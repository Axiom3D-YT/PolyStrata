// src/poly/nemochonk.cpp - Mistral 5 Nano (NemoChonk 95B-A7B) on strata-poly.
#include "nemochonk.hpp"

#include "cpu_experts.hpp"
#include "nemochonk_kernels.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {

namespace {
constexpr float kMinWeightSum = 6.103515625e-5f;
constexpr uint32_t kTypeMXFP4 = 39;
constexpr int kHc = 3;

const MetaValue* need_meta(const Shards& g, const char* key) {
    const MetaValue* v = g.get(key);
    if (!v) throw std::runtime_error(std::string("nemochonk: GGUF has no ") + key);
    return v;
}

int64_t arr_at(const MetaValue* v, int il, const char* what) {
    if (!v) throw std::runtime_error(std::string("nemochonk: no ") + what);
    if (v->type == MetaType::ARRAY) {
        if ((size_t) il >= v->items.size())
            throw std::runtime_error(std::string("nemochonk: ") + what + " ends before layer " + std::to_string(il));
        return (int64_t) v->items[(size_t) il].u;
    }
    return (int64_t) v->u;
}
}  // namespace

// ---------------------------------------------------------------- geometry / loading

void Nemochonk::load_geometry() {
    check_tu_abi("nemochonk");
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    throw std::runtime_error("nemochonk is built for CUDA and HIP in this version");
#else
    load_shape();

    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("nemochonk: unsupported model: ") + what);
    };
    const MetaValue* rbs = meta_in(*gg_, "router_bias_space");
    need(rbs && rbs->type == MetaType::STRING && (rbs->s == "score" || rbs->s == "logit"),
         "router_bias_space is not score or logit");
    router_bias_on_logits_ = rbs->s == "logit";
    need(!router_bias_on_logits_, "router_bias_space=logit is not supported yet");
    need(shape_i("hyper_connection.count") == kHc, "hyper_connection.count is not 3");
    need(shape_i("expert_gating_func") == 2, "the expert gate is not sigmoid");
    need(shape_i("expert_shared_count") == 1, "expert_shared_count is not 1");
    need(shape_i("moe_latent_size") > 0 && shape_i("moe_latent_size") % 32 == 0, "bad moe_latent_size");
    latent_ = shape_i("moe_latent_size");
    w_scale_ = shape_f("expert_weights_scale");
    w_norm_ = shape_i("expert_weights_norm") != 0;
    const MetaValue* ff = meta_in(*gg_, "feed_forward_length");
    const MetaValue* kv = meta_in(*gg_, "attention.head_count_kv");
    const MetaValue* ef = meta_in(*gg_, "expert_feed_forward_length");
    need(ff && kv && ef, "missing per-layer geometry arrays");
    n_ff_ = 0;
    n_ff_expert_ = 0;
    for (int il = 0; il < n_layer_; ++il) {
        const int64_t dff = arr_at(ff, il, "feed_forward_length");
        const int64_t eff = arr_at(ef, il, "expert_feed_forward_length");
        n_ff_ = std::max(n_ff_, (int) dff);
        if (eff > 0) {
            if (n_ff_expert_ != 0 && n_ff_expert_ != (int) eff)
                need(false, "layers use different expert_feed_forward_length values");
            n_ff_expert_ = (int) eff;
        }
    }
    n_ff_exp_ = n_ff_expert_;
    int n_dense = 0, n_moe = 0;
    for (int il = 0; il < n_layer_; ++il) {
        if (arr_at(ef, il, "expert_feed_forward_length") > 0) ++n_moe;
        else if (arr_at(ff, il, "feed_forward_length") > 0) ++n_dense;
    }
    if (const MetaValue* se = meta_in(*gg_, "expert_shared_feed_forward_length"))
        n_ff_shexp_ = (int) (se->type == MetaType::ARRAY ? se->items[0].u : se->u);
    else
        n_ff_shexp_ = n_ff_exp_;
    need((n_dense == 0 || n_ff_ > 0) && (n_moe == 0 || (n_ff_expert_ > 0 && n_ff_shexp_ > 0)),
         "bad FFN widths");

    n_head_attn_ = shape_i("attention.head_count");
    n_kv_attn_ = 1;
    head_dim_ = shape_i("attention.key_length");
    need(shape_i("attention.value_length") == head_dim_, "value and key widths differ");
    need(n_head_attn_ > 0 && head_dim_ > 0 && head_dim_ % 32 == 0 && head_dim_ <= 256, "bad attention geometry");
    idx_heads_ = shape_i("attention.indexer.head_count");
    idx_dim_ = shape_i("attention.indexer.key_length");
    idx_top_k_ = shape_i("attention.indexer.top_k");
    idx_norm_eps_ = shape_f("attention.layer_norm_epsilon");
    need(idx_heads_ > 0 && idx_heads_ <= 32 && idx_dim_ == 128 && idx_top_k_ > 0,
         "bad indexer geometry (needs 128-value keys and up to 32 heads)");

    gdp_heads_ = shape_i("ssm.group_count");
    gdp_dim_ = shape_i("ssm.state_size");
    const int time_rank = shape_i("ssm.time_step_rank");
    const int inner = shape_i("ssm.inner_size");
    need(gdp_heads_ > 0 && time_rank == gdp_heads_ && inner % gdp_heads_ == 0, "bad GDP geometry");
    gdp_v_dim_ = inner / gdp_heads_;
    gdp_r_ = 3;
    need(gdp_dim_ % 32 == 0 && gdp_dim_ <= 256 && gdp_v_dim_ > 0 && gdp_v_dim_ % 32 == 0, "bad GDP dims");
    need(shape_i("ssm.conv_kernel") == 4, "ssm.conv_kernel is not 4");
    gdp_channels_ = gdp_heads_ * (gdp_dim_ + gdp_r_ * (gdp_dim_ + gdp_v_dim_));
    need(shape_i("ssm.conv_kernel") == 4 && gdp_channels_ > 0, "bad GDP conv geometry");

    mixer_of_.assign((size_t) n_layer_, Mixer::kNone);
    ffn_of_.assign((size_t) n_layer_, Ffn::kNone);
    n_gdp_ = n_attn_ = 0;
    n_moe_ = 0;
    for (int il = 0; il < n_layer_; ++il) {
        const int64_t k = arr_at(kv, il, "attention.head_count_kv");
        need(k == 0 || k == 1, "attention.head_count_kv is neither 0 (GDP) nor 1 (attention)");
        mixer_of_[(size_t) il] = k == 0 ? Mixer::kGdp : Mixer::kAttn;
        if (k == 0) ++n_gdp_;
        else ++n_attn_;
        const int64_t dff = arr_at(ff, il, "feed_forward_length");
        const int64_t eff = arr_at(ef, il, "expert_feed_forward_length");
        if (eff > 0) {
            ffn_of_[(size_t) il] = Ffn::kMoe;
            ++n_moe_;
        } else if (dff > 0) {
            ffn_of_[(size_t) il] = Ffn::kDense;
        } else {
            ffn_of_[(size_t) il] = Ffn::kNone;
        }
    }
    need(n_gdp_ > 0, "no GDP layers");
    need(n_layer_ == (int) mixer_of_.size(), "bad layer count");
    has_attn_ = n_attn_ > 0;

    const size_t gdp_conv_floats = (size_t) 3 * (size_t) gdp_channels_;
    const size_t gdp_state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
    rec_n_calc_ = (size_t) n_gdp_ * (gdp_conv_floats + gdp_state_floats);

    // Single-sequence text-only bring-up: these paths are not enabled until their state/loop support exists.
    if (opt_.batch > 0) throw std::runtime_error("nemochonk: --batch is not supported yet");
    if (split_ || !opt_.layer_split.empty()) throw std::runtime_error("nemochonk: --layer-split is not supported yet");
    if (opt_.draft_model.size()) throw std::runtime_error("nemochonk: --draft-model is not supported yet");
    opt_.window = 1;   // no repeated-text MTP/snapshot path in this first implementation
#endif
}

void Nemochonk::begin_pass() { blocks_.assign(layers_.size(), Block{}); }

void Nemochonk::load_layer(int il) {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    (void) il;
#else
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    B.mixer = mixer_of_[(size_t) il];
    B.ffn = ffn_of_[(size_t) il];

    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) {
        return upload(tensor(il, n), blk(il, n), a, b, kF32);
    };
    auto mat = [&](const char* n, int64_t a, int64_t b) {
        return upload(tensor(il, n), blk(il, n), a, b, kAnyMat);
    };

    if (il == 0)
        hc_head_read_ = upload(gg_->find("hc_head_read.weight"), "hc_head_read.weight", kHc, 1, kF32);
    L.attn_norm = f32("attn_norm.weight", n_embd_);
    B.hc_attn_read = f32("hc_attn_read.weight", kHc, 1);
    B.hc_attn_write = f32("hc_attn_write.weight", kHc, 1);
    B.hc_attn_mix = f32("hc_attn_mix.weight", kHc, kHc);
    if (B.ffn != Ffn::kNone) {
        L.ffn_norm = f32("ffn_norm.weight", n_embd_);
        B.hc_ffn_read = f32("hc_ffn_read.weight", kHc, 1);
        B.hc_ffn_write = f32("hc_ffn_write.weight", kHc, 1);
        B.hc_ffn_mix = f32("hc_ffn_mix.weight", kHc, kHc);
    }

    if (B.mixer == Mixer::kGdp) {
        const int64_t hd = (int64_t) gdp_heads_ * gdp_dim_;
        const int64_t hv = (int64_t) gdp_heads_ * gdp_v_dim_;
        const int64_t rd = hd * gdp_r_, rv = hv * gdp_r_;
        B.wq = mat("attn_q.weight", n_embd_, hd);
        B.wk = mat("attn_k.weight", n_embd_, rd);
        B.wv = mat("attn_v.weight", n_embd_, rv);
        B.wg = mat("attn_gate.weight", n_embd_, hv);
        B.wo = mat("attn_output.weight", hv, n_embd_);
        B.conv1d = f32("ssm_conv1d.weight", 4, gdp_channels_);
        B.alpha = mat("ssm_alpha.weight", n_embd_, gdp_heads_);
        B.beta = mat("ssm_beta.weight", n_embd_, (int64_t) gdp_heads_ * gdp_r_);
        B.ssm_a = f32("ssm_a.weight", gdp_heads_, 1);
        B.ssm_dt = f32("ssm_dt.bias", gdp_heads_, 1);
        B.ssm_norm = f32("ssm_norm.weight", hv, 1);
    } else if (B.mixer == Mixer::kAttn) {
        B.wq_a = mat("attn_q.weight", n_embd_, (int64_t) n_head_attn_ * head_dim_);
        B.wk_a = mat("attn_k.weight", n_embd_, (int64_t) n_kv_attn_ * head_dim_);
        B.wv_a = mat("attn_v.weight", n_embd_, (int64_t) n_kv_attn_ * head_dim_);
        B.wo_a = mat("attn_output.weight", (int64_t) n_head_attn_ * head_dim_, n_embd_);
        B.idx_k = mat("indexer.attn_k.weight", n_embd_, idx_dim_);
        B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_, 1);
        B.idx_k_norm_b = f32("indexer.k_norm.bias", idx_dim_, 1);
        B.idx_q_b = mat("indexer.attn_q_b.weight", n_embd_, (int64_t) idx_heads_ * idx_dim_);
        B.idx_proj = mat("indexer.proj.weight", n_embd_, idx_heads_);
        B.idx_q_norm = f32("indexer.q_norm.weight", n_embd_, 1);
        B.idx_q_norm_b = f32("indexer.q_norm.bias", n_embd_, 1);
    }

    if (B.ffn == Ffn::kDense) {
        B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
        B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
    } else if (B.ffn == Ffn::kMoe) {
        B.ffn_pre_exp_norm = f32("ffn_pre_exp_norm.weight", n_embd_);
        B.hc_moe_read = f32("hc_moe_read.weight", kHc, 1);
        B.routed_norm = f32("ffn_routed_norm.weight", latent_, 1);
        B.latent_down = mat("ffn_latent_down.weight", n_embd_, latent_);
        B.latent_up = mat("ffn_latent_up.weight", latent_, n_embd_);
        if (const TensorInfo* b = tensor(il, "exp_probs_b.bias")) {
            if (b->type != kTypeF32 || (int64_t) b->elements() != n_expert_)
                throw std::runtime_error(blk(il, "exp_probs_b.bias") + " is " + shape_of(*b) +
                                         ", expected F32 [" + std::to_string(n_expert_) + "]");
            home(*b).payload(*b);
            B.probs_b.resize((size_t) n_expert_);
            std::memcpy(B.probs_b.data(), home(*b).data(*b), (size_t) n_expert_ * sizeof(float));
        } else {
            B.probs_b.assign((size_t) n_expert_, 0.f);
        }
        L.exp_embd = latent_;
        L.ungated = true;
        L.sqrelu = true;
        load_moe(il, true);
    }
#endif
}

void Nemochonk::on_loaded() {
    // The whole layer has already run inside layer_head(); the base MoE dispatcher must not run a second time.
    for (Layer& L : layers_) L.moe = false;
}

int Nemochonk::widest() const {
    return std::max({n_embd_, n_ff_, n_ff_exp_, n_ff_shexp_, n_head_attn_ * head_dim_, latent_});
}

// ---------------------------------------------------------------- caches / state

void Nemochonk::alloc_caches() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    throw std::runtime_error("nemochonk is built for CUDA and HIP in this version");
#else
    // GDP state slices in state_ (base allocates and zeroes state_ before calling alloc_caches()).
    size_t off = 0;
    for (size_t il = 0; il < blocks_.size(); ++il) {
        Block& B = blocks_[il];
        if (mixer_of_[il] != Mixer::kGdp) continue;
        const size_t conv_floats = (size_t) 3 * (size_t) gdp_channels_;
        const size_t state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
        B.state_off = off;
        B.state_len = conv_floats + state_floats;
        B.conv_state = state_ + off;
        off += conv_floats;
        B.gdp_state = state_ + off;
        off += state_floats;
    }
    if (off != rec_n_calc_) throw std::logic_error("nemochonk: state offsets disagree with recurrent_floats()");

    if (has_attn_) {
        const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
        const size_t idx_row = (size_t) idx_dim_ * sizeof(float);
        for (size_t il = 0; il < blocks_.size(); ++il) {
            if (mixer_of_[il] != Mixer::kAttn) continue;
            Block& B = blocks_[il];
            B.k_cache = (uint16_t*) kv_alloc(kv_row, 1);
            B.v_cache = (uint16_t*) kv_alloc(kv_row, 1);
            B.idx_keys = (float*) kv_alloc(idx_row, 1);
        }
    }
    caches_ready_ = true;
#endif
}

void Nemochonk::assign_scratch() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
#else
    const size_t n = (size_t) buf_rows_;
    const size_t e = (size_t) n_embd_;
    auto fb = [&](size_t count) { return fbuf(count); };
    shortcut_ = fb(n * e);
    if (n_gdp_ > 0) {
        const size_t h = (size_t) gdp_heads_, d = (size_t) gdp_dim_, v = (size_t) gdp_v_dim_, r = (size_t) gdp_r_;
        gdp_q_ = fb(n * h * d);
        gdp_k_ = fb(n * r * h * d);
        gdp_v_ = fb(n * r * h * v);
        gdp_conv_ = fb(n * (size_t) gdp_channels_);
        gdp_gate_ = fb(n * h * v);
        gdp_alpha_ = fb(n * h);
        gdp_beta_ = fb(n * r * h);
        gdp_o_ = fb(n * h * v);
        gdp_out_ = fb(n * h * v);
    }
    if (has_attn_) {
        const size_t hd = (size_t) n_head_attn_ * (size_t) head_dim_;
        const size_t kvd = (size_t) n_kv_attn_ * (size_t) head_dim_;
        q_ = fb(n * hd);
        k_ = fb(n * kvd);
        v_ = fb(n * kvd);
        att_ = fb(n * hd);
        idx_k_ = fb(n * (size_t) idx_dim_);
        idx_q_ = fb(n * (size_t) idx_heads_ * (size_t) idx_dim_);
        idx_w_ = fb(n * (size_t) idx_heads_);
        sel_ = (int32_t*) fb(n * (size_t) idx_top_k_);
        score_rows_ = (int) std::max<size_t>(1, std::min<size_t>(n, 8));
        score_ = fb((size_t) score_rows_ * (size_t) opt_.max_context);
    }
    if (n_moe_ > 0) {
        latent_in_ = fb(n * (size_t) latent_);
        latent_out_ = fb(n * (size_t) latent_);
        hid_ = fb((size_t) n_ff_expert_);
        expert_out_ = fb((size_t) latent_);
        const size_t xl = (kernels::native_q8_1_bytes(latent_) + 3) / 4;
        const size_t xh = (kernels::native_q8_1_bytes(n_ff_expert_) + 3) / 4;
        xq_lat_ = (void*) fb(xl);
        xq_hid_ = (void*) fb(xh);
    }
#endif
}

size_t Nemochonk::card_row_bytes() const {
    if (!has_attn_) return 0;
    const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(float);
    return (size_t) n_attn_ * (2 * kv_row + idx_row);
}

void Nemochonk::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    if (!has_attn_ || n == 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(float);
    const size_t kv_bytes = (size_t) n * kv_row, idx_bytes = (size_t) n * idx_row;
    for (const Block& B : blocks_) {
        if (!B.k_cache) continue;
        ck(cudaMemcpy(dst, (const uint8_t*) B.k_cache + (size_t) first * kv_row, kv_bytes, cudaMemcpyDeviceToHost),
           "save rows");
        dst += kv_bytes;
        ck(cudaMemcpy(dst, (const uint8_t*) B.v_cache + (size_t) first * kv_row, kv_bytes, cudaMemcpyDeviceToHost),
           "save rows");
        dst += kv_bytes;
        ck(cudaMemcpy(dst, (const uint8_t*) B.idx_keys + (size_t) first * idx_row, idx_bytes, cudaMemcpyDeviceToHost),
           "save rows");
        dst += idx_bytes;
    }
}

void Nemochonk::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context)
        throw std::logic_error("load_rows: the rows are outside what was saved");
    if (!has_attn_ || n == 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "load rows");
    const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(float);
    const size_t kv_all = (size_t) count * kv_row, idx_all = (size_t) count * idx_row;
    const size_t kv_skip = (size_t) (first - from) * kv_row, idx_skip = (size_t) (first - from) * idx_row;
    const size_t kv_bytes = (size_t) n * kv_row, idx_bytes = (size_t) n * idx_row;
    for (Block& B : blocks_) {
        if (!B.k_cache) continue;
        ck(cudaMemcpy((uint8_t*) B.k_cache + (size_t) first * kv_row, src + kv_skip, kv_bytes, cudaMemcpyHostToDevice),
           "load rows");
        src += kv_all;
        ck(cudaMemcpy((uint8_t*) B.v_cache + (size_t) first * kv_row, src + kv_skip, kv_bytes, cudaMemcpyHostToDevice),
           "load rows");
        src += kv_all;
        ck(cudaMemcpy((uint8_t*) B.idx_keys + (size_t) first * idx_row, src + idx_skip, idx_bytes,
                      cudaMemcpyHostToDevice),
           "load rows");
        src += idx_all;
    }
}

void Nemochonk::save_layer(int il, int64_t, uint8_t* dst) {
    const Block& B = blocks_[(size_t) il];
    if (B.state_len == 0 || !state_) return;
    ck(cudaMemcpyAsync(dst + B.state_off * sizeof(float), state_ + B.state_off, B.state_len * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "save state");
}

// ---------------------------------------------------------------- forward

void Nemochonk::layer_head(Layer& L, int il, int n) {
    if (n <= 0) return;
    Block& B = blocks_[(size_t) il];
    // Pre-mixer read (and the shortcut read from the same streams, while they are still pre-mixer).
    nemochonk::hc3_sum(r_, fp(B.hc_attn_read), cur_, n_embd_, n, st_);
    rms_norm(cur_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
    if (B.ffn == Ffn::kMoe) {
        nemochonk::hc3_sum(r_, fp(B.hc_moe_read), cur_, n_embd_, n, st_);
        rms_norm(cur_, fp(B.ffn_pre_exp_norm), shortcut_, n_embd_, n, rms_eps_, st_);
    }
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    if (B.mixer == Mixer::kGdp) {
        gdp_layer(B, il, n);
    } else {
        attn_layer(B, il, n, pos_);
    }
    nemochonk::hc3_write(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, n_embd_, n, st_);

    if (B.ffn == Ffn::kNone) return;
    nemochonk::hc3_sum(r_, fp(B.hc_ffn_read), cur_, n_embd_, n, st_);
    rms_norm(cur_, fp(L.ffn_norm), xn_, n_embd_, n, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_ * n, 1, st_);
    if (B.ffn == Ffn::kDense) dense_ffn(B, il, n);
    else moe_ffn(B, il, n);
    nemochonk::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, n_embd_, n, st_);
}

void Nemochonk::layer_tail(Layer&, int, int) {}

void Nemochonk::output_rows(int first, int rows, float* h) {
    nemochonk::hc3_sum(r_ + (size_t) first * (size_t) streams() * (size_t) n_embd_, fp(hc_head_read_), cur_, n_embd_,
                       rows, st_);
    rms_norm(cur_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

void Nemochonk::dense_ffn(const Block& B, int il, int n) {
    (void) il;
    lin(B.ffn_up, xn_, h_, n, xq_);
    nemochonk::sqrelu_clamp(h_, h_, n * n_ff_, 16.0f, st_);
    lin(B.ffn_down, h_, fo_, n);
}

void Nemochonk::gdp_layer(Block& B, int il, int n) {
    (void) il;
    const size_t h = (size_t) gdp_heads_, d = (size_t) gdp_dim_, v = (size_t) gdp_v_dim_, r = (size_t) gdp_r_;
    lin(B.wq, xn_, gdp_q_, n, xq_);
    lin(B.wk, xn_, gdp_k_, n, xq_);
    lin(B.wv, xn_, gdp_v_, n, xq_);
    lin(B.wg, xn_, gdp_gate_, n, xq_);
    lin(B.alpha, xn_, gdp_alpha_, n, xq_);
    lin(B.beta, xn_, gdp_beta_, n, xq_);

    const size_t q_channels = h * d, k_channels = r * h * d, v_channels = r * h * v;
    float* qc = gdp_conv_;
    float* kc = qc + n * q_channels;
    float* vc = kc + n * k_channels;
    const float* conv_w = fp(B.conv1d);
    conv4_silu(gdp_q_, B.conv_state, conv_w, qc, (int) q_channels, n, st_);
    conv4_silu(gdp_k_, B.conv_state + 3 * q_channels, conv_w + 4 * q_channels, kc, (int) k_channels, n, st_);
    conv4_silu(gdp_v_, B.conv_state + 3 * (q_channels + k_channels), conv_w + 4 * (q_channels + k_channels),
                        vc, (int) v_channels, n, st_);
    nemochonk::l2_norm_rows(qc, n * (int) h, (int) d, 1e-6f, 1.0f / sqrtf((float) d), st_);
    nemochonk::l2_norm_rows(kc, n * (int) (r * h), (int) d, 1e-6f, 1.0f, st_);
    nemochonk::gdp_recurrence(qc, kc, vc, gdp_alpha_, gdp_beta_, fp(B.ssm_dt), fp(B.ssm_a), B.gdp_state,
                              gdp_o_, n, (int) h, (int) d, (int) v, (int) r, 1e-6f, st_);
    nemochonk::gdp_gate_norm(gdp_o_, gdp_gate_, fp(B.ssm_norm), gdp_out_, n, (int) h, (int) v, rms_eps_, st_);
    lin(B.wo, gdp_out_, ao_, n);
}

void Nemochonk::attn_layer(Block& B, int il, int n, int64_t pos) {
    (void) il;
    lin(B.wq_a, xn_, q_, n, xq_);
    lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
    const int kv_dim = n_kv_attn_ * head_dim_;
    store_f16(k_, B.k_cache, kv_dim, pos, n, st_);
    store_f16(v_, B.v_cache, kv_dim, pos, n, st_);

    // Indexer keys (LayerNorm with bias) and queries.
    lin(B.idx_k, xn_, h_, n, xq_);
    layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, n, idx_norm_eps_, st_);
    ck(cudaMemcpyAsync(B.idx_keys + (size_t) pos * (size_t) idx_dim_, idx_k_, (size_t) n * (size_t) idx_dim_ * sizeof(float),
                       cudaMemcpyDeviceToDevice, cs(st_)),
       "indexer keys");
    layer_norm(xn_, fp(B.idx_q_norm), fp(B.idx_q_norm_b), fo_, n_embd_, n, idx_norm_eps_, st_);
    lin(B.idx_q_b, fo_, idx_q_, n);
    lin(B.idx_proj, xn_, idx_w_, n, xq_);

    const int dense = (int) std::clamp<int64_t>((int64_t) idx_top_k_ - pos, 0, n);
    if (dense < n) {
        for (int t0 = dense; t0 < n;) {
            const int c = std::min(score_rows_, n - t0);
            idx_score(idx_q_ + (size_t) t0 * (size_t) idx_heads_ * (size_t) idx_dim_,
                               idx_w_ + (size_t) t0 * (size_t) idx_heads_, B.idx_keys, score_,
                               opt_.max_context, idx_dim_, idx_heads_, 1, pos + t0, c, st_);
            idx_select(score_, opt_.max_context, sel_ + (size_t) t0 * (size_t) idx_top_k_, idx_top_k_,
                                idx_top_k_, 1, pos + t0, c, st_);
            t0 += c;
        }
    }
    nemochonk::attend(q_, B.k_cache, B.v_cache, sel_, idx_top_k_, idx_top_k_, dense, pos, n, n_head_attn_, head_dim_,
                      1.0f / sqrtf((float) head_dim_), att_, st_);
    lin(B.wo_a, att_, ao_, n);
}

void Nemochonk::route(int il, const float* logits, int32_t, int* ids, float* w, float* tmp) const {
    const Block& B = blocks_[(size_t) il];
    float* probs = tmp;
    float* pick = tmp + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        const float p = 1.0f / (1.0f + std::exp(-logits[e]));
        probs[e] = p;
        pick[e] = p + B.probs_b[(size_t) e];
    }
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (pick[e] > pick[best]) best = e;
        pick[best] = -INFINITY;
        ids[k] = best;
        w[k] = probs[best];
        sum += w[k];
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.0f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.0f) w[k] *= w_scale_;
    }
}

void Nemochonk::cpu_experts(const Layer& L, const std::vector<int>& ids, const std::vector<int>& rows,
                            const std::vector<float>& weights, const float* x_host, float* out_host) {
    using namespace strata::quant;
    const Arith arith = default_arith();
    const DotKernel* dot = dot_kernel(Type::MXFP4, arith);
    const ActKernel* act = act_kernel(Type::Q8_0, arith);
    if (!dot || !dot->fn || !act || !act->fn)
        throw std::runtime_error("nemochonk: no MXFP4/Q8_0 CPU dot kernel on this CPU");
    const size_t up_row = strata::quant::row_bytes((int) Type::MXFP4, latent_);
    const size_t down_row = strata::quant::row_bytes((int) Type::MXFP4, n_ff_expert_);
    const size_t act_row_lat = (size_t) (latent_ / 32) * 34;
    const size_t act_row_hid = (size_t) (n_ff_expert_ / 32) * 34;
    constexpr size_t kChunk = 16;
    std::vector<float> hidden(kChunk * (size_t) n_ff_expert_);
    std::vector<uint8_t> actq(kChunk * act_row_lat);
    std::vector<uint8_t> hidq(kChunk * act_row_hid);
    std::vector<float> job_out(kChunk * (size_t) latent_);
    for (size_t base = 0; base < ids.size(); base += kChunk) {
        const int c = (int) std::min(kChunk, ids.size() - base);
        for (int j = 0; j < c; ++j)
            act->fn(x_host + (size_t) rows[base + (size_t) j] * (size_t) latent_, actq.data() + (size_t) j * act_row_lat,
                    latent_);
        const int gu_tasks = n_ff_expert_ / 32;
        const auto up_task = [&](int task) {
            const int j = task / gu_tasks, r0 = (task % gu_tasks) * 32;
            const int e = ids[base + (size_t) j];
            const uint8_t* up = L.exp_gate + (size_t) e * L.gu_stride;
            const uint8_t* aq = actq.data() + (size_t) j * act_row_lat;
            float* dst = hidden.data() + (size_t) j * (size_t) n_ff_expert_;
            for (int r = 0; r < 32; ++r) {
                float s = 0.f;
                dot->fn(latent_, &s, up + (size_t) (r0 + r) * up_row, aq);
                const float t = std::tanh(s / 16.0f);
                const float z = t > 0.f ? t * 16.0f : 0.f;
                dst[r0 + r] = z * z;
            }
        };
        if (workers_) workers_->run(c * gu_tasks, up_task);
        else for (int t = 0; t < c * gu_tasks; ++t) up_task(t);
        for (int j = 0; j < c; ++j)
            act->fn(hidden.data() + (size_t) j * (size_t) n_ff_expert_, hidq.data() + (size_t) j * act_row_hid,
                    n_ff_expert_);
        const int dn_tasks = latent_ / 32;
        const auto dn_task = [&](int task) {
            const int j = task / dn_tasks, r0 = (task % dn_tasks) * 32;
            const int e = ids[base + (size_t) j];
            const uint8_t* down = L.exp_down + (size_t) e * L.d_bytes;
            const uint8_t* hq = hidq.data() + (size_t) j * act_row_hid;
            float* dst = job_out.data() + (size_t) j * (size_t) latent_;
            for (int r = 0; r < 32; ++r) {
                float s = 0.f;
                dot->fn(n_ff_expert_, &s, down + (size_t) (r0 + r) * down_row, hq);
                dst[r0 + r] = s;
            }
        };
        if (workers_) workers_->run(c * dn_tasks, dn_task);
        else for (int t = 0; t < c * dn_tasks; ++t) dn_task(t);
        for (int j = 0; j < c; ++j) {
            const float w = weights[base + (size_t) j];
            float* dst = out_host + (size_t) rows[base + (size_t) j] * (size_t) latent_;
            const float* src = job_out.data() + (size_t) j * (size_t) latent_;
            for (int d = 0; d < latent_; ++d) dst[d] += w * src[d];
        }
    }
}

void Nemochonk::moe_ffn(const Block& B, int il, int n) {
    Layer& L = layers_[(size_t) il];
    // Shared expert: ungated squared-ReLU, reads the post-mixer normed input (xn_).
    lin(L.sh_up, xn_, h_, n, xq_);
    nemochonk::sqrelu_clamp(h_, h_, n * n_ff_shexp_, 16.0f, st_);
    lin(L.sh_down, h_, fo_, n);

    // Router logits on the pre-mixer normed shortcut.
    lin(L.gate_inp, shortcut_, rl_, n);
    const size_t ne = (size_t) n_expert_;
    std::vector<float> hlog((size_t) n * ne);
    ck(cudaMemcpyAsync(hlog.data(), rl_, hlog.size() * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "router");
    ck(cudaStreamSynchronize(cs(st_)), "router");
    std::vector<int32_t> ids((size_t) n * (size_t) n_used_);
    std::vector<float> ws((size_t) n * (size_t) n_used_);
    std::vector<float> tmp(2 * ne);
    for (int t = 0; t < n; ++t)
        route(il, hlog.data() + (size_t) t * ne, tok_ ? tok_[t] : -1, ids.data() + (size_t) t * n_used_,
              ws.data() + (size_t) t * n_used_, tmp.data());

    lin(B.latent_down, shortcut_, latent_in_, n);

    if (n >= 64) {
        // Prompt batch: group all tokens' uncached experts by expert on the CPU, so each expert's weights are read
        // once for all its uses instead of once per token.
        const size_t nl = (size_t) n * (size_t) latent_;
        std::vector<float> lin_h(nl), lat_h(nl, 0.f);
        ck(cudaMemcpyAsync(lin_h.data(), latent_in_, nl * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "latent input");
        ck(cudaStreamSynchronize(cs(st_)), "latent input");
        std::vector<CpuExpert> ce;
        ce.reserve((size_t) n * (size_t) n_used_);
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used_; ++k) {
                const int e = ids[(size_t) t * n_used_ + k];
                const float w = ws[(size_t) t * n_used_ + k];
                if (e < 0 || e >= n_expert_ || w == 0.f) continue;
                const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
                if (ui < use_.size()) ++use_[ui];
                ++stats_.cpu_experts;
                CpuExpert c{};
                c.gate = c.up = L.exp_gate + (size_t) e * L.gu_stride;
                c.down = L.exp_down + (size_t) e * L.d_bytes;
                c.weight = w;
                c.row = t;
                ce.push_back(c);
            }
        }
        if (!ce.empty())
            strata::poly::cpu_experts(*workers_, ce.data(), (int) ce.size(), n, (int) L.gu_type, (int) L.u_type,
                                      (int) L.d_type, latent_, n_ff_expert_, lin_h.data(), 16.0f, false, lat_h.data(),
                                      nullptr, nullptr, nullptr, 0.f, 0.f, true);
        ck(cudaMemcpyAsync(latent_out_, lat_h.data(), nl * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "latent out");
        ck(cudaStreamSynchronize(cs(st_)), "latent out");
        rms_norm(latent_out_, fp(B.routed_norm), latent_out_, latent_, n, rms_eps_, st_);
        lin(B.latent_up, latent_out_, h_, n);
        axpy(h_, 1.0f, fo_, n * n_embd_, true, st_);
        return;
    }

    ck(cudaMemsetAsync(latent_out_, 0, (size_t) n * (size_t) latent_ * sizeof(float), cs(st_)), "latent out");

    std::vector<int> cpu_ids, cpu_rows;
    std::vector<float> cpu_w;
    cpu_ids.reserve((size_t) n * (size_t) n_used_);
    cpu_rows.reserve((size_t) n * (size_t) n_used_);
    cpu_w.reserve((size_t) n * (size_t) n_used_);
    for (int t = 0; t < n; ++t) {
        for (int k = 0; k < n_used_; ++k) {
            const int e = ids[(size_t) t * n_used_ + k];
            const float w = ws[(size_t) t * n_used_ + k];
            if (e < 0 || e >= n_expert_ || w == 0.f) continue;
            const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
            if (ui < use_.size()) ++use_[ui];
            if (L.slot[(size_t) e]) {
                ++stats_.gpu_experts;
                const uint8_t* up = L.slot[(size_t) e];
                const uint8_t* down = up + L.gu2();
                kernels::native_quantize_q8_1(latent_in_ + (size_t) t * latent_, xq_lat_, latent_, 1, st_);
                kernels::native_mmvq(kTypeMXFP4, up, xq_lat_, hid_, latent_, n_ff_expert_, 1, st_);
                nemochonk::sqrelu_clamp(hid_, hid_, n_ff_expert_, 16.0f, st_);
                kernels::native_quantize_q8_1(hid_, xq_hid_, n_ff_expert_, 1, st_);
                kernels::native_mmvq(kTypeMXFP4, down, xq_hid_, expert_out_, n_ff_expert_, latent_, 1, st_);
                axpy(expert_out_, w, latent_out_ + (size_t) t * latent_, latent_, true, st_);
            } else {
                ++stats_.cpu_experts;
                cpu_ids.push_back(e);
                cpu_rows.push_back(t);
                cpu_w.push_back(w);
            }
        }
    }
    if (!cpu_ids.empty()) {
        std::vector<float> lin_h((size_t) n * (size_t) latent_);
        ck(cudaMemcpyAsync(lin_h.data(), latent_in_, lin_h.size() * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "latent input");
        ck(cudaStreamSynchronize(cs(st_)), "latent input");
        std::vector<float> lat_cpu((size_t) n * (size_t) latent_, 0.f);
        cpu_experts(L, cpu_ids, cpu_rows, cpu_w, lin_h.data(), lat_cpu.data());
        std::vector<float> lat_dev((size_t) n * (size_t) latent_);
        ck(cudaMemcpyAsync(lat_dev.data(), latent_out_, lat_dev.size() * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "latent out");
        ck(cudaStreamSynchronize(cs(st_)), "latent out");
        for (size_t i = 0; i < lat_dev.size(); ++i) lat_dev[i] += lat_cpu[i];
        ck(cudaMemcpyAsync(latent_out_, lat_dev.data(), lat_dev.size() * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
           "latent out");
    }
    rms_norm(latent_out_, fp(B.routed_norm), latent_out_, latent_, n, rms_eps_, st_);
    lin(B.latent_up, latent_out_, h_, n);
    axpy(h_, 1.0f, fo_, n * n_embd_, true, st_);
}

}  // namespace strata::poly
