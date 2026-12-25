// src/poly/nemochonk.cpp - Mistral 5 Nano (NemoChonk 95B-A7B) on strata-poly.
#include "nemochonk.hpp"

#include "cpu_experts.hpp"
#include "dense_tc.hpp"
#include "dflash2_poly.hpp"
#include "draft_head_q4.hpp"
#include "draft_head_screen.hpp"
#include "nemochonk_kernels.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "runtime.hpp"
#include "stage_copy.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/native_mmvq.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
#include "strata/kernels/gdn_mma.hpp"
#endif

#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include <cuda_runtime.h>
#endif

namespace strata::poly {

namespace {
constexpr float kMinWeightSum = 6.103515625e-5f;

// ---------------------------------------------------------------- optional phase timing (STRATA_NEMO_PROFILE)
// 0: off; 1: sync the stream at each phase boundary for clean device phase times; 2: host-side times only.
struct NemoProfile {
    int mode = 0;
    double acc[32] = {};
    int frames = 0;
    NemoProfile() {
        const char* v = std::getenv("STRATA_NEMO_PROFILE");
        if (v && *v) mode = std::atoi(v);
    }
};
NemoProfile& nprof() {
    static NemoProfile p;
    return p;
}
const char* const kNemoProfNames[32] = {
    "pre_norm", "mixer", "ffn_pre", "ffn", "post", "gdp_proj", "gdp_conv", "gdp_recur", "gdp_wo",
    "attn_proj", "attn_idx", "attn_core", "attn_wo", "moe_router", "moe_shared", "moe_experts",
    "moe_out", "dense_ffn", "output", "cpu_host", "event_wait", "gpu_launch", "layer_host", "moe_host",
    "prompt_copy", "route_host", "layer_total", "prompt_route_host",
};
inline double nemo_now_ms() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clock::now().time_since_epoch()).count();
}
void nemo_prof_add(int idx, double ms) {
    nprof().acc[idx] += ms;
}
void nemo_prof_frame(int n) {
    NemoProfile& p = nprof();
    if (p.mode == 0) return;
    ++p.frames;
    if (p.frames < 16) return;
    std::fprintf(stderr, "nemo prof%s n=%d frames=%d:", p.mode == 1 ? "[sync]" : "[host]", n, p.frames);
    for (int i = 0; i < 28; ++i) {
        if (p.acc[i] > 0.0) std::fprintf(stderr, " %s=%.2f", kNemoProfNames[i], p.acc[i] / p.frames);
    }
    std::fprintf(stderr, "\n");
    std::fflush(stderr);
    std::memset(p.acc, 0, sizeof(p.acc));
    p.frames = 0;
}
constexpr uint32_t kTypeQ8_0 = 8;
constexpr int kHc = 3;

/// Matrices of these types read the float activation directly: a Q8_1-only activation helper's output must be
/// written back to the float buffer before their lin() call.
bool float_matrix(uint32_t type) { return type == kTypeF32 || type == kTypeBF16; }

/// One launch for several Q8_0 projections sharing one already-quantized input (native_mmvq_many): the same bits
/// as the separate lin() calls, when every matrix is plain Q8_0 of the same input width.
struct DecodeMat {
    const Dev* w;
    float* y;
};
bool decode_q8_many(int n_in, const DecodeMat* mats, int count, const void* xq, void* stream) {
    if (count < 1 || count > 8 || !xq) return false;
    kernels::NativeMmvqMany m{};
    m.count = count;
    for (int i = 0; i < count; ++i) {
        const Dev* w = mats[i].w;
        if (!w || !w->p || w->type != kTypeQ8_0 || w->scale != 1.0f || w->n_in != n_in || w->n_out <= 0 || !mats[i].y)
            return false;
        m.w[i] = w->p;
        m.x_q8_1[i] = xq;
        m.y[i] = mats[i].y;
        m.n_out[i] = w->n_out;
    }
    if (!kernels::native_mmvq_many_fits((int) kTypeQ8_0, m, n_in)) return false;
    kernels::native_mmvq_many((int) kTypeQ8_0, m, n_in, stream);
    return true;
}

/// One launch for 1..8 projections of mixed quantized types (Q8_0, Q4_K, Q5_K, Q6_K) sharing one Q8_1 input across
/// ncols = 1..8 (CUDA only; bitwise identical to separate native_mmvq calls).
bool decode_mixed_many(int n_in, const DecodeMat* mats, int count, int ncols, const void* xq, void* stream) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (count < 1 || count > 8 || ncols < 1 || ncols > 8 || !xq) return false;
    kernels::NativeMmvqMany m{};
    int types[8] = {};
    m.count = count;
    for (int i = 0; i < count; ++i) {
        const Dev* w = mats[i].w;
        if (!w || !w->p || w->scale != 1.0f || w->n_in != n_in || w->n_out <= 0 || !mats[i].y) return false;
        types[i] = (int) w->type;
        m.w[i] = w->p;
        m.x_q8_1[i] = xq;
        m.y[i] = mats[i].y;
        m.n_out[i] = w->n_out;
    }
    if (ncols == 1) {
        if (!kernels::native_mmvq_mixed_fits(types, m, n_in)) return false;
        return kernels::native_mmvq_mixed(types, m, n_in, stream);
    }
    if (!kernels::native_mmvq_mixed_rows_fits(types, m, n_in, ncols)) return false;
    return kernels::native_mmvq_mixed_rows(types, m, n_in, ncols, stream);
#else
    (void) n_in, (void) mats, (void) count, (void) ncols, (void) xq, (void) stream;
    return false;
#endif
}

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
    need(gdp_dim_ == 32 || gdp_dim_ == 64 || gdp_dim_ == 128 || gdp_dim_ == 256, "GDP state_size is not 32/64/128/256");
    need(n_used_ <= 32, "expert_used_count over 32 is not supported");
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
            last_moe_il_ = il;
            ++n_moe_;
        } else if (dff > 0) {
            ffn_of_[(size_t) il] = Ffn::kDense;
        } else {
            ffn_of_[(size_t) il] = Ffn::kNone;
        }
    }
    need(n_gdp_ > 0, "no GDP layers");
    need(n_layer_ == (int) mixer_of_.size(), "bad layer count");
    if (draft_) {
        mixer_of_.push_back(Mixer::kAttn);
        ffn_of_.push_back(Ffn::kMoe);
        ++n_attn_;
        ++n_moe_;
    }
    has_attn_ = n_attn_ > 0;

    const size_t gdp_conv_floats = (size_t) 3 * (size_t) gdp_channels_;
    const size_t gdp_state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
    rec_n_calc_ = (size_t) n_gdp_ * (gdp_conv_floats + gdp_state_floats);

    // Parallel slots: each sequence has its own state and KV/index caches (Engine binds them a row at a time).
    if (opt_.kv_resident > 0) throw std::runtime_error("nemochonk: --kv-resident is not supported yet");
    if (const char* v = std::getenv("STRATA_NEMO_RO_VERIFY")) ro_verify_en_ = !(v[0] == '0');
    dense_type_ = 0;
    dense_requant_head_ = false;
    if (!opt_.dense_requant.empty()) {
        if (!parse_dense_requant(opt_.dense_requant, dense_type_, dense_requant_head_))
            throw std::runtime_error("--dense-requant takes q4_k, q4_0, q5_0, q5_k or iq4_nl (with optional +head "
                                     "suffix), not \"" +
                                     opt_.dense_requant + "\"");
        guess_type_ = dense_type_;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
        // Enable B6=2 (bitwise-exact 2-row-per-block multi-column MMVQ for Q4_K/Q5_K/Q6_K/IQ4_XS) on CUDA
        // when dense weights are requantized, unless explicitly overridden by STRATA_B6_MMVQ_ROWS.
        const char* b6_env = std::getenv("STRATA_B6_MMVQ_ROWS");
        if ((!b6_env || !*b6_env) && prev_b6_rows_ < 0) {
            prev_b6_rows_ = kernels::native_mmvq_b6_rows();
            kernels::native_mmvq_set_b6_rows(2);
        }
#endif
    }
#endif
}

size_t Nemochonk::recurrent_floats() const {
    const size_t gdp_conv_floats = (size_t) 3 * (size_t) gdp_channels_;
    const size_t gdp_state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
    size_t card_gdp = 0;
    for (int il = 0; il < n_layer_; ++il) {
        if (runs(il) && mixer_of_[(size_t) il] == Mixer::kGdp) ++card_gdp;
    }
    return card_gdp * (gdp_conv_floats + gdp_state_floats);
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
    const bool is_draft = (il == n_layer_);

    const Want dense_mat = dense_type_ ? kGuessMat : kAnyMat;
    auto f32 = [&](const char* n, int64_t a, int64_t b = 1) {
        return upload(tensor(il, n), blk(il, n), a, b, kF32);
    };
    auto mat = [&](const char* n, int64_t a, int64_t b) {
        return upload(tensor(il, n), blk(il, n), a, b, kAnyMat);
    };
    auto dmat = [&](const char* n, int64_t a, int64_t b) {
        return upload(tensor(il, n), blk(il, n), a, b, dense_mat);
    };

    if (!next_ && !hc_head_read_.p)
        hc_head_read_ = upload(gg_->find("hc_head_read.weight"), "hc_head_read.weight", kHc, 1, kF32);
    L.attn_norm = f32("attn_norm.weight", n_embd_);
    if (!is_draft) {
        B.hc_attn_read = f32("hc_attn_read.weight", kHc, 1);
        B.hc_attn_write = f32("hc_attn_write.weight", kHc, 1);
        B.hc_attn_mix = f32("hc_attn_mix.weight", kHc, kHc);
    }
    if (B.ffn != Ffn::kNone) {
        L.ffn_norm = f32("ffn_norm.weight", n_embd_);
        if (!is_draft) {
            B.hc_ffn_read = f32("hc_ffn_read.weight", kHc, 1);
            B.hc_ffn_write = f32("hc_ffn_write.weight", kHc, 1);
            B.hc_ffn_mix = f32("hc_ffn_mix.weight", kHc, kHc);
        }
    }

    if (B.mixer == Mixer::kGdp) {
        const int64_t hd = (int64_t) gdp_heads_ * gdp_dim_;
        const int64_t hv = (int64_t) gdp_heads_ * gdp_v_dim_;
        const int64_t rd = hd * gdp_r_, rv = hv * gdp_r_;
        B.wq = dmat("attn_q.weight", n_embd_, hd);
        B.wk = dmat("attn_k.weight", n_embd_, rd);
        B.wv = dmat("attn_v.weight", n_embd_, rv);
        B.wg = dmat("attn_gate.weight", n_embd_, hv);
        B.wo = dmat("attn_output.weight", hv, n_embd_);
        B.conv1d = f32("ssm_conv1d.weight", 4, gdp_channels_);
        B.alpha = mat("ssm_alpha.weight", n_embd_, gdp_heads_);
        B.beta = mat("ssm_beta.weight", n_embd_, (int64_t) gdp_heads_ * gdp_r_);
        B.ssm_a = f32("ssm_a.weight", gdp_heads_, 1);
        B.ssm_dt = f32("ssm_dt.bias", gdp_heads_, 1);
        B.ssm_norm = f32("ssm_norm.weight", hv, 1);
    } else if (B.mixer == Mixer::kAttn) {
        B.wq_a = dmat("attn_q.weight", n_embd_, (int64_t) n_head_attn_ * head_dim_);
        B.wk_a = dmat("attn_k.weight", n_embd_, (int64_t) n_kv_attn_ * head_dim_);
        B.wv_a = dmat("attn_v.weight", n_embd_, (int64_t) n_kv_attn_ * head_dim_);
        B.wo_a = dmat("attn_output.weight", (int64_t) n_head_attn_ * head_dim_, n_embd_);
        if (!basinkv_on()) {
            B.idx_k = mat("indexer.attn_k.weight", n_embd_, idx_dim_);
            B.idx_k_norm = f32("indexer.k_norm.weight", idx_dim_, 1);
            B.idx_k_norm_b = f32("indexer.k_norm.bias", idx_dim_, 1);
            B.idx_q_b = mat("indexer.attn_q_b.weight", n_embd_, (int64_t) idx_heads_ * idx_dim_);
            B.idx_proj = mat("indexer.proj.weight", n_embd_, idx_heads_);
            B.idx_q_norm = f32("indexer.q_norm.weight", n_embd_, 1);
            B.idx_q_norm_b = f32("indexer.q_norm.bias", n_embd_, 1);
        }
    }

    if (B.ffn == Ffn::kDense) {
        B.ffn_up = dmat("ffn_up.weight", n_embd_, n_ff_);
        B.ffn_down = dmat("ffn_down.weight", n_ff_, n_embd_);
    } else if (B.ffn == Ffn::kMoe) {
        B.ffn_pre_exp_norm = f32("ffn_pre_exp_norm.weight", n_embd_);
        if (!is_draft) B.hc_moe_read = f32("hc_moe_read.weight", kHc, 1);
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
    // Non-MoE GDP layers have no pos_ dependence and no host syncs, so CUDA graphs can capture them cleanly.
    L.fixed = (B.mixer == Mixer::kGdp && B.ffn != Ffn::kMoe);
#endif
}

void Nemochonk::repack_q8_planes() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (!prefill_q8::q8_planes_enabled()) return;
    auto ok_mat = [](const Dev& d) {
        return d.p != nullptr && d.type == kTypeQ8_0 && d.n_in >= 256 && (d.n_in % 256) == 0 && d.n_out >= 32 &&
               (d.n_out % 32) == 0;
    };
    std::vector<Dev*> targets;
    targets.reserve(layers_.size() * 8u);
    for (size_t il = 0; il < blocks_.size(); ++il) {
        if (!runs((int) il)) continue;
        Block& B = blocks_[il];
        Layer& L = layers_[il];
        if (B.mixer == Mixer::kGdp) {
            if (ok_mat(B.wq) && ok_mat(B.wk) && ok_mat(B.wv)) {
                targets.push_back(&B.wq);
                targets.push_back(&B.wk);
                targets.push_back(&B.wv);
            }
            if (ok_mat(B.wg)) targets.push_back(&B.wg);
            if (ok_mat(B.wo)) targets.push_back(&B.wo);
        } else if (B.mixer == Mixer::kAttn) {
            if (ok_mat(B.wq_a) && ok_mat(B.wk_a) && ok_mat(B.wv_a)) {
                targets.push_back(&B.wq_a);
                targets.push_back(&B.wk_a);
                targets.push_back(&B.wv_a);
            }
            if (ok_mat(B.wo_a)) targets.push_back(&B.wo_a);
            if (ok_mat(B.idx_k)) targets.push_back(&B.idx_k);
            if (ok_mat(B.idx_q_b)) targets.push_back(&B.idx_q_b);
        }
        if (B.ffn == Ffn::kDense) {
            if (ok_mat(B.ffn_up)) targets.push_back(&B.ffn_up);
            if (ok_mat(B.ffn_down)) targets.push_back(&B.ffn_down);
        } else if (B.ffn == Ffn::kMoe) {
            if (ok_mat(L.sh_up)) targets.push_back(&L.sh_up);
            if (ok_mat(L.sh_down)) targets.push_back(&L.sh_down);
        }
    }
    if (targets.empty()) return;

    size_t max_bytes = 0;
    size_t total_bytes = 0;
    for (const Dev* d : targets) {
        const size_t b = prefill_q8::q8_planes_bytes(d->n_out, d->n_in);
        max_bytes = std::max(max_bytes, b);
        total_bytes += b;
    }
    sync_st("nemochonk q8_planes repack prep");
    void* tmp = nullptr;
    if (cudaMalloc(&tmp, max_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        std::fprintf(stderr,
                     "strata-poly: nemochonk: q8_planes repack skipped (could not allocate %.1f MiB temp scratch)\n",
                     (double) max_bytes / 1048576.0);
        return;
    }
    size_t repacked = 0;
    for (Dev* d : targets) {
        if (prefill_q8::repack_q8_0_to_planes_inplace(d->p, d->n_out, d->n_in, tmp, max_bytes, st_)) {
            d->type = prefill_q8::kTypeQ8Planes;
            ++repacked;
        }
    }
    sync_st("nemochonk q8_planes repack done");
    cudaFree(tmp);
    prefill_q8::warm_mmvq();
    if (repacked > 0) {
        std::fprintf(stderr,
                     "strata-poly: nemochonk: repacked %zu Q8_0 dense tensors -> q8_planes in-place (%.1f MiB weights, "
                     "0 MiB extra VRAM)\n",
                     repacked, (double) total_bytes / 1048576.0);
    }
#endif
}

void Nemochonk::prepare_lm_head() {
    repack_q8_planes();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const bool mtp_active = draft_ && opt_.draft && opt_.window != 1;
    draft_vocab_ids_.clear();
    if (!opt_.draft_vocab_file.empty()) {
        if (opt_.draft_vocab >= 0)
            throw std::runtime_error("nemochonk: --draft-vocab-file and --draft-vocab cannot be used together");
        std::string err;
        if (!load_draft_vocab_file(opt_.draft_vocab_file, n_vocab_, draft_vocab_ids_, err))
            throw std::runtime_error("nemochonk: " + err);
    }
    if (mtp_active && output_.p && (opt_.draft_head_q4 || !draft_vocab_ids_.empty())) {
        const int64_t n_rows = !draft_vocab_ids_.empty() ? (int64_t) draft_vocab_ids_.size()
                                                         : (int64_t) Engine::draft_rows();
        const size_t orig_row_bytes =
            (output_.type == kTypeF32)                            ? ((size_t) n_embd_ * 4u)
            : (output_.type == 1u || output_.type == kTypeBF16)   ? ((size_t) n_embd_ * 2u)
                                                                  : kernels::native_mmvq_weight_bytes(
                                                                        (int) output_.type, n_embd_, 1);
        if (!draft_vocab_ids_.empty()) {
            const size_t dv_bytes = draft_vocab_ids_.size() * sizeof(int32_t);
            mtp_dvocab_ = (int32_t*) dmalloc(dv_bytes, "nemochonk MTP curated draft vocab");
            h2d(mtp_dvocab_, draft_vocab_ids_.data(), dv_bytes);
        }
        if (opt_.draft_head_q4) {
            if (!q4_draft_head_type_supported(output_.type))
                throw std::runtime_error("nemochonk: --draft-head-q4 does not support output.weight GGUF type " +
                                         std::to_string(output_.type));
            const int align = q4_draft_head_type_align(output_.type);
            if ((n_embd_ % align) != 0)
                throw std::runtime_error("nemochonk: --draft-head-q4 requires n_embd divisible by " +
                                         std::to_string(align));
            const size_t q4_bytes = q4_draft_head_bytes(n_embd_, n_rows);
            mtp_head_q4_ = dmalloc(q4_bytes, "nemochonk MTP Q4_0 draft head");
            mtp_head_q4_act_ = dmalloc(q4_draft_head_act_bytes(n_embd_, 1), "nemochonk MTP Q4_0 draft head scratch");
            q4_draft_head_pack(output_.p, output_.type, n_embd_, n_vocab_, mtp_dvocab_, n_rows, mtp_head_q4_, st_);
            sync_st("nemochonk MTP Q4_0 draft head pack");
            mtp_head_rows_ = (int) n_rows;
            std::fprintf(stderr,
                         "strata-poly: nemochonk: MTP Q4_0 draft head (%d/%d rows%s, %.1f MiB vs %.1f MiB native; "
                         "target output.weight untouched)\n",
                         mtp_head_rows_, n_vocab_, mtp_dvocab_ ? ", curated vocab" : "",
                         (double) q4_bytes / 1048576.0, (double) ((size_t) n_rows * orig_row_bytes) / 1048576.0);
#if !defined(STRATA_USE_HIP)
        } else if (q4_draft_head_indexed_supported(output_.type) ||
                   (output_.type == 23u && (n_embd_ % 256) == 0)) {
            mtp_head_rows_ = (int) n_rows;
            std::fprintf(stderr,
                         "strata-poly: nemochonk: MTP curated draft vocab (%d/%d rows, zero-copy indexed, %.2f MiB "
                         "index; target output.weight untouched)\n",
                         mtp_head_rows_, n_vocab_, (double) (n_rows * sizeof(int32_t)) / 1048576.0);
#else
        } else if (output_.type == 23u && (n_embd_ % 256) == 0) {
            mtp_head_rows_ = (int) n_rows;
            std::fprintf(stderr,
                         "strata-poly: nemochonk: MTP curated draft vocab (%d/%d rows, zero-copy indexed IQ4_XS, %.2f "
                         "MiB index; target output.weight untouched)\n",
                         mtp_head_rows_, n_vocab_, (double) (n_rows * sizeof(int32_t)) / 1048576.0);
#endif
        } else {
            const size_t sub_bytes = (size_t) n_rows * orig_row_bytes;
            mtp_head_sub_ = dmalloc(sub_bytes, "nemochonk MTP curated draft head");
            q4_draft_head_gather_rows(output_.p, (int64_t) orig_row_bytes, mtp_dvocab_, n_rows, mtp_head_sub_, st_);
            sync_st("nemochonk MTP curated draft head gather");
            mtp_head_rows_ = (int) n_rows;
            std::fprintf(stderr,
                         "strata-poly: nemochonk: MTP curated draft head (%d/%d rows, %.1f MiB; target output.weight "
                         "untouched)\n",
                         mtp_head_rows_, n_vocab_, (double) sub_bytes / 1048576.0);
        }
        return;
    }
    if (mtp_active && output_.p && draft_head_screen_enabled() && draft_head_screen_supported(output_.type, n_embd_)) {
        const int64_t n_rows = (int64_t) draft_rows();
        const size_t tbl_bytes = draft_head_screen_bytes(n_embd_, n_rows);
        sync_st("nemochonk draft screen check");
        size_t free_b = 0, total_b = 0;
        bool room_ok = true;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            if (free_b < tbl_bytes + (size_t(256) << 20)) {
                std::fprintf(stderr,
                             "strata-poly: nemochonk: DraftHeadScreen needs %.1f MiB (+256 MiB margin), only %.1f MiB "
                             "free; falling back to native head\n",
                             (double) tbl_bytes / 1048576.0, (double) free_b / 1048576.0);
                room_ok = false;
            }
        } else {
            (void) cudaGetLastError();
        }
        if (room_ok && tbl_bytes > 0) {
            screen_table_ = dmalloc(tbl_bytes, "nemochonk 2-bit draft head screen");
            draft_head_screen_pack(output_.p, output_.type, n_embd_, n_vocab_, nullptr, n_rows, screen_table_, st_);
            sync_st("nemochonk draft screen pack");
            const size_t sc_bytes = std::max(draft_head_screen_top1_scratch_bytes(n_rows),
                                             draft_head_screen_topk_scratch_bytes(n_rows, 1));
            screen_scratch_ = dmalloc(sc_bytes, "nemochonk draft screen scratch");
            screen_top_val_ = (float*) dmalloc(16 * sizeof(float), "nemochonk draft screen top_val");
            screen_top_tok_ = (int32_t*) dmalloc(16 * sizeof(int32_t), "nemochonk draft screen top_tok");
            screen_rows_ = n_rows;
            pre_alloc_screen_bytes_ = tbl_bytes;
            mtp_screen_active_ = true;
            std::fprintf(stderr,
                         "strata-poly: nemochonk: MTP 2-bit shortlist draft head active (rows=%lld/%d, type=%u, "
                         "table=%.1f MiB)\n",
                         (long long) screen_rows_, n_vocab_, output_.type, (double) tbl_bytes / 1048576.0);
        }
    }
#endif
}

void Nemochonk::on_loaded() {
    // Keep L.moe = true so Engine's cache resize, ram_keep/rekeep, shrink_host_ram, and Windows read-ahead
    // all operate on NemoChonk MoE layers; base MoE execution loops skip via custom_moe_in_head().
}

bool Nemochonk::ro_verify_supported() const {
    if (!ro_verify_en_ || n_gdp_ <= 0 || opt_.window <= 1 || opt_.window > kDecFastMax) return false;
    if (split_ || next_ || pass_ || opt_.batch != 0) return false;
    return true;
}

bool Nemochonk::ro_verify_active(int t) const {
    return d_gdp_ro_ != nullptr && t >= 2 && t <= gdp_ro_max_rows_ && !in_read_;
}

void Nemochonk::alloc_ro_verify() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!ro_verify_supported() || d_gdp_ro_ != nullptr) return;
    gdp_ro_max_rows_ = std::min(kDecFastMax, std::max(opt_.window, 4));
    h_gdp_ro_.clear();
    h_gdp_ro_.reserve((size_t) n_gdp_);

    auto up64 = [](size_t v) -> size_t { return (v + 63u) & ~size_t(63u); };
    const size_t mr = (size_t) gdp_ro_max_rows_;
    const size_t raw_f = up64(mr * (size_t) gdp_channels_);
    const size_t kc_f = up64(mr * (size_t) gdp_r_ * (size_t) gdp_heads_ * (size_t) gdp_dim_);
    const size_t vc_f = up64(mr * (size_t) gdp_r_ * (size_t) gdp_heads_ * (size_t) gdp_v_dim_);
    const size_t alpha_f = up64(mr * (size_t) gdp_heads_);
    const size_t beta_f = up64(mr * (size_t) gdp_r_ * (size_t) gdp_heads_);
    const size_t per_layer_f = raw_f + kc_f + vc_f + alpha_f + beta_f;

    int count = 0;
    for (size_t il = 0; il < blocks_.size(); ++il) {
        if (runs((int) il) && blocks_[il].mixer == Mixer::kGdp) ++count;
    }
    if (count <= 0) return;

    gdp_ro_count_ = count;
    const size_t total_bytes = (size_t) count * per_layer_f * sizeof(float);
    gdp_ro_buf_ = (float*) dmalloc(total_bytes, "nemochonk GDP read-only verify stash");
    float* cur = gdp_ro_buf_;
    for (size_t il = 0; il < blocks_.size(); ++il) {
        if (!runs((int) il) || blocks_[il].mixer != Mixer::kGdp) continue;
        Block& B = blocks_[il];
        B.ro_idx = (int) h_gdp_ro_.size();
        nemochonk::GdpRoLayer rl{};
        rl.conv_state = B.conv_state;
        rl.gdp_state = B.gdp_state;
        rl.dt_bias = fp(B.ssm_dt);
        rl.ssm_a = fp(B.ssm_a);
        rl.raw_qkv = cur;
        rl.kc = cur + raw_f;
        rl.vc = cur + raw_f + kc_f;
        rl.alpha = cur + raw_f + kc_f + vc_f;
        rl.beta = cur + raw_f + kc_f + vc_f + alpha_f;
        cur += per_layer_f;
        h_gdp_ro_.push_back(rl);
    }
    d_gdp_ro_ = (nemochonk::GdpRoLayer*) dmalloc(h_gdp_ro_.size() * sizeof(nemochonk::GdpRoLayer),
                                                 "nemochonk GDP read-only layer table");
    h2d(d_gdp_ro_, h_gdp_ro_.data(), h_gdp_ro_.size() * sizeof(nemochonk::GdpRoLayer));
    const size_t saved_snaps = (size_t) std::max(0, opt_.window - 2) * rec_n_ * snap_elem_bytes();
    std::fprintf(stderr,
                 "strata-poly: nemochonk: GDP read-only verify active (%d layers, max_rows=%d, %.1f MiB stash; "
                 "%.1f MiB snapshots eliminated)\n",
                 gdp_ro_count_, gdp_ro_max_rows_, (double) total_bytes / 1048576.0,
                 (double) saved_snaps / 1048576.0);
#endif
}

void Nemochonk::commit_ro_verify(int n) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (n <= 0 || !d_gdp_ro_ || gdp_ro_count_ <= 0) return;
    nemochonk::gdp_ro_commit_all_layers(d_gdp_ro_, gdp_ro_count_, n, gdp_channels_, gdp_heads_, gdp_dim_, gdp_v_dim_,
                                        gdp_r_, st_);
#else
    (void) n;
#endif
}

int Nemochonk::head_key(int il, int n) const {
    if (il >= 0 && il < (int) blocks_.size() && blocks_[(size_t) il].mixer == Mixer::kGdp) {
        if (ro_verify_ && d_gdp_ro_ != nullptr && blocks_[(size_t) il].ro_idx >= 0 && n <= gdp_ro_max_rows_)
            return 1;
        if (snap_bits_ != 0u) return snap_at_ == snap_ ? 2 : 3;
    }
    return 0;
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
        if (!runs((int) il) || mixer_of_[il] != Mixer::kGdp) continue;
        const size_t conv_floats = (size_t) 3 * (size_t) gdp_channels_;
        const size_t state_floats = (size_t) gdp_heads_ * (size_t) gdp_v_dim_ * (size_t) gdp_dim_;
        B.state_off = off;
        B.state_len = conv_floats + state_floats;
        B.conv_state = state_ + off;
        off += conv_floats;
        B.gdp_state = state_ + off;
        off += state_floats;
    }
    if (off != recurrent_floats()) throw std::logic_error("nemochonk: state offsets disagree with recurrent_floats()");

    if (has_attn_) {
        if (basinkv_on()) {
            int basin_idx = 0;
            for (size_t il = 0; il < blocks_.size(); ++il) {
                Block& B = blocks_[il];
                if (runs((int) il) && B.mixer == Mixer::kAttn) B.basin_layer = basin_idx++;
            }
            if (basin_idx > 0 && basinkvs_.empty()) {
                BasinKvConfig cfg;
                cfg.n_layers = basin_idx;
                cfg.n_head_q = n_head_attn_;
                cfg.n_head_kv = n_kv_attn_;
                cfg.head_dim = head_dim_;
                cfg.rope_dim = 0;   // NemoChonk has no RoPE
                cfg.block_size = 16;
                basinkv_partition_window(opt_.basinkv_resident, cfg.block_size, cfg.sink_blocks, cfg.sparse_blocks,
                                         cfg.local_blocks);
                cfg.max_seq_len = opt_.max_context;
                cfg.transfer_cap = opt_.basinkv_cap;
                cfg.quest_alpha = opt_.basinkv_alpha;
                cfg.sphere_beta = opt_.basinkv_beta;
                cfg.index_mode = basinkv_parse_index_mode(opt_.basinkv_index);
                cfg.host_quant = basinkv_parse_host_quant(opt_.basinkv_kv_quant);
                cfg.hot_quant = BasinHotQuant::kF16;
                cfg.external_scores = false;
                cfg.summary_first_layer = 0;
                cfg.device_id = device_;
                const int n_seqs = std::max(1, opt_.batch + 1);
                if (opt_.basinkv_pool_mib != 0)
                    basin_store_ = BasinKvBlockStore::create(cfg, n_seqs, opt_.basinkv_pool_mib);
                basinkvs_.resize((size_t) n_seqs);
                for (int s = 0; s < n_seqs; ++s) {
                    basinkvs_[(size_t) s] = std::make_unique<BasinKvPool>();
                    if (basin_store_) basinkvs_[(size_t) s]->init(cfg, basin_store_);
                    else basinkvs_[(size_t) s]->init(cfg);
                    basinkvs_[(size_t) s]->set_seq_tag(s);
                }
                const size_t stage_elems = (size_t) basin_stage_rows_ * (size_t) n_kv_attn_ * (size_t) head_dim_;
                basin_stage_k_ = (uint16_t*) dmalloc(stage_elems * sizeof(uint16_t), "nemochonk basin stage k");
                basin_stage_v_ = (uint16_t*) dmalloc(stage_elems * sizeof(uint16_t), "nemochonk basin stage v");
                const BasinKvFootprint fp = basinkvs_[0]->footprint();
                const double mib = 1.0 / double(1024 * 1024);
                std::fprintf(stderr,
                             "strata-poly: Nemochonk BasinKV: %d attn layers, resident %d tok (%d sink + %d sparse + %d local, B=%d), "
                             "cap=%d, index=%s, host=%s, UVA=%s | %.1f MiB VRAM, %.1f MiB host\n",
                             basin_idx, cfg.resident_tokens(), cfg.sink_blocks, cfg.sparse_blocks, cfg.local_blocks,
                             cfg.block_size, cfg.transfer_cap, opt_.basinkv_index.c_str(), opt_.basinkv_kv_quant.c_str(),
                             basinkvs_[0]->is_using_uva() ? "yes" : "no",
                             (double) fp.gpu_total_bytes * mib, (double) fp.host_pinned_bytes * mib);
            }
        } else {
            const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
            const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
            for (size_t il = 0; il < blocks_.size(); ++il) {
                if (!runs((int) il) || mixer_of_[il] != Mixer::kAttn) continue;
                Block& B = blocks_[il];
                B.k_cache = (uint16_t*) kv_alloc(kv_row, 1);
                B.v_cache = (uint16_t*) kv_alloc(kv_row, 1);
                B.idx_keys = (uint16_t*) kv_alloc(idx_row, 1);
            }
        }
    }
    if (!moe_ev_)
        ck(cudaEventCreateWithFlags((cudaEvent_t*) &moe_ev_, cudaEventDisableTiming), "nemochonk event");
    if (!h_dec_log_ && n_expert_ > 0) {
        h_dec_log_ = (float*) hmalloc((size_t) kDecFastMax * ((size_t) n_expert_ + (size_t) latent_) * sizeof(float),
                                      "nemochonk router");
        h_dec_lat_ = h_dec_log_ + n_expert_;
        h_dec_cpu_ = (float*) hmalloc((size_t) kDecFastMax * (size_t) latent_ * sizeof(float), "nemochonk cpu latent");
        auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
        const size_t max_r = (size_t) kDecFastMax * (size_t) std::max(1, n_used_);
        size_t o = 0;
        dec_off_gather_ = o;
        o = al(o + max_r * sizeof(int32_t));
        dec_off_tok_off_ = o;
        o = al(o + (size_t) (kDecFastMax + 1) * sizeof(int32_t));
        dec_off_pos_idx_ = o;
        o = al(o + max_r * sizeof(int32_t));
        dec_off_pos_w_ = o;
        o = al(o + max_r * sizeof(float));
        dec_off_grp_up_ = o;
        o = al(o + max_r * sizeof(nemochonk::Mxfp4Group));
        dec_off_grp_down_ = o;
        o = al(o + max_r * sizeof(nemochonk::Mxfp4Group));
        dec_off_iq_tbl_ = o;
        o = al(o + max_r * sizeof(const void*));
        dec_off_iq_ids_ = o;
        o = al(o + max_r * sizeof(int32_t));
        dec_meta_bytes_ = o;
        dec_meta_ = (uint8_t*) dmalloc(dec_meta_bytes_, "nemochonk decode moe meta");
        dec_meta_h_ = (uint8_t*) hmalloc(dec_meta_bytes_, "nemochonk decode moe meta host");
        dec_iq_grp_ = dmalloc(kernels::kMmvqIdsGroupBytes, "nemochonk decode iq group scratch");
        if (opt_.defer_rank >= 0 && !h_def_in_) {
            h_def_in_ = (float*) hmalloc((size_t) kDecFastMax * (size_t) latent_ * sizeof(float), "nemochonk defer in");
            h_def_out_ =
                (float*) hmalloc((size_t) kDecFastMax * (size_t) latent_ * sizeof(float), "nemochonk defer out");
            def_lat_dev_ =
                (float*) dmalloc((size_t) kDecFastMax * (size_t) latent_ * sizeof(float), "nemochonk defer lat dev");
            def_rms_inv_ = (float*) dmalloc((size_t) kDecFastMax * sizeof(float), "nemochonk defer rms inv");
        }
    }
    if (!h_prompt_in_ && latent_ > 0) {
        const size_t max_rows = (size_t) std::max(rows_, opt_.prompt_batch);
        if (max_rows == 0) throw std::logic_error("nemochonk: no prompt rows");
        gqa_max_prompt_rows_ = max_rows;
        h_prompt_in_ = (float*) hmalloc(max_rows * (size_t) latent_ * sizeof(float), "nemochonk prompt input");
        h_prompt_out_ = (float*) hmalloc(max_rows * (size_t) latent_ * sizeof(float), "nemochonk prompt output");
        if (n_expert_ > 0)
            h_prompt_log_ = (float*) hmalloc(max_rows * (size_t) n_expert_ * sizeof(float), "nemochonk prompt router");
    }
    if (!gqa_inited_) {
        gqa_inited_ = true;
        bool any_gqa = false;
        for (const Layer& L : layers_) {
            kernels::gemm_iq_i8_allow((int) L.gu_type, true);
            kernels::gemm_iq_i8_allow((int) L.d_type, true);
            if (gqa_layer_ok(L)) any_gqa = true;
        }
        const char* pgpu = std::getenv("STRATA_NEMO_PROMPT_GPU");
        gqa_on_ = any_gqa && !(pgpu && pgpu[0] == '0');
        if (gqa_on_ && latent_ > 0 && n_ff_expert_ > 0) {
            const size_t chunk = (size_t) kGpuRouteChunk;
            auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
            size_t o = 0;
            gqa_off_bounds_ = o;
            o = al(o + (size_t) (n_expert_ + 1) * sizeof(int32_t));
            gqa_off_at_up_ = o;
            o = al(o + (size_t) n_expert_ * sizeof(int64_t));
            gqa_off_at_down_ = o;
            o = al(o + (size_t) n_expert_ * sizeof(int64_t));
            gqa_off_tok_ = o;
            o = al(o + chunk * sizeof(int32_t));
            gqa_off_w_ = o;
            o = al(o + chunk * sizeof(float));
            gqa_off_tok_off_ = o;
            o = al(o + (gqa_max_prompt_rows_ + 1) * sizeof(int32_t));
            gqa_off_pos_idx_ = o;
            o = al(o + chunk * sizeof(int32_t));
            gqa_off_pos_w_ = o;
            o = al(o + chunk * sizeof(float));
            gqa_desc_chunk_bytes_ = o;
            gqa_max_chunks_ = (gqa_max_prompt_rows_ * (size_t) n_used_ + chunk - 1) / chunk + 16;
            if (gqa_max_chunks_ < 16) gqa_max_chunks_ = 16;
            gqa_desc_bytes_ = gqa_desc_chunk_bytes_ * gqa_max_chunks_;
            // Device prompt buffers (gqa_xq_in_, gqa_xq_hid_, gqa_hid_, gqa_delta_, gqa_cpu_dev_, gqa_desc_) are
            // assigned in assign_scratch() for prompt layouts (n >= 64) so decode pays 0 MiB VRAM for them.
            gqa_desc_h_ = (uint8_t*) hmalloc(gqa_desc_bytes_, "nemochonk prompt gpu descriptor staging");
            const char* sten = std::getenv("STRATA_NEMO_STREAM");
            if (sten && sten[0] == '0') stream_on_ = false;
            const char* smu = std::getenv("STRATA_NEMO_STREAM_MIN_USES");
            if (smu && *smu) stream_min_uses_ = std::atoi(smu);
            const char* smb = std::getenv("STRATA_NEMO_STAGE_MB");
            const int default_mb = 256;
            const int mb = smb && *smb ? std::atoi(smb) : default_mb;
            size_t stride = 0;
            for (const Layer& L : layers_) {
                if (gqa_layer_ok(L) && L.gu2() > 0) {
                    const size_t one = (L.gu2() + L.d_bytes + 255) & ~size_t(255);
                    if (one > stride) stride = one;
                }
            }
            if (stream_on_ && mb > 0 && stride > 0) {
                const size_t slots = std::min((size_t) n_expert_, ((size_t) mb << 20) / stride);
                if (slots > 0) {
                    cudaStream_t copy = nullptr;
                    try {
                        ck(cudaStreamCreateWithFlags(&copy, cudaStreamNonBlocking), "nemochonk copy stream");
                        gqa_slot_stride_ = stride;
                        gqa_stage_cap_slots_ = slots;
                        gqa_stage_bytes_ = slots * stride;
                        gqa_copy_st_ = (void*) copy;
                        for (int b = 0; b < 2; ++b) {
                            h_stage_ring_[b] = (uint8_t*) hmalloc((size_t) kStageBatchSlots * stride,
                                                                  "nemochonk prompt pinned stage ring");
                            cudaEvent_t ev = nullptr;
                            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "nemochonk stage ring ev");
                            ev_stage_ring_[b] = ev;
                        }
                        {
                            cudaEvent_t ev = nullptr;
                            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "nemochonk copy done ev");
                            ev_copy_done_ = ev;
                            cudaEvent_t evf = nullptr;
                            ck(cudaEventCreateWithFlags(&evf, cudaEventDisableTiming), "nemochonk stage free ev");
                            ev_stage_free_ = evf;
                        }
                        if (vmm_ && !split_) {
                            // VMM-lendable: 0 MiB VRAM during decode; mapped on demand during prompt reads via
                            // lend_map() and returned to the expert cache in end_read() -> lend_give().
                            gqa_stage_vmm_ = true;
                            gqa_stage_ = nullptr;
                            gqa_stage_slots_ = 0;
                        } else {
                            gqa_stage_vmm_ = false;
                            gqa_stage_ = dmalloc(gqa_stage_bytes_, "nemochonk prompt streamed expert stage");
                            gqa_stage_slots_ = slots;
                            stage_slot_exp_.assign(slots, -1);
                            stage_slot_epoch_.assign(slots, -1);
                        }
                        const char* dsteal = std::getenv("STRATA_NEMO_DEC_STEAL");
                        dec_steal_max_ = kDecStealMax;
                        if (dsteal && *dsteal) {
                            const int v = std::atoi(dsteal);
                            dec_steal_max_ = v <= 0 ? 0 : std::min(v, kStageBatchSlots);
                        }
                        if (dec_steal_max_ > 0) {
                            dec_stage_ = dmalloc((size_t) dec_steal_max_ * stride, "nemochonk decode steal stage");
                        }
                    } catch (const std::exception& e) {
                        if (copy) (void) cudaStreamDestroy(copy);
                        gqa_copy_st_ = nullptr;
                        for (int b = 0; b < 2; ++b) {
                            if (h_stage_ring_[b]) {
                                hfree(h_stage_ring_[b]);
                                h_stage_ring_[b] = nullptr;
                            }
                            if (ev_stage_ring_[b]) {
                                cudaEventDestroy((cudaEvent_t) ev_stage_ring_[b]);
                                ev_stage_ring_[b] = nullptr;
                            }
                        }
                        if (ev_copy_done_) {
                            cudaEventDestroy((cudaEvent_t) ev_copy_done_);
                            ev_copy_done_ = nullptr;
                        }
                        if (ev_stage_free_) {
                            cudaEventDestroy((cudaEvent_t) ev_stage_free_);
                            ev_stage_free_ = nullptr;
                        }
                        gqa_stage_ = nullptr;
                        gqa_stage_slots_ = 0;
                        gqa_stage_cap_slots_ = 0;
                        gqa_stage_bytes_ = 0;
                        gqa_slot_stride_ = 0;
                        gqa_stage_vmm_ = false;
                        std::fprintf(stderr, "strata-poly: nemochonk prompt streaming disabled: %s\n", e.what());
                    }
                }
            }
        }
    }
    caches_ready_ = true;
#endif
}

Nemochonk::~Nemochonk() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    drain_nemo_defer(false);
#if !defined(STRATA_USE_HIP)
    if (prev_b6_rows_ >= 0) kernels::native_mmvq_set_b6_rows(prev_b6_rows_);
#endif
    if (moe_ev_) cudaEventDestroy((cudaEvent_t) moe_ev_);
    if (h_dec_log_) hfree(h_dec_log_);
    if (h_dec_cpu_) hfree(h_dec_cpu_);
    if (h_def_in_) hfree(h_def_in_);
    if (h_def_out_) hfree(h_def_out_);
    if (dec_meta_h_) hfree(dec_meta_h_);
    if (h_prompt_in_) hfree(h_prompt_in_);
    if (h_prompt_out_) hfree(h_prompt_out_);
    if (h_prompt_log_) hfree(h_prompt_log_);
    if (gqa_desc_h_) hfree(gqa_desc_h_);
    for (int b = 0; b < 2; ++b) {
        if (h_stage_ring_[b]) hfree(h_stage_ring_[b]);
        if (ev_stage_ring_[b]) cudaEventDestroy((cudaEvent_t) ev_stage_ring_[b]);
    }
    if (ev_copy_done_) cudaEventDestroy((cudaEvent_t) ev_copy_done_);
    if (ev_stage_free_) cudaEventDestroy((cudaEvent_t) ev_stage_free_);
    if (h_mtp_q_ids_) hfree(h_mtp_q_ids_);
    if (h_mtp_q_p_) hfree(h_mtp_q_p_);
    if (gqa_copy_st_) cudaStreamDestroy(cs(gqa_copy_st_));
    if (gqa_stage_map_.base) vmm_free(gqa_stage_map_);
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
        att_part_floats_ = std::max<size_t>(
            (size_t) n_head_attn_ * 32u * ((size_t) head_dim_ + 2u),
            std::min<size_t>(n, (size_t) kDecFastMax) * (size_t) n_head_attn_ * 16u * ((size_t) head_dim_ + 2u));
        att_part_ = fb(att_part_floats_);
        if (basinkv_on()) {
            const int res_max = std::max(opt_.basinkv_resident, basin_stage_rows_);
            basin_score_floats_ = std::max<size_t>(
                strata::poly::attend_split_floats(basin_chunk_, n_head_attn_, std::max<int>((int) n, 64), head_dim_),
                (size_t) n * (size_t) n_head_attn_ * (size_t) res_max);
            basin_score_ = fb(basin_score_floats_);
            awork_ = fb(n * hd);
            part_out_ = fb(n * hd);
            part_ml_ = fb(4 * n * (size_t) n_head_attn_);
        } else {
            idx_k_ = fb(n * (size_t) idx_dim_);
            idx_q_ = fb(n * (size_t) idx_heads_ * (size_t) idx_dim_);
            idx_w_ = fb(n * (size_t) idx_heads_);
            sel_ = (int32_t*) fb(n * (size_t) idx_top_k_);
            score_rows_ = (int) std::max<size_t>(1, std::min<size_t>(n, 16));
            basin_score_floats_ = (size_t) score_rows_ * (size_t) opt_.max_context;
            score_ = fb(basin_score_floats_);
            awork_ = (n >= (size_t) kStageRows) ? fb(n * hd) : nullptr;
        }
    }
    if (n_moe_ > 0) {
        const size_t df = (size_t) kDecFastMax;
        const size_t df_r = df * (size_t) std::max(1, n_used_);
        latent_in_ = fb(n * (size_t) latent_);
        latent_out_ = fb(n * (size_t) latent_);
        dec_rl_lat_ = fb(df * ((size_t) n_expert_ + (size_t) latent_));
        hid_ = fb((size_t) n_ff_expert_);
        expert_out_ = fb((size_t) latent_);
        const size_t xl = (df * kernels::native_q8_1_bytes(latent_) + 3) / 4;
        const int widest_q8 = std::max({n_ff_expert_, n_ff_shexp_, n_ff_, n_embd_, n_head_attn_ * head_dim_});
        const size_t xh = (df * kernels::native_q8_1_bytes(widest_q8) + 3) / 4;
        xq_lat_ = (void*) fb(xl);
        xq_hid_ = (void*) fb(xh);
        xq_short_ = (void*) fb((df * kernels::native_q8_1_bytes(n_embd_) + 3) / 4);
        dec_hid_ = fb(df_r * (size_t) n_ff_expert_);
        dec_out_ = fb(df_r * (size_t) latent_);
        dec_hid_q8_ = (void*) fb((df_r * kernels::native_q8_1_bytes(n_ff_expert_) + 3) / 4);
        dec_xq_pack_ = (void*) fb((df_r * kernels::native_q8_1_bytes(latent_) + 3) / 4);
        lat_cpu_dev_ = fb(df * (size_t) latent_);
        // Prompt-only grouped MoE + GDN MMA scratch: lent during prompt reads (n >= 64) and 0 MiB during decode.
        if (n >= 64 && latent_ > 0 && n_ff_expert_ > 0) {
            const size_t chunk = (size_t) kGpuRouteChunk;
            const size_t max_rows = std::max<size_t>(n, (size_t) opt_.prompt_batch);
            auto al = [](size_t x) { return (x + 255) & ~size_t(255); };
            size_t o = 0;
            o = al(o + (size_t) (n_expert_ + 1) * sizeof(int32_t));
            o = al(o + (size_t) n_expert_ * sizeof(int64_t));
            o = al(o + (size_t) n_expert_ * sizeof(int64_t));
            o = al(o + chunk * sizeof(int32_t));
            o = al(o + chunk * sizeof(float));
            o = al(o + (max_rows + 1) * sizeof(int32_t));
            o = al(o + chunk * sizeof(int32_t));
            o = al(o + chunk * sizeof(float));
            const size_t max_chunks = std::max<size_t>(16u, (max_rows * (size_t) n_used_ + chunk - 1) / chunk + 16);
            const size_t desc_bytes = o * max_chunks;
            auto fbytes = [&](size_t b) { return (void*) fb((b + 255) / 4); };
            gqa_xq_in_ = fbytes(chunk * (size_t) latent_ * 5 / 4 + 256);
            gqa_xq_hid_ = fbytes(chunk * (size_t) n_ff_expert_ * 5 / 4 + 256);
            gqa_hid_ = fb(chunk * (size_t) n_ff_expert_);
            gqa_delta_ = fb(chunk * (size_t) latent_);
            gqa_cpu_dev_ = fb(max_rows * (size_t) latent_);
            gqa_desc_ = (uint8_t*) fbytes(desc_bytes);
        } else {
            gqa_xq_in_ = nullptr;
            gqa_xq_hid_ = nullptr;
            gqa_hid_ = nullptr;
            gqa_delta_ = nullptr;
            gqa_cpu_dev_ = nullptr;
            gqa_desc_ = nullptr;
        }
    }
#endif
}

void Nemochonk::on_keep_truncate(int64_t new_pos, int, int) {
    if (!basinkv_on()) return;
    BasinKvPool* pool = basinkv_cur();
    if (!pool) return;
    for (int il = 0; il < n_layer_; ++il) {
        if (!runs(il)) continue;
        const int bl = blocks_[(size_t) il].basin_layer;
        if (bl >= 0) pool->truncate_layer(bl, (int32_t) new_pos, st_);
    }
}

void Nemochonk::on_after_keep(int64_t new_pos) {
    if (!basinkv_on() || !draft_ || (int) blocks_.size() <= n_layer_) return;
    BasinKvPool* pool = basinkv_cur();
    if (!pool) return;
    const int bl = blocks_[(size_t) n_layer_].basin_layer;
    if (bl >= 0) pool->truncate_layer(bl, (int32_t) new_pos, st_);
}

void Nemochonk::on_reset() {
    drain_nemo_defer(false);
    if (!basinkv_on()) return;
    BasinKvPool* pool = basinkv_cur();
    if (pool) pool->reset_all(st_);
}

void Nemochonk::on_eval_abort() { drain_nemo_defer(false); }

void Nemochonk::on_end_read() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    drain_nemo_defer(false);
    if (gqa_stage_vmm_ && gqa_stage_ != nullptr) {
        if (ev_stage_free_) ck(cudaEventSynchronize((cudaEvent_t) ev_stage_free_), "nemochonk end_read stage free");
        if (gqa_copy_st_) ck(cudaStreamSynchronize(cs(gqa_copy_st_)), "nemochonk end_read stage");
        gqa_stage_ = nullptr;
        gqa_stage_slots_ = 0;
        stage_layer_ = -1;
    }
#endif
}

std::string Nemochonk::row_format_tag() const {
    if (!basinkv_on()) return "nemochonk-fp16kv-gdr-v1";
    const BasinKvPool* pool = basinkv_of(0);
    const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
    const uint64_t seed = pool ? pool->config().wht_seed : BasinKvConfig{}.wht_seed;
    return "nemochonk:basinkv:v1:" + std::string(basinkv_host_quant_name(hq)) + ":seed=" + std::to_string(seed);
}

size_t Nemochonk::card_row_bytes() const {
    size_t card_attn = 0;
    for (size_t il = 0; il < mixer_of_.size(); ++il) {
        if (runs((int) il) && mixer_of_[il] == Mixer::kAttn) ++card_attn;
    }
    if (card_attn == 0) return 0;
    if (basinkv_on()) {
        const BasinKvPool* pool = basinkv_of(0);
        const BasinHostQuant hq = pool ? pool->config().host_quant : basinkv_parse_host_quant(opt_.basinkv_kv_quant);
        return card_attn * basinkv_packed_row_bytes(n_kv_attn_, head_dim_, hq);
    }
    const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
    return card_attn * (2 * kv_row + idx_row);
}

bool Nemochonk::prepare_save_rows(int64_t end) {
    if (!basinkv_on() || !basin_store_) return true;
    BasinKvPool* pool = basinkv_cur();
    if (!pool || !pool->is_paged()) return true;
    const int32_t need = pool->blocks_needed_to((int32_t) end);
    if (need <= 0) return true;
    try {
        basin_store_->reserve(need, st_);
        return true;
    } catch (const BasinKvPoolExhausted&) {
        return false;
    }
}

void Nemochonk::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context)
        throw std::logic_error("save_rows: the rows are outside the context");
    if (!has_attn_ || n == 0) return;
    ck(cudaStreamSynchronize(cs(st_)), "save rows");
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        const size_t layer_bytes = (size_t) n * pool->packed_row_bytes();
        for (const Block& B : blocks_) {
            if (B.basin_layer < 0) continue;
            pool->pad_zeros_to(B.basin_layer, (int32_t) (first + n), st_);
            pool->export_rows_packed(B.basin_layer, (int32_t) first, (int32_t) n, dst, st_);
            dst += layer_bytes;
        }
        return;
    }
    const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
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
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        const size_t rbytes = pool->packed_row_bytes();
        const size_t layer_all = (size_t) count * rbytes;
        const size_t skip = (size_t) (first - from) * rbytes;
        for (const Block& B : blocks_) {
            if (B.basin_layer < 0) continue;
            pool->import_rows_packed(B.basin_layer, src + skip, (int32_t) first, (int32_t) n, st_);
            src += layer_all;
        }
        return;
    }
    const size_t kv_row = (size_t) n_kv_attn_ * (size_t) head_dim_ * sizeof(uint16_t);
    const size_t idx_row = (size_t) idx_dim_ * sizeof(uint16_t);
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
    const bool prof = nprof().mode != 0 && !recording_;
    const bool ps = nprof().mode == 1 && !recording_;
    const double host_start = prof ? nemo_now_ms() : 0.0;
    double t0 = host_start;
    auto mark = [&](int slot) {
        if (!prof) return;
        if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
        const double t1 = nemo_now_ms();
        nemo_prof_add(slot, t1 - t0);
        t0 = t1;
    };
    Block& B = blocks_[(size_t) il];
    // Pre-mixer read (and the shortcut read from the same streams, while they are still pre-mixer), fused with the
    // RMS norm(s).
    const bool dec_fast = B.ffn == Ffn::kMoe && n >= 1 && n <= kDecFastMax;
    const bool prompt_fast =
        B.ffn == Ffn::kMoe && n >= 64 && (size_t) n <= gqa_max_prompt_rows_ && h_prompt_log_ != nullptr;
    if (B.ffn == Ffn::kMoe)
        nemochonk::hc3_pre_norm(r_, fp(B.hc_attn_read), fp(L.attn_norm), fp(B.hc_moe_read), fp(B.ffn_pre_exp_norm),
                                xn_, shortcut_, xq_, n_embd_, n, rms_eps_, st_, dec_fast ? xq_short_ : nullptr);
    else
        nemochonk::hc3_pre_norm(r_, fp(B.hc_attn_read), fp(L.attn_norm), nullptr, nullptr, xn_, nullptr, xq_, n_embd_,
                                n, rms_eps_, st_);
    mark(0);
    if (dec_fast) {
        // The router logits and latent input depend only on the pre-mixer shortcut, so queue them before the mixer
        // and let the CPU route and run the uncached experts while the card runs the mixer and shared expert.
        Layer& Lm = layers_[(size_t) il];
        const size_t rl_floats = (size_t) n * (size_t) n_expert_;
        const size_t lat_floats = (size_t) n * (size_t) latent_;
        bool routed_latent = false;
        if (Lm.gate_inp.type == 0 && Lm.gate_inp.scale == 1.0f && B.latent_down.type == kTypeQ8_0 &&
            B.latent_down.scale == 1.0f)
            routed_latent = nemochonk::decode_router_latent(Lm.gate_inp.p, B.latent_down.p, shortcut_, xq_short_,
                                                            dec_rl_lat_, n_embd_, n_expert_, latent_, st_, n);
        if (!routed_latent) {
            lin(Lm.gate_inp, shortcut_, dec_rl_lat_, n);
            lin(B.latent_down, shortcut_, dec_rl_lat_ + rl_floats, n, xq_short_);
        }
        ck(cudaMemcpyAsync(h_dec_log_, dec_rl_lat_, (rl_floats + lat_floats) * sizeof(float), cudaMemcpyDeviceToHost,
                           cs(st_)),
           "router and latent");
        ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "moe ready");
        kernels::native_quantize_q8_1(dec_rl_lat_ + rl_floats, xq_lat_, latent_, n, st_);
    } else if (prompt_fast) {
        // Overlap prefill router logits + latent_down + pinned router D2H with the mixer and shared expert.
        Layer& Lm = layers_[(size_t) il];
        lin(Lm.gate_inp, shortcut_, rl_, n);
        lin(B.latent_down, shortcut_, latent_in_, n);
        ck(cudaMemcpyAsync(h_prompt_log_, rl_, (size_t) n * (size_t) n_expert_ * sizeof(float), cudaMemcpyDeviceToHost,
                           cs(st_)),
           "prompt router");
        ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "prompt moe ready");
    }
    if (B.mixer == Mixer::kGdp) {
        gdp_layer(B, il, n);
    } else {
        attn_layer(B, il, n, pos_);
    }
    mark(1);

    if (B.ffn == Ffn::kNone) {
        nemochonk::hc3_write(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, n_embd_, n, st_);
        if (prof) {
            nemo_prof_add(22, nemo_now_ms() - host_start);
            nemo_prof_frame(n);
        }
        return;
    }
    nemochonk::hc3_write_ffn_norm(r_, fp(B.hc_attn_mix), fp(B.hc_attn_write), ao_, fp(B.hc_ffn_read), fp(L.ffn_norm),
                                  xn_, xq_, n_embd_, n, rms_eps_, st_);
    mark(2);
    decode_wrote_hc3_ = false;
    if (B.ffn == Ffn::kDense) dense_ffn(B, il, n);
    else moe_ffn(B, il, n);
    mark(3);
    if (dec_fast) {
        if (!decode_wrote_hc3_)
            nemochonk::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, n_embd_, n, st_, h_);
    } else {
        nemochonk::hc3_write(r_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), fo_, n_embd_, n, st_);
    }
    mark(4);
    if (prof) {
        nemo_prof_add(22, nemo_now_ms() - host_start);
        nemo_prof_frame(n);
    }
}

void Nemochonk::layer_tail(Layer&, int, int) {}

void Nemochonk::output_rows(int first, int rows, float* h) {
    if (nemo_def_.active) drain_nemo_defer(true, rows);
    const bool prof = nprof().mode != 0 && !recording_;
    const double t0 = prof ? nemo_now_ms() : 0.0;
    nemochonk::hc3_head_norm(r_ + (size_t) first * (size_t) streams() * (size_t) n_embd_, fp(hc_head_read_),
                             fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
    if (prof) {
        if (nprof().mode == 1) ck(cudaStreamSynchronize(cs(st_)), "profile");
        nemo_prof_add(18, nemo_now_ms() - t0);
    }
}

void Nemochonk::dense_ffn(const Block& B, int il, int n) {
    (void) il;
    const bool prof = nprof().mode == 1 && !recording_;
    double t0 = prof ? nemo_now_ms() : 0.0;
    lin(B.ffn_up, xn_, h_, n, xq_);
    if (n <= kDecFastMax && !float_matrix(B.ffn_down.type)) {
        nemochonk::sqrelu_q8_1(h_, xq_hid_, n * n_ff_, 16.0f, st_);
        lin(B.ffn_down, h_, fo_, n, xq_hid_);
    } else {
        nemochonk::sqrelu_clamp(h_, h_, n * n_ff_, 16.0f, st_);
        lin(B.ffn_down, h_, fo_, n);
    }
    if (prof) {
        ck(cudaStreamSynchronize(cs(st_)), "profile");
        nemo_prof_add(17, nemo_now_ms() - t0);
    }
}

void Nemochonk::gdp_layer(Block& B, int il, int n) {
    (void) il;
    const bool ps = nprof().mode == 1 && !recording_;
    double t0 = ps ? nemo_now_ms() : 0.0;
    auto mark = [&](int slot) {
        if (!ps) return;
        ck(cudaStreamSynchronize(cs(st_)), "profile");
        const double t1 = nemo_now_ms();
        nemo_prof_add(slot, t1 - t0);
        t0 = t1;
    };
    const size_t h = (size_t) gdp_heads_, d = (size_t) gdp_dim_, v = (size_t) gdp_v_dim_, r = (size_t) gdp_r_;
    const bool ro_on = ro_verify_ && d_gdp_ro_ != nullptr && B.ro_idx >= 0 && n <= gdp_ro_max_rows_;
    float* const alpha_buf = ro_on ? h_gdp_ro_[(size_t) B.ro_idx].alpha : gdp_alpha_;
    float* const beta_buf = ro_on ? h_gdp_ro_[(size_t) B.ro_idx].beta : gdp_beta_;
    bool did_proj = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const bool q8p_qkv = B.wq.type == prefill_q8::kTypeQ8Planes && B.wk.type == prefill_q8::kTypeQ8Planes &&
                         B.wv.type == prefill_q8::kTypeQ8Planes;
    if (q8p_qkv && n >= 32 && dense_tc_ && !recording_) {
        const void* ws[3] = {B.wq.p, B.wk.p, B.wv.p};
        const float sc[3] = {B.wq.scale, B.wk.scale, B.wv.scale};
        const int no[3] = {B.wq.n_out, B.wk.n_out, B.wv.n_out};
        float* ys[3] = {gdp_q_, gdp_k_, gdp_v_};
        if (dense_tc_->mul_q8_planes_multi(ws, sc, no, ys, 3, n_embd_, xn_, n, st_)) {
            lin(B.wg, xn_, gdp_gate_, n, xq_);
            lin_pair(B.alpha, B.beta, xn_, alpha_buf, beta_buf, n, xq_);
            did_proj = true;
        }
    } else if (q8p_qkv && B.wg.type == prefill_q8::kTypeQ8Planes && n <= 16 && xq_) {
        const prefill_q8::DecodeMat dm[4] = {
            {B.wq.p, gdp_q_, B.wq.n_out, B.wq.scale},
            {B.wk.p, gdp_k_, B.wk.n_out, B.wk.scale},
            {B.wv.p, gdp_v_, B.wv.n_out, B.wv.scale},
            {B.wg.p, gdp_gate_, B.wg.n_out, B.wg.scale},
        };
        prefill_q8::mmvq_multi(dm, 4, xq_, n_embd_, n, st_);
        lin_pair(B.alpha, B.beta, xn_, alpha_buf, beta_buf, n, xq_);
        did_proj = true;
    }
#endif
    if (!did_proj) {
        const DecodeMat proj[6] = {
            {&B.wq, gdp_q_}, {&B.wk, gdp_k_}, {&B.wv, gdp_v_},
            {&B.wg, gdp_gate_}, {&B.alpha, alpha_buf}, {&B.beta, beta_buf},
        };
        if (!(n == 1 && decode_q8_many(n_embd_, proj, 6, xq_, st_)) &&
            !(n <= 8 && decode_mixed_many(n_embd_, proj, 6, n, xq_, st_))) {
            lin_pair(B.wq, B.wg, xn_, gdp_q_, gdp_gate_, n, xq_);
            lin_pair(B.wk, B.wv, xn_, gdp_k_, gdp_v_, n, xq_);
            lin_pair(B.alpha, B.beta, xn_, alpha_buf, beta_buf, n, xq_);
        }
    }
    mark(5);

    const size_t q_channels = h * d, k_channels = r * h * d, v_channels = r * h * v;
    float* qc = gdp_conv_;
    float* kc = qc + n * q_channels;
    float* vc = ro_on ? h_gdp_ro_[(size_t) B.ro_idx].vc : (kc + n * k_channels);
    const float* conv_w = fp(B.conv1d);
    if (n <= kDecFastMax) {
        void* const snap_q = (!ro_on && snap_bits_) ? snap_ptr(snap_at_, (size_t) (B.conv_state - state_)) : nullptr;
        void* const snap_k =
            (!ro_on && snap_bits_) ? snap_ptr(snap_at_, (size_t) (B.conv_state - state_) + 3 * q_channels) : nullptr;
        void* const snap_v = (!ro_on && snap_bits_)
                                 ? snap_ptr(snap_at_, (size_t) (B.conv_state - state_) + 3 * (q_channels + k_channels))
                                 : nullptr;
        nemochonk::gdp_conv3_silu_batch(gdp_q_, gdp_k_, gdp_v_, B.conv_state, B.conv_state + 3 * q_channels,
                                        B.conv_state + 3 * (q_channels + k_channels), conv_w, conv_w + 4 * q_channels,
                                        conv_w + 4 * (q_channels + k_channels), qc, kc, vc, (int) q_channels,
                                        (int) k_channels, (int) v_channels, n, st_, snap_q, snap_k, snap_v,
                                        snap_stride_, snap_bits_, (int) snap_dtype_, d_snap_ovf_,
                                        ro_on ? h_gdp_ro_[(size_t) B.ro_idx].raw_qkv : nullptr);
        mark(6);
        nemochonk::gdp_recurrence(
            qc, kc, vc, alpha_buf, beta_buf, fp(B.ssm_dt), fp(B.ssm_a), B.gdp_state, gdp_o_, n, (int) h, (int) d,
            (int) v, (int) r, 1e-6f, st_,
            (!ro_on && snap_bits_) ? snap_ptr(snap_at_, (size_t) (B.gdp_state - state_)) : nullptr, snap_stride_,
            snap_bits_, (int) snap_dtype_, d_snap_ovf_, /*fuse_l2_norm=*/true, /*read_only=*/ro_on,
            ro_on ? h_gdp_ro_[(size_t) B.ro_idx].kc : nullptr);
    } else {
        void* const snap_q = snap_bits_ ? snap_ptr(snap_at_, (size_t) (B.conv_state - state_)) : nullptr;
        void* const snap_k =
            snap_bits_ ? snap_ptr(snap_at_, (size_t) (B.conv_state - state_) + 3 * q_channels) : nullptr;
        void* const snap_v =
            snap_bits_ ? snap_ptr(snap_at_, (size_t) (B.conv_state - state_) + 3 * (q_channels + k_channels)) : nullptr;
        conv4_silu(gdp_q_, B.conv_state, conv_w, qc, (int) q_channels, n, st_, snap_q, snap_stride_, snap_bits_,
                   (int) snap_dtype_, d_snap_ovf_);
        conv4_silu(gdp_k_, B.conv_state + 3 * q_channels, conv_w + 4 * q_channels, kc, (int) k_channels, n, st_,
                   snap_k, snap_stride_, snap_bits_, (int) snap_dtype_, d_snap_ovf_);
        conv4_silu(gdp_v_, B.conv_state + 3 * (q_channels + k_channels), conv_w + 4 * (q_channels + k_channels),
                   vc, (int) v_channels, n, st_, snap_v, snap_stride_, snap_bits_, (int) snap_dtype_, d_snap_ovf_);
        nemochonk::l2_norm_qk_decode(qc, kc, n * (int) h, n * (int) (r * h), (int) d, 1e-6f, 1.0f / sqrtf((float) d),
                                     1.0f, st_);
        mark(6);
        bool did_tc_gdp = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
        static const bool gdp_mma_on = [] {
            const char* v = std::getenv("STRATA_NEMO_GDP_MMA");
            return !(v && v[0] == '0');
        }();
        if (gdp_mma_on && n >= 64 && !recording_ && !ro_on && snap_bits_ == 0 && d == 128 && v == 128 && h == 16 &&
            gqa_hid_ != nullptr) {
            const size_t gqa_floats = (size_t) kGpuRouteChunk * (size_t) n_ff_expert_;
            const size_t per_tok_f = r * (2u * h * d + 2u * h);
            const int chunk_cap = std::min(128, (int) (gqa_floats / std::max<size_t>(1u, per_tok_f)));
            if (chunk_cap >= 22 && strata::kernels::gdn_mma_available((int) d, (int) h, (int) h)) {
                did_tc_gdp = true;
                for (int t0 = 0; t0 < n;) {
                    const int c = std::min(chunk_cap, n - t0);
                    const int sub_rows = c * (int) r;
                    if (sub_rows < 64) {
                        nemochonk::gdp_recurrence(
                            qc + (size_t) t0 * q_channels, kc + (size_t) t0 * k_channels, vc + (size_t) t0 * v_channels,
                            alpha_buf + (size_t) t0 * h, beta_buf + (size_t) t0 * r * h, fp(B.ssm_dt), fp(B.ssm_a),
                            B.gdp_state, gdp_o_ + (size_t) t0 * h * v, c, (int) h, (int) d, (int) v, (int) r, 1e-6f,
                            st_);
                        t0 += c;
                        continue;
                    }
                    float* q_exp = gqa_hid_;
                    float* out_exp = q_exp + (size_t) sub_rows * h * d;
                    float* log_dec = out_exp + (size_t) sub_rows * h * v;
                    float* beta_act = log_dec + (size_t) sub_rows * h;
                    nemochonk::gdp_gdn_mma_prep(qc + (size_t) t0 * q_channels, alpha_buf + (size_t) t0 * h,
                                                beta_buf + (size_t) t0 * r * h, fp(B.ssm_dt), fp(B.ssm_a), q_exp,
                                                log_dec, beta_act, c, (int) h, (int) d, (int) r, st_);
                    strata::kernels::GdnMmaArgs ma{};
                    ma.q = q_exp;
                    ma.k = kc + (size_t) t0 * k_channels;
                    ma.v = vc + (size_t) t0 * v_channels;
                    ma.log_decay = log_dec;
                    ma.beta = beta_act;
                    ma.state = B.gdp_state;
                    ma.output = out_exp;
                    ma.state_out = B.gdp_state;
                    ma.dim = (int) d;
                    ma.heads = (int) h;
                    ma.key_heads = (int) h;
                    ma.rows = sub_rows;
                    ma.qk_row_stride = (int64_t) (h * d);
                    ma.v_row_stride = (int64_t) (h * v);
                    ma.gate_row_stride = (int64_t) h;
                    ma.query_scale = 1.0f;
                    if (!strata::kernels::gdn_mma_try(ma, st_)) {
                        if (t0 == 0) {
                            did_tc_gdp = false;
                            break;
                        }
                        nemochonk::gdp_recurrence(
                            qc + (size_t) t0 * q_channels, kc + (size_t) t0 * k_channels, vc + (size_t) t0 * v_channels,
                            alpha_buf + (size_t) t0 * h, beta_buf + (size_t) t0 * r * h, fp(B.ssm_dt), fp(B.ssm_a),
                            B.gdp_state, gdp_o_ + (size_t) t0 * h * v, n - t0, (int) h, (int) d, (int) v, (int) r,
                            1e-6f, st_);
                        break;
                    }
                    nemochonk::gdp_gdn_mma_gather(out_exp, gdp_o_ + (size_t) t0 * h * v, c, (int) h, (int) v, (int) r,
                                                  st_);
                    t0 += c;
                }
            }
        }
#endif
        if (!did_tc_gdp) {
            nemochonk::gdp_recurrence(qc, kc, vc, alpha_buf, beta_buf, fp(B.ssm_dt), fp(B.ssm_a), B.gdp_state, gdp_o_,
                                      n, (int) h, (int) d, (int) v, (int) r, 1e-6f, st_,
                                      snap_bits_ ? snap_ptr(snap_at_, (size_t) (B.gdp_state - state_)) : nullptr,
                                      snap_stride_, snap_bits_, (int) snap_dtype_, d_snap_ovf_);
        }
    }
    mark(7);
    if (n <= kDecFastMax && !float_matrix(B.wo.type)) {
        nemochonk::gdp_gate_norm_q8(gdp_o_, gdp_gate_, fp(B.ssm_norm), gdp_out_, xq_hid_, n, (int) h, (int) v,
                                    rms_eps_, st_);
        lin(B.wo, gdp_out_, ao_, n, xq_hid_);
    } else {
        nemochonk::gdp_gate_norm(gdp_o_, gdp_gate_, fp(B.ssm_norm), gdp_out_, n, (int) h, (int) v, rms_eps_, st_);
        lin(B.wo, gdp_out_, ao_, n);
    }
    mark(8);
}

void Nemochonk::attn_basinkv_exact(int basin_layer, int64_t pos, int n, const float* q, float* out) {
    BasinKvPool* pool = basinkv_cur();
    if (!pool) throw std::logic_error("Nemochonk BasinKV: missing current sequence pool");
    const int64_t total = pos + n;
    const size_t hq = (size_t) n_head_attn_ * (size_t) head_dim_;
    const float scale = 1.0f / sqrtf((float) head_dim_);
    const Kvq8 empty_q8{};
    float* acc_ml = part_ml_;
    float* piece_ml = part_ml_ + 2 * (size_t) n * (size_t) n_head_attn_;

    auto run_piece = [&](const float* qp, int64_t p0, int np, bool whole, float* dst_out, float* dst_ml) {
        if (np >= kStageRows) {
            strata::poly::attend_batch(blas_, qp, basin_stage_k_, basin_stage_v_, p0, np, basin_score_,
                                       basin_score_floats_, awork_, dst_out, head_dim_, n_head_attn_, n_kv_attn_,
                                       scale, st_, 0, 0, whole, empty_q8, empty_q8, nullptr, nullptr, 0, nullptr,
                                       dst_ml);
        } else {
            strata::poly::attend(qp, basin_stage_k_, basin_stage_v_, p0, np, basin_score_, basin_chunk_, dst_out,
                                 head_dim_, n_head_attn_, n_kv_attn_, scale, st_, 0, 0, whole, nullptr, 0,
                                 basin_score_floats_, empty_q8, empty_q8, nullptr, basin_score_floats_, dst_ml);
        }
    };

    for (int64_t r0 = 0; r0 < total; r0 += basin_stage_rows_) {
        const int m = (int) std::min<int64_t>(total - r0, basin_stage_rows_);
        const bool first_piece = (r0 == 0);
        pool->materialize_range_f16(basin_layer, (int32_t) r0, m, basin_stage_k_, basin_stage_v_, st_);

        const int t0 = (int) std::clamp<int64_t>(r0 - pos, 0, n);
        const int t1 = (int) std::clamp<int64_t>(r0 + m - pos, 0, n);
        const int n_causal = t1 - t0;
        const int n_full = n - t1;
        if (n_causal > 0) {
            const float* q_sub = q + (size_t) t0 * hq;
            float* dst_out = first_piece ? (out + (size_t) t0 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t0 * (size_t) n_head_attn_) : piece_ml;
            run_piece(q_sub, (pos + t0) - r0, n_causal, false, dst_out, dst_ml);
            if (!first_piece)
                strata::poly::merge_attn_piece(out + (size_t) t0 * hq,
                                               acc_ml + 2 * (size_t) t0 * (size_t) n_head_attn_, part_out_, piece_ml,
                                               n_causal, n_head_attn_, head_dim_, st_);
        }
        if (n_full > 0) {
            const float* q_sub = q + (size_t) t1 * hq;
            float* dst_out = first_piece ? (out + (size_t) t1 * hq) : part_out_;
            float* dst_ml = first_piece ? (acc_ml + 2 * (size_t) t1 * (size_t) n_head_attn_) : piece_ml;
            run_piece(q_sub, (int64_t) m - n_full, n_full, true, dst_out, dst_ml);
            if (!first_piece)
                strata::poly::merge_attn_piece(out + (size_t) t1 * hq,
                                               acc_ml + 2 * (size_t) t1 * (size_t) n_head_attn_, part_out_, piece_ml,
                                               n_full, n_head_attn_, head_dim_, st_);
        }
    }
}

void Nemochonk::attn_basinkv(Block& B, int il, int n, int64_t pos) {
    (void) il;
    BasinKvPool* pool = basinkv_cur();
    if (!pool) throw std::logic_error("Nemochonk BasinKV: missing current sequence pool");
    bool did_proj = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const bool q8p_qkv = B.wq_a.type == prefill_q8::kTypeQ8Planes && B.wk_a.type == prefill_q8::kTypeQ8Planes &&
                         B.wv_a.type == prefill_q8::kTypeQ8Planes;
    if (q8p_qkv && n >= 32 && dense_tc_ && !recording_) {
        const void* ws[3] = {B.wq_a.p, B.wk_a.p, B.wv_a.p};
        const float sc[3] = {B.wq_a.scale, B.wk_a.scale, B.wv_a.scale};
        const int no[3] = {B.wq_a.n_out, B.wk_a.n_out, B.wv_a.n_out};
        float* ys[3] = {q_, k_, v_};
        did_proj = dense_tc_->mul_q8_planes_multi(ws, sc, no, ys, 3, n_embd_, xn_, n, st_);
    } else if (q8p_qkv && n <= 16 && xq_) {
        const prefill_q8::DecodeMat dm[3] = {
            {B.wq_a.p, q_, B.wq_a.n_out, B.wq_a.scale},
            {B.wk_a.p, k_, B.wk_a.n_out, B.wk_a.scale},
            {B.wv_a.p, v_, B.wv_a.n_out, B.wv_a.scale},
        };
        prefill_q8::mmvq_multi(dm, 3, xq_, n_embd_, n, st_);
        did_proj = true;
    }
#endif
    if (!did_proj) {
        const DecodeMat attn_proj[3] = {{&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}};
        if (!(n == 1 && decode_q8_many(n_embd_, attn_proj, 3, xq_, st_)) &&
            !(n <= 8 && decode_mixed_many(n_embd_, attn_proj, 3, n, xq_, st_))) {
            lin(B.wq_a, xn_, q_, n, xq_);
            lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
        }
    }
    uint16_t* hk = pool->hot_k(B.basin_layer);
    uint16_t* hv = pool->hot_v(B.basin_layer);
    const int res = pool->resident_tokens();
    const float scale = 1.0f / sqrtf((float) head_dim_);
    const size_t hq = (size_t) n_head_attn_ * (size_t) head_dim_;
    const size_t kv_s = (size_t) n_kv_attn_ * (size_t) head_dim_;

    const bool want_q8 = n <= kDecFastMax && !float_matrix(B.wo_a.type) && xq_hid_ != nullptr;
    bool wrote_q8 = false;
    if (n == 1) {
        pool->append_decode_token_f32(B.basin_layer, k_, v_, (int32_t) pos, st_);
        const int64_t epos = pool->effective_pos(pos);
        wrote_q8 = nemochonk::attend(q_, hk, hv, nullptr, 0, 0, 1, epos, 1, n_head_attn_, head_dim_, scale, att_,
                                     att_part_, st_, att_part_floats_, want_q8 ? xq_hid_ : nullptr);
        pool->submit_lookahead_f32(B.basin_layer, q_, st_);
    } else if (!in_read_ && n <= kDecFastMax) {
        // Speculative decode verification: append in block-aligned segments and attend the BasinKV hot slab
        // (avoids materializing up to 256K host KV rows on every draft verification step).
        pool->sync_host_state(st_);
        if ((int32_t) pos < pool->seq_len(B.basin_layer)) pool->truncate_layer(B.basin_layer, (int32_t) pos, st_);
        const int blk_sz = pool->config().block_size;
        const size_t q8_row_bytes = kernels::native_q8_1_bytes((int) hq);
        bool all_q8 = want_q8;
        for (int off = 0; off < n;) {
            const int64_t cur_pos = pos + off;
            const int rem_in_blk = blk_sz - (int) (cur_pos % blk_sz);
            const int seg_n = std::min(n - off, rem_in_blk);
            for (int t = 0; t < seg_n; ++t) {
                pool->append_decode_token_f32(B.basin_layer, k_ + (size_t) (off + t) * kv_s,
                                              v_ + (size_t) (off + t) * kv_s, (int32_t) (cur_pos + t), st_);
            }
            const int64_t epos = pool->effective_pos(cur_pos);
            void* seg_q8 = all_q8 ? ((uint8_t*) xq_hid_ + (size_t) off * q8_row_bytes) : nullptr;
            const bool seg_ok =
                nemochonk::attend(q_ + (size_t) off * hq, hk, hv, nullptr, 0, 0, seg_n, epos, seg_n, n_head_attn_,
                                  head_dim_, scale, att_ + (size_t) off * hq, att_part_, st_, att_part_floats_, seg_q8);
            all_q8 = all_q8 && seg_ok;
            off += seg_n;
        }
        wrote_q8 = all_q8;
        pool->submit_lookahead_f32(B.basin_layer, q_ + (size_t) (n - 1) * hq, st_);
    } else {
        pool->append_prefill_chunk_f32(B.basin_layer, k_, v_, (int32_t) pos, n, st_, prefill_more_packs_);
        if (pos + n <= res) {
            if (n >= kStageRows && blas_ != nullptr) {
                const Kvq8 empty_q8{};
                strata::poly::attend_batch(blas_, q_, hk, hv, pos, n, basin_score_, basin_score_floats_, awork_, att_,
                                           head_dim_, n_head_attn_, n_kv_attn_, scale, st_, 0, 0, false, empty_q8,
                                           empty_q8, nullptr, nullptr, 0, nullptr, nullptr);
            } else {
                nemochonk::attend(q_, hk, hv, nullptr, 0, 0, n, pos, n, n_head_attn_, head_dim_, scale, att_, att_part_,
                                  st_, att_part_floats_);
            }
        } else {
            attn_basinkv_exact(B.basin_layer, pos, n, q_, att_);
            const int prime_cap = std::min(64, pool->config().sparse_blocks);
            if (prime_cap > 0) {
                const float* q_last = q_ + (size_t) (n - 1) * hq;
                pool->submit_lookahead_f32(B.basin_layer, q_last, st_, prime_cap);
            }
        }
    }
    lin(B.wo_a, att_, ao_, n, wrote_q8 ? xq_hid_ : nullptr);
}

void Nemochonk::attn_layer(Block& B, int il, int n, int64_t pos) {
    if (basinkv_on()) {
        attn_basinkv(B, il, n, pos);
        return;
    }
    (void) il;
    const bool ps = nprof().mode == 1 && !recording_;
    double t0 = ps ? nemo_now_ms() : 0.0;
    auto mark = [&](int slot) {
        if (!ps) return;
        ck(cudaStreamSynchronize(cs(st_)), "profile");
        const double t1 = nemo_now_ms();
        nemo_prof_add(slot, t1 - t0);
        t0 = t1;
    };
    const int kv_dim = n_kv_attn_ * head_dim_;
    const int dense = (int) std::clamp<int64_t>((int64_t) idx_top_k_ - pos, 0, n);
    const bool need_idx_q = dense < n;
    bool did_proj = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const bool q8p_qkvk = B.wq_a.type == prefill_q8::kTypeQ8Planes && B.wk_a.type == prefill_q8::kTypeQ8Planes &&
                          B.wv_a.type == prefill_q8::kTypeQ8Planes && B.idx_k.type == prefill_q8::kTypeQ8Planes;
    if (q8p_qkvk && n >= 32 && dense_tc_ && !recording_) {
        const void* ws[4] = {B.wq_a.p, B.wk_a.p, B.wv_a.p, B.idx_k.p};
        const float sc[4] = {B.wq_a.scale, B.wk_a.scale, B.wv_a.scale, B.idx_k.scale};
        const int no[4] = {B.wq_a.n_out, B.wk_a.n_out, B.wv_a.n_out, B.idx_k.n_out};
        float* ys[4] = {q_, k_, v_, h_};
        did_proj = dense_tc_->mul_q8_planes_multi(ws, sc, no, ys, 4, n_embd_, xn_, n, st_);
    } else if (q8p_qkvk && n <= kDecFastMax && xq_) {
        const prefill_q8::DecodeMat dm[4] = {
            {B.wq_a.p, q_, B.wq_a.n_out, B.wq_a.scale},
            {B.wk_a.p, k_, B.wk_a.n_out, B.wk_a.scale},
            {B.wv_a.p, v_, B.wv_a.n_out, B.wv_a.scale},
            {B.idx_k.p, h_, B.idx_k.n_out, B.idx_k.scale},
        };
        prefill_q8::mmvq_multi(dm, 4, xq_, n_embd_, n, st_);
        did_proj = true;
    }
#endif
    bool did_idx_proj = false;
    if (!did_proj) {
        const DecodeMat attn_proj[5] = {
            {&B.wq_a, q_}, {&B.wk_a, k_}, {&B.wv_a, v_}, {&B.idx_k, h_}, {&B.idx_proj, idx_w_},
        };
        const int n_mats = need_idx_q ? 5 : 4;
        if (n == 1 && decode_q8_many(n_embd_, attn_proj, n_mats, xq_, st_)) {
            did_proj = true;
            did_idx_proj = need_idx_q;
        } else if (n <= 8 && decode_mixed_many(n_embd_, attn_proj, n_mats, n, xq_, st_)) {
            did_proj = true;
            did_idx_proj = need_idx_q;
        } else {
            lin(B.wq_a, xn_, q_, n, xq_);
            lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
            lin(B.idx_k, xn_, h_, n, xq_);
        }
    }
    layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, n, idx_norm_eps_, st_);
    if (n <= kDecFastMax) {
        nemochonk::store_f16_3_decode(k_, v_, idx_k_, B.k_cache, B.v_cache, B.idx_keys, kv_dim, idx_dim_, pos, st_, n);
    } else {
        store_f16(k_, B.k_cache, kv_dim, pos, n, st_);
        store_f16(v_, B.v_cache, kv_dim, pos, n, st_);
        store_f16(idx_k_, B.idx_keys, idx_dim_, pos, n, st_);
    }
    if (need_idx_q) {
        if (!did_idx_proj) lin(B.idx_proj, xn_, idx_w_, n, xq_);
        if (n <= kDecFastMax && !float_matrix(B.idx_q_b.type) && xq_hid_ != nullptr) {
            nemochonk::layer_norm_q8_decode(xn_, fp(B.idx_q_norm), fp(B.idx_q_norm_b), fo_, xq_hid_, n_embd_,
                                            idx_norm_eps_, st_, n);
            lin(B.idx_q_b, fo_, idx_q_, n, xq_hid_);
        } else {
            layer_norm(xn_, fp(B.idx_q_norm), fp(B.idx_q_norm_b), fo_, n_embd_, n, idx_norm_eps_, st_);
            lin(B.idx_q_b, fo_, idx_q_, n);
        }
    }
    mark(9);

    if (dense < n) {
        for (int t0 = dense; t0 < n;) {
            const int c = std::min(score_rows_, n - t0);
            static const bool idx4_on = [] {
                const char* v = std::getenv("STRATA_NEMO_IDX4");
                return !(v && v[0] == '0');
            }();
            if (idx_heads_ == 4 && idx_dim_ == 128 && idx4_on) {
                nemochonk::idx_score4(idx_q_ + (size_t) t0 * (size_t) idx_heads_ * (size_t) idx_dim_,
                                      idx_w_ + (size_t) t0 * (size_t) idx_heads_, B.idx_keys, score_,
                                      opt_.max_context, c, pos + t0, 1.0f / sqrtf((float) (idx_dim_ * idx_heads_)),
                                      st_);
            } else {
                nemochonk::idx_score_f16(idx_q_ + (size_t) t0 * (size_t) idx_heads_ * (size_t) idx_dim_,
                                         idx_w_ + (size_t) t0 * (size_t) idx_heads_, B.idx_keys, score_,
                                         opt_.max_context, idx_dim_, idx_heads_, pos + t0, c,
                                         1.0f / sqrtf((float) (idx_dim_ * idx_heads_)), st_);
            }
            static const bool fast_sel = [] {
                const char* v = std::getenv("STRATA_NEMO_FAST_SELECT");
                return !(v && v[0] == '0');
            }();
            if (fast_sel) {
                nemochonk::idx_select_fast(score_, opt_.max_context, sel_ + (size_t) t0 * (size_t) idx_top_k_,
                                           idx_top_k_, idx_top_k_, pos + t0, c, st_);
            } else {
                idx_select(score_, opt_.max_context, sel_ + (size_t) t0 * (size_t) idx_top_k_, idx_top_k_, idx_top_k_,
                           1, pos + t0, c, st_);
            }
            t0 += c;
        }
    }
    mark(10);
    const float scale = 1.0f / sqrtf((float) head_dim_);
    const bool want_q8 = n <= kDecFastMax && !float_matrix(B.wo_a.type) && xq_hid_ != nullptr;
    bool wrote_q8 = false;
    if (dense >= kStageRows && blas_ != nullptr && awork_ != nullptr) {
        const Kvq8 empty_q8{};
        strata::poly::attend_batch(blas_, q_, B.k_cache, B.v_cache, pos, dense, score_, basin_score_floats_, awork_,
                                   att_, head_dim_, n_head_attn_, n_kv_attn_, scale, st_, 0, 0, false, empty_q8,
                                   empty_q8, nullptr, nullptr, 0, nullptr, nullptr);
        if (dense < n) {
            const size_t hq = (size_t) n_head_attn_ * (size_t) head_dim_;
            nemochonk::attend(q_ + (size_t) dense * hq, B.k_cache, B.v_cache, sel_ + (size_t) dense * idx_top_k_,
                              idx_top_k_, idx_top_k_, 0, pos + dense, n - dense, n_head_attn_, head_dim_, scale,
                              att_ + (size_t) dense * hq, att_part_, st_, att_part_floats_);
        }
    } else {
        wrote_q8 = nemochonk::attend(q_, B.k_cache, B.v_cache, sel_, idx_top_k_, idx_top_k_, dense, pos, n,
                                     n_head_attn_, head_dim_, scale, att_, att_part_, st_, att_part_floats_,
                                     want_q8 ? xq_hid_ : nullptr);
    }
    mark(11);
    lin(B.wo_a, att_, ao_, n, wrote_q8 ? xq_hid_ : nullptr);
    mark(12);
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
    apply_route_top(w);
}

void Nemochonk::apply_route_top(float* w) const {
    if (opt_.route_top <= 0 || opt_.route_top >= n_used_) return;
    float orig_sum = 0.f, kept_sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        orig_sum += w[k];
        if (k < opt_.route_top) kept_sum += w[k];
        else w[k] = 0.f;
    }
    if (opt_.tail_renorm && kept_sum > kMinWeightSum && orig_sum > kMinWeightSum) {
        const float sc = orig_sum / kept_sum;
        for (int k = 0; k < opt_.route_top; ++k) w[k] *= sc;
    }
}

void Nemochonk::prune_decode_cold_routes(const Layer& L, int il, int n, int32_t* ids, float* w) {
    if ((opt_.skip_weight <= 0.f && opt_.tail_skip <= 0) || all_cached() || block_pass_ || il >= n_layer_) return;
    float orig_sum[kDecFastMax] = {};
    int kept_cnt[kDecFastMax] = {};
    for (int t = 0; t < n; ++t) {
        float s = 0.f;
        int kc = 0;
        for (int k = 0; k < n_used_; ++k) {
            const float wt = w[(size_t) t * (size_t) n_used_ + (size_t) k];
            if (wt > 0.f) {
                s += wt;
                ++kc;
            }
        }
        orig_sum[t] = s;
        kept_cnt[t] = kc;
    }
    uint8_t seen[1024];
    std::vector<uint8_t> seen_heap;
    uint8_t* sp = seen;
    if (n_expert_ <= 1024) std::memset(seen, 0, (size_t) n_expert_);
    else {
        seen_heap.assign((size_t) n_expert_, 0);
        sp = seen_heap.data();
    }
    bool any_dropped[kDecFastMax] = {};
    for (int t = 0; t < n; ++t) {
        for (int k = 0; k < n_used_; ++k) {
            const int e = ids[(size_t) t * (size_t) n_used_ + (size_t) k];
            const float wt = w[(size_t) t * (size_t) n_used_ + (size_t) k];
            if (e < 0 || e >= n_expert_ || wt <= 0.f || L.slot[(size_t) e] || sp[e]) continue;
            sp[e] = 1;
            bool drop = true;
            for (int t2 = 0; t2 < n && drop; ++t2) {
                for (int k2 = 0; k2 < n_used_; ++k2) {
                    if (ids[(size_t) t2 * (size_t) n_used_ + (size_t) k2] != e) continue;
                    const float wt2 = w[(size_t) t2 * (size_t) n_used_ + (size_t) k2];
                    if (wt2 <= 0.f) continue;
                    if (kept_cnt[t2] <= 1) {
                        drop = false;
                        break;
                    }
                    if (opt_.skip_weight > 0.f) {
                        const float rel = orig_sum[t2] > kMinWeightSum ? (wt2 / orig_sum[t2]) : 1.f;
                        if (rel >= opt_.skip_weight) {
                            drop = false;
                            break;
                        }
                    } else if (k2 < opt_.tail_skip) {
                        drop = false;
                        break;
                    }
                }
            }
            if (drop) {
                for (int t2 = 0; t2 < n; ++t2) {
                    for (int k2 = 0; k2 < n_used_; ++k2) {
                        if (ids[(size_t) t2 * (size_t) n_used_ + (size_t) k2] == e &&
                            w[(size_t) t2 * (size_t) n_used_ + (size_t) k2] > 0.f) {
                            w[(size_t) t2 * (size_t) n_used_ + (size_t) k2] = 0.f;
                            --kept_cnt[t2];
                            any_dropped[t2] = true;
                            ++stats_.tail_experts;
                        }
                    }
                }
            }
        }
    }
    if (opt_.tail_renorm) {
        for (int t = 0; t < n; ++t) {
            if (!any_dropped[t] || orig_sum[t] <= kMinWeightSum) continue;
            float ks = 0.f;
            for (int k = 0; k < n_used_; ++k) ks += w[(size_t) t * (size_t) n_used_ + (size_t) k];
            if (ks > kMinWeightSum) {
                const float sc = orig_sum[t] / ks;
                for (int k = 0; k < n_used_; ++k) w[(size_t) t * (size_t) n_used_ + (size_t) k] *= sc;
            }
        }
    }
}

bool Nemochonk::gqa_layer_ok(const Layer& L) const {
    if (L.gu2() <= 0 || L.d_bytes == 0 || L.u_type != L.gu_type) return false;
    return kernels::gemm_iq_i8_takes((int) L.gu_type, latent_) &&
           kernels::gemm_iq_i8_takes((int) L.d_type, n_ff_expert_);
}

void Nemochonk::route_sigmoid_cached(const Layer& L, int il, const float* logits, int* ids, float* w, float* tmp,
                                     float bias, int k0) const {
    const Block& B = blocks_[(size_t) il];
    float* probs = tmp;
    float* pick = tmp + n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        const float p = 1.0f / (1.0f + std::exp(-logits[e]));
        probs[e] = p;
        pick[e] = p + B.probs_b[(size_t) e];
    }
    const int k_unbiased = std::clamp(k0, 0, n_used_);
    for (int k = 0; k < k_unbiased; ++k) {
        int best = 0;
        for (int e = 1; e < n_expert_; ++e)
            if (pick[e] > pick[best]) best = e;
        ids[k] = best;
        pick[best] = -INFINITY;
    }
    if (k_unbiased < n_used_) {
        for (int e = 0; e < n_expert_; ++e)
            if (L.slot[(size_t) e] && pick[e] > -INFINITY) pick[e] += bias;
        for (int k = k_unbiased; k < n_used_; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert_; ++e)
                if (pick[e] > pick[best]) best = e;
            ids[k] = best;
            pick[best] = -INFINITY;
        }
        std::sort(ids + k_unbiased, ids + n_used_, [&](int a, int b) {
            const float sa = probs[a] + B.probs_b[(size_t) a];
            const float sb = probs[b] + B.probs_b[(size_t) b];
            return sa != sb ? sa > sb : a < b;
        });
    }
    float sum = 0.f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] = probs[ids[k]];
        sum += w[k];
    }
    const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.0f;
    for (int k = 0; k < n_used_; ++k) {
        w[k] /= denom;
        if (w_scale_ != 0.0f) w[k] *= w_scale_;
    }
    apply_route_top(w);
}

void Nemochonk::route_sigmoid_consensus(const Layer& L, int il, const float* logits_base, int m, int* ids_out,
                                        float* w_out) const {
    const Block& B = blocks_[(size_t) il];
    const int k0 = std::clamp(opt_.cache_bias_from_rank, 0, n_used_);
    uint8_t forced[1024];
    std::vector<uint8_t> forced_heap;
    uint8_t* fptr = forced;
    if (n_expert_ <= 1024) {
        std::memset(forced, 0, (size_t) n_expert_);
    } else {
        forced_heap.assign((size_t) n_expert_, 0);
        fptr = forced_heap.data();
    }
    std::vector<float> probs((size_t) m * (size_t) n_expert_);
    std::vector<float> pick((size_t) n_expert_);
    for (int t = 0; t < m; ++t) {
        const float* lg = logits_base + (size_t) t * (size_t) n_expert_;
        float* pr = probs.data() + (size_t) t * (size_t) n_expert_;
        int* ids = ids_out + (size_t) t * (size_t) n_used_;
        for (int e = 0; e < n_expert_; ++e) {
            const float p = 1.0f / (1.0f + std::exp(-lg[e]));
            pr[e] = p;
            pick[(size_t) e] = p + B.probs_b[(size_t) e];
        }
        for (int k = 0; k < k0; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert_; ++e)
                if (pick[(size_t) e] > pick[(size_t) best]) best = e;
            ids[k] = best;
            pick[(size_t) best] = -INFINITY;
            if (!L.slot[(size_t) best]) fptr[best] = 1;
        }
    }
    for (int t = 0; t < m; ++t) {
        const float* pr = probs.data() + (size_t) t * (size_t) n_expert_;
        int* ids = ids_out + (size_t) t * (size_t) n_used_;
        float* w = w_out + (size_t) t * (size_t) n_used_;
        for (int e = 0; e < n_expert_; ++e) {
            const float bonus = L.slot[(size_t) e] ? opt_.cache_bias : (fptr[e] ? opt_.consensus_bias : 0.f);
            pick[(size_t) e] = pr[e] + B.probs_b[(size_t) e] + bonus;
        }
        for (int k = 0; k < k0; ++k) pick[(size_t) ids[k]] = -INFINITY;
        for (int k = k0; k < n_used_; ++k) {
            int best = 0;
            for (int e = 1; e < n_expert_; ++e)
                if (pick[(size_t) e] > pick[(size_t) best]) best = e;
            ids[k] = best;
            pick[(size_t) best] = -INFINITY;
        }
        if (k0 < n_used_) {
            std::sort(ids + k0, ids + n_used_, [&](int a, int b) {
                const float sa = pr[a] + B.probs_b[(size_t) a];
                const float sb = pr[b] + B.probs_b[(size_t) b];
                return sa != sb ? sa > sb : a < b;
            });
        }
        float sum = 0.f;
        for (int k = 0; k < n_used_; ++k) {
            w[k] = pr[ids[k]];
            sum += w[k];
        }
        const float denom = w_norm_ ? std::max(sum, kMinWeightSum) : 1.0f;
        for (int k = 0; k < n_used_; ++k) {
            w[k] /= denom;
            if (w_scale_ != 0.0f) w[k] *= w_scale_;
        }
        apply_route_top(w);
    }
}

void Nemochonk::begin_decode_cpu_reads_vec(const Layer& L, int il, std::vector<CpuExpert>& jobs) {
    if (!pool_ || jobs.empty()) return;
    const int n_host = (int) jobs.size();
    pool_take(L, il, jobs.data(), n_host);
    if (L.u_bytes == 0) {
        for (int i = 0; i < n_host; ++i) jobs[(size_t) i].up = jobs[(size_t) i].gate;
    }
    pool_queue_reads(L);
    pool_reads_.clear();
}

void Nemochonk::begin_decode_cpu_reads(const Layer& L, int il) { begin_decode_cpu_reads_vec(L, il, dec_cpu_); }

void Nemochonk::run_decode_cpu_experts_vec(const Layer& L, int il, int n, std::vector<CpuExpert>& jobs,
                                           const float* h_lat_in, float* h_lat_out, double* out_ms) {
    if (jobs.empty()) return;
    const double t0 = nemo_now_ms();
    const int n_host = (int) jobs.size();
    uint8_t late[kDecFastMax * 64];
    bool any_late = false;
    if (pool_) {
        const int cap = (int) sizeof(late);
        for (int i = 0; i < n_host && i < cap; ++i) {
            const size_t v = pool_slot_of(il, jobs[(size_t) i].gate);
            late[i] = v != SIZE_MAX && pool_state_[v].load(std::memory_order_acquire) != 0;
            any_late = any_late || late[i];
        }
    }
    const std::function<void(int)> wait = [&](int j) {
        const size_t v = pool_slot_of(il, jobs[(size_t) j].gate);
        if (v == SIZE_MAX) return;
        uint8_t st;
        while ((st = pool_state_[v].load(std::memory_order_acquire)) != 0) {
            if (st == 2 && pool_state_[v].compare_exchange_strong(st, 3)) {
                const size_t x = (size_t) pool_who_[v], e = x % (size_t) n_expert_;
                PoolRead r{e, (int32_t) v, false};
                pool_read(L, r);
                if (!r.ok) {
                    uint8_t* p = pool_at(v);
                    std::memcpy(p, L.exp_gate + e * L.gu_stride, L.gu_bytes);
                    if (L.u_bytes > 0) std::memcpy(p + L.gu_bytes, L.exp_up + e * L.u_stride, L.u_bytes);
                    std::memcpy(p + L.gu2(), L.exp_down + e * L.d_bytes, L.d_bytes);
                }
                pool_state_[v].store(0, std::memory_order_release);
                break;
            }
            if (!pool_help()) std::this_thread::yield();
        }
    };
    const bool use_late = any_late && n_host <= (int) sizeof(late);
    strata::poly::cpu_experts(*workers_, jobs.data(), n_host, n, (int) L.gu_type, (int) L.u_type, (int) L.d_type,
                              latent_, n_ff_expert_, h_lat_in, 16.0f, false, h_lat_out, nullptr,
                              use_late ? late : nullptr, use_late ? &wait : nullptr, 0.f, 0.f, true);
    const double dt = nemo_now_ms() - t0;
    if (out_ms) *out_ms = dt;
    else stats_.cpu_ms += dt;
}

void Nemochonk::finish_decode_cpu_experts(const Layer& L, int il, int n, const float* h_lat_in, float* h_lat_out) {
    run_decode_cpu_experts_vec(L, il, n, dec_cpu_, h_lat_in, h_lat_out, nullptr);
}

void Nemochonk::drain_nemo_defer(bool apply, int expect_n) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!nemo_def_.active) return;
    std::exception_ptr err;
    try {
        if (defer_aside_) defer_aside_->finish();
    } catch (...) {
        err = std::current_exception();
    }
    stats_.cpu_ms += nemo_def_.cpu_ms;
    nemo_def_.cpu_ms = 0.0;
    for (size_t v : nemo_def_.pinned_slots)
        if (v < pool_pin_.size()) pool_pin_[v] = 0;
    nemo_def_.pinned_slots.clear();
    const int prev_il = nemo_def_.prev_il;
    const int prev_n = nemo_def_.n;
    nemo_def_.active = false;
    if (err) std::rethrow_exception(err);
    if (!apply || prev_il < 0 || prev_n <= 0 || (expect_n > 0 && prev_n != expect_n)) return;
    const Block& PB = blocks_[(size_t) prev_il];
    if (!PB.hc_ffn_write.p || !def_lat_dev_ || !def_rms_inv_ || !h_def_out_) return;
    ck(cudaMemcpyAsync(def_lat_dev_, h_def_out_, (size_t) prev_n * (size_t) latent_ * sizeof(float),
                       cudaMemcpyHostToDevice, cs(st_)),
       "nemochonk defer h2d");
    bool fused = false;
    if (PB.latent_up.type == kTypeQ8_0 && PB.latent_up.scale == 1.0f) {
        fused = nemochonk::hc3_add_deferred_latent_q8(def_lat_dev_, def_rms_inv_, fp(PB.routed_norm), PB.latent_up.p,
                                                      fp(PB.hc_ffn_write), r_, prev_n, n_embd_, latent_, st_);
    }
    if (!fused) {
        nemochonk::scale_deferred_latent(def_lat_dev_, def_rms_inv_, fp(PB.routed_norm), latent_out_, prev_n, latent_,
                                         st_);
        lin(PB.latent_up, latent_out_, h_, prev_n);
        nemochonk::hc3_add_update(r_, fp(PB.hc_ffn_write), h_, n_embd_, prev_n, st_);
    }
#else
    (void) apply, (void) expect_n;
#endif
}

void Nemochonk::launch_nemo_defer(const Layer& L, int il, int n, const float* h_lat_src) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (dec_def_cpu_.empty() || !defer_aside_ || !h_def_in_ || !h_def_out_) return;
    std::memcpy(h_def_in_, h_lat_src, (size_t) n * (size_t) latent_ * sizeof(float));
    nemo_def_.jobs.swap(dec_def_cpu_);
    dec_def_cpu_.clear();
    nemo_def_.pinned_slots.clear();
    if (pool_) {
        for (const CpuExpert& c : nemo_def_.jobs) {
            const size_t v = pool_slot_of(il, c.gate);
            if (v != SIZE_MAX && v < pool_pin_.size() && !pool_pin_[v]) {
                pool_pin_[v] = 1;
                nemo_def_.pinned_slots.push_back(v);
            }
        }
    }
    nemo_def_.prev_il = il;
    nemo_def_.n = n;
    nemo_def_.cpu_ms = 0.0;
    nemo_def_.active = true;
    nemo_def_.task = [this, &L, il, n]() {
        run_decode_cpu_experts_vec(L, il, n, nemo_def_.jobs, h_def_in_, h_def_out_, &nemo_def_.cpu_ms);
    };
    defer_aside_->start(nemo_def_.task);
#else
    (void) L, (void) il, (void) n, (void) h_lat_src;
#endif
}

void Nemochonk::moe_ffn(const Block& B, int il, int n) {
    Layer& L = layers_[(size_t) il];
    const int pmode = recording_ ? 0 : nprof().mode;
    const bool ps = pmode == 1;
    const double moe_h0 = pmode ? nemo_now_ms() : 0.0;
    if (n == 1) {
        if (pool_ && prompt_rows_ >= 4096 && !block_pass_) {
            rekeep();
            pool_reseed();
        }
        // Decode: the router logits and latent input were queued before the mixer; start the shared expert on the
        // card, wait only for those small copies, then batch cached experts through MmvqSlots and compute uncached
        // experts on the CPU while the card finishes the mixer and shared expert.
        dec_ids_.resize((size_t) n_used_);
        dec_w_.resize((size_t) n_used_);
        dec_tmp_.resize(2 * (size_t) n_expert_);
        const double r0 = pmode ? nemo_now_ms() : 0.0;
        lin(L.sh_up, xn_, h_, 1, xq_);
        if (float_matrix(L.sh_down.type)) {
            nemochonk::sqrelu_clamp(h_, h_, n_ff_shexp_, 16.0f, st_);
            lin(L.sh_down, h_, fo_, 1);
        } else {
            nemochonk::sqrelu_q8_1(h_, xq_hid_, n_ff_shexp_, 16.0f, st_);
            lin(L.sh_down, h_, fo_, 1, xq_hid_);
        }
        const double w0 = nemo_now_ms();
        ck(cudaEventSynchronize((cudaEvent_t) moe_ev_), "moe ready");
        const double w_dt = nemo_now_ms() - w0;
        stats_.route_wait_ms += w_dt;
        if (pmode) nemo_prof_add(20, w_dt);
        if (opt_.cache_bias > 0.f && !all_cached() && !block_pass_ && il < n_layer_)
            route_sigmoid_cached(L, il, h_dec_log_, dec_ids_.data(), dec_w_.data(), dec_tmp_.data(), opt_.cache_bias,
                                 opt_.cache_bias_from_rank);
        else
            route(il, h_dec_log_, tok_ ? tok_[0] : -1, dec_ids_.data(), dec_w_.data(), dec_tmp_.data());
        prune_decode_cold_routes(L, il, 1, dec_ids_.data(), dec_w_.data());
        if (pmode) nemo_prof_add(13, nemo_now_ms() - r0);
        int32_t cid[64];
        float cw[64];
        int nc_res = 0;
        struct ColdOne {
            int e;
            int rank;
            float w;
            StealSrc src;
        };
        ColdOne cold_one[64];
        int n_cold = 0;
        dec_cpu_.clear();
        dec_def_cpu_.clear();
        for (int k = 0; k < n_used_; ++k) {
            const int e = dec_ids_[(size_t) k];
            const float w = dec_w_[(size_t) k];
            if (e < 0 || e >= n_expert_ || w == 0.f) continue;
            const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
            if (ui < use_.size()) ++use_[ui];
            if (n_swap_ > 0 && ui < recent_.size()) recent_[ui] += 1.f;
            if (L.slot[(size_t) e]) {
                cid[nc_res] = e;
                cw[nc_res] = w;
                ++nc_res;
                ++stats_.gpu_experts;
            } else if (n_cold < 64) {
                cold_one[n_cold++] = {e, k, w, dec_steal_src(L, il, e)};
            }
        }
        const bool defer_cur = can_nemo_defer(il, 1) && B.hc_ffn_mix.p && B.latent_up.type == kTypeQ8_0 &&
                               B.latent_up.scale == 1.0f;
        const size_t xfer_bytes = L.gu2() + L.d_bytes;
        const bool can_steal = dec_stage_ != nullptr && dec_steal_max_ > 0 && gqa_copy_st_ != nullptr &&
                               h_stage_ring_[0] != nullptr && L.u_bytes == 0 && xfer_bytes <= gqa_slot_stride_ &&
                               kernels::native_mmvq_supported((int) L.gu_type) &&
                               kernels::native_mmvq_supported((int) L.d_type);
        ColdOne stolen_one[kStageBatchSlots];
        int ns = 0;
        bool stolen_mark[64] = {};
        if (can_steal && n_cold > 0) {
            // Pass 1: always steal zero-copy warm_pin_ experts (PCIe DMA + GPU beats CPU even for 1-2 cold misses).
            for (int i = 0; i < n_cold && ns < dec_steal_max_; ++i) {
                if (stolen_mark[i] || !cold_one[i].src.up || !cold_one[i].src.pinned) continue;
                stolen_mark[i] = true;
                stolen_one[ns++] = cold_one[i];
            }
            // Pass 2: steal non-pinned RAM pool/mirror/kept experts when miss-heavy (n_cold >= 3).
            if (n_cold >= 3) {
                const int max_steal = std::min(dec_steal_max_, n_cold / 2);
                for (int i = 0; i < n_cold && ns < max_steal; ++i) {
                    if (stolen_mark[i] || !cold_one[i].src.up) continue;
                    stolen_mark[i] = true;
                    stolen_one[ns++] = cold_one[i];
                }
            }
        }
        for (int i = 0; i < n_cold; ++i) {
            if (stolen_mark[i]) {
                touch_pool_slot(il, cold_one[i].e, /*promote=*/true);
                ++stats_.gpu_experts;
                continue;
            }
            const int e = cold_one[i].e;
            CpuExpert c{};
            // Keep pool_ hits pointing at L.exp_gate so pool_take() updates SLRU tick/ref/prot instead of skipping them.
            if (const uint8_t* wp = warm_pin_has(il, e)) {
                c.gate = c.up = wp;
                c.down = wp + L.gu2();
            } else if (const uint8_t* m = mirror(il, e)) {
                c.gate = c.up = m;
                c.down = m + L.gu2();
            } else {
                c.gate = c.up = L.exp_gate + (size_t) e * L.gu_stride;
                c.down = L.exp_down + (size_t) e * L.d_bytes;
            }
            c.weight = cold_one[i].w;
            c.row = 0;
            if (defer_cur && cold_one[i].rank >= opt_.defer_rank) dec_def_cpu_.push_back(c);
            else dec_cpu_.push_back(c);
            ++stats_.cpu_experts;
        }
        if (nc_res + ns == 0 && dec_cpu_.empty() && !dec_def_cpu_.empty()) {
            dec_cpu_.swap(dec_def_cpu_);
        }
        // Enqueue cold-pool reads BEFORE launching resident GPU experts or stealing DMA so pool_threads_ start reading early.
        begin_decode_cpu_reads_vec(L, il, dec_cpu_);
        begin_decode_cpu_reads_vec(L, il, dec_def_cpu_);
        static const bool dec_stats = [] {
            const char* v = std::getenv("STRATA_NEMO_DECODE_STATS");
            return v != nullptr && v[0] != '0';
        }();
        if (dec_stats)
            std::fprintf(stderr, "nemo decode il=%d gpu=%d steal=%d cpu=%d def=%d\n", il, nc_res, ns,
                         (int) dec_cpu_.size(), (int) dec_def_cpu_.size());
        const double g0 = pmode ? nemo_now_ms() : 0.0;
        const size_t q8h = kernels::native_q8_1_bytes(n_ff_expert_);
        if (nc_res > 0) {
            kernels::MmvqSlots up{}, down{};
            up.lanes = true;
            down.lanes = true;
            for (int j = 0; j < nc_res; ++j) {
                up.w[j] = L.slot[(size_t) cid[j]];
                up.x[j] = xq_lat_;
                up.y[j] = dec_hid_ + (size_t) j * (size_t) n_ff_expert_;
            }
            const bool one_up =
                nc_res > 1 && kernels::native_mmvq_slots((int) L.gu_type, up, nc_res, latent_, n_ff_expert_, st_);
            if (!one_up)
                for (int j = 0; j < nc_res; ++j)
                    kernels::native_mmvq((int) L.gu_type, up.w[j], up.x[j], up.y[j], latent_, n_ff_expert_, 1, st_);
            nemochonk::sqrelu_q8_1(dec_hid_, dec_hid_q8_, nc_res * n_ff_expert_, 16.0f, st_);
            for (int j = 0; j < nc_res; ++j) {
                down.w[j] = (const uint8_t*) L.slot[(size_t) cid[j]] + L.gu2();
                down.x[j] = (const uint8_t*) dec_hid_q8_ + (size_t) j * q8h;
                down.y[j] = dec_out_ + (size_t) j * (size_t) latent_;
            }
            const bool one_down =
                nc_res > 1 && kernels::native_mmvq_slots((int) L.d_type, down, nc_res, n_ff_expert_, latent_, st_);
            if (!one_down)
                for (int j = 0; j < nc_res; ++j)
                    kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_expert_, latent_, 1,
                                         st_);
        }
        // Drain any previous layer's deferred CPU experts AFTER launching resident GPU experts and BEFORE touching workers_.
        if (nemo_def_.active) drain_nemo_defer(true, 1);
        if (ns > 0) {
            const cudaStream_t cst = cs(gqa_copy_st_);
            bool need_ring = false;
            for (int j = 0; j < ns; ++j)
                if (!stolen_one[j].src.pinned) need_ring = true;
            if (need_ring) ck(cudaEventSynchronize((cudaEvent_t) ev_stage_ring_[0]), "dec steal ring wait");
            if (ev_stage_free_) ck(cudaStreamWaitEvent(cst, (cudaEvent_t) ev_stage_free_, 0), "dec steal stage free");
            uint8_t* hbuf = h_stage_ring_[0];
            auto copy_steal = [&](int j) {
                const StealSrc& ss = stolen_one[j].src;
                if (ss.pinned) return;
                uint8_t* hd = hbuf + (size_t) j * gqa_slot_stride_;
                if (ss.contiguous) {
                    if (stream_stage_) stage_copy_streaming(hd, ss.up, xfer_bytes);
                    else std::memcpy(hd, ss.up, xfer_bytes);
                } else {
                    if (stream_stage_) {
                        stage_copy_streaming(hd, ss.up, L.gu_bytes);
                        stage_copy_streaming(hd + L.gu2(), ss.down, L.d_bytes);
                    } else {
                        std::memcpy(hd, ss.up, L.gu_bytes);
                        std::memcpy(hd + L.gu2(), ss.down, L.d_bytes);
                    }
                }
            };
            if (need_ring && ns >= 2 && workers_) {
                workers_->run(ns, copy_steal);
                for (int j = 0; j < ns; ++j) {
                    uint8_t* dst = (uint8_t*) dec_stage_ + (size_t) j * gqa_slot_stride_;
                    const uint8_t* src_p =
                        stolen_one[j].src.pinned ? stolen_one[j].src.up : (hbuf + (size_t) j * gqa_slot_stride_);
                    ck(cudaMemcpyAsync(dst, src_p, xfer_bytes, cudaMemcpyHostToDevice, cst), "dec steal dma");
                }
            } else {
                for (int j = 0; j < ns; ++j) {
                    uint8_t* dst = (uint8_t*) dec_stage_ + (size_t) j * gqa_slot_stride_;
                    if (stolen_one[j].src.pinned) {
                        ck(cudaMemcpyAsync(dst, stolen_one[j].src.up, xfer_bytes, cudaMemcpyHostToDevice, cst),
                           "dec steal pin dma");
                    } else {
                        copy_steal(j);
                        ck(cudaMemcpyAsync(dst, hbuf + (size_t) j * gqa_slot_stride_, xfer_bytes,
                                           cudaMemcpyHostToDevice, cst),
                           "dec steal dma");
                    }
                }
            }
            if (need_ring) ck(cudaEventRecord((cudaEvent_t) ev_stage_ring_[0], cst), "dec steal ring ev");
            ck(cudaEventRecord((cudaEvent_t) ev_copy_done_, cst), "dec steal copy done");
            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_copy_done_, 0), "dec steal wait copy");
            kernels::MmvqSlots up{}, down{};
            up.lanes = true;
            down.lanes = true;
            for (int j = 0; j < ns; ++j) {
                up.w[j] = (const uint8_t*) dec_stage_ + (size_t) j * gqa_slot_stride_;
                up.x[j] = xq_lat_;
                up.y[j] = dec_hid_ + (size_t) (nc_res + j) * (size_t) n_ff_expert_;
                cw[nc_res + j] = stolen_one[j].w;
            }
            const bool one_up =
                ns > 1 && kernels::native_mmvq_slots((int) L.gu_type, up, ns, latent_, n_ff_expert_, st_);
            if (!one_up)
                for (int j = 0; j < ns; ++j)
                    kernels::native_mmvq((int) L.gu_type, up.w[j], up.x[j], up.y[j], latent_, n_ff_expert_, 1, st_);
            nemochonk::sqrelu_q8_1(dec_hid_ + (size_t) nc_res * (size_t) n_ff_expert_,
                                   (uint8_t*) dec_hid_q8_ + (size_t) nc_res * q8h, ns * n_ff_expert_, 16.0f, st_);
            for (int j = 0; j < ns; ++j) {
                down.w[j] = (const uint8_t*) dec_stage_ + (size_t) j * gqa_slot_stride_ + L.gu2();
                down.x[j] = (const uint8_t*) dec_hid_q8_ + (size_t) (nc_res + j) * q8h;
                down.y[j] = dec_out_ + (size_t) (nc_res + j) * (size_t) latent_;
            }
            const bool one_down =
                ns > 1 && kernels::native_mmvq_slots((int) L.d_type, down, ns, n_ff_expert_, latent_, st_);
            if (!one_down)
                for (int j = 0; j < ns; ++j)
                    kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_expert_, latent_, 1,
                                         st_);
            if (ev_stage_free_) ck(cudaEventRecord((cudaEvent_t) ev_stage_free_, cs(st_)), "dec steal stage free");
        }
        const int nc = nc_res + ns;
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(21, nemo_now_ms() - g0);
        }
        const double c0 = pmode ? nemo_now_ms() : 0.0;
        const bool cpu_any = !dec_cpu_.empty();
        if (cpu_any) {
            finish_decode_cpu_experts(L, il, 1, h_dec_lat_, h_dec_cpu_);
            ck(cudaMemcpyAsync(lat_cpu_dev_, h_dec_cpu_, (size_t) latent_ * sizeof(float), cudaMemcpyHostToDevice,
                               cs(st_)), "latent out");
        }
        const bool will_defer = !dec_def_cpu_.empty() && def_rms_inv_ != nullptr;
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(19, nemo_now_ms() - c0);
        }
        const double o0 = pmode ? nemo_now_ms() : 0.0;
        bool fused_epilogue = false;
        if ((nc > 0 || cpu_any) && float_matrix(B.latent_up.type)) {
            nemochonk::decode_moe_combine_norm(dec_out_, cw, nc, cpu_any ? lat_cpu_dev_ : nullptr,
                                               fp(B.routed_norm), latent_out_, latent_, rms_eps_, st_);
            lin(B.latent_up, latent_out_, h_, 1);
            if (!B.hc_ffn_mix.p) axpy(h_, 1.0f, fo_, n_embd_, true, st_);
        } else {
            if ((nc > 0 || cpu_any) && B.hc_ffn_mix.p && B.latent_up.type == kTypeQ8_0 && B.latent_up.scale == 1.0f)
                fused_epilogue = nemochonk::decode_moe_combine_latent_hc3(
                    dec_out_, cw, nc, cpu_any ? lat_cpu_dev_ : nullptr, fp(B.routed_norm), B.latent_up.p, r_, fo_,
                    fp(B.hc_ffn_mix), fp(B.hc_ffn_write), xq_lat_, n_embd_, latent_, rms_eps_, st_,
                    will_defer ? def_rms_inv_ : nullptr);
            if (!fused_epilogue && (nc > 0 || cpu_any)) {
                nemochonk::decode_moe_combine_norm_q8(dec_out_, cw, nc, cpu_any ? lat_cpu_dev_ : nullptr,
                                                      fp(B.routed_norm), xq_lat_, latent_, rms_eps_, st_);
                lin(B.latent_up, latent_out_, h_, 1, xq_lat_);
                if (!B.hc_ffn_mix.p) axpy(h_, 1.0f, fo_, n_embd_, true, st_);
            } else if (nc == 0 && !cpu_any) {
                ck(cudaMemsetAsync(h_, 0, (size_t) n_embd_ * sizeof(float), cs(st_)), "moe zero");
            }
        }
        decode_wrote_hc3_ = fused_epilogue;
        if (will_defer && fused_epilogue) launch_nemo_defer(L, il, 1, h_dec_lat_);
        else if (!dec_def_cpu_.empty()) dec_def_cpu_.clear();
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(16, nemo_now_ms() - o0);
            nemo_prof_add(23, nemo_now_ms() - moe_h0);
        }
        return;
    }
    if (n >= 2 && n <= kDecFastMax) {
        if (pool_ && prompt_rows_ >= 4096 && !block_pass_) {
            rekeep();
            pool_reseed();
        }
        // Multi-token speculative decode / verify fast path (n = 2..16):
        // Router logits & latent inputs were queued before the mixer into pinned h_dec_log_; run the shared expert,
        // wait only on moe_ev_, group resident GPU routes by expert (batching m==1 via MmvqSlots and m>=2 via
        // multi-col native_mmvq so each shared MXFP4 weight is read once), run CPU misses in parallel on workers_,
        // and combine+RMSNorm in one launch.
        const size_t n_routes_cap = (size_t) n * (size_t) n_used_;
        dec_ids_.resize(n_routes_cap);
        dec_w_.resize(n_routes_cap);
        dec_tmp_.resize(2 * (size_t) n_expert_);
        const double r0 = pmode ? nemo_now_ms() : 0.0;
        lin(L.sh_up, xn_, h_, n, xq_);
        if (float_matrix(L.sh_down.type)) {
            nemochonk::sqrelu_clamp(h_, h_, n * n_ff_shexp_, 16.0f, st_);
            lin(L.sh_down, h_, fo_, n);
        } else {
            nemochonk::sqrelu_q8_1(h_, xq_hid_, n * n_ff_shexp_, 16.0f, st_);
            lin(L.sh_down, h_, fo_, n, xq_hid_);
        }
        const double w0 = nemo_now_ms();
        ck(cudaEventSynchronize((cudaEvent_t) moe_ev_), "moe ready");
        const double w_dt = nemo_now_ms() - w0;
        stats_.route_wait_ms += w_dt;
        if (pmode) nemo_prof_add(20, w_dt);
        if (consensus_routing_active(il, n)) {
            route_sigmoid_consensus(L, il, h_dec_log_, n, dec_ids_.data(), dec_w_.data());
        } else if (opt_.cache_bias > 0.f && !all_cached() && !block_pass_ && il < n_layer_) {
            for (int t = 0; t < n; ++t)
                route_sigmoid_cached(L, il, h_dec_log_ + (size_t) t * (size_t) n_expert_,
                                     dec_ids_.data() + (size_t) t * (size_t) n_used_,
                                     dec_w_.data() + (size_t) t * (size_t) n_used_, dec_tmp_.data(), opt_.cache_bias,
                                     opt_.cache_bias_from_rank);
        } else {
            for (int t = 0; t < n; ++t) {
                route(il, h_dec_log_ + (size_t) t * (size_t) n_expert_, tok_ ? tok_[(size_t) t] : -1,
                      dec_ids_.data() + (size_t) t * (size_t) n_used_, dec_w_.data() + (size_t) t * (size_t) n_used_,
                      dec_tmp_.data());
            }
        }
        prune_decode_cold_routes(L, il, n, dec_ids_.data(), dec_w_.data());
        if (pmode) nemo_prof_add(13, nemo_now_ms() - r0);

        dec_cpu_.clear();
        dec_def_cpu_.clear();
        dec_routes_.clear();
        dec_cold_routes_.clear();
        dec_steal_routes_.clear();
        dec_exp_cnt_.assign((size_t) n_expert_, 0);
        const bool defer_cur = can_nemo_defer(il, n);
        if (defer_cur) dec_sync_exp_.assign((size_t) n_expert_, 0);
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used_; ++k) {
                const int e = dec_ids_[(size_t) t * (size_t) n_used_ + (size_t) k];
                const float w = dec_w_[(size_t) t * (size_t) n_used_ + (size_t) k];
                if (e < 0 || e >= n_expert_ || w == 0.f) continue;
                const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
                if (ui < use_.size()) ++use_[ui];
                if (n_swap_ > 0 && ui < recent_.size()) recent_[ui] += 1.f;
                ++dec_exp_cnt_[(size_t) e];
                if (L.slot[(size_t) e]) {
                    dec_routes_.push_back({e, t, w});
                    ++stats_.gpu_experts;
                } else {
                    if (defer_cur && k < opt_.defer_rank) dec_sync_exp_[(size_t) e] = 1;
                    dec_cold_routes_.push_back({e, t, w});
                }
            }
        }
        const size_t xfer_bytes = L.gu2() + L.d_bytes;
        const bool can_steal = dec_stage_ != nullptr && dec_steal_max_ > 0 && gqa_copy_st_ != nullptr &&
                               h_stage_ring_[0] != nullptr && L.u_bytes == 0 && xfer_bytes <= gqa_slot_stride_ &&
                               kernels::native_mmvq_supported((int) L.gu_type) &&
                               kernels::native_mmvq_supported((int) L.d_type);
        struct StealCand {
            int e, cnt;
            StealSrc src;
        };
        StealCand steal_list[kStageBatchSlots];
        int n_steal_exp = 0;
        if (!dec_cold_routes_.empty()) {
            const int total_cold_routes = (int) dec_cold_routes_.size();
            if (can_steal) {
                dec_steal_slot_.assign((size_t) n_expert_, -1);
                std::vector<StealCand> cands;
                cands.reserve(32);
                int uniq_cold = 0;
                for (const DecRoute& rt : dec_cold_routes_) {
                    if (dec_steal_slot_[(size_t) rt.e] != -1) continue;
                    dec_steal_slot_[(size_t) rt.e] = -2;   // seen
                    ++uniq_cold;
                    const StealSrc ss = dec_steal_src(L, il, rt.e);
                    if (ss.up) cands.push_back({rt.e, dec_exp_cnt_[(size_t) rt.e], ss});
                }
                std::sort(cands.begin(), cands.end(), [](const StealCand& a, const StealCand& b) {
                    if (a.src.pinned != b.src.pinned) return a.src.pinned;
                    if (a.cnt != b.cnt) return a.cnt > b.cnt;
                    return a.e < b.e;
                });
                int stolen_routes = 0;
                for (const StealCand& c : cands) {
                    if (n_steal_exp >= dec_steal_max_) break;
                    const int rem_routes = total_cold_routes - stolen_routes - c.cnt;
                    const bool ok =
                        c.src.pinned ||
                        (total_cold_routes >= 3 &&
                         ((c.cnt >= 2 && (rem_routes >= 1 || c.cnt >= 3)) ||
                          (uniq_cold >= 3 && n_steal_exp < uniq_cold / 2 && rem_routes >= 2)));
                    if (!ok) continue;
                    dec_steal_slot_[(size_t) c.e] = n_steal_exp;
                    steal_list[n_steal_exp++] = c;
                    stolen_routes += c.cnt;
                }
            }
            for (int j = 0; j < n_steal_exp; ++j) touch_pool_slot(il, steal_list[j].e, /*promote=*/true);
            for (const DecRoute& rt : dec_cold_routes_) {
                if (n_steal_exp > 0 && dec_steal_slot_[(size_t) rt.e] >= 0) {
                    dec_steal_routes_.push_back(rt);
                    ++stats_.gpu_experts;
                } else {
                    CpuExpert c{};
                    // Keep pool_ hits pointing at L.exp_gate so pool_take() updates SLRU tick/ref/prot instead of skipping them.
                    if (const uint8_t* wp = warm_pin_has(il, rt.e)) {
                        c.gate = c.up = wp;
                        c.down = wp + L.gu2();
                    } else if (const uint8_t* m = mirror(il, rt.e)) {
                        c.gate = c.up = m;
                        c.down = m + L.gu2();
                    } else {
                        c.gate = c.up = L.exp_gate + (size_t) rt.e * L.gu_stride;
                        c.down = L.exp_down + (size_t) rt.e * L.d_bytes;
                    }
                    c.weight = rt.w;
                    c.row = rt.tok;
                    if (defer_cur && !dec_sync_exp_[(size_t) rt.e]) dec_def_cpu_.push_back(c);
                    else dec_cpu_.push_back(c);
                    ++stats_.cpu_experts;
                }
            }
            if ((int) dec_routes_.size() + (int) dec_steal_routes_.size() == 0 && dec_cpu_.empty() &&
                !dec_def_cpu_.empty()) {
                dec_cpu_.swap(dec_def_cpu_);
            }
        }
        // Enqueue cold-pool reads BEFORE building GPU descriptors and launching resident experts or stealing DMA.
        begin_decode_cpu_reads_vec(L, il, dec_cpu_);
        begin_decode_cpu_reads_vec(L, il, dec_def_cpu_);

        const int nc_res = (int) dec_routes_.size();
        const int nc_steal = (int) dec_steal_routes_.size();
        const int nc = nc_res + nc_steal;
        const double g0 = pmode ? nemo_now_ms() : 0.0;
        if (nc > 0) {
            // Partition resident routes into [0..nc_res) and stolen routes into [nc_res..nc), each split into
            // single-token experts (batched via MmvqSlots) and multi-token groups (batched via multi-col native_mmvq).
            dec_grouped_.resize((size_t) nc);
            dec_groups_.clear();
            dec_steal_groups_.clear();
            dec_exp_off_.assign((size_t) n_expert_, -1);
            int n_res_single = 0, n_steal_single = 0, gather_total = 0;
            auto pack_partition = [&](const std::vector<DecRoute>& src, int base_off, int& out_single,
                                      std::vector<DecGroup>& groups) {
                int ns_part = 0;
                for (const DecRoute& rt : src)
                    if (dec_exp_cnt_[(size_t) rt.e] == 1) dec_grouped_[(size_t) (base_off + ns_part++)] = rt;
                out_single = ns_part;
                int cursor = base_off + ns_part;
                for (const DecRoute& rt : src) {
                    const int cnt = dec_exp_cnt_[(size_t) rt.e];
                    if (cnt > 1 && dec_exp_off_[(size_t) rt.e] < 0) {
                        dec_exp_off_[(size_t) rt.e] = cursor;
                        groups.push_back({rt.e, cursor, cnt, gather_total});
                        cursor += cnt;
                        gather_total += cnt;
                    }
                }
                dec_exp_cur_ = dec_exp_off_;
                for (const DecRoute& rt : src) {
                    if (dec_exp_cnt_[(size_t) rt.e] > 1) {
                        const int pos_slot = dec_exp_cur_[(size_t) rt.e]++;
                        dec_grouped_[(size_t) pos_slot] = rt;
                    }
                }
            };
            if (nc_res > 0) pack_partition(dec_routes_, 0, n_res_single, dec_groups_);
            if (nc_steal > 0) pack_partition(dec_steal_routes_, nc_res, n_steal_single, dec_steal_groups_);

            // Fill pinned descriptor metadata (gather token IDs + per-token combine CSR) and upload in one H2D copy.
            int32_t* h_gather = (int32_t*) (dec_meta_h_ + dec_off_gather_);
            int32_t* h_tok_off = (int32_t*) (dec_meta_h_ + dec_off_tok_off_);
            int32_t* h_pos_idx = (int32_t*) (dec_meta_h_ + dec_off_pos_idx_);
            float* h_pos_w = (float*) (dec_meta_h_ + dec_off_pos_w_);
            for (const DecGroup& gr : dec_groups_)
                for (int j = 0; j < gr.count; ++j)
                    h_gather[gr.gather_off + j] = dec_grouped_[(size_t) (gr.start + j)].tok;
            for (const DecGroup& gr : dec_steal_groups_)
                for (int j = 0; j < gr.count; ++j)
                    h_gather[gr.gather_off + j] = dec_grouped_[(size_t) (gr.start + j)].tok;
            dec_tok_cnt_.assign((size_t) n, 0);
            for (int i = 0; i < nc; ++i) ++dec_tok_cnt_[(size_t) dec_grouped_[(size_t) i].tok];
            h_tok_off[0] = 0;
            for (int t = 0; t < n; ++t) h_tok_off[t + 1] = h_tok_off[t] + dec_tok_cnt_[(size_t) t];
            dec_tok_cur_.resize((size_t) n);
            for (int t = 0; t < n; ++t) dec_tok_cur_[(size_t) t] = h_tok_off[t];
            for (int i = 0; i < nc; ++i) {
                const int t = dec_grouped_[(size_t) i].tok;
                const int p = dec_tok_cur_[(size_t) t]++;
                h_pos_idx[p] = i;
                h_pos_w[p] = dec_grouped_[(size_t) i].w;
            }
            const size_t q8l = kernels::native_q8_1_bytes(latent_);
            const size_t q8h = kernels::native_q8_1_bytes(n_ff_expert_);
            static const bool mxfp4_grp_on = [] {
                const char* v = std::getenv("STRATA_NEMO_MXFP4_GROUPS");
                return !(v && v[0] == '0');
            }();
            const bool use_mxfp4_grp = mxfp4_grp_on && L.gu_type == 39u && L.d_type == 39u && (latent_ % 32) == 0 &&
                                       (n_ff_expert_ % 32) == 0;
            static const bool iq_ids_on = [] {
                const char* v = std::getenv("STRATA_NEMO_IQ_IDS");
                return !(v && v[0] == '0');
            }();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
            const auto is_iq_grp_type = [](uint32_t t) {
                return t == 16u || t == 17u || t == 18u || t == 19u || t == 21u || t == 22u || t == 29u || t == 40u;
            };
            const bool use_iq_ids = !use_mxfp4_grp && iq_ids_on && dec_iq_grp_ != nullptr &&
                                    L.gu_type == L.d_type && is_iq_grp_type(L.gu_type) &&
                                    kernels::native_mmvq_ids_supported((int) L.gu_type);
#else
            (void) iq_ids_on;
            const bool use_iq_ids = false;
#endif
            int ng_res = 0, ng_steal = 0;
            if (use_mxfp4_grp) {
                auto* h_gu = reinterpret_cast<nemochonk::Mxfp4Group*>(dec_meta_h_ + dec_off_grp_up_);
                auto* h_gd = reinterpret_cast<nemochonk::Mxfp4Group*>(dec_meta_h_ + dec_off_grp_down_);
                auto fill_groups = [&](int base_off, int n_single, const std::vector<DecGroup>& groups, int g0,
                                       auto&& weight_ptr) -> int {
                    int g = g0;
                    for (int j = 0; j < n_single; ++j) {
                        const DecRoute& rt = dec_grouped_[(size_t) (base_off + j)];
                        const uint8_t* wp = static_cast<const uint8_t*>(weight_ptr(rt.e));
                        h_gu[g] = {wp, (const uint8_t*) xq_lat_ + (size_t) rt.tok * q8l,
                                   dec_hid_ + (size_t) (base_off + j) * (size_t) n_ff_expert_, 1, 0};
                        h_gd[g] = {wp + L.gu2(), (const uint8_t*) dec_hid_q8_ + (size_t) (base_off + j) * q8h,
                                   dec_out_ + (size_t) (base_off + j) * (size_t) latent_, 1, 0};
                        ++g;
                    }
                    for (const DecGroup& gr : groups) {
                        const uint8_t* wp = static_cast<const uint8_t*>(weight_ptr(gr.e));
                        h_gu[g] = {wp, (const uint8_t*) dec_xq_pack_ + (size_t) gr.gather_off * q8l,
                                   dec_hid_ + (size_t) gr.start * (size_t) n_ff_expert_, gr.count, 0};
                        h_gd[g] = {wp + L.gu2(), (const uint8_t*) dec_hid_q8_ + (size_t) gr.start * q8h,
                                   dec_out_ + (size_t) gr.start * (size_t) latent_, gr.count, 0};
                        ++g;
                    }
                    return g - g0;
                };
                if (nc_res > 0)
                    ng_res = fill_groups(0, n_res_single, dec_groups_, 0,
                                         [&](int e) -> const void* { return L.slot[(size_t) e]; });
                if (nc_steal > 0)
                    ng_steal = fill_groups(nc_res, n_steal_single, dec_steal_groups_, ng_res, [&](int e) -> const void* {
                        return (const uint8_t*) dec_stage_ + (size_t) dec_steal_slot_[(size_t) e] * gqa_slot_stride_;
                    });
            } else if (use_iq_ids) {
                gather_total = nc;
                for (int i = 0; i < nc; ++i) h_gather[i] = dec_grouped_[(size_t) i].tok;
                auto* h_tbl = reinterpret_cast<const void**>(dec_meta_h_ + dec_off_iq_tbl_);
                auto* h_ids = reinterpret_cast<int32_t*>(dec_meta_h_ + dec_off_iq_ids_);
                auto fill_iq = [&](int base_off, int part_nc, int g0, auto&& weight_ptr) -> int {
                    int g = 0;
                    dec_exp_cur_.assign((size_t) n_expert_, -1);
                    for (int j = 0; j < part_nc; ++j) {
                        const int e = dec_grouped_[(size_t) (base_off + j)].e;
                        int lid = dec_exp_cur_[(size_t) e];
                        if (lid < 0) {
                            lid = g++;
                            dec_exp_cur_[(size_t) e] = lid;
                            h_tbl[g0 + lid] = weight_ptr(e);
                        }
                        h_ids[base_off + j] = lid;
                    }
                    return g;
                };
                if (nc_res > 0)
                    ng_res = fill_iq(0, nc_res, 0, [&](int e) -> const void* { return L.slot[(size_t) e]; });
                if (nc_steal > 0)
                    ng_steal = fill_iq(nc_res, nc_steal, ng_res, [&](int e) -> const void* {
                        return (const uint8_t*) dec_stage_ + (size_t) dec_steal_slot_[(size_t) e] * gqa_slot_stride_;
                    });
            }
            ck(cudaMemcpyAsync(dec_meta_, dec_meta_h_, dec_meta_bytes_, cudaMemcpyHostToDevice, cs(st_)),
               "decode moe meta");

            const int32_t* d_gather = (const int32_t*) (dec_meta_ + dec_off_gather_);
            const auto* d_gu = reinterpret_cast<const nemochonk::Mxfp4Group*>(dec_meta_ + dec_off_grp_up_);
            const auto* d_gd = reinterpret_cast<const nemochonk::Mxfp4Group*>(dec_meta_ + dec_off_grp_down_);
            const auto* d_iq_tbl = reinterpret_cast<const void* const*>(dec_meta_ + dec_off_iq_tbl_);
            const auto* d_iq_ids = reinterpret_cast<const int32_t*>(dec_meta_ + dec_off_iq_ids_);

            if (gather_total > 0)
                nemochonk::gather_q8_1_rows(xq_lat_, d_gather, gather_total, latent_ / 32, dec_xq_pack_, st_);

            auto run_partition = [&](int base_off, int part_nc, int n_single, const std::vector<DecGroup>& groups,
                                     int g0, int ng, auto&& weight_ptr) {
                if (use_mxfp4_grp && ng > 0) {
                    nemochonk::mxfp4_mmvq_groups(d_gu + g0, ng, latent_, n_ff_expert_, st_);
                    nemochonk::sqrelu_q8_1(dec_hid_ + (size_t) base_off * (size_t) n_ff_expert_,
                                           (uint8_t*) dec_hid_q8_ + (size_t) base_off * q8h, part_nc * n_ff_expert_,
                                           16.0f, st_);
                    nemochonk::mxfp4_mmvq_groups(d_gd + g0, ng, n_ff_expert_, latent_, st_);
                    return;
                }
                if (use_iq_ids && part_nc > 0) {
                    for (int c0 = 0; c0 < part_nc; c0 += 64) {
                        const int cnt = std::min(64, part_nc - c0);
                        const int off = base_off + c0;
                        if (cnt == 1) {
                            const DecRoute& rt = dec_grouped_[(size_t) off];
                            const uint8_t* wp = static_cast<const uint8_t*>(weight_ptr(rt.e));
                            kernels::native_mmvq((int) L.gu_type, wp, (const uint8_t*) dec_xq_pack_ + (size_t) off * q8l,
                                                 dec_hid_ + (size_t) off * (size_t) n_ff_expert_, latent_, n_ff_expert_,
                                                 1, st_);
                            nemochonk::sqrelu_q8_1(dec_hid_ + (size_t) off * (size_t) n_ff_expert_,
                                                   (uint8_t*) dec_hid_q8_ + (size_t) off * q8h, n_ff_expert_, 16.0f,
                                                   st_);
                            kernels::native_mmvq((int) L.d_type, wp + L.gu2(),
                                                 (const uint8_t*) dec_hid_q8_ + (size_t) off * q8h,
                                                 dec_out_ + (size_t) off * (size_t) latent_, n_ff_expert_, latent_, 1,
                                                 st_);
                        } else {
                            kernels::MmvqIds up{};
                            up.table = d_iq_tbl + g0;
                            up.ids = d_iq_ids + off;
                            up.offset = 0;
                            up.x = (const uint8_t*) dec_xq_pack_ + (size_t) off * q8l;
                            up.x_stride = q8l;
                            up.x_every = 1;
                            up.y = dec_hid_ + (size_t) off * (size_t) n_ff_expert_;
                            up.y_stride = (size_t) n_ff_expert_;
                            up.lanes = true;
                            up.group_buf = dec_iq_grp_;
                            up.group_ready = false;
                            kernels::native_mmvq_ids((int) L.gu_type, up, cnt, latent_, n_ff_expert_, st_);
                            nemochonk::sqrelu_q8_1(dec_hid_ + (size_t) off * (size_t) n_ff_expert_,
                                                   (uint8_t*) dec_hid_q8_ + (size_t) off * q8h, cnt * n_ff_expert_,
                                                   16.0f, st_);
                            kernels::MmvqIds dn{};
                            dn.table = d_iq_tbl + g0;
                            dn.ids = d_iq_ids + off;
                            dn.offset = L.gu2();
                            dn.x = (const uint8_t*) dec_hid_q8_ + (size_t) off * q8h;
                            dn.x_stride = q8h;
                            dn.x_every = 1;
                            dn.y = dec_out_ + (size_t) off * (size_t) latent_;
                            dn.y_stride = (size_t) latent_;
                            dn.lanes = true;
                            dn.group_buf = dec_iq_grp_;
                            dn.group_ready = true;
                            kernels::native_mmvq_ids((int) L.d_type, dn, cnt, n_ff_expert_, latent_, st_);
                        }
                    }
                    return;
                }
                for (int s0 = 0; s0 < n_single; s0 += kernels::kMmvqSlotsMax) {
                    const int cnt = std::min(kernels::kMmvqSlotsMax, n_single - s0);
                    kernels::MmvqSlots up{};
                    up.lanes = true;
                    for (int j = 0; j < cnt; ++j) {
                        const DecRoute& rt = dec_grouped_[(size_t) (base_off + s0 + j)];
                        up.w[j] = weight_ptr(rt.e);
                        up.x[j] = (const uint8_t*) xq_lat_ + (size_t) rt.tok * q8l;
                        up.y[j] = dec_hid_ + (size_t) (base_off + s0 + j) * (size_t) n_ff_expert_;
                    }
                    const bool one =
                        cnt > 1 && kernels::native_mmvq_slots((int) L.gu_type, up, cnt, latent_, n_ff_expert_, st_);
                    if (!one)
                        for (int j = 0; j < cnt; ++j)
                            kernels::native_mmvq((int) L.gu_type, up.w[j], up.x[j], up.y[j], latent_, n_ff_expert_, 1,
                                                 st_);
                }
                for (const DecGroup& gr : groups) {
                    kernels::native_mmvq((int) L.gu_type, weight_ptr(gr.e),
                                         (const uint8_t*) dec_xq_pack_ + (size_t) gr.gather_off * q8l,
                                         dec_hid_ + (size_t) gr.start * (size_t) n_ff_expert_, latent_, n_ff_expert_,
                                         gr.count, st_);
                }
                nemochonk::sqrelu_q8_1(dec_hid_ + (size_t) base_off * (size_t) n_ff_expert_,
                                       (uint8_t*) dec_hid_q8_ + (size_t) base_off * q8h, part_nc * n_ff_expert_, 16.0f,
                                       st_);
                for (int s0 = 0; s0 < n_single; s0 += kernels::kMmvqSlotsMax) {
                    const int cnt = std::min(kernels::kMmvqSlotsMax, n_single - s0);
                    kernels::MmvqSlots down{};
                    down.lanes = true;
                    for (int j = 0; j < cnt; ++j) {
                        const DecRoute& rt = dec_grouped_[(size_t) (base_off + s0 + j)];
                        down.w[j] = (const uint8_t*) weight_ptr(rt.e) + L.gu2();
                        down.x[j] = (const uint8_t*) dec_hid_q8_ + (size_t) (base_off + s0 + j) * q8h;
                        down.y[j] = dec_out_ + (size_t) (base_off + s0 + j) * (size_t) latent_;
                    }
                    const bool one =
                        cnt > 1 && kernels::native_mmvq_slots((int) L.d_type, down, cnt, n_ff_expert_, latent_, st_);
                    if (!one)
                        for (int j = 0; j < cnt; ++j)
                            kernels::native_mmvq((int) L.d_type, down.w[j], down.x[j], down.y[j], n_ff_expert_, latent_,
                                                 1, st_);
                }
                for (const DecGroup& gr : groups) {
                    kernels::native_mmvq((int) L.d_type, (const uint8_t*) weight_ptr(gr.e) + L.gu2(),
                                         (const uint8_t*) dec_hid_q8_ + (size_t) gr.start * q8h,
                                         dec_out_ + (size_t) gr.start * (size_t) latent_, n_ff_expert_, latent_,
                                         gr.count, st_);
                }
            };
            // Launch resident GPU experts FIRST so the GPU runs while workers_ stage stolen cold experts in parallel.
            if (nc_res > 0)
                run_partition(0, nc_res, n_res_single, dec_groups_, 0, ng_res,
                              [&](int e) -> const void* { return L.slot[(size_t) e]; });
            // Drain any previous layer's deferred CPU experts AFTER launching resident GPU experts and BEFORE touching workers_.
            if (nemo_def_.active) drain_nemo_defer(true, n);
            if (nc_steal > 0) {
                const cudaStream_t cst = cs(gqa_copy_st_);
                bool need_ring = false;
                for (int j = 0; j < n_steal_exp; ++j)
                    if (!steal_list[j].src.pinned) need_ring = true;
                if (need_ring) ck(cudaEventSynchronize((cudaEvent_t) ev_stage_ring_[0]), "dec steal ring wait");
                if (ev_stage_free_) ck(cudaStreamWaitEvent(cst, (cudaEvent_t) ev_stage_free_, 0), "dec steal stage free");
                uint8_t* hbuf = h_stage_ring_[0];
                auto copy_steal = [&](int j) {
                    const StealSrc& ss = steal_list[j].src;
                    if (ss.pinned) return;
                    uint8_t* hd = hbuf + (size_t) j * gqa_slot_stride_;
                    if (ss.contiguous) {
                        if (stream_stage_) stage_copy_streaming(hd, ss.up, xfer_bytes);
                        else std::memcpy(hd, ss.up, xfer_bytes);
                    } else {
                        if (stream_stage_) {
                            stage_copy_streaming(hd, ss.up, L.gu_bytes);
                            stage_copy_streaming(hd + L.gu2(), ss.down, L.d_bytes);
                        } else {
                            std::memcpy(hd, ss.up, L.gu_bytes);
                            std::memcpy(hd + L.gu2(), ss.down, L.d_bytes);
                        }
                    }
                };
                if (need_ring && n_steal_exp >= 2 && workers_) {
                    workers_->run(n_steal_exp, copy_steal);
                    for (int j = 0; j < n_steal_exp; ++j) {
                        uint8_t* dst = (uint8_t*) dec_stage_ + (size_t) j * gqa_slot_stride_;
                        const uint8_t* src_p =
                            steal_list[j].src.pinned ? steal_list[j].src.up : (hbuf + (size_t) j * gqa_slot_stride_);
                        ck(cudaMemcpyAsync(dst, src_p, xfer_bytes, cudaMemcpyHostToDevice, cst), "dec steal dma");
                    }
                } else {
                    for (int j = 0; j < n_steal_exp; ++j) {
                        uint8_t* dst = (uint8_t*) dec_stage_ + (size_t) j * gqa_slot_stride_;
                        if (steal_list[j].src.pinned) {
                            ck(cudaMemcpyAsync(dst, steal_list[j].src.up, xfer_bytes, cudaMemcpyHostToDevice, cst),
                               "dec steal pin dma");
                        } else {
                            copy_steal(j);
                            ck(cudaMemcpyAsync(dst, hbuf + (size_t) j * gqa_slot_stride_, xfer_bytes,
                                               cudaMemcpyHostToDevice, cst),
                               "dec steal dma");
                        }
                    }
                }
                if (need_ring) ck(cudaEventRecord((cudaEvent_t) ev_stage_ring_[0], cst), "dec steal ring ev");
                ck(cudaEventRecord((cudaEvent_t) ev_copy_done_, cst), "dec steal copy done");
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_copy_done_, 0), "dec steal wait copy");
                run_partition(nc_res, nc_steal, n_steal_single, dec_steal_groups_, ng_res, ng_steal,
                              [&](int e) -> const void* {
                                  return (const uint8_t*) dec_stage_ +
                                         (size_t) dec_steal_slot_[(size_t) e] * gqa_slot_stride_;
                              });
                if (ev_stage_free_) ck(cudaEventRecord((cudaEvent_t) ev_stage_free_, cs(st_)), "dec steal stage free");
            }
        } else if (nemo_def_.active) {
            drain_nemo_defer(true, n);
        }
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(21, nemo_now_ms() - g0);
        }

        const double c0 = pmode ? nemo_now_ms() : 0.0;
        const bool cpu_any = !dec_cpu_.empty();
        const float* h_lat_n = h_dec_log_ + (size_t) n * (size_t) n_expert_;
        if (cpu_any) {
            finish_decode_cpu_experts(L, il, n, h_lat_n, h_dec_cpu_);
            ck(cudaMemcpyAsync(lat_cpu_dev_, h_dec_cpu_, (size_t) n * (size_t) latent_ * sizeof(float),
                               cudaMemcpyHostToDevice, cs(st_)),
               "latent out");
        }
        const bool will_defer = !dec_def_cpu_.empty() && def_rms_inv_ != nullptr;
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(19, nemo_now_ms() - c0);
        }

        const double o0 = pmode ? nemo_now_ms() : 0.0;
        bool fused_epilogue = false;
        if (nc > 0 || cpu_any) {
            const int32_t* d_tok_off = nc > 0 ? (const int32_t*) (dec_meta_ + dec_off_tok_off_) : nullptr;
            const int32_t* d_pos_idx = nc > 0 ? (const int32_t*) (dec_meta_ + dec_off_pos_idx_) : nullptr;
            const float* d_pos_w = nc > 0 ? (const float*) (dec_meta_ + dec_off_pos_w_) : nullptr;
            if (B.hc_ffn_mix.p && B.latent_up.type == kTypeQ8_0 && B.latent_up.scale == 1.0f) {
                fused_epilogue = nemochonk::decode_moe_combine_latent_hc3_batch(
                    dec_out_, d_tok_off, d_pos_idx, d_pos_w, cpu_any ? lat_cpu_dev_ : nullptr, fp(B.routed_norm),
                    B.latent_up.p, r_, fo_, fp(B.hc_ffn_mix), fp(B.hc_ffn_write), n, n_embd_, latent_, rms_eps_, st_,
                    will_defer ? def_rms_inv_ : nullptr);
            }
            if (!fused_epilogue) {
                if (float_matrix(B.latent_up.type)) {
                    nemochonk::decode_moe_combine_norm_batch(dec_out_, d_tok_off, d_pos_idx, d_pos_w,
                                                             cpu_any ? lat_cpu_dev_ : nullptr, fp(B.routed_norm),
                                                             latent_out_, nullptr, n, latent_, rms_eps_, st_,
                                                             will_defer ? def_rms_inv_ : nullptr);
                    lin(B.latent_up, latent_out_, h_, n);
                } else {
                    nemochonk::decode_moe_combine_norm_batch(dec_out_, d_tok_off, d_pos_idx, d_pos_w,
                                                             cpu_any ? lat_cpu_dev_ : nullptr, fp(B.routed_norm),
                                                             nullptr, xq_lat_, n, latent_, rms_eps_, st_,
                                                             will_defer ? def_rms_inv_ : nullptr);
                    lin(B.latent_up, latent_out_, h_, n, xq_lat_);
                }
                if (!B.hc_ffn_mix.p) axpy(h_, 1.0f, fo_, n * n_embd_, true, st_);
            }
        } else {
            ck(cudaMemsetAsync(h_, 0, (size_t) n * (size_t) n_embd_ * sizeof(float), cs(st_)), "moe zero");
        }
        decode_wrote_hc3_ = fused_epilogue;
        if (will_defer && (nc > 0 || cpu_any)) launch_nemo_defer(L, il, n, h_lat_n);
        else if (!dec_def_cpu_.empty()) dec_def_cpu_.clear();
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(16, nemo_now_ms() - o0);
            nemo_prof_add(23, nemo_now_ms() - moe_h0);
        }
        return;
    }
    // Shared expert: ungated squared-ReLU, reads the post-mixer normed input (xn_).
    const double sh0 = pmode ? nemo_now_ms() : 0.0;
    lin(L.sh_up, xn_, h_, n, xq_);
    nemochonk::sqrelu_clamp(h_, h_, n * n_ff_shexp_, 16.0f, st_);
    lin(L.sh_down, h_, fo_, n);
    if (pmode) {
        if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
        nemo_prof_add(14, nemo_now_ms() - sh0);
    }

    // Router logits on the pre-mixer normed shortcut.
    const double rt0 = pmode ? nemo_now_ms() : 0.0;
    const size_t ne = (size_t) n_expert_;
    const bool prompt_fast = n >= 64 && (size_t) n <= gqa_max_prompt_rows_ && h_prompt_log_ != nullptr;
    std::vector<float> hlog_fallback;
    const float* hlog_ptr = nullptr;
    if (prompt_fast) {
        // gate_inp, latent_down, and async router D2H into pinned h_prompt_log_ were queued before the mixer.
        ck(cudaEventSynchronize((cudaEvent_t) moe_ev_), "prompt moe ready");
        hlog_ptr = h_prompt_log_;
    } else {
        lin(L.gate_inp, shortcut_, rl_, n);
        hlog_fallback.resize((size_t) n * ne);
        ck(cudaMemcpyAsync(hlog_fallback.data(), rl_, hlog_fallback.size() * sizeof(float), cudaMemcpyDeviceToHost,
                           cs(st_)),
           "router");
        ck(cudaStreamSynchronize(cs(st_)), "router");
        hlog_ptr = hlog_fallback.data();
    }
    const double rh0 = pmode ? nemo_now_ms() : 0.0;
    std::vector<int32_t> ids((size_t) n * (size_t) n_used_);
    std::vector<float> ws((size_t) n * (size_t) n_used_);
    const bool pf_bias = opt_.prefill_cache_bias > 0.f && !all_cached() && !block_pass_ && il < n_layer_ &&
                         (opt_.prefill_cache_bias_max == 0 || n <= opt_.prefill_cache_bias_max);
    const float pf_skip_w = (opt_.prefill_skip_weight >= 0.f) ? opt_.prefill_skip_weight
                                                              : (pf_bias ? opt_.skip_weight : 0.f);
    const bool do_pf_skip = pf_skip_w > 0.f && !all_cached() && !block_pass_ && il < n_layer_;
    std::atomic<int64_t> pf_skipped{0};
    const auto route_one = [&](int t) {
        static thread_local std::vector<float> tmp;
        if (tmp.size() < 2 * ne) tmp.resize(2 * ne);
        int32_t* tid = ids.data() + (size_t) t * n_used_;
        float* tw = ws.data() + (size_t) t * n_used_;
        if (pf_bias)
            route_sigmoid_cached(L, il, hlog_ptr + (size_t) t * ne, tid, tw, tmp.data(), opt_.prefill_cache_bias,
                                 opt_.cache_bias_from_rank);
        else
            route(il, hlog_ptr + (size_t) t * ne, tok_ ? tok_[(size_t) t] : -1, tid, tw, tmp.data());
        if (do_pf_skip) {
            float orig_s = 0.f;
            for (int k = 0; k < n_used_; ++k) orig_s += tw[k];
            if (orig_s > kMinWeightSum) {
                int64_t dropped = 0;
                for (int k = 2; k < n_used_; ++k) {
                    const int e = tid[k];
                    if (e >= 0 && e < n_expert_ && !L.slot[(size_t) e] && tw[k] > 0.f && (tw[k] / orig_s) < pf_skip_w) {
                        tw[k] = 0.f;
                        ++dropped;
                    }
                }
                if (dropped > 0) {
                    pf_skipped.fetch_add(dropped, std::memory_order_relaxed);
                    if (opt_.tail_renorm) {
                        float kept_s = 0.f;
                        for (int k = 0; k < n_used_; ++k) kept_s += tw[k];
                        if (kept_s > kMinWeightSum) {
                            const float sc = orig_s / kept_s;
                            for (int k = 0; k < n_used_; ++k) tw[k] *= sc;
                        }
                    }
                }
            }
        }
    };
    if (workers_ && n >= 64)
        workers_->run(n, route_one);
    else
        for (int t = 0; t < n; ++t) route_one(t);
    if (do_pf_skip) stats_.tail_experts += pf_skipped.load(std::memory_order_relaxed);
    if (pmode) {
        nemo_prof_add(13, nemo_now_ms() - rt0);
        nemo_prof_add(27, nemo_now_ms() - rh0);
    }

    if (!prompt_fast) lin(B.latent_down, shortcut_, latent_in_, n);

    if (n >= 64) {
        // Prompt batch: VRAM-resident experts and streamed cold experts run on the card through gemm_iq_i8_grouped.
        // When cold experts exceed gqa_stage_slots_, they execute in pipelined multi-wave passes reusing gqa_stage_,
        // overlapping CPU NVMe/RAM staging with GPU compute and avoiding slow mmap page faults in cpu_experts().
        const size_t nl = (size_t) n * (size_t) latent_;
        const double ex0 = pmode ? nemo_now_ms() : 0.0;
        const double cp0 = pmode ? nemo_now_ms() : 0.0;
        const bool use_gpu = gqa_on_ && gqa_layer_ok(L) && gqa_desc_ != nullptr &&
                             (size_t) n <= gqa_max_prompt_rows_ && (L.gu2() % 16) == 0 &&
                             (L.d_bytes % 16) == 0;
        // Borrow VMM staging buffer BEFORE inspecting L.slot[] because lend_map() may shrink the expert cache.
        if (use_gpu && stream_on_ && gqa_stage_vmm_ && gqa_stage_ == nullptr && gqa_stage_cap_slots_ > 0 &&
            gqa_stage_bytes_ > 0) {
            const size_t min_bytes = std::min(gqa_stage_bytes_, size_t(64) << 20);
            if (lend_map(gqa_stage_map_, min_bytes, gqa_stage_bytes_, "nemochonk prompt streamed expert stage")) {
                gqa_stage_ = (void*) gqa_stage_map_.base;
                gqa_stage_slots_ = std::min(gqa_stage_cap_slots_, gqa_stage_map_.mapped / gqa_slot_stride_);
                stage_slot_exp_.assign(gqa_stage_slots_, -1);
                stage_slot_epoch_.assign(gqa_stage_slots_, -1);
                stage_layer_ = -1;
            }
        }
        prompt_ce_.clear();
        prompt_ce_.reserve((size_t) n * (size_t) n_used_);
        g_chunks_.clear();
        s_slot_.assign((size_t) n_expert_, -1);
        std::vector<int> s_wave((size_t) n_expert_, -1);
        if (use_gpu) {
            g_counts_.assign((size_t) n_expert_, 0);
            g_all_exp_.clear();
            g_all_tok_.clear();
            g_all_wf_.clear();
        }
        s_cpu_counts_.assign((size_t) n_expert_, 0);
        // First pass: collect VRAM-resident routes and count the cold routes of each expert.
        const bool track_pu = pool_ && !prompt_use_.empty();
        if (track_pu && il == first_moe_layer()) prompt_rows_ += n;
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used_; ++k) {
                const int e = ids[(size_t) t * n_used_ + k];
                const float w = ws[(size_t) t * n_used_ + k];
                if (e < 0 || e >= n_expert_ || w == 0.f) continue;
                const size_t ui = (size_t) il * (size_t) n_expert_ + (size_t) e;
                if (ui < use_.size()) ++use_[ui];
                if (track_pu && ui < prompt_use_.size()) prompt_use_[ui] += 1.f;
                if (use_gpu && L.slot[(size_t) e]) {
                    ++stats_.gpu_experts;
                    g_all_exp_.push_back(e);
                    g_all_tok_.push_back(t);
                    g_all_wf_.push_back(w);
                    ++g_counts_[(size_t) e];
                } else {
                    ++s_cpu_counts_[(size_t) e];
                }
            }
        }
        const int total_resident = use_gpu ? (int) g_all_tok_.size() : 0;
        struct StreamCand {
            int benefit;
            int uses;
            int e;
            int slot;   // -1 for a miss
        };
        struct StreamWave {
            std::vector<std::pair<int, int>> copies;   // (slot, expert)
            int ci0 = 0, ci1 = 0;
        };
        std::vector<StreamWave> waves;
        std::vector<StreamCand> sc;
        int stream_hits = 0;
        int total_copies = 0;
        if (use_gpu && stream_on_ && gqa_stage_ != nullptr && gqa_stage_slots_ > 0) {
            if (stage_layer_ != il) {
                stage_layer_ = il;
                std::fill(stage_slot_exp_.begin(), stage_slot_exp_.end(), -1);
                std::fill(stage_slot_epoch_.begin(), stage_slot_epoch_.end(), -1);
                stage_epoch_ = 0;
            }
            ++stage_epoch_;
            std::vector<int> cache_slot((size_t) n_expert_, -1);
            for (size_t sl = 0; sl < stage_slot_exp_.size(); ++sl)
                if (stage_slot_exp_[sl] >= 0) cache_slot[(size_t) stage_slot_exp_[sl]] = (int) sl;
            sc.reserve(512);
            for (int e = 0; e < n_expert_; ++e) {
                const int u = s_cpu_counts_[(size_t) e];
                if (u <= 0) continue;
                const int sl = cache_slot[(size_t) e];
                if (sl >= 0) {
                    sc.push_back({u, u, e, sl});
                } else if (u > stream_min_uses_) {
                    sc.push_back({u - stream_min_uses_, u, e, -1});
                }
            }
            const bool multi_wave = sc.size() > gqa_stage_slots_;
            std::sort(sc.begin(), sc.end(), [multi_wave](const StreamCand& a, const StreamCand& b) {
                if ((a.slot >= 0) != (b.slot >= 0)) return a.slot >= 0;   // keep existing stage hits in wave 0
                if (!multi_wave && a.benefit != b.benefit) return a.benefit > b.benefit;
                return a.e < b.e;   // multi-wave streams all misses: keep sequential GGUF file order across waves
            });
            const size_t n_sc = sc.size();
            const size_t n_waves = (n_sc + gqa_stage_slots_ - 1) / gqa_stage_slots_;
            waves.resize(n_waves);
            for (size_t wv = 0; wv < n_waves; ++wv) {
                const size_t w0 = wv * gqa_stage_slots_;
                const size_t w1 = std::min(n_sc, w0 + gqa_stage_slots_);
                if (wv == 0) {
                    std::vector<uint8_t> used(stage_slot_exp_.size(), 0);
                    for (size_t i = w0; i < w1; ++i) {
                        const StreamCand& c = sc[i];
                        if (c.slot >= 0) {
                            s_slot_[(size_t) c.e] = c.slot;
                            s_wave[(size_t) c.e] = 0;
                            used[(size_t) c.slot] = 1;
                            stage_slot_epoch_[(size_t) c.slot] = stage_epoch_;
                            ++stream_hits;
                        }
                    }
                    std::vector<int> free_slots;
                    free_slots.reserve(stage_slot_exp_.size());
                    for (size_t sl = 0; sl < stage_slot_exp_.size(); ++sl)
                        if (!used[sl]) free_slots.push_back((int) sl);
                    std::sort(free_slots.begin(), free_slots.end(), [&](int a, int b) {
                        return stage_slot_epoch_[(size_t) a] < stage_slot_epoch_[(size_t) b];
                    });
                    size_t fi = 0;
                    for (size_t i = w0; i < w1; ++i) {
                        const StreamCand& c = sc[i];
                        if (c.slot >= 0) continue;
                        if (fi >= free_slots.size()) break;
                        const int sl = free_slots[fi++];
                        s_slot_[(size_t) c.e] = sl;
                        s_wave[(size_t) c.e] = 0;
                        stage_slot_exp_[(size_t) sl] = c.e;
                        stage_slot_epoch_[(size_t) sl] = stage_epoch_;
                        waves[0].copies.emplace_back(sl, c.e);
                    }
                } else {
                    ++stage_epoch_;
                    int sl = 0;
                    for (size_t i = w0; i < w1; ++i, ++sl) {
                        const StreamCand& c = sc[i];
                        s_slot_[(size_t) c.e] = sl;
                        s_wave[(size_t) c.e] = (int) wv;
                        stage_slot_exp_[(size_t) sl] = c.e;
                        stage_slot_epoch_[(size_t) sl] = stage_epoch_;
                        waves[wv].copies.emplace_back(sl, c.e);
                    }
                }
                total_copies += (int) waves[wv].copies.size();
            }
        }
        int n_selected_stream = 0;
        for (int e = 0; e < n_expert_; ++e)
            if (s_slot_[(size_t) e] >= 0) ++n_selected_stream;
        const bool any_stream = n_selected_stream > 0;
        if (any_stream) {
            s_counts_.assign((size_t) n_expert_, 0);
            s_all_exp_.clear();
            s_all_tok_.clear();
            s_all_wf_.clear();
            s_all_exp_.reserve((size_t) n * (size_t) n_used_);
            s_all_tok_.reserve((size_t) n * (size_t) n_used_);
            s_all_wf_.reserve((size_t) n * (size_t) n_used_);
        }
        // Second pass: cold routes become streamed GPU routes or CPU experts.
        for (int t = 0; t < n; ++t) {
            for (int k = 0; k < n_used_; ++k) {
                const int e = ids[(size_t) t * n_used_ + k];
                const float w = ws[(size_t) t * n_used_ + k];
                if (e < 0 || e >= n_expert_ || w == 0.f) continue;
                if (use_gpu && L.slot[(size_t) e]) continue;
                if (any_stream && s_slot_[(size_t) e] >= 0) {
                    ++stats_.gpu_experts;
                    s_all_exp_.push_back(e);
                    s_all_tok_.push_back(t);
                    s_all_wf_.push_back(w);
                    ++s_counts_[(size_t) e];
                } else {
                    ++stats_.cpu_experts;
                    CpuExpert c{};
                    if (const uint8_t* p = pool_has(il, e)) {
                        c.gate = c.up = p;
                        c.down = p + L.gu2();
                    } else if (const uint8_t* m = mirror(il, e)) {
                        c.gate = c.up = m;
                        c.down = m + L.gu2();
                    } else {
                        c.gate = c.up = L.exp_gate + (size_t) e * L.gu_stride;
                        c.down = L.exp_down + (size_t) e * L.d_bytes;
                    }
                    c.weight = w;
                    c.row = t;
                    prompt_ce_.push_back(c);
                }
            }
        }
        const int total_stream = any_stream ? (int) s_all_tok_.size() : 0;
        auto group_routes = [&](std::vector<int>& counts, const std::vector<int32_t>& all_exp,
                                const std::vector<int32_t>& all_tok, const std::vector<float>& all_wf,
                                std::vector<int32_t>& grouped_tok, std::vector<float>& grouped_w,
                                std::vector<int>& off, std::vector<int>& cursor, std::vector<PromptGroup>& groups) {
            const int total = (int) all_tok.size();
            off.resize((size_t) n_expert_ + 1);
            int acc = 0;
            for (int e = 0; e < n_expert_; ++e) {
                off[(size_t) e] = acc;
                acc += counts[(size_t) e];
            }
            off[(size_t) n_expert_] = acc;
            cursor.resize((size_t) n_expert_);
            for (int e = 0; e < n_expert_; ++e) cursor[(size_t) e] = off[(size_t) e];
            grouped_tok.resize((size_t) total);
            grouped_w.resize((size_t) total);
            for (int i = 0; i < total; ++i) {
                const int e = all_exp[(size_t) i];
                const int p = cursor[(size_t) e]++;
                grouped_tok[(size_t) p] = all_tok[(size_t) i];
                grouped_w[(size_t) p] = all_wf[(size_t) i];
            }
            groups.clear();
            for (int e = 0; e < n_expert_; ++e)
                if (counts[(size_t) e] > 0) groups.push_back({e, off[(size_t) e], counts[(size_t) e]});
        };
        g_tok_count_.resize((size_t) n);
        g_tok_cursor_.resize((size_t) n);
        auto build_chunks = [&](const std::vector<PromptGroup>& groups, const std::vector<int32_t>& gtok,
                                const std::vector<float>& gw, uintptr_t base, auto&& offset_of, bool streamed) {
            size_t gi = 0;
            int g_at = 0;
            const size_t chunk_cap = (size_t) kGpuRouteChunk;
            while (gi < groups.size()) {
                const size_t ci = g_chunks_.size();
                if (ci >= gqa_max_chunks_) break;
                uint8_t* ch = gqa_desc_h_ + ci * gqa_desc_chunk_bytes_;
                int32_t* bounds = (int32_t*) (ch + gqa_off_bounds_);
                int32_t* rtok = (int32_t*) (ch + gqa_off_tok_);
                float* rw = (float*) (ch + gqa_off_w_);
                int rows = 0, mats = 0, max_rows = 0;
                bounds[0] = 0;
                g_ch_exp_.clear();
                g_ch_cnt_.clear();
                while (gi < groups.size() && (size_t) rows < chunk_cap) {
                    const PromptGroup& gr = groups[gi];
                    const int avail = gr.count - g_at;
                    const int take = (int) std::min<size_t>((size_t) avail, chunk_cap - (size_t) rows);
                    if (take <= 0) break;
                    std::memcpy(rtok + rows, gtok.data() + gr.start + g_at, (size_t) take * sizeof(int32_t));
                    std::memcpy(rw + rows, gw.data() + gr.start + g_at, (size_t) take * sizeof(float));
                    g_ch_exp_.push_back(gr.e);
                    g_ch_cnt_.push_back(take);
                    rows += take;
                    bounds[mats + 1] = rows;
                    ++mats;
                    if (take > max_rows) max_rows = take;
                    g_at += take;
                    if (g_at >= gr.count) {
                        ++gi;
                        g_at = 0;
                    }
                }
                if (rows == 0) break;
                int64_t* at_up = (int64_t*) (ch + gqa_off_at_up_);
                int64_t* at_down = (int64_t*) (ch + gqa_off_at_down_);
                for (int k = 0; k < mats; ++k) {
                    at_up[k] = offset_of(g_ch_exp_[(size_t) k]);
                    at_down[k] = at_up[k] + (int64_t) L.gu2();
                }
                int32_t* tok_off = (int32_t*) (ch + gqa_off_tok_off_);
                int32_t* pos_idx = (int32_t*) (ch + gqa_off_pos_idx_);
                float* pos_w = (float*) (ch + gqa_off_pos_w_);
                std::fill(g_tok_count_.begin(), g_tok_count_.begin() + n, 0);
                for (int i = 0; i < rows; ++i) ++g_tok_count_[(size_t) rtok[i]];
                tok_off[0] = 0;
                for (int t = 0; t < n; ++t) tok_off[t + 1] = tok_off[t] + g_tok_count_[(size_t) t];
                for (int t = 0; t < n; ++t) g_tok_cursor_[(size_t) t] = tok_off[t];
                for (int i = 0; i < rows; ++i) {
                    const int t = rtok[i];
                    const int p = g_tok_cursor_[(size_t) t]++;
                    pos_idx[p] = i;
                    pos_w[p] = rw[i];
                }
                g_chunks_.push_back({base, rows, mats, max_rows, streamed});
            }
        };
        if (total_resident > 0) {
            group_routes(g_counts_, g_all_exp_, g_all_tok_, g_all_wf_, g_grouped_tok_, g_grouped_w_, g_off_,
                         g_cursor_, g_groups_);
            uintptr_t base = ~(uintptr_t) 0;
            for (const PromptGroup& gr : g_groups_) {
                const uintptr_t sp = (uintptr_t) L.slot[(size_t) gr.e];
                if (sp < base) base = sp;
            }
            build_chunks(g_groups_, g_grouped_tok_, g_grouped_w_, base,
                         [&](int e) { return (int64_t) ((uintptr_t) L.slot[(size_t) e] - base); }, false);
        } else {
            g_groups_.clear();
        }
        const int n_res_chunks = (int) g_chunks_.size();
        if (total_stream > 0) {
            group_routes(s_counts_, s_all_exp_, s_all_tok_, s_all_wf_, s_grouped_tok_, s_grouped_w_, s_off_,
                         s_cursor_, s_groups_);
            std::vector<PromptGroup> wgroups;
            wgroups.reserve(s_groups_.size());
            for (size_t wv = 0; wv < waves.size(); ++wv) {
                waves[wv].ci0 = (int) g_chunks_.size();
                wgroups.clear();
                for (const PromptGroup& gr : s_groups_)
                    if (s_wave[(size_t) gr.e] == (int) wv) wgroups.push_back(gr);
                if (!wgroups.empty()) {
                    build_chunks(wgroups, s_grouped_tok_, s_grouped_w_, (uintptr_t) gqa_stage_,
                                 [&](int e) {
                                     return (int64_t) s_slot_[(size_t) e] * (int64_t) gqa_slot_stride_;
                                 },
                                 true);
                }
                waves[wv].ci1 = (int) g_chunks_.size();
            }
        } else {
            s_groups_.clear();
        }
        const int n_total_chunks = (int) g_chunks_.size();
        const int n_stream_chunks = n_total_chunks - n_res_chunks;
        auto launch_chunk = [&](int ci) {
            const PromptChunk& pc = g_chunks_[(size_t) ci];
            uint8_t* ch = gqa_desc_ + (size_t) ci * gqa_desc_chunk_bytes_;
            const int32_t* bounds = (const int32_t*) (ch + gqa_off_bounds_);
            const int64_t* at_up = (const int64_t*) (ch + gqa_off_at_up_);
            const int64_t* at_down = (const int64_t*) (ch + gqa_off_at_down_);
            const int32_t* rtok = (const int32_t*) (ch + gqa_off_tok_);
            const int32_t* tok_off = (const int32_t*) (ch + gqa_off_tok_off_);
            const int32_t* pos_idx = (const int32_t*) (ch + gqa_off_pos_idx_);
            const float* pos_w = (const float*) (ch + gqa_off_pos_w_);
            const void* wbase = (const void*) pc.base;
            nemochonk::i8_quantize_q8(latent_in_, rtok, latent_, pc.rows, latent_, gqa_xq_in_, st_);
            if (!kernels::gemm_iq_i8_grouped((int) L.gu_type, wbase, L.gu_stride, n_ff_expert_, latent_, gqa_xq_in_,
                                             pc.rows, bounds, pc.mats, pc.max_rows, nullptr, gqa_hid_, n_ff_expert_,
                                             st_, nullptr, at_up))
                throw std::runtime_error("nemochonk: grouped prompt up failed");
            nemochonk::sqrelu_i8_quantize_q8(gqa_hid_, pc.rows, n_ff_expert_, gqa_xq_hid_, 16.0f, st_);
            if (!kernels::gemm_iq_i8_grouped((int) L.d_type, wbase, L.d_bytes, latent_, n_ff_expert_, gqa_xq_hid_,
                                             pc.rows, bounds, pc.mats, pc.max_rows, nullptr, gqa_delta_, latent_, st_,
                                             nullptr, at_down))
                throw std::runtime_error("nemochonk: grouped prompt down failed");
            nemochonk::gqa_reduce(gqa_delta_, tok_off, pos_idx, pos_w, n, latent_, latent_out_, st_);
        };
        if (n_total_chunks > 0) {
            ck(cudaMemcpyAsync(gqa_desc_, gqa_desc_h_, (size_t) n_total_chunks * gqa_desc_chunk_bytes_,
                               cudaMemcpyHostToDevice, cs(st_)),
               "prompt gpu descriptors");
            ck(cudaMemsetAsync(latent_out_, 0, nl * sizeof(float), cs(st_)), "latent out zero");
            for (int ci = 0; ci < n_res_chunks; ++ci) launch_chunk(ci);
        }
        static const bool route_stats = [] {
            const char* v = std::getenv("STRATA_NEMO_ROUTES");
            return v != nullptr && v[0] != '0';
        }();
        const double copy_t0 = route_stats ? nemo_now_ms() : 0.0;
        double copy_elapsed = 0.0;
        const size_t xfer_bytes = L.gu2() + L.d_bytes;
        auto put_buf = [&](uint8_t* dst, const uint8_t* src, size_t bytes) {
            if (stream_stage_) stage_copy_streaming(dst, src, bytes);
            else std::memcpy(dst, src, bytes);
        };
        // Zero-I/O prefill-to-pool deposit: keep the hottest cold experts read during prefill directly inside pool_
        // (up to 75% of this layer's fair share of pool_ slots) so decode hits RAM immediately instead of re-reading NVMe.
        static const bool pool_deposit_on = [] {
            const char* v = std::getenv("STRATA_NEMO_POOL_DEPOSIT");
            return !(v != nullptr && v[0] == '0');
        }();
        std::vector<uint8_t> want_dep;
        size_t dep_cls = 0;
        const bool do_deposit = pool_deposit_on && pool_ != nullptr && !pool_sizes_.empty() && !block_pass_ &&
                                n >= 128 && L.u_bytes == 0 && il < (int) pool_size_of_.size();
        if (do_deposit) {
            dep_cls = pool_size_of_[(size_t) il];
            size_t n_moe_cls = 0;
            for (size_t li = 0; li < layers_.size() && li < pool_size_of_.size(); ++li)
                if (layers_[li].moe && pool_size_of_[li] == dep_cls) ++n_moe_cls;
            const size_t fair_cap =
                std::max<size_t>(16, (pool_sizes_[dep_cls].n * 3 / 4) / std::max<size_t>(1, n_moe_cls));
            // Miss-weighted deposit cap: NemoChonk's early MoE layers have ~3-5x higher cold miss rates than late
            // layers; scale the deposit cap by observed cold-route fraction (0.5x..2.0x of fair share).
            const double total_r = std::max(1.0, (double) n * (double) n_used_);
            const double cold_frac = std::clamp((double) (total_stream + (int) prompt_ce_.size()) / total_r, 0.0, 1.0);
            const double weight = std::clamp(0.4 + 2.0 * cold_frac, 0.5, 2.0);
            const size_t dep_cap = std::clamp<size_t>((size_t) std::llround((double) fair_cap * weight), 16u,
                                                      std::max<size_t>(16u, pool_sizes_[dep_cls].n / 8u));
            want_dep.assign((size_t) n_expert_, 0);
            std::vector<std::pair<int, int>> dep_rank;
            dep_rank.reserve(sc.size());
            for (const StreamCand& c : sc)
                if (c.uses >= 2) dep_rank.emplace_back(c.uses, c.e);
            std::sort(dep_rank.begin(), dep_rank.end(), [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                return a.first != b.first ? a.first > b.first : a.second < b.second;
            });
            const size_t marked = std::min(dep_cap, dep_rank.size());
            for (size_t i = 0; i < marked; ++i) want_dep[(size_t) dep_rank[i].second] = 1;
            ++pool_now_;
        }
        int turn = 0;
        for (size_t wv = 0; wv < waves.size(); ++wv) {
            auto& copy_list = waves[wv].copies;
            if (!copy_list.empty()) {
                const cudaStream_t cst = cs(gqa_copy_st_);
                bool waited_stage = false;
                auto ensure_stage_wait = [&] {
                    if (!waited_stage && ev_stage_free_) {
                        // Order GPU H2D into gqa_stage_ behind the previous wave/layer's compute without host stall.
                        ck(cudaStreamWaitEvent(cst, (cudaEvent_t) ev_stage_free_, 0), "wait stage free");
                        waited_stage = true;
                    }
                };
                // Zero-copy direct H2D DMA for experts already pinned in warm_pin_; stage remaining experts through
                // double-buffered pinned h_stage_ring_ in sequential expert order.
                std::vector<std::pair<int, int>> staged_list;
                staged_list.reserve(copy_list.size());
                for (const auto& pr : copy_list) {
                    if (const uint8_t* wp = warm_pin_has(il, pr.second)) {
                        ensure_stage_wait();
                        uint8_t* dst = (uint8_t*) gqa_stage_ + (size_t) pr.first * gqa_slot_stride_;
                        ck(cudaMemcpyAsync(dst, wp, xfer_bytes, cudaMemcpyHostToDevice, cst), "warm pin expert dma");
                    } else {
                        staged_list.push_back(pr);
                    }
                }
                if (!staged_list.empty()) {
                    std::sort(staged_list.begin(), staged_list.end(),
                              [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                                  return a.second < b.second;
                              });
                    const size_t total_copy = staged_list.size();
                    for (size_t b0 = 0; b0 < total_copy; b0 += (size_t) kStageBatchSlots) {
                        const size_t cnt = std::min((size_t) kStageBatchSlots, total_copy - b0);
                        int32_t dep_slot[kStageBatchSlots];
                        for (size_t j = 0; j < cnt; ++j) {
                            dep_slot[j] = -1;
                            if (!do_deposit) continue;
                            const int e = staged_list[b0 + j].second;
                            if (!want_dep[(size_t) e]) continue;
                            if (pool_has(il, e) != nullptr) {
                                touch_pool_slot(il, e, /*promote=*/true);
                                continue;
                            }
                            if (mirror(il, e) != nullptr) continue;
                            const size_t x = (size_t) il * (size_t) n_expert_ + (size_t) e;
                            if (!kept_.empty() && kept_[x]) continue;
                            if (pool_of_[x] >= 0) continue;   // in-flight
                            const size_t v = pool_victim(il);
                            if (v == SIZE_MAX) continue;
                            if (pool_who_[v] >= 0) pool_of_[(size_t) pool_who_[v]] = -1;
                            pool_who_[v] = (int64_t) x;
                            pool_of_[x] = (int32_t) v;
                            pool_state_[v].store(1, std::memory_order_release);
                            pool_tick_[v] = pool_now_;
                            pool_ref_[v] = 1;
                            if (!pool_prot_[v]) {
                                pool_prot_[v] = 1;
                                ++pool_sizes_[dep_cls].nprot;
                            }
                            dep_slot[j] = (int32_t) v;
                        }
                        ck(cudaEventSynchronize((cudaEvent_t) ev_stage_ring_[turn]), "stage ring wait");
                        uint8_t* hbuf = h_stage_ring_[turn];
                        workers_->run((int) (2 * cnt), [&](int task) {
                            const size_t j = (size_t) (task >> 1);
                            const bool is_down = (task & 1) != 0;
                            const int e = staged_list[b0 + j].second;
                            const uint8_t* in = dep_slot[j] >= 0 ? nullptr : pool_has(il, e);
                            if (!in && dep_slot[j] < 0) in = mirror(il, e);
                            const bool mapped =
                                mapper_done_.load(std::memory_order_acquire) && mapped_expert(il, (size_t) e);
                            uint8_t* dst = hbuf + j * gqa_slot_stride_ + (is_down ? L.gu2() : 0);
                            const size_t bytes = is_down ? L.d_bytes : L.gu_bytes;
                            if (dep_slot[j] >= 0) {
                                uint8_t* pdst = pool_at((size_t) dep_slot[j]) + (is_down ? L.gu2() : 0);
                                const uint8_t* src = is_down ? (L.exp_down + (size_t) e * L.d_bytes)
                                                             : (L.exp_gate + (size_t) e * L.gu_stride);
                                if (mapped || !read_file(pdst, src, bytes)) std::memcpy(pdst, src, bytes);
                                put_buf(dst, pdst, bytes);
                            } else if (in) {
                                put_buf(dst, in + (is_down ? L.gu2() : 0), bytes);
                            } else {
                                const uint8_t* src = is_down ? (L.exp_down + (size_t) e * L.d_bytes)
                                                             : (L.exp_gate + (size_t) e * L.gu_stride);
                                if (mapped || !read_file(dst, src, bytes)) put_buf(dst, src, bytes);
                            }
                        });
                        for (size_t j = 0; j < cnt; ++j)
                            if (dep_slot[j] >= 0) pool_state_[(size_t) dep_slot[j]].store(0, std::memory_order_release);
                        ensure_stage_wait();
                        for (size_t j = 0; j < cnt; ++j) {
                            uint8_t* dst =
                                (uint8_t*) gqa_stage_ + (size_t) staged_list[b0 + j].first * gqa_slot_stride_;
                            const uint8_t* src_p = hbuf + j * gqa_slot_stride_;
                            ck(cudaMemcpyAsync(dst, src_p, xfer_bytes, cudaMemcpyHostToDevice, cst),
                               "streamed expert dma");
                        }
                        ck(cudaEventRecord((cudaEvent_t) ev_stage_ring_[turn], cst), "stage ring ev");
                        turn ^= 1;
                    }
                }
                ck(cudaEventRecord((cudaEvent_t) ev_copy_done_, cst), "streamed copy done");
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_copy_done_, 0), "wait streamed copy");
            }
            if (waves[wv].ci1 > waves[wv].ci0) {
                for (int ci = waves[wv].ci0; ci < waves[wv].ci1; ++ci) launch_chunk(ci);
                if (ev_stage_free_) ck(cudaEventRecord((cudaEvent_t) ev_stage_free_, cs(st_)), "stage free ev");
            }
        }
        if (route_stats && total_copies > 0) copy_elapsed = nemo_now_ms() - copy_t0;
        const bool cpu_any = !prompt_ce_.empty();
        if (route_stats) {
            int cpu_uniq = 0;
            std::vector<int> seen((size_t) n_expert_, 0);
            for (const auto& c : prompt_ce_) {
                const int e = (int) ((c.gate - L.exp_gate) / L.gu_stride);
                if (e >= 0 && e < n_expert_ && !seen[(size_t) e]) {
                    seen[(size_t) e] = 1;
                    ++cpu_uniq;
                }
            }
            std::fprintf(stderr,
                         "nemo routes il=%d n=%d gpu_routes=%d stream_routes=%d cpu_routes=%d gpu_experts=%d "
                         "stream_experts=%d waves=%zu hits=%d copies=%d cpu_experts=%d chunks=%d+%d\n",
                         il, n, total_resident, total_stream, (int) prompt_ce_.size(), (int) g_groups_.size(),
                         n_selected_stream, waves.size(), stream_hits, total_copies, cpu_uniq, n_res_chunks,
                         n_stream_chunks);
            if (total_copies > 0)
                std::fprintf(stderr, "nemo stream il=%d selected=%d hits=%d misses=%d bytes=%.1fMiB copy=%.2f ms\n", il,
                             n_selected_stream, stream_hits, total_copies,
                             (double) total_copies * (double) gqa_slot_stride_ / 1048576.0, copy_elapsed);
        }
        const double cc0 = pmode ? nemo_now_ms() : 0.0;
        float* lin_h = h_prompt_in_;
        float* lat_h = h_prompt_out_;
        if (cpu_any) {
            ck(cudaMemcpyAsync(lin_h, latent_in_, nl * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)), "latent input");
            ck(cudaStreamSynchronize(cs(st_)), "latent input");
            strata::poly::cpu_experts(*workers_, prompt_ce_.data(), (int) prompt_ce_.size(), n, (int) L.gu_type,
                                      (int) L.u_type, (int) L.d_type, latent_, n_ff_expert_, lin_h, 16.0f, false,
                                      lat_h, nullptr, nullptr, nullptr, 0.f, 0.f, true);
        }
        if (pmode) nemo_prof_add(19, nemo_now_ms() - cc0);
        if (n_total_chunks > 0) {
            if (cpu_any) {
                ck(cudaMemcpyAsync(gqa_cpu_dev_, lat_h, nl * sizeof(float), cudaMemcpyHostToDevice, cs(st_)),
                   "latent cpu");
                axpy(gqa_cpu_dev_, 1.0f, latent_out_, (int) nl, true, st_);
            }
        } else if (cpu_any) {
            ck(cudaMemcpyAsync(latent_out_, lat_h, nl * sizeof(float), cudaMemcpyHostToDevice, cs(st_)), "latent out");
            ck(cudaStreamSynchronize(cs(st_)), "latent out");
        }
        if (pmode) {
            nemo_prof_add(15, nemo_now_ms() - ex0);
            nemo_prof_add(24, nemo_now_ms() - cp0);
        }
        const double o0 = pmode ? nemo_now_ms() : 0.0;
        rms_norm(latent_out_, fp(B.routed_norm), latent_out_, latent_, n, rms_eps_, st_);
        lin(B.latent_up, latent_out_, h_, n);
        axpy(h_, 1.0f, fo_, n * n_embd_, true, st_);
        if (pmode) {
            if (ps) ck(cudaStreamSynchronize(cs(st_)), "profile");
            nemo_prof_add(16, nemo_now_ms() - o0);
            nemo_prof_add(23, nemo_now_ms() - moe_h0);
        }
        return;
    }

    ck(cudaMemsetAsync(latent_out_, 0, (size_t) n * (size_t) latent_ * sizeof(float), cs(st_)), "latent out");

    std::vector<CpuExpert> cpu_jobs;
    cpu_jobs.reserve((size_t) n * (size_t) n_used_);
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
                kernels::native_mmvq((int) L.gu_type, up, xq_lat_, hid_, latent_, n_ff_expert_, 1, st_);
                nemochonk::sqrelu_clamp(hid_, hid_, n_ff_expert_, 16.0f, st_);
                kernels::native_quantize_q8_1(hid_, xq_hid_, n_ff_expert_, 1, st_);
                kernels::native_mmvq((int) L.d_type, down, xq_hid_, expert_out_, n_ff_expert_, latent_, 1, st_);
                axpy(expert_out_, w, latent_out_ + (size_t) t * latent_, latent_, true, st_);
            } else {
                ++stats_.cpu_experts;
                CpuExpert c{};
                c.gate = c.up = L.exp_gate + (size_t) e * L.gu_stride;
                c.down = L.exp_down + (size_t) e * L.d_bytes;
                c.weight = w;
                c.row = t;
                cpu_jobs.push_back(c);
            }
        }
    }
    if (!cpu_jobs.empty()) {
        std::vector<float> lin_h((size_t) n * (size_t) latent_);
        ck(cudaMemcpyAsync(lin_h.data(), latent_in_, lin_h.size() * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "latent input");
        ck(cudaStreamSynchronize(cs(st_)), "latent input");
        std::vector<float> lat_cpu((size_t) n * (size_t) latent_, 0.f);
        strata::poly::cpu_experts(*workers_, cpu_jobs.data(), (int) cpu_jobs.size(), n, (int) L.gu_type,
                                  (int) L.u_type, (int) L.d_type, latent_, n_ff_expert_, lin_h.data(), 16.0f, false,
                                  lat_cpu.data(), nullptr, nullptr, nullptr, 0.f, 0.f, true);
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

void Nemochonk::attn_store_only(Block& B, int n, int64_t pos) {
    if (n <= 0) return;
    lin_pair(B.wk_a, B.wv_a, xn_, k_, v_, n, xq_);
    if (basinkv_on()) {
        BasinKvPool* pool = basinkv_cur();
        if (!pool) return;
        if (n == 1) {
            pool->append_decode_token_f32(B.basin_layer, k_, v_, (int32_t) pos, st_);
        } else if (n <= 4) {
            pool->sync_host_state(st_);
            if ((int32_t) pos < pool->seq_len(B.basin_layer)) pool->truncate_layer(B.basin_layer, (int32_t) pos, st_);
            const size_t kv_s = (size_t) n_kv_attn_ * (size_t) head_dim_;
            for (int t = 0; t < n; ++t)
                pool->append_decode_token_f32(B.basin_layer, k_ + (size_t) t * kv_s, v_ + (size_t) t * kv_s,
                                              (int32_t) (pos + t), st_);
        } else {
            pool->append_prefill_chunk_f32(B.basin_layer, k_, v_, (int32_t) pos, n, st_, false);
        }
        return;
    }
    const int kv_dim = n_kv_attn_ * head_dim_;
    store_f16(k_, B.k_cache, kv_dim, pos, n, st_);
    store_f16(v_, B.v_cache, kv_dim, pos, n, st_);
    lin(B.idx_k, xn_, h_, n, xq_);
    layer_norm(h_, fp(B.idx_k_norm), fp(B.idx_k_norm_b), idx_k_, idx_dim_, n, idx_norm_eps_, st_);
    store_f16(idx_k_, B.idx_keys, idx_dim_, pos, n, st_);
}

void Nemochonk::block_rows(int64_t pos, int n) {
    if (!draft_ || n <= 0) return;
    attn_store_only(blocks_[(size_t) n_layer_], n, pos);
}

void Nemochonk::on_zero_draft_gap(int64_t from, int64_t to) {
    (void) from;
    if (!draft_ || !basinkv_on()) return;
    BasinKvPool* pool = basinkv_cur();
    if (!pool) return;
    const Block& B = blocks_[(size_t) n_layer_];
    if (B.basin_layer >= 0) pool->pad_zeros_to(B.basin_layer, (int32_t) to, st_);
}

void Nemochonk::ensure_mtp_leviathan_scratch() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!d_mtp_q_ids_) {
        d_mtp_q_ids_ = (int32_t*) dmalloc(16 * sizeof(int32_t), "nemochonk MTP Leviathan q_ids");
        d_mtp_q_p_ = (float*) dmalloc(16 * sizeof(float), "nemochonk MTP Leviathan q_p");
        h_mtp_q_ids_ = (int32_t*) hmalloc(16 * sizeof(int32_t), "nemochonk MTP Leviathan host q_ids");
        h_mtp_q_p_ = (float*) hmalloc(16 * sizeof(float), "nemochonk MTP Leviathan host q_p");
    }
    if (!mtp_screen_active_ && !mtp_topk_scratch_) {
        mtp_topk_scratch_ = dmalloc(q4_mtp_logits_topk16_scratch_bytes(), "nemochonk MTP Leviathan topk scratch");
    }
#endif
}

bool Nemochonk::pick_guess(Likeliest* out) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    mtp_drew_stochastic_ = false;
    const auto& dctx = dflash2_draw_context();
    const bool want_stoch = (dctx.temperature > 0.0f);
    const float* own = hn_ + n_embd_;
    if (mtp_screen_active_ && screen_table_) {
        if (want_stoch) {
            ensure_mtp_leviathan_scratch();
            draft_head_screen_topk(screen_table_, output_.p, output_.type, xq_, own, n_embd_, screen_rows_, 1, 16,
                                   output_.scale, nullptr, screen_scratch_, screen_top_val_, screen_top_tok_, st_);
            draft_head_screen_sample_topk16(screen_top_val_, screen_top_tok_, 16, dctx.temperature, dctx.seed,
                                            dctx.counter + (uint64_t) mtp_draw_slot_, &out->token, &out->prob,
                                            d_mtp_q_ids_, d_mtp_q_p_, st_);
            ck(cudaMemcpyAsync(h_mtp_q_ids_, d_mtp_q_ids_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
               "nemochonk mtp q_ids d2h");
            ck(cudaMemcpyAsync(h_mtp_q_p_, d_mtp_q_p_, 16 * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
               "nemochonk mtp q_p d2h");
            mtp_drew_stochastic_ = true;
            return true;
        }
        draft_head_screen_top1(screen_table_, output_.p, output_.type, xq_, own, n_embd_, screen_rows_, output_.scale,
                               nullptr, screen_scratch_, &out->token, nullptr, &out->prob, st_);
        return true;
    }
    if (want_stoch) {
        ensure_mtp_leviathan_scratch();
        const int64_t nrows = mtp_head_rows_ > 0 ? (int64_t) mtp_head_rows_ : (int64_t) draft_rows();
        q4_mtp_logits_topk16_sample(logits_, mtp_dvocab_, nrows, dctx.temperature, dctx.seed,
                                    dctx.counter + (uint64_t) mtp_draw_slot_, mtp_topk_scratch_, out, d_mtp_q_ids_,
                                    d_mtp_q_p_, st_);
        ck(cudaMemcpyAsync(h_mtp_q_ids_, d_mtp_q_ids_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
           "nemochonk mtp q_ids d2h");
        ck(cudaMemcpyAsync(h_mtp_q_p_, d_mtp_q_p_, 16 * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "nemochonk mtp q_p d2h");
        mtp_drew_stochastic_ = true;
        return true;
    }
    if (mtp_dvocab_) {
        q4_likeliest_remap(logits_, mtp_head_rows_, mtp_dvocab_, out, st_);
        return true;
    }
#else
    (void) out;
#endif
    return false;
}

void Nemochonk::on_draft_picked(int i) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!mtp_drew_stochastic_) return;
    mtp_drew_stochastic_ = false;
    if (i < 0 || i >= DFlash2Drafter::kMaxDrafts || !h_mtp_q_ids_ || !h_mtp_q_p_) return;
    auto& dctx = dflash2_draw_context();
    std::memcpy(dctx.q_ids + (size_t) i * 16u, h_mtp_q_ids_, 16u * sizeof(int32_t));
    std::memcpy(dctx.q_p + (size_t) i * 16u, h_mtp_q_p_, 16u * sizeof(float));
    dctx.n_drafts = std::max(dctx.n_drafts, i + 1);
    dctx.top_k = 16;
    dctx.valid = true;
#else
    (void) i;
#endif
}

void Nemochonk::draft_step(int32_t token, int i) {
    mtp_draw_slot_ = i;
    Layer& L = layers_[(size_t) n_layer_];
    Block& B = blocks_[(size_t) n_layer_];
    float* own = hn_ + n_embd_;
    float* x = draft_input(&token, pos_ + i, i == 0 ? hn_ : own, 1);

    rms_norm(x, fp(B.ffn_pre_exp_norm), shortcut_, n_embd_, 1, rms_eps_, st_);
    bool routed_latent = false;
    if (L.gate_inp.type == 0 && L.gate_inp.scale == 1.0f && B.latent_down.type == kTypeQ8_0 &&
        B.latent_down.scale == 1.0f) {
        kernels::native_quantize_q8_1(shortcut_, xq_short_, n_embd_, 1, st_);
        routed_latent = nemochonk::decode_router_latent(L.gate_inp.p, B.latent_down.p, shortcut_, xq_short_,
                                                        dec_rl_lat_, n_embd_, n_expert_, latent_, st_);
    }
    if (!routed_latent) {
        lin(L.gate_inp, shortcut_, dec_rl_lat_, 1);
        lin(B.latent_down, shortcut_, dec_rl_lat_ + n_expert_, 1);
    }
    ck(cudaMemcpyAsync(h_dec_log_, dec_rl_lat_, ((size_t) n_expert_ + (size_t) latent_) * sizeof(float),
                       cudaMemcpyDeviceToHost, cs(st_)),
       "draft router and latent");
    ck(cudaEventRecord((cudaEvent_t) moe_ev_, cs(st_)), "draft moe ready");
    kernels::native_quantize_q8_1(dec_rl_lat_ + n_expert_, xq_lat_, latent_, 1, st_);

    attn_layer(B, n_layer_, 1, pos_ + i);
    axpy(ao_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(L.ffn_norm), xn_, n_embd_, 1, rms_eps_, st_);
    kernels::native_quantize_q8_1(xn_, xq_, n_embd_, 1, st_);
    tok_ = nullptr;
    moe_ffn(B, n_layer_, 1);
    axpy(fo_, 1.f, x, n_embd_, true, st_);
    rms_norm(x, fp(d_head_), own, n_embd_, 1, rms_eps_, st_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (mtp_screen_active_) {
        kernels::native_quantize_q8_1(own, xq_, n_embd_, 1, st_);
        return;
    }
    if (mtp_head_q4_) {
        q4_draft_head_gemv(mtp_head_q4_, own, mtp_head_q4_act_, logits_, n_embd_, mtp_head_rows_, 1, output_.scale,
                           st_);
        finish_logits(logits_, 1);
        return;
    }
    if (mtp_dvocab_) {
        if (!mtp_head_sub_ && output_.type == 23u && (n_embd_ % 256) == 0) {
            kernels::native_quantize_q8_1(own, xq_, n_embd_, 1, st_);
            nemochonk::indexed_iq4_xs_gemv(output_.p, mtp_dvocab_, xq_, logits_, n_embd_, mtp_head_rows_, st_);
            if (output_.scale != 1.0f) axpy(logits_, output_.scale, logits_, mtp_head_rows_, false, st_);
            finish_logits(logits_, 1);
            return;
        }
#if !defined(STRATA_USE_HIP)
        if (!mtp_head_sub_ && q4_draft_head_indexed_supported(output_.type)) {
            if (!float_matrix(output_.type)) kernels::native_quantize_q8_1(own, xq_, n_embd_, 1, st_);
            q4_draft_head_indexed_gemv(output_.p, output_.type, mtp_dvocab_, own, xq_, logits_, n_embd_,
                                       mtp_head_rows_, 1, st_);
            if (output_.scale != 1.0f) axpy(logits_, output_.scale, logits_, mtp_head_rows_, false, st_);
            finish_logits(logits_, 1);
            return;
        }
#endif
        Dev head = output_;
        head.p = mtp_head_sub_;
        head.n_out = mtp_head_rows_;
        lin(head, own, logits_, 1);
        finish_logits(logits_, 1);
        return;
    }
#endif
    Dev head = output_;
    head.n_out = draft_rows();
    lin(head, own, logits_, 1);
    finish_logits(logits_, 1);
}

}  // namespace strata::poly
