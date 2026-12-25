// src/poly/nemochonk.hpp - Mistral 5 Nano (NemoChonk 95B-A7B; llama.cpp architecture "nemochonk").
//
// Text and pictures, single-card implementation for NemoChonk GGUFs (MXFP4_MOE experts and other GGUF quantizations).
//   * 40 blocks: 32 Gated DeltaProduct mixers, 8 full-MQA attention layers, 28 MoE FFNs and 4 dense FFNs;
//   * three-stream wide residual with per-layer read/write/mix weights;
//   * latent (768-wide) ungated quantized MoE experts with shortcut routing and one shared expert;
//   * DSA-style top-2048 token-position indexer for the attention layers.
#pragma once

#include "cpu_experts.hpp"
#include "basinkv.hpp"
#include "engine.hpp"
#include "nemochonk_kernels.hpp"

#include <cstdint>
#include <vector>

namespace strata::poly {

class Nemochonk final : public Engine {
public:
    ~Nemochonk() override;
    bool sees() const override { return true; }
    size_t card_row_bytes() const override;
    std::string row_format_tag() const override;
    bool prepare_save_rows(int64_t end) override;
    void save_card_rows(int64_t first, int64_t n, uint8_t* dst) override;
    void load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) override;

protected:
    void load_geometry() override;
    void load_layer(int il) override;
    void begin_pass() override;
    void prepare_lm_head() override;
    void on_loaded() override;
    size_t recurrent_floats() const override;
    bool snaps_spread() const override { return true; }
    bool supports_snap16() const override { return true; }
    bool ro_verify_supported() const override;
    bool ro_verify_active(int t) const override;
    void alloc_ro_verify() override;
    void commit_ro_verify(int n) override;
    int head_key(int il, int n) const override;
    void alloc_caches() override;
    void assign_scratch() override;
    bool scratch_layouts() const override { return true; }
    void on_keep_truncate(int64_t new_pos, int kept, int win) override;
    void on_after_keep(int64_t new_pos) override;
    void on_reset() override;
    void on_eval_abort() override;
    void on_end_read() override;
    int widest() const override;
    int streams() const override { return 3; }
    void layer_head(Layer& L, int il, int n) override;
    void layer_tail(Layer& L, int il, int n) override;
    void output_rows(int first, int rows, float* h) override;
    void route(int il, const float* logits, int32_t token, int* ids, float* w, float* tmp) const override;
    bool route_card(int il, int n, int32_t* ids, float* w) override { (void) il, (void) n, (void) ids, (void) w; return false; }
    void moe_shared(const Layer& L, int il, int n) override { (void) L, (void) il, (void) n; }
    void save_layer(int il, int64_t pos, uint8_t* dst) override;
    void load_extra(const uint8_t* src, int64_t pos) override { (void) src, (void) pos; }
    void block_rows(int64_t pos, int n) override;
    void draft_step(int32_t token, int i) override;
    bool pick_guess(Likeliest* out) override;
    void on_draft_picked(int i) override;
    void on_zero_draft_gap(int64_t from, int64_t to) override;
    bool custom_moe_in_head() const override { return true; }
    Want shexp_want() const override { return dense_type_ ? kGuessMat : kAnyMat; }
    Want head_want() const override { return (dense_type_ && dense_requant_head_) ? kGuessMat : kAnyMat; }

private:
    enum class Mixer { kNone = 0, kGdp, kAttn };
    enum class Ffn { kNone = 0, kDense, kMoe };

    struct Block {
        Mixer mixer = Mixer::kNone;
        Ffn ffn = Ffn::kNone;
        // Three-stream wide-residual weights (host copies stay on the device as F32).
        Dev hc_attn_read, hc_attn_write, hc_attn_mix;
        Dev hc_ffn_read, hc_ffn_write, hc_ffn_mix;
        Dev hc_moe_read, ffn_pre_exp_norm;

        // GDP mixer
        Dev wq, wk, wv, wg, wo, conv1d, alpha, beta, ssm_a, ssm_dt, ssm_norm;
        float* conv_state = nullptr;   ///< 3 * gdp_channels in state_
        float* gdp_state = nullptr;    ///< heads * v_dim * dim in state_
        size_t state_off = 0;          ///< floats from state_
        size_t state_len = 0;          ///< conv_state + gdp_state floats
        int ro_idx = -1;               ///< index in h_gdp_ro_ / d_gdp_ro_ when ro_verify is active

        // Full attention + indexer
        Dev wq_a, wk_a, wv_a, wo_a;
        Dev idx_k, idx_q_norm, idx_q_norm_b, idx_q_b, idx_k_norm, idx_k_norm_b, idx_proj;
        int basin_layer = -1;
        uint16_t* k_cache = nullptr;   ///< [max_context, 256] fp16
        uint16_t* v_cache = nullptr;   ///< [max_context, 256] fp16
        uint16_t* idx_keys = nullptr;  ///< [max_context, 128] fp16

        // Dense FFN
        Dev ffn_up, ffn_down;

        // MoE layer extras (router/shared/expert pointers live in Layer)
        Dev latent_down, latent_up, routed_norm;
        std::vector<float> probs_b;    ///< ffn_gate_inp bias in score/logit space
    };

    void gdp_layer(Block& B, int il, int n);
    void attn_layer(Block& B, int il, int n, int64_t pos);
    void attn_store_only(Block& B, int n, int64_t pos);
    void attn_basinkv(Block& B, int il, int n, int64_t pos);
    void attn_basinkv_exact(int basin_layer, int64_t pos, int n, const float* q, float* out);
    bool basinkv_on() const { return opt_.basinkv; }
    BasinKvPool* basinkv_of(int seq) const noexcept {
        return (seq >= 0 && (size_t) seq < basinkvs_.size()) ? basinkvs_[(size_t) seq].get() : nullptr;
    }
    BasinKvPool* basinkv_cur() const noexcept { return basinkv_of(bound()); }
    void dense_ffn(const Block& B, int il, int n);
    void moe_ffn(const Block& B, int il, int n);
    void route_sigmoid_cached(const Layer& L, int il, const float* logits, int* ids, float* w, float* tmp,
                              float bias, int k0) const;
    void route_sigmoid_consensus(const Layer& L, int il, const float* logits_base, int m, int* ids_out,
                                 float* w_out) const;
    void apply_route_top(float* w) const;
    void prune_decode_cold_routes(const Layer& L, int il, int n, int32_t* ids, float* w);
    const uint8_t* warm_pin_has(int il, int e) const noexcept {
        if (warm_pin_.empty()) return nullptr;
        const size_t idx = (size_t) il * (size_t) n_expert_ + (size_t) e;
        return idx < warm_pin_.size() ? warm_pin_[idx] : nullptr;
    }
    struct StealSrc {
        const uint8_t* up = nullptr;
        const uint8_t* down = nullptr;
        bool pinned = false;
        bool contiguous = false;
    };
    StealSrc dec_steal_src(const Layer& L, int il, int e) const noexcept {
        if (const uint8_t* wp = warm_pin_has(il, e)) return {wp, wp + L.gu2(), true, true};
        if (const uint8_t* p = pool_has(il, e)) return {p, p + L.gu2(), false, true};
        if (const uint8_t* m = mirror(il, e)) return {m, m + L.gu2(), false, true};
        if (soft_mmap_ && !kept_.empty()) {
            const size_t idx = (size_t) il * (size_t) n_expert_ + (size_t) e;
            if (idx < kept_.size() && kept_[idx])
                return {L.exp_gate + (size_t) e * L.gu_stride, L.exp_down + (size_t) e * L.d_bytes, false, false};
        }
        return {};
    }
    void touch_pool_slot(int il, int e, bool promote) noexcept {
        if (!pool_ || pool_of_.empty()) return;
        const int32_t s = pool_of_[(size_t) il * (size_t) n_expert_ + (size_t) e];
        if (s < 0 || pool_state_[(size_t) s].load(std::memory_order_acquire) != 0) return;
        if (promote && !pool_prot_[(size_t) s]) {
            pool_prot_[(size_t) s] = 1;
            ++pool_sizes_[pool_size_of_[(size_t) il]].nprot;
        }
        pool_tick_[(size_t) s] = pool_now_;
        pool_ref_[(size_t) s] = 1;
    }
    void begin_decode_cpu_reads_vec(const Layer& L, int il, std::vector<CpuExpert>& jobs);
    void begin_decode_cpu_reads(const Layer& L, int il);
    void run_decode_cpu_experts_vec(const Layer& L, int il, int n, std::vector<CpuExpert>& jobs,
                                    const float* h_lat_in, float* h_lat_out, double* out_ms = nullptr);
    void finish_decode_cpu_experts(const Layer& L, int il, int n, const float* h_lat_in, float* h_lat_out);
    bool can_nemo_defer(int il, int n) const noexcept {
        return opt_.defer_rank >= 0 && defer_aside_ != nullptr && !all_cached() && !block_pass_ && !recording_ &&
               il >= 0 && il < last_moe_il_ && n >= 1 && n <= kDecFastMax;
    }
    void drain_nemo_defer(bool apply, int expect_n = -1);
    void launch_nemo_defer(const Layer& L, int il, int n, const float* h_lat_src);
    void ensure_mtp_leviathan_scratch();
    void repack_q8_planes();
    int latent_dim() const { return latent_; }
    bool gqa_layer_ok(const Layer& L) const;

    Dev hc_head_read_;
    std::vector<Block> blocks_;
    std::vector<Mixer> mixer_of_;
    std::vector<Ffn> ffn_of_;
    std::vector<int> kv_of_;
    std::vector<int> ff_of_;
    std::vector<int> exp_ff_of_;

    int n_head_attn_ = 0, n_kv_attn_ = 0, head_dim_ = 0;
    int idx_heads_ = 0, idx_dim_ = 0, idx_top_k_ = 0;
    float idx_norm_eps_ = 1e-6f;
    int gdp_heads_ = 0, gdp_dim_ = 0, gdp_v_dim_ = 0, gdp_r_ = 3, gdp_channels_ = 0;
    int latent_ = 768, n_ff_dense_ = 12288, n_ff_expert_ = 4096;
    float w_scale_ = 3.16f;
    bool w_norm_ = true, router_bias_on_logits_ = false;
    bool has_attn_ = false;
    size_t rec_n_calc_ = 0;
    int n_gdp_ = 0, n_attn_ = 0;
    int score_rows_ = 1;
    uint32_t dense_type_ = 0;
    bool dense_requant_head_ = false;
    int prev_b6_rows_ = -1;

    // device scratch
    float* hc_cur_ = nullptr;
    float* shortcut_ = nullptr;
    float* tmp_embd_ = nullptr;
    float *gdp_q_ = nullptr, *gdp_k_ = nullptr, *gdp_v_ = nullptr, *gdp_gate_ = nullptr, *gdp_alpha_ = nullptr,
          *gdp_beta_ = nullptr, *gdp_o_ = nullptr, *gdp_out_ = nullptr, *gdp_conv_ = nullptr;
    float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *att_ = nullptr, *idx_k_ = nullptr, *idx_q_ = nullptr,
          *idx_w_ = nullptr, *score_ = nullptr;
    float* att_part_ = nullptr;   ///< split-K decode attention partials: heads * 32 * (head_dim + 2) floats
    int32_t* sel_ = nullptr;
    float *latent_in_ = nullptr, *latent_out_ = nullptr, *hid_ = nullptr, *expert_out_ = nullptr;
    float* dec_rl_lat_ = nullptr;   ///< decode: router logits | latent input, contiguous for one D2H copy
    void *xq_lat_ = nullptr, *xq_hid_ = nullptr, *xq_short_ = nullptr;
    bool decode_wrote_hc3_ = false;
    // Decode's batched cached experts and CPU output staging (n == 1..kDecFastMax).
    static constexpr int kDecFastMax = 16;
    float *dec_hid_ = nullptr, *dec_out_ = nullptr, *lat_cpu_dev_ = nullptr;
    void *dec_hid_q8_ = nullptr, *dec_xq_pack_ = nullptr, *dec_iq_grp_ = nullptr;
    uint8_t *dec_meta_ = nullptr, *dec_meta_h_ = nullptr;
    size_t dec_meta_bytes_ = 0, dec_off_gather_ = 0, dec_off_tok_off_ = 0, dec_off_pos_idx_ = 0, dec_off_pos_w_ = 0,
           dec_off_grp_up_ = 0, dec_off_grp_down_ = 0, dec_off_iq_tbl_ = 0, dec_off_iq_ids_ = 0;
    void* moe_ev_ = nullptr;
    float *h_dec_log_ = nullptr, *h_dec_lat_ = nullptr, *h_dec_cpu_ = nullptr;   // pinned (hmalloc)
    std::vector<int32_t> dec_ids_;
    std::vector<float> dec_w_, dec_tmp_;
    std::vector<CpuExpert> dec_cpu_;
    std::vector<int> dec_exp_cnt_, dec_exp_off_, dec_exp_cur_, dec_tok_cnt_, dec_tok_cur_;
    struct DecRoute {
        int e, tok;
        float w;
    };
    struct DecGroup {
        int e, start, count, gather_off;
    };
    std::vector<DecRoute> dec_routes_, dec_grouped_;
    std::vector<DecGroup> dec_groups_;
    // Decode cold-expert stealing: small permanent device staging buffer (default 4 slots = ~12.8 MiB) that lets
    // the idle GPU stream RAM-resident cold misses in parallel with CPU workers on miss-heavy decode layers.
    static constexpr int kDecStealMax = 4;
    void* dec_stage_ = nullptr;
    int dec_steal_max_ = kDecStealMax;
    std::vector<int> dec_steal_slot_;
    std::vector<DecRoute> dec_cold_routes_, dec_steal_routes_;
    std::vector<DecGroup> dec_steal_groups_;
    // Opt-in async tail-expert deferral (--defer-rank N, strictly OFF when opt_.defer_rank < 0).
    int last_moe_il_ = -1;
    struct NemoDefer {
        bool active = false;
        int prev_il = -1;
        int n = 0;
        double cpu_ms = 0.0;
        std::vector<CpuExpert> jobs;
        std::vector<size_t> pinned_slots;
        std::function<void()> task;
    };
    NemoDefer nemo_def_;
    std::vector<CpuExpert> dec_def_cpu_;
    std::vector<uint8_t> dec_sync_exp_;
    float *h_def_in_ = nullptr, *h_def_out_ = nullptr;
    float *def_lat_dev_ = nullptr, *def_rms_inv_ = nullptr;

    // Prompt MoE: VRAM-resident experts run through gemm_iq_i8_grouped in chunks while the CPU runs the rest.
    static constexpr int kGpuRouteChunk = 512;
    struct PromptGroup {
        int e;
        int start;
        int count;
    };
    struct PromptChunk {
        uintptr_t base;
        int rows, mats, max_rows;
        bool streamed;
    };
    bool gqa_inited_ = false, gqa_on_ = false;
    size_t gqa_max_prompt_rows_ = 0;
    void *gqa_xq_in_ = nullptr, *gqa_xq_hid_ = nullptr;
    float *gqa_hid_ = nullptr, *gqa_delta_ = nullptr, *gqa_cpu_dev_ = nullptr;
    uint8_t *gqa_desc_ = nullptr, *gqa_desc_h_ = nullptr;   // device descriptor block and its pinned copy
    size_t gqa_off_bounds_ = 0, gqa_off_at_up_ = 0, gqa_off_at_down_ = 0, gqa_off_tok_ = 0, gqa_off_w_ = 0,
           gqa_off_tok_off_ = 0, gqa_off_pos_idx_ = 0, gqa_off_pos_w_ = 0;
    size_t gqa_desc_chunk_bytes_ = 0, gqa_desc_bytes_ = 0, gqa_max_chunks_ = 0;
    float *h_prompt_in_ = nullptr, *h_prompt_out_ = nullptr, *h_prompt_log_ = nullptr;   // pinned prompt staging
    std::vector<CpuExpert> prompt_ce_;
    std::vector<int> g_counts_, g_off_, g_cursor_, g_tok_count_, g_tok_cursor_, g_ch_exp_, g_ch_cnt_;
    std::vector<int32_t> g_all_exp_, g_all_tok_, g_grouped_tok_, g_all_w_;   // g_all_w_ bits of float
    std::vector<float> g_all_wf_, g_grouped_w_;
    std::vector<PromptGroup> g_groups_;
    std::vector<PromptChunk> g_chunks_;
    // Streamed cold experts: a VMM-lendable device staging buffer (0 MiB during decode, lent from the expert cache
    // during prompt reads) filled via double-buffered pinned host staging + multi-threaded pool_has/read_file/streaming
    // stores and true async pinned H2D DMA.
    static constexpr int kStageBatchSlots = 8;
    Mapped gqa_stage_map_;
    void* gqa_stage_ = nullptr;
    void* gqa_copy_st_ = nullptr;
    uint8_t* h_stage_ring_[2] = {nullptr, nullptr};
    void* ev_stage_ring_[2] = {nullptr, nullptr};
    void* ev_copy_done_ = nullptr;
    void* ev_stage_free_ = nullptr;
    size_t gqa_stage_slots_ = 0, gqa_stage_cap_slots_ = 0, gqa_stage_bytes_ = 0, gqa_slot_stride_ = 0;
    bool gqa_stage_vmm_ = false;
    int stage_layer_ = -1, stage_epoch_ = 0;
    std::vector<int> stage_slot_exp_, stage_slot_epoch_;
    bool stream_on_ = true;
    int stream_min_uses_ = 0;
    std::vector<int> s_counts_, s_off_, s_cursor_, s_slot_, s_cpu_counts_;
    std::vector<int32_t> s_all_exp_, s_all_tok_, s_grouped_tok_;
    std::vector<float> s_all_wf_, s_grouped_w_;
    std::vector<PromptGroup> s_groups_;
    bool caches_ready_ = false;

    // Opt-in curated/Q4_0 draft head (--draft-vocab-file / --draft-head-q4), 2-bit shortlist draft head
    // (--draft-screen), and Leviathan stochastic MTP scratch.
    std::vector<int32_t> draft_vocab_ids_;
    int32_t* mtp_dvocab_ = nullptr;
    void* mtp_head_q4_ = nullptr;
    void* mtp_head_q4_act_ = nullptr;
    void* mtp_head_sub_ = nullptr;
    int mtp_head_rows_ = 0;
    bool mtp_screen_active_ = false;
    void* screen_table_ = nullptr;
    void* screen_scratch_ = nullptr;
    float* screen_top_val_ = nullptr;
    int32_t* screen_top_tok_ = nullptr;
    int64_t screen_rows_ = 0;
    void* mtp_topk_scratch_ = nullptr;
    int32_t* d_mtp_q_ids_ = nullptr;
    float* d_mtp_q_p_ = nullptr;
    int32_t* h_mtp_q_ids_ = nullptr;
    float* h_mtp_q_p_ = nullptr;
    int mtp_draw_slot_ = 0;
    bool mtp_drew_stochastic_ = false;

    // BasinKV (opt_.basinkv): replaces flat FP16 K/V/idx caches with hot VRAM slab + compressed host pool.
    std::shared_ptr<BasinKvBlockStore> basin_store_;
    std::vector<std::unique_ptr<BasinKvPool>> basinkvs_;
    uint16_t *basin_stage_k_ = nullptr, *basin_stage_v_ = nullptr;
    float *part_out_ = nullptr, *part_ml_ = nullptr, *awork_ = nullptr, *basin_score_ = nullptr;
    size_t basin_score_floats_ = 0;
    size_t att_part_floats_ = 0;
    int basin_stage_rows_ = 2048, basin_chunk_ = 256;

    // Read-only speculative verify stash for the 32 GDP layers (eliminates 2 of 3 FP32 rollback snapshot slots).
    bool ro_verify_en_ = true;
    int gdp_ro_max_rows_ = 0;
    int gdp_ro_count_ = 0;
    float* gdp_ro_buf_ = nullptr;
    std::vector<nemochonk::GdpRoLayer> h_gdp_ro_;
    nemochonk::GdpRoLayer* d_gdp_ro_ = nullptr;
};

}  // namespace strata::poly
