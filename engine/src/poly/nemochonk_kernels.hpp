// src/poly/nemochonk_kernels.hpp - strata-poly kernels for Mistral 5 Nano (NemoChonk 95B-A7B).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::nemochonk {

/// NemoChonk's three-stream wide residual read: cur = sum_s w[s] * r[s] for each token, then its RMS norm.
/// Kept separate so the caller can reuse strata::poly::rms_norm() with the layer's norm weight.
void hc3_sum(const float* r, const float* w, float* cur, int n_embd, int rows, void* stream);

/// Three-stream wide residual read + RMS norm(s) in one pass over r: xn = rms_norm(sum_s wa[s] * r[s], attn_norm),
/// and when shortcut is not null shortcut = rms_norm(sum_s wm[s] * r[s], moe_norm).  Same bits as hc3_sum() then
/// rms_norm() (same block size and reduction order).
void hc3_pre_norm(const float* r, const float* wa, const float* attn_norm, const float* wm, const float* moe_norm,
                  float* xn, float* shortcut, void* xq, int n_embd, int rows, float eps, void* stream,
                  void* xq_short = nullptr);

/// hc3_write() of the attention update into r, then hc3_sum(hc_ffn_read) + rms_norm() into xn.
void hc3_write_ffn_norm(float* r, const float* mix, const float* w, const float* update, const float* w_ffn_read,
                        const float* ffn_norm, float* xn, void* xq, int n_embd, int rows, float eps, void* stream);

/// output_rows: hc3_sum(hc_head_read) + rms_norm(out_norm) into h.
void hc3_head_norm(const float* r, const float* w_head_read, const float* out_norm, float* h, int n_embd, int rows,
                   float eps, void* stream);

/// NemoChonk's three-stream wide residual write:
///   r'[s] = sum_t mix[s * 3 + t] * r[t] + w[s] * update,  s = 0..2
void hc3_write(float* r, const float* mix, const float* w, const float* update, int n_embd, int rows, void* stream,
               const float* extra = nullptr);

/// relu(limit * tanh(x / limit))^2, in place when y == x.  NemoChonk's squared-ReLU activation.
void sqrelu_clamp(const float* x, float* y, int n, float limit, void* stream);

/// In-place L2 normalization of `rows` rows of `width` values: x /= sqrt(sum(x^2) + eps), then * extra_scale.
void l2_norm_rows(float* x, int rows, int width, float eps, float extra_scale, void* stream);

/// Decode GDP: the causal conv4+SiLU and L2 norms of q, k and v in one launch each (3 conv calls and 2 L2 calls
/// become 2 launches), the exact per-channel and per-row arithmetic of conv4_silu() and l2_norm_rows().
void gdp_conv3_silu_decode(const float* q_in, const float* k_in, const float* v_in, float* q_state, float* k_state,
                           float* v_state, const float* q_w, const float* k_w, const float* v_w, float* q_out,
                           float* k_out, float* v_out, int q_channels, int k_channels, int v_channels, void* stream);

/// Multi-token fused GDP conv4+SiLU (rows = 1..16): replaces 3 separate conv4_silu launches with 1 launch.
/// Supports optional rollback snapshot writes (when ro_raw_out == nullptr) OR read-only verify mode (when
/// ro_raw_out != nullptr, leaves q/k/v_state untouched and stashes contiguous raw [rows, q+k+v] inputs).
void gdp_conv3_silu_batch(const float* q_in, const float* k_in, const float* v_in, float* q_state, float* k_state,
                          float* v_state, const float* q_w, const float* k_w, const float* v_w, float* q_out,
                          float* k_out, float* v_out, int q_channels, int k_channels, int v_channels, int rows,
                          void* stream, void* snap_q = nullptr, void* snap_k = nullptr, void* snap_v = nullptr,
                          size_t snap_stride = 0, unsigned snaps = 0, int snap_fmt = 0, uint32_t* snap_ovf = nullptr,
                          float* ro_raw_out = nullptr);

void l2_norm_qk_decode(float* q, float* k, int q_rows, int k_rows, int width, float eps, float q_scale,
                       float k_scale, void* stream);

/// Decode GDP gate/norm writing both the float output and its Q8_1 image (same bytes as native_quantize_q8_1) for
/// the following projection.
void gdp_gate_norm_q8(const float* o, const float* gate, const float* ssm_norm, float* y, void* y_q8, int rows,
                      int heads, int v_dim, float eps, void* stream);

/// Squared-ReLU clamp of n floats (n a multiple of 32) quantized straight to Q8_1 blocks in one launch, replacing
/// sqrelu_clamp() then native_quantize_q8_1().
void sqrelu_q8_1(const float* x, void* x_q8, int n, float limit, void* stream);

/// Decode MoE epilogue: out_q8 = q8_1(rms_norm(cpu_out + sum_{j<nc} w[j] * gpu_out[j], routed_norm)) in one launch.
/// gpu_out has nc contiguous rows of `latent` floats, cpu_out has one row when not null, weights are host floats.
void decode_moe_combine_norm_q8(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                                const float* norm_w, void* out_q8, int latent, float eps, void* stream);

/// The same combine and rms_norm writing the floating-point latent vector (for a BF16/F32 latent_up projection).
void decode_moe_combine_norm(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                             const float* norm_w, float* out, int latent, float eps, void* stream);

/// Multi-token decode (n = 2..16): gather Q8_1 rows from src_q8[tok_ids[i]] into dst_q8[i].
/// `n_blocks` is the number of 32-value Q8_1 blocks per row (row stride = n_blocks * 36 bytes).
void gather_q8_1_rows(const void* src_q8, const int32_t* tok_ids, int count, int n_blocks, void* dst_q8, void* stream);

/// Multi-token decode MoE epilogue: for each token t in 0..n_tokens-1, sums pos_w[i] * gpu_out[pos_idx[i]] over
/// i in [tok_off[t], tok_off[t+1]) plus cpu_out[t] (when non-null), applies RMSNorm(norm_w), and writes out_f32
/// (when non-null) and/or Q8_1 blocks into out_q8 (when non-null). Optional rms_inv_out stores per-token 1/rms.
void decode_moe_combine_norm_batch(const float* gpu_out, const int32_t* tok_off, const int32_t* pos_idx,
                                   const float* pos_w, const float* cpu_out, const float* norm_w, float* out_f32,
                                   void* out_q8, int n_tokens, int latent, float eps, void* stream,
                                   float* rms_inv_out = nullptr);

/// Decode MoE epilogue all in one launch: weighted sum of the resident outputs and CPU output, routed RMS norm,
/// Q8_1 image, latent_up Q8_0 projection and the hc3 wide-residual write of fo + latent_up.  Returns false (nothing
/// launched) when a condition does not hold; the caller runs the separate steps then.
bool decode_moe_combine_latent_hc3(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                                   const float* norm_w, const void* latent_up_w, float* r, const float* fo,
                                   const float* mix, const float* wmix, void* q8_scratch, int n_embd, int latent,
                                   float eps, void* stream, float* rms_inv_out = nullptr);

/// Batched (n = 1..16) fused decode MoE epilogue: CSR weighted sum + optional cpu_out + routed RMS norm + Q8_1
/// quantization + Q8_0 latent_up + fo add + hc3 wide-residual write in one launch.
bool decode_moe_combine_latent_hc3_batch(const float* gpu_out, const int32_t* tok_off, const int32_t* pos_idx,
                                         const float* pos_w, const float* cpu_out, const float* norm_w,
                                         const void* latent_up_w, float* r, const float* fo, const float* mix,
                                         const float* wmix, int n_tokens, int n_embd, int latent, float eps,
                                         void* stream, float* rms_inv_out = nullptr);

/// Opt-in --defer-rank: apply a previous layer's deferred latent delta directly into r via
/// r[tok, s, row] += wmix[s] * (latent_up @ (def_lat[tok] * rms_inv[tok] * norm_w)).
bool hc3_add_deferred_latent_q8(const float* def_lat, const float* rms_inv, const float* norm_w,
                                const void* latent_up_w, const float* wmix, float* r, int n_tokens, int n_embd,
                                int latent, void* stream);

/// Fallback deferred helpers for non-Q8_0 latent_up: scale def_lat by rms_inv * norm_w, and add wmix * embd into r.
void scale_deferred_latent(const float* def_lat, const float* rms_inv, const float* norm_w, float* out, int n_tokens,
                           int latent, void* stream);
void hc3_add_update(float* r, const float* wmix, const float* update, int n_embd, int rows, void* stream);

/// Decode MoE router + latent shortcut in one launch for n_tokens (1..16): F32 gate_inp (n_expert rows) and Q8_0
/// latent_down (latent rows) against shortcut[0..n_tokens), outputs as [n_tokens * n_expert | n_tokens * latent].
bool decode_router_latent(const void* gate_f32, const void* latent_q8, const float* shortcut, const void* shortcut_q8,
                          float* out, int n_embd, int n_expert, int latent, void* stream, int n_tokens = 1);

/// Decode/verify attention: store `rows` fp16 rows (K, V, indexer K) to their caches in one launch.
void store_f16_3_decode(const float* k, const float* v, const float* idx_k, uint16_t* k_cache, uint16_t* v_cache,
                        uint16_t* idx_keys, int kv_dim, int idx_dim, int64_t pos, void* stream, int rows = 1);

/// Decode/verify attention: layer norm of `rows` rows of xn into fo and their Q8_1 image for idx_q_b.
void layer_norm_q8_decode(const float* x, const float* w, const float* b, float* y, void* y_q8, int n, float eps,
                          void* stream, int rows = 1);

/// GDP's recurrent delta-rule updates: r = 3 Householder updates per token, decay on update 0 only, output read on
/// update r-1.  When fuse_l2_norm is true, q_norm and k_norm are raw conv outputs normalized in-register/SMEM
/// (q scaled by 1/sqrt(dim), k scaled by 1.0), eliminating the separate l2_norm_qk_decode launch.
/// When read_only is true, `state` is not written back; if ro_kc_out != nullptr, normalized k rows are stashed there.
void gdp_recurrence(const float* q_norm, const float* k_norm, const float* v_conv, const float* alpha,
                    const float* beta, const float* dt_bias, const float* ssm_a, float* state, float* out,
                    int rows, int heads, int dim, int v_dim, int r, float eps, void* stream,
                    void* snap = nullptr, size_t snap_stride = 0, unsigned snaps = 0,
                    int snap_fmt = 0, uint32_t* snap_ovf = nullptr, bool fuse_l2_norm = false,
                    bool read_only = false, float* ro_kc_out = nullptr);

/// Per-layer descriptor for read-only verify commit across all GDP layers in two multi-layer launches.
struct GdpRoLayer {
    float* conv_state;
    float* gdp_state;
    const float* dt_bias;
    const float* ssm_a;
    float* raw_qkv;   ///< [max_rows, gdp_channels]
    float* kc;        ///< [max_rows * r, heads * dim] (already L2-normalized)
    float* vc;        ///< [max_rows * r, heads * v_dim]
    float* alpha;     ///< [max_rows, heads]
    float* beta;      ///< [max_rows * r, heads]
};

void gdp_ro_commit_all_layers(const GdpRoLayer* d_layers, int n_layers, int n_keep, int gdp_channels,
                              int heads, int dim, int v_dim, int r, void* stream);

/// Helpers for Tensor Core rank-3 GDP prefill via strata::kernels::gdn_mma_try (packs r*rows sub-steps & gathers).
void gdp_gdn_mma_prep(const float* q_norm, const float* alpha, const float* beta, const float* dt_bias,
                      const float* ssm_a, float* q_exp, float* log_decay, float* beta_act,
                      int rows, int heads, int dim, int r, void* stream);
void gdp_gdn_mma_gather(const float* out_exp, float* out, int rows, int heads, int v_dim, int r, void* stream);

/// GDP output gate and norm: y = rms_norm_per_head(o * silu(gate), v_dim, eps) * ssm_norm.
void gdp_gate_norm(const float* o, const float* gate, const float* ssm_norm, float* y, int rows, int heads,
                   int v_dim, float eps, void* stream);

/// DSA indexer scores for 4 heads of 128 values (NemoChonk): score[tok][p] = sum_h relu(q[tok,h] . keys[p]) *
/// w[tok,h] * wscale for p < pos + tok + 1.  `rows` tokens in one launch (one key tile is shared by the warps).
/// Indexer keys are fp16 rows of 128 values.
void idx_score4(const float* q, const float* w, const uint16_t* keys, float* score, int score_stride, int rows,
                int64_t pos, float wscale, void* stream);
void idx_select_fast(const float* score, int score_stride, int32_t* sel, int sel_stride, int n_top, int64_t pos,
                     int rows, void* stream);

/// The same scores for other head counts (any head_dim handled as 128-value rows here; kept for fixtures).
void idx_score_f16(const float* q, const float* w, const uint16_t* keys, float* score, int score_stride, int dim,
                   int n_head, int64_t pos, int rows, float wscale, void* stream);

/// Prompt i8 GEMM activation quantization matching the CPU Q8_0 quantizer: row i of xq is x[ids[i]] (row i without
/// ids), codes K bytes a row, FP32 scales (the half-rounded block scale) K/32 floats a row after the codes.
void i8_quantize_q8(const float* x, const int32_t* ids, long long ld, int rows, int K, void* xq, void* stream);

/// Fused squared-ReLU clamp and prompt i8 Q8 activation quantization: the same bits as sqrelu_clamp() then
/// i8_quantize_q8() for `rows` contiguous rows of K values (no ids).
void sqrelu_i8_quantize_q8(const float* x, int rows, int K, void* xq, float limit, void* stream);

/// Prompt resident-expert epilogue: for each token t, out[t] += sum over its routes (off[t]..off[t+1]) of
/// w[i] * delta[idx[i]] (delta rows of `latent` floats).
void gqa_reduce(const float* delta, const int32_t* tok_off, const int32_t* idx, const float* w, int n_tokens,
                int latent, float* out, void* stream);

/// One MXFP4 expert group descriptor for `mxfp4_mmvq_groups()` (contiguous `ncols` Q8_1 rows -> `ncols` FP32 rows).
struct Mxfp4Group {
    const void* w;
    const void* x;
    float* y;
    int ncols;
    int pad;
};

/// Batched multi-group MXFP4 x Q8_1 MMVQ for decode/verify MoE experts: evaluates `n_groups` expert matrices
/// (`[n_out, n_in]` in GGML MXFP4, 17 bytes/32 values), each across its own `ncols >= 1` contiguous Q8_1 input
/// columns in ONE kernel launch (reading each MXFP4 weight block once per group). Portable CUDA & HIP.
void mxfp4_mmvq_groups(const Mxfp4Group* d_groups, int n_groups, int n_in, int n_out, void* stream);

/// Zero-copy curated-vocab indexed IQ4_XS x Q8_1 GEMV for 1-column MTP draft head (avoids duplicating 100+ MiB of
/// output.weight rows when target LM head is GGML type 23 / IQ4_XS). Portable CUDA & HIP.
void indexed_iq4_xs_gemv(const void* w, const int32_t* ids, const void* xq, float* y, int n_in, int count,
                         void* stream);

/// Sparse/dense MQA attention for NemoChonk.  K and V caches are fp16 rows of head_dim floats.
/// For query row t: if t < dense_rows, attends keys 0..pos+t (causal); otherwise attends the top_k indices in
/// sel[t * sel_stride ...].  out is [rows, n_head * head_dim].  `partial` is scratch of `partial_floats` floats
/// for the split-K decode/verify path; when `out_q8 != nullptr`, also writes Q8_1 blocks of `out` for wo_a.
/// Returns true iff `out_q8 != nullptr` was populated by the fused combine kernel.
bool attend(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* sel, int sel_stride,
            int top_k, int dense_rows, int64_t pos, int rows, int n_head, int head_dim, float scale, float* out,
            float* partial, void* stream, size_t partial_floats = 0, void* out_q8 = nullptr);

}  // namespace strata::poly::nemochonk
