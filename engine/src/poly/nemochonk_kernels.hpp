// src/poly/nemochonk_kernels.hpp - strata-poly kernels for Mistral 5 Nano (NemoChonk 95B-A7B).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::nemochonk {

/// NemoChonk's three-stream wide residual read: cur = sum_s w[s] * r[s] for each token, then its RMS norm.
/// Kept separate so the caller can reuse strata::poly::rms_norm() with the layer's norm weight.
void hc3_sum(const float* r, const float* w, float* cur, int n_embd, int rows, void* stream);

/// NemoChonk's three-stream wide residual write:
///   r'[s] = sum_t mix[s * 3 + t] * r[t] + w[s] * update,  s = 0..2
void hc3_write(float* r, const float* mix, const float* w, const float* update, int n_embd, int rows, void* stream);

/// relu(limit * tanh(x / limit))^2, in place when y == x.  NemoChonk's squared-ReLU activation.
void sqrelu_clamp(const float* x, float* y, int n, float limit, void* stream);

/// In-place L2 normalization of `rows` rows of `width` values: x /= sqrt(sum(x^2) + eps), then * extra_scale.
void l2_norm_rows(float* x, int rows, int width, float eps, float extra_scale, void* stream);

/// GDP's recurrent delta-rule updates: r = 3 Householder updates per token, decay on update 0 only, output read on
/// update r-1.  q_norm is scoped by q_scale (the caller applies 1/sqrt(dim) as in gdn_step()).
/// Layouts: q [rows, heads * dim]; k [rows, r, heads * dim]; v [rows, r, heads * v_dim]; alpha [rows, heads];
/// beta [rows, r, heads]; state [heads, v_dim, dim]; out [rows, heads * v_dim].
void gdp_recurrence(const float* q_norm, const float* k_norm, const float* v_conv, const float* alpha,
                    const float* beta, const float* dt_bias, const float* ssm_a, float* state, float* out,
                    int rows, int heads, int dim, int v_dim, int r, float eps, void* stream);

/// GDP output gate and norm: y = rms_norm_per_head(o, v_dim, eps) * silu(gate) * ssm_norm.
void gdp_gate_norm(const float* o, const float* gate, const float* ssm_norm, float* y, int rows, int heads,
                   int v_dim, float eps, void* stream);

/// Sparse/dense MQA attention for NemoChonk.  K and V caches are fp16 rows of head_dim floats.
/// For query row t: if t < dense_rows, attends keys 0..pos+t (causal); otherwise attends the top_k indices in
/// sel[t * sel_stride ...].  out is [rows, n_head * head_dim].
void attend(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* sel, int sel_stride,
            int top_k, int dense_rows, int64_t pos, int rows, int n_head, int head_dim, float scale, float* out,
            void* stream);

}  // namespace strata::poly::nemochonk
