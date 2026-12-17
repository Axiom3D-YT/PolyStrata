// src/poly/nemochonk_kernels.cu - strata-poly kernels for Mistral 5 Nano (NemoChonk 95B-A7B).
#include "nemochonk_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace strata::poly::nemochonk {
namespace {

constexpr int kWarp = 32;

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, kWarp);
    return x;
}

void check_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        const char* s = cudaGetErrorString(e);
        throw std::runtime_error(std::string("nemochonk ") + what + ": " + (s ? s : "unknown error"));
    }
}

__global__ void hc3_sum_kernel(const float* __restrict__ r, const float* __restrict__ w, float* __restrict__ cur,
                               int n_embd, int rows) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= n_embd || t >= rows) return;
    const float* p = r + (size_t) t * 3u * n_embd + (size_t) d;
    float sum = w[0] * p[0] + w[1] * p[n_embd] + w[2] * p[2 * n_embd];
    cur[(size_t) t * n_embd + (size_t) d] = sum;
}

__global__ void hc3_write_kernel(float* __restrict__ r, const float* __restrict__ mix, const float* __restrict__ w,
                                 const float* __restrict__ update, int n_embd, int rows) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= n_embd || t >= rows) return;
    float* p = r + (size_t) t * 3u * n_embd + (size_t) d;
    const float r0 = p[0], r1 = p[n_embd], r2 = p[2 * n_embd];
    const float u = update[(size_t) t * n_embd + (size_t) d];
    p[0] = mix[0] * r0 + mix[1] * r1 + mix[2] * r2 + w[0] * u;
    p[n_embd] = mix[3] * r0 + mix[4] * r1 + mix[5] * r2 + w[1] * u;
    p[2 * n_embd] = mix[6] * r0 + mix[7] * r1 + mix[8] * r2 + w[2] * u;
}

__global__ void sqrelu_clamp_kernel(const float* __restrict__ x, float* __restrict__ y, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float t = tanhf(x[i] / limit);
    const float z = t > 0.0f ? t * limit : 0.0f;
    y[i] = z * z;
}

__global__ void l2_norm_rows_kernel(float* __restrict__ x, int width, float eps, float extra_scale) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    float* p = x + (size_t) row * width;
    float v = 0.0f;
    for (int i = tid; i < width; i += blockDim.x) {
        const float a = p[i];
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float scale = extra_scale / sqrtf(total + eps);
    for (int i = tid; i < width; i += blockDim.x) p[i] *= scale;
}

__device__ __forceinline__ float softplusf(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

template <int PER>
__global__ void __launch_bounds__(256)
    gdp_recurrence_kernel(const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ vv,
                          const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ dt,
                          const float* __restrict__ ssm_a, float* __restrict__ s, float* __restrict__ out, int rows,
                          int heads, int dim, int v_dim, int r) {
    const int nw = (int) (blockDim.x / kWarp);
    const int cols_per_head = (v_dim + nw - 1) / nw;
    const int h = (int) blockIdx.x / cols_per_head;
    const int j = ((int) blockIdx.x % cols_per_head) * nw + (int) (threadIdx.x / kWarp);
    const int lane = (int) threadIdx.x & (kWarp - 1);
    if (h >= heads || j >= v_dim) return;
    extern __shared__ float sh[];
    float* qs = sh;                  // dim
    float* ks = sh + dim;            // dim, reused per update

    const size_t k_row = (size_t) heads * dim;
    const size_t v_row = (size_t) heads * v_dim;
    const size_t b_row = (size_t) heads * r;
    float* col = s + ((size_t) h * v_dim + (size_t) j) * (size_t) dim;
    float c[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) c[k] = col[lane + k * kWarp];

    for (int t = 0; t < rows; ++t) {
        for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x)
            qs[i] = qn[(size_t) t * k_row + (size_t) h * dim + i];
        __syncthreads();
        const float g0 = expf(softplusf(alpha[(size_t) t * heads + h] + dt[h]) * ssm_a[h]);
        for (int u = 0; u < r; ++u) {
            for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x)
                ks[i] = kn[((size_t) t * r + (size_t) u) * k_row + (size_t) h * dim + i];
            __syncthreads();
            const float decay = u == 0 ? g0 : 1.0f;
            const float bt = 1.0f / (1.0f + expf(-beta[((size_t) t * r + (size_t) u) * heads + h]));
            float sk = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int i = lane + k * kWarp;
                sk += c[k] * decay * ks[i];
            }
            sk = warp_sum(sk);
            const float v = vv[((size_t) t * r + (size_t) u) * v_row + (size_t) h * v_dim + (size_t) j];
            const float d = (v - sk) * bt;
            float o = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int i = lane + k * kWarp;
                c[k] = c[k] * decay + ks[i] * d;
                if (u == r - 1) o += c[k] * qs[i];
            }
            if (u == r - 1) {
                o = warp_sum(o);
                if (lane == 0) out[(size_t) t * v_row + (size_t) h * v_dim + (size_t) j] = o;
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) col[lane + k * kWarp] = c[k];
}

__global__ void gdp_gate_norm_kernel(const float* __restrict__ o, const float* __restrict__ gate,
                                     const float* __restrict__ norm_w, float* __restrict__ y, int rows, int heads,
                                     int v_dim, float eps) {
    const int row = blockIdx.x;
    const int h = blockIdx.y;
    const int tid = (int) threadIdx.x;
    const size_t base = ((size_t) row * heads + (size_t) h) * (size_t) v_dim;
    // NemoChonk's graph multiplies the output by SiLU(gate) before the per-head RMS norm.
    float v = 0.0f;
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float a = o[base + (size_t) i] * (g / (1.0f + expf(-g)));
        v += a * a;
    }
    __shared__ float part[kWarp];
    v = warp_sum(v);
    if ((tid & 31) == 0) part[tid >> 5] = v;
    __syncthreads();
    float total = 0.0f;
    const int nw = (int) (blockDim.x + 31) / 32;
    for (int w = 0; w < nw; ++w) total += part[w];
    const float inv = rsqrtf(total / (float) v_dim + eps);
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float silu = g / (1.0f + expf(-g));
        y[base + (size_t) i] = o[base + (size_t) i] * silu * inv * norm_w[(size_t) h * v_dim + (size_t) i];
    }
}

__global__ void attend_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                              const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel, int sel_stride,
                              int top_k, int dense_rows, long long pos, int rows, int n_head, int head_dim,
                              float scale, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    const int h = (int) (blockIdx.y);
    const int lane = (int) threadIdx.x & (kWarp - 1);
    if (t >= rows || h >= n_head) return;
    constexpr int kMaxPer = 8;   // head_dim up to 256 (8 values a lane)
    float qv[kMaxPer];
    const int per = head_dim / kWarp;
#pragma unroll
    for (int k = 0; k < kMaxPer; ++k) qv[k] = 0.0f;
    const float* qrow = q + ((size_t) t * n_head + (size_t) h) * (size_t) head_dim;
    for (int k = 0; k < per; ++k) qv[k] = qrow[lane + k * kWarp];

    float m = -INFINITY, l = 0.0f;
    float acc[kMaxPer];
#pragma unroll
    for (int k = 0; k < kMaxPer; ++k) acc[k] = 0.0f;
    const bool dense = t < dense_rows;
    const long long n_keys = dense ? (pos + t + 1) : (long long) top_k;
    const int32_t* srow = dense ? nullptr : sel + (size_t) t * (size_t) sel_stride;
    for (long long kk = 0; kk < n_keys; ++kk) {
        const long long key = dense ? kk : (long long) srow[kk];
        if (key < 0 || key > pos + t) continue;
        const __half* kh = reinterpret_cast<const __half*>(kc) + (size_t) key * (size_t) head_dim;
        const __half* vh = reinterpret_cast<const __half*>(vc) + (size_t) key * (size_t) head_dim;
        float dot = 0.0f;
        for (int k = 0; k < per; ++k) {
            const int d = lane + k * kWarp;
            dot += qv[k] * __half2float(kh[d]);
        }
        dot = warp_sum(dot) * scale;
        const float m_new = fmaxf(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : expf(m - m_new);
        const float p = expf(dot - m_new);
        l = l * alpha + p;
        m = m_new;
        for (int k = 0; k < per; ++k) {
            const int d = lane + k * kWarp;
            acc[k] = acc[k] * alpha + p * __half2float(vh[d]);
        }
    }
    float* orow = out + ((size_t) t * n_head + (size_t) h) * (size_t) head_dim;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (int k = 0; k < per; ++k) orow[lane + k * kWarp] = acc[k] * inv;
}

}  // namespace

void hc3_sum(const float* r, const float* w, float* cur, int n_embd, int rows, void* stream) {
    if (rows <= 0) return;
    dim3 grid((n_embd + 255) / 256, (unsigned) rows);
    hc3_sum_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, w, cur, n_embd, rows);
    check_launch("hc3_sum");
}

void hc3_write(float* r, const float* mix, const float* w, const float* update, int n_embd, int rows, void* stream) {
    if (rows <= 0) return;
    dim3 grid((n_embd + 255) / 256, (unsigned) rows);
    hc3_write_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, mix, w, update, n_embd, rows);
    check_launch("hc3_write");
}

void sqrelu_clamp(const float* x, float* y, int n, float limit, void* stream) {
    if (n <= 0) return;
    sqrelu_clamp_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, y, n, limit);
    check_launch("sqrelu_clamp");
}

void l2_norm_rows(float* x, int rows, int width, float eps, float extra_scale, void* stream) {
    if (rows <= 0) return;
    l2_norm_rows_kernel<<<rows, 128, 0, (cudaStream_t) stream>>>(x, width, eps, extra_scale);
    check_launch("l2_norm_rows");
}

void gdp_recurrence(const float* q_norm, const float* k_norm, const float* v_conv, const float* alpha,
                    const float* beta, const float* dt_bias, const float* ssm_a, float* state, float* out,
                    int rows, int heads, int dim, int v_dim, int r, float eps, void* stream) {
    (void) eps;
    const int nw = 8;
    const int cols_per_head = (v_dim + nw - 1) / nw;
    const unsigned blocks = (unsigned) (heads * cols_per_head);
    const size_t sh = (size_t) 2 * (size_t) dim * sizeof(float);
    if (dim == 32) gdp_recurrence_kernel<1><<<blocks, 256, sh, (cudaStream_t) stream>>>(q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r);
    else if (dim == 64) gdp_recurrence_kernel<2><<<blocks, 256, sh, (cudaStream_t) stream>>>(q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r);
    else if (dim == 128) gdp_recurrence_kernel<4><<<blocks, 256, sh, (cudaStream_t) stream>>>(q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r);
    else if (dim == 256) gdp_recurrence_kernel<8><<<blocks, 256, sh, (cudaStream_t) stream>>>(q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r);
    else throw std::runtime_error("nemochonk gdp_recurrence: unsupported state dim " + std::to_string(dim));
    check_launch("gdp_recurrence");
}

void gdp_gate_norm(const float* o, const float* gate, const float* ssm_norm, float* y, int rows, int heads,
                   int v_dim, float eps, void* stream) {
    if (rows <= 0) return;
    dim3 grid((unsigned) rows, (unsigned) heads);
    gdp_gate_norm_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(o, gate, ssm_norm, y, rows, heads, v_dim, eps);
    check_launch("gdp_gate_norm");
}

void attend(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* sel, int sel_stride,
            int top_k, int dense_rows, int64_t pos, int rows, int n_head, int head_dim, float scale, float* out,
            void* stream) {
    if (rows <= 0) return;
    if (head_dim > 256) throw std::runtime_error("nemochonk attend: head_dim over 256");
    dim3 grid((unsigned) rows, (unsigned) n_head);
    attend_kernel<<<grid, kWarp, 0, (cudaStream_t) stream>>>(q, k_cache, v_cache, sel, sel_stride, top_k, dense_rows,
                                                             (long long) pos, rows, n_head, head_dim, scale, out);
    check_launch("attend");
}

}  // namespace strata::poly::nemochonk
