// src/poly/nemochonk_kernels.cu - strata-poly kernels for Mistral 5 Nano (NemoChonk 95B-A7B).
#include "nemochonk_kernels.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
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

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, o, kWarp));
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

__device__ __forceinline__ float block_sum_n(float x, float* part) {
    x = warp_sum(x);
    if ((threadIdx.x & 31) == 0) part[threadIdx.x >> 5] = x;
    __syncthreads();
    float s = 0.0f;
    for (int k = 0; k < (int) (blockDim.x / kWarp); ++k) s += part[k];
    __syncthreads();
    return s;
}

__host__ __device__ __forceinline__ int sum_threads_n(int n) {
    int threads = 128;
    while (threads < 1024 && threads * 4 < n) threads *= 2;
    return threads;
}

struct Q81BlockM {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81BlockM) == 36, "q8_1 block size");

__device__ __forceinline__ void q81_store(float xi, int i, void* xq) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    Q81BlockM* y = (Q81BlockM*) xq;
    y[i / 32].qs[i % 32] = q;
    if ((i % 32) == 0) y[i / 32].ds = strata::kernels::q8_1_ds(d, sum);
}

template <bool DUAL>
__global__ void hc3_pre_norm_kernel(const float* __restrict__ r, const float* __restrict__ wa,
                                    const float* __restrict__ na, const float* __restrict__ wm,
                                    const float* __restrict__ nm, float* __restrict__ xn,
                                    float* __restrict__ shortcut, void* __restrict__ xq,
                                    void* __restrict__ xq_short, int n_embd, int rows, float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const float* p = r + (size_t) t * 3u * (size_t) n_embd;
    float sa = 0.0f, sb = 0.0f;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float p0 = p[d], p1 = p[n_embd + d], p2 = p[2 * n_embd + d];
        const float a = wa[0] * p0 + wa[1] * p1 + wa[2] * p2;
        sa += a * a;
        if (DUAL) {
            const float b = wm[0] * p0 + wm[1] * p1 + wm[2] * p2;
            sb += b * b;
        }
    }
    sa = block_sum_n(sa, part);
    if (DUAL) sb = block_sum_n(sb, part);
    const float sca = 1.0f / sqrtf(sa / (float) n_embd + eps);
    const float scb = DUAL ? 1.0f / sqrtf(sb / (float) n_embd + eps) : 0.0f;
    float* xa = xn + (size_t) t * (size_t) n_embd;
    float* xs = DUAL ? shortcut + (size_t) t * (size_t) n_embd : nullptr;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float p0 = p[d], p1 = p[n_embd + d], p2 = p[2 * n_embd + d];
        const float a = wa[0] * p0 + wa[1] * p1 + wa[2] * p2;
        const float xi = na ? a * sca * na[d] : a * sca;
        xa[d] = xi;
        if (xq) q81_store(xi, t * n_embd + d, xq);
        if (DUAL) {
            const float b = wm[0] * p0 + wm[1] * p1 + wm[2] * p2;
            const float xs_i = nm ? b * scb * nm[d] : b * scb;
            xs[d] = xs_i;
            if (xq_short) q81_store(xs_i, t * n_embd + d, xq_short);
        }
    }
}

__global__ void hc3_write_ffn_norm_kernel(float* __restrict__ r, const float* __restrict__ mix,
                                          const float* __restrict__ w, const float* __restrict__ update,
                                          const float* __restrict__ wf, const float* __restrict__ nf,
                                          float* __restrict__ xn, void* __restrict__ xq, int n_embd, int rows,
                                          float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    float* p = r + (size_t) t * 3u * (size_t) n_embd;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float r0 = p[d], r1 = p[n_embd + d], r2 = p[2 * n_embd + d];
        const float u = update[(size_t) t * (size_t) n_embd + (size_t) d];
        p[d] = mix[0] * r0 + mix[1] * r1 + mix[2] * r2 + w[0] * u;
        p[n_embd + d] = mix[3] * r0 + mix[4] * r1 + mix[5] * r2 + w[1] * u;
        p[2 * n_embd + d] = mix[6] * r0 + mix[7] * r1 + mix[8] * r2 + w[2] * u;
    }
    float ss = 0.0f;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = wf[0] * p[d] + wf[1] * p[n_embd + d] + wf[2] * p[2 * n_embd + d];
        ss += v * v;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) n_embd + eps);
    float* x = xn + (size_t) t * (size_t) n_embd;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = wf[0] * p[d] + wf[1] * p[n_embd + d] + wf[2] * p[2 * n_embd + d];
        const float xi = nf ? v * scale * nf[d] : v * scale;
        x[d] = xi;
        if (xq) q81_store(xi, t * n_embd + d, xq);
    }
}

__global__ void hc3_head_norm_kernel(const float* __restrict__ r, const float* __restrict__ w,
                                     const float* __restrict__ norm, float* __restrict__ h, int n_embd, int rows,
                                     float eps) {
    __shared__ float part[32];
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const float* p = r + (size_t) t * 3u * (size_t) n_embd;
    float ss = 0.0f;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = w[0] * p[d] + w[1] * p[n_embd + d] + w[2] * p[2 * n_embd + d];
        ss += v * v;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) n_embd + eps);
    float* y = h + (size_t) t * (size_t) n_embd;
    for (int d = (int) threadIdx.x; d < n_embd; d += (int) blockDim.x) {
        const float v = w[0] * p[d] + w[1] * p[n_embd + d] + w[2] * p[2 * n_embd + d];
        y[d] = norm ? v * scale * norm[d] : v * scale;
    }
}

__global__ void hc3_write_kernel(float* __restrict__ r, const float* __restrict__ mix, const float* __restrict__ w,
                                 const float* __restrict__ update, const float* __restrict__ extra, int n_embd,
                                 int rows) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    const int t = blockIdx.y;
    if (d >= n_embd || t >= rows) return;
    float* p = r + (size_t) t * 3u * n_embd + (size_t) d;
    const float r0 = p[0], r1 = p[n_embd], r2 = p[2 * n_embd];
    float u = update[(size_t) t * n_embd + (size_t) d];
    if (extra) u = u + extra[(size_t) t * n_embd + (size_t) d] * 1.0f;
    p[0] = mix[0] * r0 + mix[1] * r1 + mix[2] * r2 + w[0] * u;
    p[n_embd] = mix[3] * r0 + mix[4] * r1 + mix[5] * r2 + w[1] * u;
    p[2 * n_embd] = mix[6] * r0 + mix[7] * r1 + mix[8] * r2 + w[2] * u;
}

__global__ void sqrelu_clamp_kernel(const float* __restrict__ x, float* __restrict__ y, int n, float limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    if (xi <= 0.0f) {
        y[i] = 0.0f;
        return;
    }
    const float z = tanhf(xi / limit) * limit;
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

__device__ __forceinline__ void store_snap_val(void* base, size_t idx, float v, int snap_fmt, uint32_t* snap_ovf) {
    if (snap_fmt == 0) {
        static_cast<float*>(base)[idx] = v;
    } else if (snap_fmt == 1) {
        if (snap_ovf && (!isfinite(v) || fabsf(v) > 65504.0f)) atomicExch(snap_ovf, 1u);
        static_cast<__half*>(base)[idx] = __float2half_rn(v);
    } else {
        static_cast<__nv_bfloat16*>(base)[idx] = __float2bfloat16_rn(v);
    }
}

template <int PER, bool FUSE_L2, bool READ_ONLY>
__global__ void __launch_bounds__(256)
    gdp_recurrence_kernel(const float* __restrict__ qn, const float* __restrict__ kn, const float* __restrict__ vv,
                          const float* __restrict__ alpha, const float* __restrict__ beta, const float* __restrict__ dt,
                          const float* __restrict__ ssm_a, float* __restrict__ s, float* __restrict__ out, int rows,
                          int heads, int dim, int v_dim, int r, float eps, void* __restrict__ snap, size_t snap_stride,
                          unsigned snaps, int snap_fmt, uint32_t* __restrict__ snap_ovf,
                          float* __restrict__ ro_kc_out) {
    const int nw = (int) (blockDim.x / kWarp);
    const int cols_per_block = nw * 2;
    const int cols_per_head = (v_dim + cols_per_block - 1) / cols_per_block;
    const int h = (int) blockIdx.x / cols_per_head;
    const int col_blk = (int) blockIdx.x % cols_per_head;
    const int j0 = col_blk * cols_per_block + (int) (threadIdx.x / kWarp) * 2;
    const int j1 = j0 + 1;
    const int lane = (int) threadIdx.x & (kWarp - 1);
    const int warp = (int) (threadIdx.x >> 5);
    if (h >= heads || j0 >= v_dim) return;
    const bool has1 = j1 < v_dim;
    extern __shared__ float sh[];
    float* qs = sh;                  // dim
    float* ks = sh + dim;            // dim, reused per update
    __shared__ float norm_part[8];

    const size_t k_row = (size_t) heads * dim;
    const size_t v_row = (size_t) heads * v_dim;
    const float q_extra = FUSE_L2 ? (1.0f / sqrtf((float) dim)) : 1.0f;
    float* col0 = s + ((size_t) h * v_dim + (size_t) j0) * (size_t) dim;
    float* col1 = col0 + dim;
    float c0[PER], c1[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        c0[k] = col0[lane + k * kWarp];
        c1[k] = has1 ? col1[lane + k * kWarp] : 0.0f;
    }

    auto norm_sh = [&](float* buf, float extra_scale) {
        float sq = 0.0f;
        for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x) {
            const float a = buf[i];
            sq += a * a;
        }
        sq = warp_sum(sq);
        if (lane == 0) norm_part[warp] = sq;
        __syncthreads();
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += norm_part[w];
        const float sc = extra_scale / sqrtf(tot + eps);
        for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x) buf[i] *= sc;
        __syncthreads();
    };

    for (int t = 0; t < rows; ++t) {
        for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x)
            qs[i] = qn[(size_t) t * k_row + (size_t) h * dim + i];
        __syncthreads();
        if (FUSE_L2) norm_sh(qs, q_extra);
        float g0 = 0.0f;
        if (lane == 0) g0 = expf(softplusf(alpha[(size_t) t * heads + h] + dt[h]) * ssm_a[h]);
        g0 = __shfl_sync(0xffffffffu, g0, 0);
        for (int u = 0; u < r; ++u) {
            const size_t k_base = ((size_t) t * r + (size_t) u) * k_row + (size_t) h * dim;
            for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x)
                ks[i] = kn[k_base + i];
            __syncthreads();
            if (FUSE_L2) norm_sh(ks, 1.0f);
            if (READ_ONLY && ro_kc_out && col_blk == 0) {
                for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x)
                    ro_kc_out[k_base + i] = ks[i];
            }
            const float decay = u == 0 ? g0 : 1.0f;
            float bt = 0.0f;
            if (lane == 0)
                bt = 1.0f / (1.0f + expf(-beta[((size_t) t * r + (size_t) u) * heads + h]));
            bt = __shfl_sync(0xffffffffu, bt, 0);
            float sk0 = 0.0f, sk1 = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int i = lane + k * kWarp;
                sk0 += c0[k] * decay * ks[i];
                sk1 += c1[k] * decay * ks[i];
            }
            sk0 = warp_sum(sk0);
            sk1 = warp_sum(sk1);
            const size_t vat = ((size_t) t * r + (size_t) u) * v_row + (size_t) h * v_dim + (size_t) j0;
            const float v0 = vv[vat];
            const float v1 = has1 ? vv[vat + 1] : 0.0f;
            const float d0 = (v0 - sk0) * bt;
            const float d1 = (v1 - sk1) * bt;
            float o0 = 0.0f, o1 = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int i = lane + k * kWarp;
                c0[k] = c0[k] * decay + ks[i] * d0;
                c1[k] = c1[k] * decay + ks[i] * d1;
                if (u == r - 1) {
                    o0 += c0[k] * qs[i];
                    o1 += c1[k] * qs[i];
                }
            }
            if (u == r - 1) {
                o0 = warp_sum(o0);
                o1 = warp_sum(o1);
                if (lane == 0) {
                    const size_t oat = (size_t) t * v_row + (size_t) h * v_dim + (size_t) j0;
                    out[oat] = o0;
                    if (has1) out[oat + 1] = o1;
                }
                if (!READ_ONLY && snap && (snaps & (1u << t))) {
                    const int slot = __popc(snaps & ((1u << t) - 1u));
                    const size_t base0 =
                        (size_t) slot * snap_stride + ((size_t) h * v_dim + (size_t) j0) * (size_t) dim;
                    const size_t base1 = base0 + (size_t) dim;
#pragma unroll
                    for (int k = 0; k < PER; ++k) {
                        const size_t o = (size_t) (lane + k * kWarp);
                        store_snap_val(snap, base0 + o, c0[k], snap_fmt, snap_ovf);
                        if (has1) store_snap_val(snap, base1 + o, c1[k], snap_fmt, snap_ovf);
                    }
                }
            }
            __syncthreads();
        }
    }
    if (!READ_ONLY) {
#pragma unroll
        for (int k = 0; k < PER; ++k) {
            col0[lane + k * kWarp] = c0[k];
            if (has1) col1[lane + k * kWarp] = c1[k];
        }
    }
}

__global__ void gdp_ro_commit_conv_all_kernel(const GdpRoLayer* __restrict__ layers, int n_layers, int n_keep,
                                              int gdp_channels) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int li = (int) blockIdx.y;
    if (c >= gdp_channels || li >= n_layers) return;
    const GdpRoLayer L = layers[li];
    float* st = L.conv_state + (size_t) c * 3;
    float s0 = st[0], s1 = st[1], s2 = st[2];
    for (int t = 0; t < n_keep; ++t) {
        const float v = L.raw_qkv[(size_t) t * (size_t) gdp_channels + (size_t) c];
        s0 = s1;
        s1 = s2;
        s2 = v;
    }
    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
}

template <int PER>
__global__ void __launch_bounds__(256)
    gdp_ro_commit_state_all_kernel(const GdpRoLayer* __restrict__ layers, int n_layers, int n_keep, int heads, int dim,
                                   int v_dim, int r) {
    const int li = (int) blockIdx.y;
    if (li >= n_layers) return;
    const int nw = (int) (blockDim.x / kWarp);
    const int cols_per_block = nw * 2;
    const int cols_per_head = (v_dim + cols_per_block - 1) / cols_per_block;
    const int h = (int) blockIdx.x / cols_per_head;
    const int j0 = ((int) blockIdx.x % cols_per_head) * cols_per_block + (int) (threadIdx.x / kWarp) * 2;
    const int j1 = j0 + 1;
    const int lane = (int) threadIdx.x & (kWarp - 1);
    if (h >= heads || j0 >= v_dim) return;
    const bool has1 = j1 < v_dim;
    extern __shared__ float ks[];
    const GdpRoLayer L = layers[li];
    const size_t k_row = (size_t) heads * dim;
    const size_t v_row = (size_t) heads * v_dim;
    float* col0 = L.gdp_state + ((size_t) h * v_dim + (size_t) j0) * (size_t) dim;
    float* col1 = col0 + dim;
    float c0[PER], c1[PER];
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        c0[k] = col0[lane + k * kWarp];
        c1[k] = has1 ? col1[lane + k * kWarp] : 0.0f;
    }
    for (int t = 0; t < n_keep; ++t) {
        float g0 = 0.0f;
        if (lane == 0) g0 = expf(softplusf(L.alpha[(size_t) t * heads + h] + L.dt_bias[h]) * L.ssm_a[h]);
        g0 = __shfl_sync(0xffffffffu, g0, 0);
        for (int u = 0; u < r; ++u) {
            for (int i = (int) threadIdx.x; i < dim; i += (int) blockDim.x)
                ks[i] = L.kc[((size_t) t * r + (size_t) u) * k_row + (size_t) h * dim + i];
            __syncthreads();
            const float decay = u == 0 ? g0 : 1.0f;
            float bt = 0.0f;
            if (lane == 0) bt = 1.0f / (1.0f + expf(-L.beta[((size_t) t * r + (size_t) u) * heads + h]));
            bt = __shfl_sync(0xffffffffu, bt, 0);
            float sk0 = 0.0f, sk1 = 0.0f;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int i = lane + k * kWarp;
                sk0 += c0[k] * decay * ks[i];
                sk1 += c1[k] * decay * ks[i];
            }
            sk0 = warp_sum(sk0);
            sk1 = warp_sum(sk1);
            const size_t vat = ((size_t) t * r + (size_t) u) * v_row + (size_t) h * v_dim + (size_t) j0;
            const float d0 = (L.vc[vat] - sk0) * bt;
            const float d1 = ((has1 ? L.vc[vat + 1] : 0.0f) - sk1) * bt;
#pragma unroll
            for (int k = 0; k < PER; ++k) {
                const int i = lane + k * kWarp;
                c0[k] = c0[k] * decay + ks[i] * d0;
                c1[k] = c1[k] * decay + ks[i] * d1;
            }
            __syncthreads();
        }
    }
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        col0[lane + k * kWarp] = c0[k];
        if (has1) col1[lane + k * kWarp] = c1[k];
    }
}

__global__ void gdp_gdn_mma_prep_kernel(const float* __restrict__ qn, const float* __restrict__ alpha,
                                        const float* __restrict__ beta, const float* __restrict__ dt,
                                        const float* __restrict__ ssm_a, float* __restrict__ q_exp,
                                        float* __restrict__ log_decay, float* __restrict__ beta_act,
                                        int rows, int heads, int dim, int r) {
    const int s = (int) blockIdx.x;
    const int total_s = rows * r;
    if (s >= total_s) return;
    const int t = s / r;
    const int u = s - t * r;
    const int hd = heads * dim;
    const size_t q_dst_base = (size_t) s * (size_t) hd;
    const size_t q_src_base = (size_t) t * (size_t) hd;
    if (u == r - 1) {
        for (int i = (int) threadIdx.x; i < hd; i += (int) blockDim.x) q_exp[q_dst_base + i] = qn[q_src_base + i];
    } else {
        for (int i = (int) threadIdx.x; i < hd; i += (int) blockDim.x) q_exp[q_dst_base + i] = 0.0f;
    }
    for (int h = (int) threadIdx.x; h < heads; h += (int) blockDim.x) {
        const size_t g_idx = (size_t) s * (size_t) heads + (size_t) h;
        log_decay[g_idx] = (u == 0) ? (softplusf(alpha[(size_t) t * heads + h] + dt[h]) * ssm_a[h]) : 0.0f;
        beta_act[g_idx] = 1.0f / (1.0f + expf(-beta[g_idx]));
    }
}

__global__ void gdp_gdn_mma_gather_kernel(const float* __restrict__ out_exp, float* __restrict__ out,
                                          int rows, int hv, int r) {
    const int t = (int) blockIdx.x;
    if (t >= rows) return;
    const float* src = out_exp + (size_t) (t * r + (r - 1)) * (size_t) hv;
    float* dst = out + (size_t) t * (size_t) hv;
    for (int i = (int) threadIdx.x; i < hv; i += (int) blockDim.x) dst[i] = src[i];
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

__device__ __forceinline__ void load_half8(const __half* __restrict__ p, float* out) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    const __half2* h2 = reinterpret_cast<const __half2*>(&v);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __half22float2(h2[j]);
        out[2 * j] = f.x;
        out[2 * j + 1] = f.y;
    }
}

// Vectorized warp attention for a prompt row: one warp per (row, head), each lane holds 8 contiguous values so
// K and V loads are single 16-byte accesses (head_dim 256), two keys unrolled to overlap dot and softmax.
template <bool DENSE>
__device__ __forceinline__ void attend_row_impl(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                                const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel,
                                                int sel_stride, int top_k, long long pos, int rows, int n_head,
                                                int head_dim, float scale, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    if (t >= rows || h >= n_head) return;
    const size_t dim = (size_t) head_dim;
    float qv[8];
    const float* qrow = q + ((size_t) t * n_head + (size_t) h) * dim + lane * 8;
    const float4 qa = *reinterpret_cast<const float4*>(qrow);
    const float4 qb = *reinterpret_cast<const float4*>(qrow + 4);
    qv[0] = qa.x; qv[1] = qa.y; qv[2] = qa.z; qv[3] = qa.w;
    qv[4] = qb.x; qv[5] = qb.y; qv[6] = qb.z; qv[7] = qb.w;
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const long long n_keys = DENSE ? (pos + t + 1) : (long long) top_k;
    const int32_t* srow = DENSE ? nullptr : sel + (size_t) t * (size_t) sel_stride;
    const __half* kh = reinterpret_cast<const __half*>(kc);
    const __half* vh = reinterpret_cast<const __half*>(vc);
    const long long at = pos + t;
    auto one = [&](long long key) {
        if (key < 0 || (!DENSE && key > at)) return;
        float xv[8], vv[8];
        load_half8(kh + (size_t) key * dim + lane * 8, xv);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d += qv[j] * xv[j];
        d = warp_sum(d) * scale;
        const float mn = fmaxf(m, d);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p = __expf(d - mn);
        l = l * alpha + p;
        m = mn;
        load_half8(vh + (size_t) key * dim + lane * 8, vv);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p * vv[j];
    };
    long long kk = 0;
    for (; kk + 1 < n_keys; kk += 2) {
        const long long k0 = DENSE ? kk : (long long) srow[kk];
        const long long k1 = DENSE ? kk + 1 : (long long) srow[kk + 1];
        const bool ok0 = k0 >= 0 && (DENSE || k0 <= at);
        const bool ok1 = k1 >= 0 && (DENSE || k1 <= at);
        if (!ok0 || !ok1) {
            if (ok0) one(k0);
            if (ok1) one(k1);
            continue;
        }
        float x0[8], x1[8];
        load_half8(kh + (size_t) k0 * dim + lane * 8, x0);
        load_half8(kh + (size_t) k1 * dim + lane * 8, x1);
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0 += qv[j] * x0[j];
            d1 += qv[j] * x1[j];
        }
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o, kWarp);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o, kWarp);
        }
        d0 *= scale;
        d1 *= scale;
        const float mn = fmaxf(m, fmaxf(d0, d1));
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p0 = __expf(d0 - mn), p1 = __expf(d1 - mn);
        l = l * alpha + p0 + p1;
        m = mn;
        float v0[8], v1[8];
        load_half8(vh + (size_t) k0 * dim + lane * 8, v0);
        load_half8(vh + (size_t) k1 * dim + lane * 8, v1);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p0 * v0[j] + p1 * v1[j];
    }
    if (kk < n_keys) {
        const long long key = DENSE ? kk : (long long) srow[kk];
        one(key);
    }
    float* orow = out + ((size_t) t * n_head + (size_t) h) * dim + lane * 8;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    *reinterpret_cast<float4*>(orow) = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
    *reinterpret_cast<float4*>(orow + 4) = make_float4(acc[4] * inv, acc[5] * inv, acc[6] * inv, acc[7] * inv);
}

__global__ void attend_kernel_dense(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel,
                                    int sel_stride, int top_k, long long pos, int rows, int n_head, int head_dim,
                                    float scale, float* out) {
    attend_row_impl<true>(q, kc, vc, sel, sel_stride, top_k, pos, rows, n_head, head_dim, scale, out);
}
__global__ void attend_kernel_sparse(const float* q, const uint16_t* kc, const uint16_t* vc, const int32_t* sel,
                                     int sel_stride, int top_k, long long pos, int rows, int n_head, int head_dim,
                                     float scale, float* out) {
    attend_row_impl<false>(q, kc, vc, sel, sel_stride, top_k, pos, rows, n_head, head_dim, scale, out);
}

// Generic head_dim (multiple of 32, up to 256): lane reads strided values.
__global__ void attend_kernel_generic(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                      const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel, int sel_stride,
                                      int top_k, int dense_rows, long long pos, int rows, int n_head, int head_dim,
                                      float scale, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    if (t >= rows || h >= n_head) return;
    const int per = head_dim / kWarp;
    float qv[8];
    const float* qrow = q + ((size_t) t * n_head + (size_t) h) * (size_t) head_dim;
#pragma unroll
    for (int k = 0; k < 8; ++k) qv[k] = 0.0f;
    for (int k = 0; k < per; ++k) qv[k] = qrow[lane + k * kWarp];
    float m = -INFINITY, l = 0.0f;
    float acc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
    const bool dense = t < dense_rows;
    const long long n_keys = dense ? (pos + t + 1) : (long long) top_k;
    const int32_t* srow = dense ? nullptr : sel + (size_t) t * (size_t) sel_stride;
    for (long long kk = 0; kk < n_keys; ++kk) {
        const long long key = dense ? kk : (long long) srow[kk];
        if (key < 0 || key > pos + t) continue;
        const __half* kh = reinterpret_cast<const __half*>(kc) + (size_t) key * (size_t) head_dim;
        const __half* vh = reinterpret_cast<const __half*>(vc) + (size_t) key * (size_t) head_dim;
        float dot = 0.0f;
        for (int k = 0; k < per; ++k) dot += qv[k] * __half2float(kh[lane + k * kWarp]);
        dot = warp_sum(dot) * scale;
        const float mn = fmaxf(m, dot);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p = __expf(dot - mn);
        l = l * alpha + p;
        m = mn;
        for (int k = 0; k < per; ++k)
            acc[k] = acc[k] * alpha + p * __half2float(vh[lane + k * kWarp]);
    }
    float* orow = out + ((size_t) t * n_head + (size_t) h) * (size_t) head_dim;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    for (int k = 0; k < per; ++k) orow[lane + k * kWarp] = acc[k] * inv;
}

// Split-K attention for a single decode row: one warp per (head, split), then combine partial softmax statistics
// per head.  head_dim is 256 (8 contiguous values a lane).
constexpr int kAttSplits = 32;

__global__ void __launch_bounds__(kWarp)
attend_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                    const int32_t* __restrict__ sel, int n_keys, int dense, long long pos, int n_head, float scale,
                    int n_splits, int per_split, float* __restrict__ pm, float* __restrict__ pl,
                    float* __restrict__ pacc) {
    const int h = (int) blockIdx.y;
    const int s = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    if (h >= n_head) return;
    const size_t dim = 256;
    const float* qrow = q + (size_t) h * dim + lane * 8;
    const float4 qa = *reinterpret_cast<const float4*>(qrow);
    const float4 qb = *reinterpret_cast<const float4*>(qrow + 4);
    float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    const __half* kh = reinterpret_cast<const __half*>(kc);
    const __half* vh = reinterpret_cast<const __half*>(vc);
    const int first = s * per_split;
    const int last = min(first + per_split, n_keys);
    auto one = [&](long long key) {
        if (key < 0 || (!dense && key > pos)) return;
        float xv[8], vv[8];
        load_half8(kh + (size_t) key * dim + lane * 8, xv);
        float d = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) d += qv[j] * xv[j];
        d = warp_sum(d) * scale;
        const float mn = fmaxf(m, d);
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p = __expf(d - mn);
        l = l * alpha + p;
        m = mn;
        load_half8(vh + (size_t) key * dim + lane * 8, vv);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p * vv[j];
    };
    int kk = first;
    for (; kk + 1 < last; kk += 2) {
        const long long k0 = dense ? kk : (long long) sel[kk];
        const long long k1 = dense ? kk + 1 : (long long) sel[kk + 1];
        const bool ok0 = k0 >= 0 && (dense || k0 <= pos);
        const bool ok1 = k1 >= 0 && (dense || k1 <= pos);
        if (!ok0 || !ok1) {
            if (ok0) one(k0);
            if (ok1) one(k1);
            continue;
        }
        float x0[8], x1[8];
        load_half8(kh + (size_t) k0 * dim + lane * 8, x0);
        load_half8(kh + (size_t) k1 * dim + lane * 8, x1);
        float d0 = 0.0f, d1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            d0 += qv[j] * x0[j];
            d1 += qv[j] * x1[j];
        }
#pragma unroll
        for (int o = kWarp / 2; o > 0; o >>= 1) {
            d0 += __shfl_xor_sync(0xffffffffu, d0, o, kWarp);
            d1 += __shfl_xor_sync(0xffffffffu, d1, o, kWarp);
        }
        d0 *= scale;
        d1 *= scale;
        const float mn = fmaxf(m, fmaxf(d0, d1));
        const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
        const float p0 = __expf(d0 - mn), p1 = __expf(d1 - mn);
        l = l * alpha + p0 + p1;
        m = mn;
        float v0[8], v1[8];
        load_half8(vh + (size_t) k0 * dim + lane * 8, v0);
        load_half8(vh + (size_t) k1 * dim + lane * 8, v1);
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p0 * v0[j] + p1 * v1[j];
    }
    if (kk < last) {
        const long long key = dense ? kk : (long long) sel[kk];
        if (key >= 0 && (dense || key <= pos)) one(key);
    }
    const int idx = h * n_splits + s;
    if (lane == 0) {
        pm[idx] = m;
        pl[idx] = l;
    }
    float* dst = pacc + (size_t) idx * dim + lane * 8;
    *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

__global__ void attend_split_combine_kernel(const float* __restrict__ pm, const float* __restrict__ pl,
                                            const float* __restrict__ pacc, int n_head, int n_splits, int dim,
                                            float* __restrict__ out, void* __restrict__ out_q8) {
    const int h = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int d = (int) threadIdx.x;
    const int row_h = t * n_head + h;
    __shared__ float w[64];
    __shared__ float inv_l;
    if (threadIdx.x == 0) {
        float mx = -INFINITY;
        for (int s = 0; s < n_splits; ++s) mx = fmaxf(mx, pm[row_h * n_splits + s]);
        float L = 0.0f;
        for (int s = 0; s < n_splits; ++s) {
            const float ms = pm[row_h * n_splits + s];
            const float ws = (ms == -INFINITY || mx == -INFINITY) ? 0.0f : __expf(ms - mx);
            w[s] = ws;
            L += ws * pl[row_h * n_splits + s];
        }
        inv_l = L > 0.0f ? 1.0f / L : 0.0f;
    }
    __syncthreads();
    if (d < dim) {
        float sum = 0.0f;
        for (int s = 0; s < n_splits; ++s)
            sum += w[s] * pacc[((size_t) row_h * n_splits + s) * (size_t) dim + d];
        const float val = sum * inv_l;
        const int gidx = row_h * dim + d;
        out[(size_t) gidx] = val;
        if (out_q8) q81_store(val, gidx, out_q8);
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ unsigned nemo_smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void nemo_cp_async_16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(nemo_smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void nemo_cp_async_16_z(void* dst, const void* src, int src_size) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(nemo_smem_addr(dst)), "l"(src), "r"(src_size));
}
__device__ __forceinline__ void nemo_cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N>
__device__ __forceinline__ void nemo_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void nemo_ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void nemo_ldsm_x2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void nemo_ldsm_x2_trans(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void nemo_mma_f16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                             unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

static bool nemo_device_is_sm80() {
#if !defined(__HIPCC__)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    static std::atomic<int> sm_cache[64];
    int major = sm_cache[dev].load(std::memory_order_relaxed);
    if (major == 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        major = attr > 0 ? attr : -1;
        sm_cache[dev].store(major, std::memory_order_relaxed);
    }
    return major >= 8;
#else
    return false;
#endif
}

// Shared-KV batched Split-K MQA attention for head_dim=256, n_head=16 (dense causal):
// 16 warps (512 threads) = 1 warp per query head; all 16 heads and NT tokens (1 or 2) share one 16-key FP16 K/V
// tile in shared memory (reads K/V once per split instead of 16 * rows times). Uses SM80+ cp.async double-buffering
// on NVIDIA Ampere+ and portable synchronous uint4 loads on HIP / pre-SM80.
template <int NT>
__global__ void __launch_bounds__(512)
attend_mqa_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,
                        long long pos, int rows, float scale, int n_splits, int per_split,
                        float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    const int s = (int) blockIdx.x;
    const int t_base = (int) blockIdx.y * NT;
    const int h = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int max_keys = (int) (pos + rows);
    const int first = s * per_split;
    const int last = min(first + per_split, max_keys);

    float qv[NT][8];
    float m[NT], l[NT];
    float acc[NT][8];
#pragma unroll
    for (int it = 0; it < NT; ++it) {
        m[it] = -INFINITY;
        l[it] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) acc[it][j] = 0.0f;
        const int t = t_base + it;
        if (t < rows) {
            const float* qrow = q + ((size_t) t * 16u + (size_t) h) * 256u + (size_t) lane * 8u;
            const float4 qa = *reinterpret_cast<const float4*>(qrow);
            const float4 qb = *reinterpret_cast<const float4*>(qrow + 4);
            qv[it][0] = qa.x; qv[it][1] = qa.y; qv[it][2] = qa.z; qv[it][3] = qa.w;
            qv[it][4] = qb.x; qv[it][5] = qb.y; qv[it][6] = qb.z; qv[it][7] = qb.w;
        }
    }

    const uint4* k4 = reinterpret_cast<const uint4*>(kc);
    const uint4* v4 = reinterpret_cast<const uint4*>(vc);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sh_k[2][16][32];
    __shared__ uint4 sh_v[2][16][32];
    int stage = 0;
    if (first < last) {
        const int cnt0 = min(16, last - first);
        if (h < cnt0) {
            const size_t row_off = (size_t) (first + h) * 32u + (size_t) lane;
            nemo_cp_async_16(&sh_k[0][h][lane], k4 + row_off);
            nemo_cp_async_16(&sh_v[0][h][lane], v4 + row_off);
        }
        nemo_cp_async_commit();
    }
    for (int k0 = first; k0 < last; k0 += 16) {
        const int cnt = min(16, last - k0);
        const int next_k0 = k0 + 16;
        const int next_stage = stage ^ 1;
        if (next_k0 < last) {
            const int ncnt = min(16, last - next_k0);
            if (h < ncnt) {
                const size_t row_off = (size_t) (next_k0 + h) * 32u + (size_t) lane;
                nemo_cp_async_16(&sh_k[next_stage][h][lane], k4 + row_off);
                nemo_cp_async_16(&sh_v[next_stage][h][lane], v4 + row_off);
            }
            nemo_cp_async_commit();
            nemo_cp_async_wait<1>();
        } else {
            nemo_cp_async_wait<0>();
        }
        __syncthreads();
        for (int kk = 0; kk < cnt; ++kk) {
            const long long key = (long long) (k0 + kk);
            const uint4 ku = sh_k[stage][kk][lane];
            const __half2* kh2 = reinterpret_cast<const __half2*>(&ku);
            float xv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(kh2[j]);
                xv[2 * j] = f.x;
                xv[2 * j + 1] = f.y;
            }
            const uint4 vu = sh_v[stage][kk][lane];
            const __half2* vh2 = reinterpret_cast<const __half2*>(&vu);
            float vv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(vh2[j]);
                vv[2 * j] = f.x;
                vv[2 * j + 1] = f.y;
            }
#pragma unroll
            for (int it = 0; it < NT; ++it) {
                const int t = t_base + it;
                if (t < rows && key <= pos + t) {
                    float d = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) d += qv[it][j] * xv[j];
                    d = warp_sum(d) * scale;
                    const float mn = fmaxf(m[it], d);
                    const float alpha = (m[it] == -INFINITY) ? 0.0f : __expf(m[it] - mn);
                    const float p = __expf(d - mn);
                    l[it] = l[it] * alpha + p;
                    m[it] = mn;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[it][j] = acc[it][j] * alpha + p * vv[j];
                }
            }
        }
        __syncthreads();
        stage = next_stage;
    }
#else
    __shared__ uint4 sh_k[16][32];
    __shared__ uint4 sh_v[16][32];
    for (int k0 = first; k0 < last; k0 += 16) {
        const int cnt = min(16, last - k0);
        if (h < cnt) {
            const size_t row_off = (size_t) (k0 + h) * 32u + (size_t) lane;
            sh_k[h][lane] = k4[row_off];
            sh_v[h][lane] = v4[row_off];
        }
        __syncthreads();
        for (int kk = 0; kk < cnt; ++kk) {
            const long long key = (long long) (k0 + kk);
            const uint4 ku = sh_k[kk][lane];
            const __half2* kh2 = reinterpret_cast<const __half2*>(&ku);
            float xv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(kh2[j]);
                xv[2 * j] = f.x;
                xv[2 * j + 1] = f.y;
            }
            const uint4 vu = sh_v[kk][lane];
            const __half2* vh2 = reinterpret_cast<const __half2*>(&vu);
            float vv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(vh2[j]);
                vv[2 * j] = f.x;
                vv[2 * j + 1] = f.y;
            }
#pragma unroll
            for (int it = 0; it < NT; ++it) {
                const int t = t_base + it;
                if (t < rows && key <= pos + t) {
                    float d = 0.0f;
#pragma unroll
                    for (int j = 0; j < 8; ++j) d += qv[it][j] * xv[j];
                    d = warp_sum(d) * scale;
                    const float mn = fmaxf(m[it], d);
                    const float alpha = (m[it] == -INFINITY) ? 0.0f : __expf(m[it] - mn);
                    const float p = __expf(d - mn);
                    l[it] = l[it] * alpha + p;
                    m[it] = mn;
#pragma unroll
                    for (int j = 0; j < 8; ++j) acc[it][j] = acc[it][j] * alpha + p * vv[j];
                }
            }
        }
        __syncthreads();
    }
#endif

#pragma unroll
    for (int it = 0; it < NT; ++it) {
        const int t = t_base + it;
        if (t < rows) {
            const int idx = (t * 16 + h) * n_splits + s;
            if (lane == 0) {
                pm[idx] = m[it];
                pl[idx] = l[it];
            }
            float* dst = pacc + (size_t) idx * 256u + (size_t) lane * 8u;
            *reinterpret_cast<float4*>(dst) = make_float4(acc[it][0], acc[it][1], acc[it][2], acc[it][3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[it][4], acc[it][5], acc[it][6], acc[it][7]);
        }
    }
}

// Shared-KV batched Split-K MQA attention for sparse top-K verify/decode (head_dim=256, n_head=16, rows=1..16):
// all 16 query heads of token t share the same 1 KV head and sel[t] indices (16x VRAM bandwidth reduction + full SM
// occupancy, with SM80+ cp.async double-buffering on NVIDIA Ampere+).
__global__ void __launch_bounds__(512)
attend_mqa_sparse_split_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                               const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel, int sel_stride,
                               int top_k, long long pos, float scale, int n_splits, int per_split,
                               float* __restrict__ pm, float* __restrict__ pl, float* __restrict__ pacc) {
    const int s = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int h = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const long long at = pos + t;
    const int32_t* srow = sel + (size_t) t * (size_t) sel_stride;
    const int first = s * per_split;
    const int last = min(first + per_split, top_k);

    const float* qrow = q + ((size_t) t * 16u + (size_t) h) * 256u + (size_t) lane * 8u;
    const float4 qa = *reinterpret_cast<const float4*>(qrow);
    const float4 qb = *reinterpret_cast<const float4*>(qrow + 4);
    float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint4* k4 = reinterpret_cast<const uint4*>(kc);
    const uint4* v4 = reinterpret_cast<const uint4*>(vc);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sh_k[2][16][32];
    __shared__ uint4 sh_v[2][16][32];
    __shared__ uint8_t sh_ok[2][16];
    int stage = 0;
    if (first < last) {
        const int cnt0 = min(16, last - first);
        const long long key0 = h < cnt0 ? (long long) srow[first + h] : -1LL;
        const bool ok0 = key0 >= 0 && key0 <= at;
        if (lane == 0) sh_ok[0][h] = ok0 ? 1 : 0;
        if (ok0) {
            const size_t row_off = (size_t) key0 * 32u + (size_t) lane;
            nemo_cp_async_16(&sh_k[0][h][lane], k4 + row_off);
            nemo_cp_async_16(&sh_v[0][h][lane], v4 + row_off);
        }
        nemo_cp_async_commit();
    }
    for (int k0 = first; k0 < last; k0 += 16) {
        const int cnt = min(16, last - k0);
        const int next_k0 = k0 + 16;
        const int next_stage = stage ^ 1;
        if (next_k0 < last) {
            const int ncnt = min(16, last - next_k0);
            const long long nkey = h < ncnt ? (long long) srow[next_k0 + h] : -1LL;
            const bool nok = nkey >= 0 && nkey <= at;
            if (lane == 0) sh_ok[next_stage][h] = nok ? 1 : 0;
            if (nok) {
                const size_t row_off = (size_t) nkey * 32u + (size_t) lane;
                nemo_cp_async_16(&sh_k[next_stage][h][lane], k4 + row_off);
                nemo_cp_async_16(&sh_v[next_stage][h][lane], v4 + row_off);
            }
            nemo_cp_async_commit();
            nemo_cp_async_wait<1>();
        } else {
            nemo_cp_async_wait<0>();
        }
        __syncthreads();
        for (int kk = 0; kk < cnt; ++kk) {
            if (!sh_ok[stage][kk]) continue;
            const uint4 ku = sh_k[stage][kk][lane];
            const __half2* kh2 = reinterpret_cast<const __half2*>(&ku);
            float xv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(kh2[j]);
                xv[2 * j] = f.x;
                xv[2 * j + 1] = f.y;
            }
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += qv[j] * xv[j];
            d = warp_sum(d) * scale;
            const float mn = fmaxf(m, d);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
            const float p = __expf(d - mn);
            l = l * alpha + p;
            m = mn;
            const uint4 vu = sh_v[stage][kk][lane];
            const __half2* vh2 = reinterpret_cast<const __half2*>(&vu);
            float vv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(vh2[j]);
                vv[2 * j] = f.x;
                vv[2 * j + 1] = f.y;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p * vv[j];
        }
        __syncthreads();
        stage = next_stage;
    }
#else
    __shared__ uint4 sh_k[16][32];
    __shared__ uint4 sh_v[16][32];
    __shared__ uint8_t sh_ok[16];
    for (int k0 = first; k0 < last; k0 += 16) {
        const int cnt = min(16, last - k0);
        const long long key = h < cnt ? (long long) srow[k0 + h] : -1LL;
        const bool ok = key >= 0 && key <= at;
        if (lane == 0) sh_ok[h] = ok ? 1 : 0;
        if (ok) {
            const size_t row_off = (size_t) key * 32u + (size_t) lane;
            sh_k[h][lane] = k4[row_off];
            sh_v[h][lane] = v4[row_off];
        }
        __syncthreads();
        for (int kk = 0; kk < cnt; ++kk) {
            if (!sh_ok[kk]) continue;
            const uint4 ku = sh_k[kk][lane];
            const __half2* kh2 = reinterpret_cast<const __half2*>(&ku);
            float xv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(kh2[j]);
                xv[2 * j] = f.x;
                xv[2 * j + 1] = f.y;
            }
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += qv[j] * xv[j];
            d = warp_sum(d) * scale;
            const float mn = fmaxf(m, d);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
            const float p = __expf(d - mn);
            l = l * alpha + p;
            m = mn;
            const uint4 vu = sh_v[kk][lane];
            const __half2* vh2 = reinterpret_cast<const __half2*>(&vu);
            float vv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(vh2[j]);
                vv[2 * j] = f.x;
                vv[2 * j + 1] = f.y;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p * vv[j];
        }
        __syncthreads();
    }
#endif

    const int idx = (t * 16 + h) * n_splits + s;
    if (lane == 0) {
        pm[idx] = m;
        pl[idx] = l;
    }
    float* dst = pacc + (size_t) idx * 256u + (size_t) lane * 8u;
    *reinterpret_cast<float4*>(dst) = make_float4(acc[0], acc[1], acc[2], acc[3]);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4], acc[5], acc[6], acc[7]);
}

// Portable Shared-KV sparse MQA prefill kernel (head_dim=256, n_head=16, 1 block per token, 16 warps = 1 warp/head):
// loads each selected K/V row ONCE into shared memory across all 16 query heads (16x VRAM bandwidth reduction vs
// attend_kernel_sparse). Works on HIP, pre-SM80 CUDA, and as fallback when STRATA_NEMO_SPARSE_TC=0.
__global__ void __launch_bounds__(512)
attend_mqa_sparse_shared_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                                const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel, int sel_stride,
                                int top_k, long long pos, float scale, float* __restrict__ out) {
    __shared__ uint4 sh_k[16][32];
    __shared__ uint4 sh_v[16][32];
    __shared__ uint8_t sh_ok[16];
    const int t = (int) blockIdx.x;
    const int h = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const long long at = pos + t;
    const int32_t* srow = sel + (size_t) t * (size_t) sel_stride;

    const float* qrow = q + ((size_t) t * 16u + (size_t) h) * 256u + (size_t) lane * 8u;
    const float4 qa = *reinterpret_cast<const float4*>(qrow);
    const float4 qb = *reinterpret_cast<const float4*>(qrow + 4);
    float qv[8] = {qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w};
    float m = -INFINITY, l = 0.0f;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};

    const uint4* k4 = reinterpret_cast<const uint4*>(kc);
    const uint4* v4 = reinterpret_cast<const uint4*>(vc);
    for (int k0 = 0; k0 < top_k; k0 += 16) {
        const int cnt = min(16, top_k - k0);
        const long long key = h < cnt ? (long long) srow[k0 + h] : -1LL;
        const bool ok = key >= 0 && key <= at;
        if (lane == 0) sh_ok[h] = ok ? 1 : 0;
        if (ok) {
            const size_t row_off = (size_t) key * 32u + (size_t) lane;
            sh_k[h][lane] = k4[row_off];
            sh_v[h][lane] = v4[row_off];
        }
        __syncthreads();
        for (int kk = 0; kk < cnt; ++kk) {
            if (!sh_ok[kk]) continue;
            const uint4 ku = sh_k[kk][lane];
            const __half2* kh2 = reinterpret_cast<const __half2*>(&ku);
            float xv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(kh2[j]);
                xv[2 * j] = f.x;
                xv[2 * j + 1] = f.y;
            }
            float d = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) d += qv[j] * xv[j];
            d = warp_sum(d) * scale;
            const float mn = fmaxf(m, d);
            const float alpha = (m == -INFINITY) ? 0.0f : __expf(m - mn);
            const float p = __expf(d - mn);
            l = l * alpha + p;
            m = mn;
            const uint4 vu = sh_v[kk][lane];
            const __half2* vh2 = reinterpret_cast<const __half2*>(&vu);
            float vv[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __half22float2(vh2[j]);
                vv[2 * j] = f.x;
                vv[2 * j + 1] = f.y;
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[j] = acc[j] * alpha + p * vv[j];
        }
        __syncthreads();
    }
    const float inv = l > 0.0f ? (1.0f / l) : 0.0f;
    float* dst = out + ((size_t) t * 16u + (size_t) h) * 256u + (size_t) lane * 8u;
    *reinterpret_cast<float4*>(dst) = make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv);
    *reinterpret_cast<float4*>(dst + 4) = make_float4(acc[4] * inv, acc[5] * inv, acc[6] * inv, acc[7] * inv);
}

// NVIDIA SM80+ Tensor Core Flash Sparse MQA prefill kernel (head_dim=256, n_head=16, 4 warps = 128 threads, 1 block
// per token): shares each 16-key FP16 K/V tile across all 16 query heads using 2-stage cp.async double-buffering +
// XOR-swizzled shared memory + mma.sync.aligned.m16n8k16 for both Q@K^T and P@V with online FP32 softmax.
__global__ void __launch_bounds__(128)
attend_mqa_sparse_tc_kernel(const float* __restrict__ q, const uint16_t* __restrict__ kc,
                            const uint16_t* __restrict__ vc, const int32_t* __restrict__ sel, int sel_stride,
                            int top_k, long long pos, float scale, float* __restrict__ out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ uint4 sh_q[16][32];
    __shared__ uint4 sh_k[2][16][32];
    __shared__ uint4 sh_v[2][16][32];
    __shared__ float sh_s0[16][16];
    __shared__ float sh_s1[16][16];
    __shared__ __half sh_p[16][16];
    __shared__ uint8_t sh_ok[2][16];
    __shared__ float sh_m[16];
    __shared__ float sh_l[16];
    __shared__ float sh_alpha[16];

    const int t = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const long long at = pos + t;
    const int32_t* srow = sel + (size_t) t * (size_t) sel_stride;

    // Load Q[16][256] FP32 -> FP16 into XOR-swizzled shared memory.
    const float* qt = q + (size_t) t * (16u * 256u);
    for (int i = tid; i < 16 * 32; i += 128) {
        const int r = i >> 5;
        const int c8 = i & 31;
        const float* qr = qt + (size_t) r * 256u + (size_t) c8 * 8u;
        const float4 a = *reinterpret_cast<const float4*>(qr);
        const float4 b = *reinterpret_cast<const float4*>(qr + 4);
        uint4 pack;
        __half2* ph = reinterpret_cast<__half2*>(&pack);
        ph[0] = __floats2half2_rn(a.x, a.y);
        ph[1] = __floats2half2_rn(a.z, a.w);
        ph[2] = __floats2half2_rn(b.x, b.y);
        ph[3] = __floats2half2_rn(b.z, b.w);
        sh_q[r][c8 ^ (r & 7)] = pack;
    }
    if (tid < 16) {
        sh_m[tid] = -1e30f;
        sh_l[tid] = 0.0f;
    }

    float o_acc[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        o_acc[j][0] = 0.0f;
        o_acc[j][1] = 0.0f;
        o_acc[j][2] = 0.0f;
        o_acc[j][3] = 0.0f;
    }

    const uint4* k4 = reinterpret_cast<const uint4*>(kc);
    const uint4* v4 = reinterpret_cast<const uint4*>(vc);
    auto issue_stage = [&](int stg, int k_start) {
        const int cnt = min(16, top_k - k_start);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int r = warp * 4 + u;
            const long long key = (r < cnt) ? (long long) srow[k_start + r] : -1LL;
            const bool ok = key >= 0 && key <= at;
            if (lane == 0) sh_ok[stg][r] = ok ? 1 : 0;
            const size_t row_off = ok ? ((size_t) key * 32u + (size_t) lane) : 0u;
            const int swz = lane ^ (r & 7);
            const int sz = ok ? 16 : 0;
            nemo_cp_async_16_z(&sh_k[stg][r][swz], k4 + row_off, sz);
            nemo_cp_async_16_z(&sh_v[stg][r][swz], v4 + row_off, sz);
        }
        nemo_cp_async_commit();
    };

    int stage = 0;
    if (top_k > 0) issue_stage(0, 0);

    const int k_half = warp >> 1;
    const int n_half = warp & 1;
    const int ar = lane & 15;
    const int ac8_off = lane >> 4;
    const int br = n_half * 8 + (lane & 7);
    const int bc8_off = (lane >> 3) & 1;
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c_in_tile = (lane & 3) * 2;
    const int sm_h = tid >> 3;
    const int sm_g = tid & 7;

    for (int k0 = 0; k0 < top_k; k0 += 16) {
        const int next_k0 = k0 + 16;
        const int next_stage = stage ^ 1;
        if (next_k0 < top_k) {
            issue_stage(next_stage, next_k0);
            nemo_cp_async_wait<1>();
        } else {
            nemo_cp_async_wait<0>();
        }
        __syncthreads();

        // 1) Q[16, 256] @ K[16, 256]^T using 4 warps (split-K=2 x split-N=2).
        float s_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            const int c8_base = k_half * 16 + kk * 2;
            unsigned a0, a1, a2, a3, b0, b1;
            nemo_ldsm_x4(a0, a1, a2, a3, nemo_smem_addr(&sh_q[ar][(c8_base + ac8_off) ^ (ar & 7)]));
            nemo_ldsm_x2(b0, b1, nemo_smem_addr(&sh_k[stage][br][(c8_base + bc8_off) ^ (br & 7)]));
            nemo_mma_f16(s_acc, a0, a1, a2, a3, b0, b1);
        }
        float (*sh_s)[16] = (k_half == 0) ? sh_s0 : sh_s1;
        const int sc0 = n_half * 8 + c_in_tile;
        sh_s[r0][sc0] = s_acc[0];
        sh_s[r0][sc0 + 1] = s_acc[1];
        sh_s[r1][sc0] = s_acc[2];
        sh_s[r1][sc0 + 1] = s_acc[3];
        __syncthreads();

        // 2) Online FP32 softmax across 16 heads x 16 keys (8 lanes/head inside one warp).
        const int ka = sm_g;
        const int kb = sm_g + 8;
        const bool oka = sh_ok[stage][ka] != 0;
        const bool okb = sh_ok[stage][kb] != 0;
        const float sa = oka ? (sh_s0[sm_h][ka] + sh_s1[sm_h][ka]) * scale : -1e30f;
        const float sb = okb ? (sh_s0[sm_h][kb] + sh_s1[sm_h][kb]) * scale : -1e30f;
        float tmax = fmaxf(sa, sb);
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 4));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 2));
        tmax = fmaxf(tmax, __shfl_xor_sync(0xffffffffu, tmax, 1));
        const float m_old = sh_m[sm_h];
        const float m_new = fmaxf(m_old, tmax);
        const float alpha = (m_old <= -1e29f) ? 0.0f : (tmax <= -1e29f ? 1.0f : __expf(m_old - m_new));
        const float pa = (oka && tmax > -1e29f) ? __expf(sa - m_new) : 0.0f;
        const float pb = (okb && tmax > -1e29f) ? __expf(sb - m_new) : 0.0f;
        float tsum = pa + pb;
        tsum += __shfl_xor_sync(0xffffffffu, tsum, 4);
        tsum += __shfl_xor_sync(0xffffffffu, tsum, 2);
        tsum += __shfl_xor_sync(0xffffffffu, tsum, 1);
        sh_p[sm_h][ka] = __float2half(pa);
        sh_p[sm_h][kb] = __float2half(pb);
        if (sm_g == 0) {
            sh_alpha[sm_h] = alpha;
            if (tmax > -1e29f) {
                sh_m[sm_h] = m_new;
                sh_l[sm_h] = sh_l[sm_h] * alpha + tsum;
            }
        }
        __syncthreads();

        // 3) Rescale O and accumulate P[16, 16] @ V[16, 256] (64 output cols per warp).
        const float asc0 = sh_alpha[r0];
        const float asc1 = sh_alpha[r1];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            o_acc[j][0] *= asc0;
            o_acc[j][1] *= asc0;
            o_acc[j][2] *= asc1;
            o_acc[j][3] *= asc1;
        }
        unsigned p0, p1, p2, p3;
        nemo_ldsm_x4(p0, p1, p2, p3, nemo_smem_addr(&sh_p[ar][ac8_off * 8]));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int c8 = warp * 8 + j;
            unsigned v0, v1;
            nemo_ldsm_x2_trans(v0, v1, nemo_smem_addr(&sh_v[stage][ar][c8 ^ (ar & 7)]));
            nemo_mma_f16(o_acc[j], p0, p1, p2, p3, v0, v1);
        }
        __syncthreads();
        stage = next_stage;
    }

    const float inv0 = sh_l[r0] > 0.0f ? (1.0f / sh_l[r0]) : 0.0f;
    const float inv1 = sh_l[r1] > 0.0f ? (1.0f / sh_l[r1]) : 0.0f;
    float* o0 = out + ((size_t) t * 16u + (size_t) r0) * 256u;
    float* o1 = out + ((size_t) t * 16u + (size_t) r1) * 256u;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int col = warp * 64 + j * 8 + c_in_tile;
        o0[col] = o_acc[j][0] * inv0;
        o0[col + 1] = o_acc[j][1] * inv0;
        o1[col] = o_acc[j][2] * inv1;
        o1[col + 1] = o_acc[j][3] * inv1;
    }
#else
    (void) q; (void) kc; (void) vc; (void) sel; (void) sel_stride;
    (void) top_k; (void) pos; (void) scale; (void) out;
#endif
}

// NVIDIA SM80+ Tensor Core DSA 4-head indexer scorer (16 query rows = 4 tokens x 4 heads against 32 FP16 keys per
// block via mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32, reducing the 4 heads in-register via warp shuffles).
__global__ void __launch_bounds__(128)
idx_score4_tc_kernel(const float* __restrict__ q, const float* __restrict__ w, const uint16_t* __restrict__ keys,
                     float* __restrict__ score, int score_stride, int rows, long long pos, float wscale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __half sh_q[16][128];
    __shared__ __half sh_k[32][128];
    __shared__ float sh_w[16];
    const int p_base = (int) blockIdx.x * 32;
    const int tok_base = (int) blockIdx.y * 4;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int max_end = (int) (pos + rows);
    const int n_k = min(32, max_end - p_base);
    if (n_k <= 0) return;

    // Load up to 4 tokens x 4 heads = 16 rows of 128 floats -> FP16 into sh_q[16][128].
    for (int i = tid; i < 16 * 128; i += 128) {
        const int r = i >> 7;
        const int c = i & 127;
        const int tok = tok_base + (r >> 2);
        sh_q[r][c] = tok < rows ? __float2half_rn(q[(size_t) (tok * 4 + (r & 3)) * 128u + (size_t) c]) : __float2half(0.0f);
    }
    if (tid < 16) {
        const int tok = tok_base + (tid >> 2);
        sh_w[tid] = tok < rows ? (w[(size_t) tok * 4u + (size_t) (tid & 3)] * wscale) : 0.0f;
    }
    // Load up to 32 keys of 128 FP16 (256 bytes/key = 16 uint4s/key) into sh_k[32][128].
    const uint4* k4 = reinterpret_cast<const uint4*>(keys);
    uint4* sk4 = reinterpret_cast<uint4*>(&sh_k[0][0]);
    for (int i = tid; i < 32 * 16; i += 128) {
        const int r = i >> 4;
        const int c4 = i & 15;
        if (r < n_k) nemo_cp_async_16(sk4 + i, k4 + (size_t) (p_base + r) * 16u + (size_t) c4);
        else sk4[i] = make_uint4(0u, 0u, 0u, 0u);
    }
    nemo_cp_async_commit();
    nemo_cp_async_wait<0>();
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int k_row_base = warp * 8;
#pragma unroll
    for (int k = 0; k < 128; k += 16) {
        unsigned a[4], b[2];
        nemo_ldsm_x4(a[0], a[1], a[2], a[3], nemo_smem_addr(&sh_q[lane & 15][k + ((lane >> 4) * 8)]));
        nemo_ldsm_x2(b[0], b[1], nemo_smem_addr(&sh_k[k_row_base + (lane & 7)][k + (((lane >> 3) & 1) * 8)]));
        nemo_mma_f16(acc, a[0], a[1], a[2], a[3], b[0], b[1]);
    }
    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int col0 = (lane & 3) * 2;
    const float w0 = sh_w[r0];
    const float w1 = sh_w[r1];
    float v0 = fmaxf(acc[0], 0.0f) * w0;
    float v1 = fmaxf(acc[1], 0.0f) * w0;
    float v2 = fmaxf(acc[2], 0.0f) * w1;
    float v3 = fmaxf(acc[3], 0.0f) * w1;
    v0 += __shfl_xor_sync(0xffffffffu, v0, 4); v0 += __shfl_xor_sync(0xffffffffu, v0, 8);
    v1 += __shfl_xor_sync(0xffffffffu, v1, 4); v1 += __shfl_xor_sync(0xffffffffu, v1, 8);
    v2 += __shfl_xor_sync(0xffffffffu, v2, 4); v2 += __shfl_xor_sync(0xffffffffu, v2, 8);
    v3 += __shfl_xor_sync(0xffffffffu, v3, 4); v3 += __shfl_xor_sync(0xffffffffu, v3, 8);
    if ((r0 & 3) == 0) {
        const int tok0 = tok_base + (r0 >> 2);
        const int tok1 = tok_base + (r1 >> 2);
        const int p0 = p_base + k_row_base + col0;
        const int p1 = p0 + 1;
        if (tok0 < rows) {
            const int lim0 = (int) (pos + tok0 + 1);
            if (p0 < lim0) score[(size_t) tok0 * (size_t) score_stride + (size_t) p0] = v0;
            if (p1 < lim0) score[(size_t) tok0 * (size_t) score_stride + (size_t) p1] = v1;
        }
        if (tok1 < rows) {
            const int lim1 = (int) (pos + tok1 + 1);
            if (p0 < lim1) score[(size_t) tok1 * (size_t) score_stride + (size_t) p0] = v2;
            if (p1 < lim1) score[(size_t) tok1 * (size_t) score_stride + (size_t) p1] = v3;
        }
    }
#else
    (void) q; (void) w; (void) keys; (void) score; (void) score_stride; (void) rows; (void) pos; (void) wscale;
#endif
}

constexpr int kIdxTile = 32;

// One warp computes the combined 4-head score of keys from a shared 32-key tile: 4 groups of 8 lanes hold the four
// heads, each lane 16 of the 128 values, so all 32 lanes are busy (the generic kernel leaves 28 of 32 lanes idle).
__device__ __forceinline__ float idx4_key_dot(const float* __restrict__ q, float wh, const float4* __restrict__ key,
                                              int sub) {
    float d = 0.0f;
    const float4 a0 = key[0], a1 = key[1], a2 = key[2], a3 = key[3];
    d = q[0] * a0.x;  d += q[1] * a0.y;  d += q[2] * a0.z;  d += q[3] * a0.w;
    d += q[4] * a1.x; d += q[5] * a1.y; d += q[6] * a1.z; d += q[7] * a1.w;
    d += q[8] * a2.x; d += q[9] * a2.y; d += q[10] * a2.z; d += q[11] * a2.w;
    d += q[12] * a3.x; d += q[13] * a3.y; d += q[14] * a3.z; d += q[15] * a3.w;
    d += __shfl_xor_sync(0xffffffffu, d, 4, 8);
    d += __shfl_xor_sync(0xffffffffu, d, 2, 8);
    d += __shfl_xor_sync(0xffffffffu, d, 1, 8);
    float v = sub == 0 ? fmaxf(d, 0.0f) * wh : 0.0f;
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ void idx4_load_tile(float4* __restrict__ tile, const uint16_t* __restrict__ keys, int p0,
                                               int cnt, int tid, int stride) {
    const uint2* k2 = reinterpret_cast<const uint2*>(keys);
    for (int i = tid; i < cnt * 32; i += stride) {
        const uint2 v = k2[(size_t) p0 * 32 + (size_t) i];
        const __half2 h0 = *reinterpret_cast<const __half2*>(&v.x);
        const __half2 h1 = *reinterpret_cast<const __half2*>(&v.y);
        const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        tile[i] = make_float4(f0.x, f0.y, f1.x, f1.y);
    }
}

__global__ void idx_score4_prompt_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                         const uint16_t* __restrict__ keys, float* __restrict__ score,
                                         int score_stride, int rows, long long pos, float wscale) {
    __shared__ float4 tile[kIdxTile * 32];
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int warps = (int) blockDim.x >> 5;
    const int tok = (int) blockIdx.y * warps + warp;
    const int p0 = (int) blockIdx.x * kIdxTile;
    const int max_end = (int) (pos + rows);
    const int n = max_end - p0;
    if (n <= 0) return;
    const int cnt = n < kIdxTile ? n : kIdxTile;
    idx4_load_tile(tile, keys, p0, cnt, (int) threadIdx.x, (int) blockDim.x);
    __syncthreads();
    if (tok >= rows) return;
    const int grp = lane >> 3, sub = lane & 7;
    float qr[16];
    const float4* qv = reinterpret_cast<const float4*>(q + ((size_t) tok * 4 + (size_t) grp) * 128 + sub * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = qv[i];
        qr[4 * i] = v.x; qr[4 * i + 1] = v.y; qr[4 * i + 2] = v.z; qr[4 * i + 3] = v.w;
    }
    const float wh = w[(size_t) tok * 4 + (size_t) grp] * wscale;
    const int n_pool = (int) (pos + tok + 1) - p0;
    if (n_pool <= 0) return;
    float* out = score + (size_t) tok * (size_t) score_stride + p0;
    int j = 0;
    const int lim = n_pool < cnt ? n_pool : cnt;
    for (; j + 1 < lim; j += 2) {
        const float4* k0 = tile + j * 32 + sub * 4;
        const float4* k1 = tile + (j + 1) * 32 + sub * 4;
        const float s0 = idx4_key_dot(qr, wh, k0, sub);
        const float s1 = idx4_key_dot(qr, wh, k1, sub);
        if (lane == 0) {
            out[j] = s0;
            out[j + 1] = s1;
        }
    }
    if (j < lim) {
        const float s = idx4_key_dot(qr, wh, tile + j * 32 + sub * 4, sub);
        if (lane == 0) out[j] = s;
    }
}

__global__ void idx_score4_decode_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                         const uint16_t* __restrict__ keys, float* __restrict__ score, long long pos,
                                         float wscale) {
    __shared__ float4 tile[kIdxTile * 32];
    const int lane = (int) threadIdx.x & 31, warp = (int) threadIdx.x >> 5;
    const int p0 = (int) blockIdx.x * kIdxTile;
    const int remaining = (int) (pos + 1) - p0;
    if (remaining <= 0) return;
    const int cnt = remaining < kIdxTile ? remaining : kIdxTile;
    idx4_load_tile(tile, keys, p0, cnt, (int) threadIdx.x, (int) blockDim.x);
    __syncthreads();
    const int grp = lane >> 3, sub = lane & 7;
    float qr[16];
    const float4* qv = reinterpret_cast<const float4*>(q + (size_t) grp * 128 + sub * 16);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = qv[i];
        qr[4 * i] = v.x; qr[4 * i + 1] = v.y; qr[4 * i + 2] = v.z; qr[4 * i + 3] = v.w;
    }
    const float wh = w[grp] * wscale;
    for (int j = warp; j < cnt; j += 8) {
        const float s = idx4_key_dot(qr, wh, tile + j * 32 + sub * 4, sub);
        if (lane == 0) score[p0 + j] = s;
    }
}

__global__ void idx_score_f16_kernel(const float* __restrict__ q, const float* __restrict__ w,
                                     const uint16_t* __restrict__ keys, float* __restrict__ score, int score_stride,
                                     int dim, int n_head, long long pos, int rows, float wscale) {
    const int tok = (int) blockIdx.y;
    const int p = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (tok >= rows) return;
    const int n_pool = (int) (pos + tok + 1);
    if (p >= n_pool) return;
    const __half* kp = reinterpret_cast<const __half*>(keys + (size_t) p * (size_t) dim);
    float s = 0.0f;
    for (int h = 0; h < n_head; ++h) {
        const float* qr = q + ((size_t) tok * n_head + (size_t) h) * (size_t) dim;
        float d = 0.0f;
        for (int j = 0; j < dim; j += 8) {
            float kf[8];
            load_half8(kp + j, kf);
#pragma unroll
            for (int u = 0; u < 8 && j + u < dim; ++u) d += qr[j + u] * kf[u];
        }
        s += fmaxf(d, 0.0f) * w[(size_t) tok * n_head + (size_t) h] * wscale;
    }
    score[(size_t) tok * (size_t) score_stride + (size_t) p] = s;
}

__global__ void i8_quantize_q8_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, long long ld,
                                     long long rows, int K, uint8_t* __restrict__ q, float* __restrict__ d) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const float* src = x + (ids ? (long long) ids[row] : row) * ld;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nw = (int) (blockDim.x >> 5), nb = K / 32;
    for (int b = warp; b < nb; b += nw) {
        const float v = src[(size_t) b * 32 + (size_t) lane];
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale = amax / 127.0f;
        const float dhalf = __half2float(__float2half(scale));
        float code = 0.0f;
        if (amax != 0.0f) {
            code = nearbyintf(v * (127.0f / amax));
            code = fminf(127.0f, fmaxf(-127.0f, code));
        }
        q[(size_t) row * (size_t) K + (size_t) b * 32 + (size_t) lane] = (uint8_t) (int8_t) (int) code;
        if (lane == 0) d[(size_t) row * (size_t) nb + (size_t) b] = dhalf;
    }
}

__global__ void sqrelu_i8_quantize_q8_kernel(const float* __restrict__ x, long long rows, int K,
                                             uint8_t* __restrict__ q, float* __restrict__ d, float limit) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const float* src = x + row * (long long) K;
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int nw = (int) (blockDim.x >> 5), nb = K / 32;
    for (int b = warp; b < nb; b += nw) {
        const float xi = src[(size_t) b * 32 + (size_t) lane];
        float v = 0.0f;
        if (xi > 0.0f) {
            const float z = tanhf(xi / limit) * limit;
            v = z * z;
        }
        float amax = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float scale = amax / 127.0f;
        const float dhalf = __half2float(__float2half(scale));
        float code = 0.0f;
        if (amax != 0.0f) {
            code = nearbyintf(v * (127.0f / amax));
            code = fminf(127.0f, fmaxf(-127.0f, code));
        }
        q[(size_t) row * (size_t) K + (size_t) b * 32 + (size_t) lane] = (uint8_t) (int8_t) (int) code;
        if (lane == 0) d[(size_t) row * (size_t) nb + (size_t) b] = dhalf;
    }
}

__global__ void gqa_reduce_kernel(const float* __restrict__ delta, const int32_t* __restrict__ tok_off,
                                  const int32_t* __restrict__ idx, const float* __restrict__ w, int n_tokens,
                                  int latent, float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    if (t >= n_tokens) return;
    const int b = tok_off[t], e = tok_off[t + 1];
    if (b >= e) return;
    for (int d = (int) threadIdx.x; d < latent; d += (int) blockDim.x) {
        float s = 0.0f;
        for (int i = b; i < e; ++i) s += w[i] * delta[(size_t) idx[i] * (size_t) latent + (size_t) d];
        out[(size_t) t * (size_t) latent + (size_t) d] += s;
    }
}


// ---- decode fusions -------------------------------------------------------
__global__ void gdp_conv3_silu_kernel(const float* __restrict__ qx, const float* __restrict__ kx,
                                      const float* __restrict__ vx, float* __restrict__ qs,
                                      float* __restrict__ ks, float* __restrict__ vs,
                                      const float* __restrict__ qw, const float* __restrict__ kw,
                                      const float* __restrict__ vw, float* __restrict__ qo,
                                      float* __restrict__ ko, float* __restrict__ vo, int qch, int kch, int vch) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const float *x, *w;
    float *st, *out;
    int ch;
    if (c < qch) {
        ch = c;
        x = qx + c;
        st = qs + (size_t) c * 3;
        w = qw + (size_t) c * 4;
        out = qo + c;
    } else if (c < qch + kch) {
        ch = c - qch;
        x = kx + ch;
        st = ks + (size_t) ch * 3;
        w = kw + (size_t) ch * 4;
        out = ko + ch;
    } else if (c < qch + kch + vch) {
        ch = c - qch - kch;
        x = vx + ch;
        st = vs + (size_t) ch * 3;
        w = vw + (size_t) ch * 4;
        out = vo + ch;
    } else {
        return;
    }
    (void) ch;
    const float s0 = st[0], s1 = st[1], s2 = st[2], v = *x;
    const float y = s0 * w[0] + s1 * w[1] + s2 * w[2] + v * w[3];
    st[0] = s1;
    st[1] = s2;
    st[2] = v;
    *out = y * (1.0f / (1.0f + expf(-y)));
}

__global__ void gdp_conv3_silu_batch_kernel(const float* __restrict__ qx, const float* __restrict__ kx,
                                            const float* __restrict__ vx, float* __restrict__ qs,
                                            float* __restrict__ ks, float* __restrict__ vs,
                                            const float* __restrict__ qw, const float* __restrict__ kw,
                                            const float* __restrict__ vw, float* __restrict__ qo,
                                            float* __restrict__ ko, float* __restrict__ vo, int qch, int kch, int vch,
                                            int rows, void* __restrict__ snap_q, void* __restrict__ snap_k,
                                            void* __restrict__ snap_v, size_t snap_stride, unsigned snaps, int snap_fmt,
                                            uint32_t* __restrict__ snap_ovf, float* __restrict__ ro_raw_out) {
    const int c = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int total = qch + kch + vch;
    if (c >= total) return;
    const float *x, *w;
    float *st, *out;
    void* snap;
    int ch, stride;
    if (c < qch) {
        ch = c;
        stride = qch;
        x = qx;
        st = qs + (size_t) ch * 3;
        w = qw + (size_t) ch * 4;
        out = qo;
        snap = snap_q;
    } else if (c < qch + kch) {
        ch = c - qch;
        stride = kch;
        x = kx;
        st = ks + (size_t) ch * 3;
        w = kw + (size_t) ch * 4;
        out = ko;
        snap = snap_k;
    } else {
        ch = c - qch - kch;
        stride = vch;
        x = vx;
        st = vs + (size_t) ch * 3;
        w = vw + (size_t) ch * 4;
        out = vo;
        snap = snap_v;
    }
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float s0 = st[0], s1 = st[1], s2 = st[2];
    const bool ro = ro_raw_out != nullptr;
    for (int t = 0; t < rows; ++t) {
        const float v = x[(size_t) t * (size_t) stride + (size_t) ch];
        if (ro) ro_raw_out[(size_t) t * (size_t) total + (size_t) c] = v;
        const float y = s0 * w0 + s1 * w1 + s2 * w2 + v * w3;
        s0 = s1;
        s1 = s2;
        s2 = v;
        out[(size_t) t * (size_t) stride + (size_t) ch] = y * (1.0f / (1.0f + expf(-y)));
        if (!ro && snap && (snaps & (1u << t))) {
            const int slot = __popc(snaps & ((1u << t) - 1u));
            const size_t base = (size_t) slot * snap_stride + (size_t) ch * 3;
            store_snap_val(snap, base + 0, s0, snap_fmt, snap_ovf);
            store_snap_val(snap, base + 1, s1, snap_fmt, snap_ovf);
            store_snap_val(snap, base + 2, s2, snap_fmt, snap_ovf);
        }
    }
    if (!ro) {
        st[0] = s0;
        st[1] = s1;
        st[2] = s2;
    }
}

__global__ void l2_norm_qk_kernel(float* __restrict__ q, float* __restrict__ k, int q_rows, int width, float eps,
                                  float q_scale, float k_scale) {
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const bool is_q = row < q_rows;
    float* p = is_q ? q + (size_t) row * width : k + (size_t) (row - q_rows) * width;
    const float extra_scale = is_q ? q_scale : k_scale;
    float v = 0.0f;
    for (int i = tid; i < width; i += (int) blockDim.x) {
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
    for (int i = tid; i < width; i += (int) blockDim.x) p[i] *= scale;
}

__global__ void gdp_gate_norm_q8_kernel(const float* __restrict__ o, const float* __restrict__ gate,
                                        const float* __restrict__ norm_w, float* __restrict__ y,
                                        void* __restrict__ y_q8, int rows, int heads, int v_dim, float eps) {
    const int row = (int) blockIdx.x;
    const int h = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const size_t base = ((size_t) row * heads + (size_t) h) * (size_t) v_dim;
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
    extern __shared__ float sh_g[];   // v_dim values of this head, for the Q8_1 image
    for (int i = tid; i < v_dim; i += (int) blockDim.x) {
        const float g = gate[base + (size_t) i];
        const float silu = g / (1.0f + expf(-g));
        const float val = o[base + (size_t) i] * silu * inv * norm_w[(size_t) h * v_dim + (size_t) i];
        y[base + (size_t) i] = val;
        sh_g[i] = val;
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int nb = v_dim / 32;
    for (int b = warp; b < nb; b += nw) {
        const float val = sh_g[b * 32 + lane];
        // q81_store expects the global index of the 32-value block in the output vector
        const int idx = (row * heads + h) * v_dim + b * 32 + lane;
        q81_store(val, idx, y_q8);
    }
}

__global__ void sqrelu_q8_kernel(const float* __restrict__ x, void* __restrict__ x_q8, int n, float limit) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    float v = 0.0f;
    if (xi > 0.0f) {
        const float z = tanhf(xi / limit) * limit;
        v = z * z;
    }
    q81_store(v, i, x_q8);
}

struct DecodeMoeWeights {
    float w[16];
};

__global__ void decode_moe_combine_norm_f32_kernel(const float* __restrict__ gpu_out, DecodeMoeWeights w, int nc,
                                                   const float* __restrict__ cpu_out,
                                                   const float* __restrict__ norm_w, float* __restrict__ out,
                                                   int latent, float eps) {
    extern __shared__ float sh_x[];
    __shared__ float part[kWarp];
    const int tid = (int) threadIdx.x;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += (int) blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < nc; ++j) acc += w.w[j] * gpu_out[(size_t) j * (size_t) latent + (size_t) d];
        if (cpu_out) acc = acc + cpu_out[d];
        sh_x[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) latent + eps);
    for (int d = tid; d < latent; d += (int) blockDim.x) out[d] = sh_x[d] * scale * norm_w[d];
}

__global__ void decode_moe_combine_norm_q8_kernel(const float* __restrict__ gpu_out, DecodeMoeWeights w, int nc,
                                                  const float* __restrict__ cpu_out,
                                                  const float* __restrict__ norm_w, void* __restrict__ out_q8,
                                                  int latent, float eps) {
    extern __shared__ float sh_x[];
    __shared__ float part[kWarp];
    const int tid = (int) threadIdx.x;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += (int) blockDim.x) {
        float acc = 0.0f;
        for (int j = 0; j < nc; ++j) acc += w.w[j] * gpu_out[(size_t) j * (size_t) latent + (size_t) d];
        if (cpu_out) acc = acc + cpu_out[d];
        sh_x[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) latent + eps);
    for (int d = tid; d < latent; d += (int) blockDim.x) sh_x[d] = sh_x[d] * scale * norm_w[d];
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = (int) (blockDim.x >> 5);
    const int nb = latent / 32;
    for (int b = warp; b < nb; b += nw) {
        const int i = b * 32 + lane;
        q81_store(sh_x[i], i, out_q8);
    }
}

__global__ void gather_q8_1_rows_kernel(const uint32_t* __restrict__ src, const int32_t* __restrict__ tok_ids,
                                        int count, int words_per_row, uint32_t* __restrict__ dst) {
    const int row = (int) blockIdx.x;
    if (row >= count) return;
    const int tok = tok_ids[row];
    const uint32_t* s = src + (size_t) tok * (size_t) words_per_row;
    uint32_t* d = dst + (size_t) row * (size_t) words_per_row;
    for (int i = (int) threadIdx.x; i < words_per_row; i += (int) blockDim.x) d[i] = s[i];
}

__global__ void decode_moe_combine_norm_batch_kernel(const float* __restrict__ gpu_out,
                                                     const int32_t* __restrict__ tok_off,
                                                     const int32_t* __restrict__ pos_idx,
                                                     const float* __restrict__ pos_w,
                                                     const float* __restrict__ cpu_out,
                                                     const float* __restrict__ norm_w, float* __restrict__ out_f32,
                                                     void* __restrict__ out_q8, int n_tokens, int latent, float eps,
                                                     float* __restrict__ rms_inv_out) {
    extern __shared__ float sh_x[];
    __shared__ float part[kWarp];
    const int t = (int) blockIdx.x;
    if (t >= n_tokens) return;
    const int tid = (int) threadIdx.x;
    const int b0 = tok_off ? tok_off[t] : 0;
    const int b1 = tok_off ? tok_off[t + 1] : 0;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += (int) blockDim.x) {
        float acc = 0.0f;
        for (int i = b0; i < b1; ++i)
            acc += pos_w[i] * gpu_out[(size_t) pos_idx[i] * (size_t) latent + (size_t) d];
        if (cpu_out) acc += cpu_out[(size_t) t * (size_t) latent + (size_t) d];
        sh_x[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float scale = 1.0f / sqrtf(ss / (float) latent + eps);
    if (rms_inv_out && tid == 0) rms_inv_out[t] = scale;
    for (int d = tid; d < latent; d += (int) blockDim.x) {
        const float val = sh_x[d] * scale * norm_w[d];
        sh_x[d] = val;
        if (out_f32) out_f32[(size_t) t * (size_t) latent + (size_t) d] = val;
    }
    if (out_q8) {
        __syncthreads();
        const int warp = tid >> 5, lane = tid & 31;
        const int nw = (int) (blockDim.x >> 5);
        const int nb = latent / 32;
        for (int b = warp; b < nb; b += nw) {
            const int local_i = b * 32 + lane;
            q81_store(sh_x[local_i], t * latent + local_i, out_q8);
        }
    }
}

__global__ void store_f16_3_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                   const float* __restrict__ ik, uint16_t* __restrict__ kc,
                                   uint16_t* __restrict__ vc, uint16_t* __restrict__ ic, int kv_dim, int idx_dim,
                                   long long pos) {
    const int i = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    const int n0 = kv_dim, n1 = 2 * kv_dim, n2 = 2 * kv_dim + idx_dim;
    const long long dst_pos = pos + t;
    if (i < n0) kc[(size_t) dst_pos * kv_dim + i] = __half_as_ushort(__float2half(k[(size_t) t * kv_dim + i]));
    else if (i < n1) vc[(size_t) dst_pos * kv_dim + (i - n0)] = __half_as_ushort(__float2half(v[(size_t) t * kv_dim + (i - n0)]));
    else if (i < n2) ic[(size_t) dst_pos * idx_dim + (i - n1)] = __half_as_ushort(__float2half(ik[(size_t) t * idx_dim + (i - n1)]));
}

__global__ void layer_norm_q8_decode_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                            const float* __restrict__ b, float* __restrict__ y, void* __restrict__ y_q8,
                                            int n, float eps) {
    __shared__ float part[kWarp];
    extern __shared__ float sh_l[];
    const int tok = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float* xt = x + (size_t) tok * (size_t) n;
    float* yt = y + (size_t) tok * (size_t) n;
    float s = 0.0f;
    for (int i = tid; i < n; i += (int) blockDim.x) s += xt[i];
    const float mean = block_sum_n(s, part) / (float) n;
    float v = 0.0f;
    for (int i = tid; i < n; i += (int) blockDim.x) {
        const float d = xt[i] - mean;
        v += d * d;
    }
    const float scale = 1.0f / sqrtf(block_sum_n(v, part) / (float) n + eps);
    for (int i = tid; i < n; i += (int) blockDim.x) {
        const float val = (xt[i] - mean) * scale * w[i] + b[i];
        yt[i] = val;
        sh_l[i] = val;
    }
    __syncthreads();
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = (int) (blockDim.x >> 5);
    const int nb = n / 32;
    for (int blk = warp; blk < nb; blk += nw) {
        const int i = blk * 32 + lane;
        q81_store(sh_l[i], tok * n + i, y_q8);
    }
}


struct DecQ80Block {
    __half d;
    int8_t qs[32];
};
struct DecQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(DecQ80Block) == 34 && sizeof(DecQ81Block) == 36, "Q8_0/Q8_1 block sizes");

__device__ __forceinline__ int warp_sum_i32(int x) {
#pragma unroll
    for (int o = kWarp / 2; o > 0; o >>= 1) x += __shfl_xor_sync(0xffffffffu, x, o, kWarp);
    return x;
}

__device__ __forceinline__ int load_i32_b2(const void* ptr, int i32) {
#if defined(__HIPCC__) && (defined(__gfx1200__) || defined(__gfx1201__))
    int value;
    __builtin_memcpy(&value, static_cast<const uint16_t*>(ptr) + 2 * i32, sizeof(int));
    return value;
#else
    const auto* x = static_cast<const uint16_t*>(ptr);
    int value = x[2 * i32];
    value |= x[2 * i32 + 1] << 16;
    return value;
#endif
}

// Helper: quantize one 32-value block held by a warp from xi, writing Q81BlockM at index block (shared or global
// pointer is fine since the pointer is typed).
__device__ __forceinline__ void q81_store_warp_typed(float xi, int lane, DecQ81Block* y, int block) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    y[block].qs[lane] = q;
    if (lane == 0) y[block].ds = strata::kernels::q8_1_ds(d, sum);
}

__global__ void decode_router_latent_kernel(const float* __restrict__ gate_f32,
                                            const DecQ80Block* __restrict__ latent_q8,
                                            const float* __restrict__ shortcut,
                                            const DecQ81Block* __restrict__ shortcut_q8, float* __restrict__ out,
                                            int n_embd, int n_expert, int latent, int n_tokens) {
    const int row = (int) blockIdx.x;
    const int tok = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    if (tok >= n_tokens) return;
    if (row < n_expert) {
        const float4* wr = reinterpret_cast<const float4*>(gate_f32 + (size_t) row * (size_t) n_embd);
        const float4* x4 = reinterpret_cast<const float4*>(shortcut + (size_t) tok * (size_t) n_embd);
        const int nv = n_embd / 4;
        float acc = 0.0f;
        for (int i = tid; i < nv; i += (int) blockDim.x) {
            const float4 w = wr[i], x = x4[i];
            acc += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
        __shared__ float part[32];
        acc = block_sum_n(acc, part);
        if (tid == 0) out[(size_t) tok * (size_t) n_expert + (size_t) row] = acc;
    } else {
        const int lr = row - n_expert;
        const int nb = n_embd / 32;
        const DecQ80Block* wrow = latent_q8 + (size_t) lr * (size_t) nb;
        const DecQ81Block* xq_tok = shortcut_q8 + (size_t) tok * (size_t) nb;
        const int kqs = 2 * (tid & 3);
        const int kbx0 = tid >> 2;
        const int step = (int) blockDim.x / 4;
        float acc = 0.0f;
        for (int b = kbx0; b < nb; b += step) {
            const int w0 = load_i32_b2(wrow[b].qs, kqs);
            const int w1 = load_i32_b2(wrow[b].qs, kqs + 1);
            const int* xq = reinterpret_cast<const int*>(xq_tok[b].qs);
            int sumi = STRATA_DP4A(w0, xq[kqs], 0);
            sumi = STRATA_DP4A(w1, xq[kqs + 1], sumi);
            acc += __half2float(wrow[b].d) * __low2float(xq_tok[b].ds) * (float) sumi;
        }
        acc = warp_sum(acc);
        __shared__ float wsum[8];
        const int warp = tid >> 5, lane = tid & 31;
        if (lane == 0) wsum[warp] = acc;
        __syncthreads();
        if (tid == 0) {
            const int nw = (int) (blockDim.x >> 5);
            float s = 0.0f;
            for (int i = 0; i < nw; ++i) s += wsum[i];
            out[(size_t) n_tokens * (size_t) n_expert + (size_t) tok * (size_t) latent + (size_t) lr] = s;
        }
    }
}

__global__ void decode_moe_combine_latent_hc3_kernel(
    const float* __restrict__ gpu_out, DecodeMoeWeights w, int nc, const float* __restrict__ cpu_out,
    const float* __restrict__ norm_w, const DecQ80Block* __restrict__ latent_w, float* __restrict__ r,
    const float* __restrict__ fo, const float* __restrict__ mix, const float* __restrict__ wmix, int n_embd,
    int latent, float eps, float* __restrict__ rms_inv_out) {
    __shared__ float sx[1024];
    __shared__ DecQ81Block sq8[32];
    __shared__ float part[kWarp];
    const int tid = (int) threadIdx.x;
    const int nthreads = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = nthreads >> 5;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += nthreads) {
        float acc = 0.0f;
        for (int j = 0; j < nc; ++j) acc += w.w[j] * gpu_out[(size_t) j * (size_t) latent + (size_t) d];
        if (cpu_out) acc = acc + cpu_out[d];
        sx[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float sc = 1.0f / sqrtf(ss / (float) latent + eps);
    if (rms_inv_out && blockIdx.x == 0 && tid == 0) rms_inv_out[0] = sc;
    for (int d = tid; d < latent; d += nthreads) sx[d] = sx[d] * sc * norm_w[d];
    __syncthreads();
    const int nbk = latent / 32;
    for (int b = warp; b < nbk; b += nw) {
        const float xi = sx[b * 32 + lane];
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float dsc = strata::kernels::q8_1_finite(amax / 127.0f);
        const int8_t q = strata::kernels::q8_1_quant(xi, dsc, amax);
        sq8[b].qs[lane] = q;
        if (lane == 0) sq8[b].ds = strata::kernels::q8_1_ds(dsc, sum);
    }
    __syncthreads();
    const int rows_per_block = (n_embd + (int) gridDim.x - 1) / (int) gridDim.x;
    const int r0 = (int) blockIdx.x * rows_per_block;
    const int r1 = min(n_embd, r0 + rows_per_block);
    const int kqs = 2 * (lane & 3);
    const int b0 = lane >> 2;
    for (int row = r0 + warp; row < r1; row += nw) {
        const DecQ80Block* wr = latent_w + (size_t) row * (size_t) nbk;
        float acc = 0.0f;
        for (int b = b0; b < nbk; b += 8) {
            const int w0 = load_i32_b2(wr[b].qs, kqs);
            const int w1 = load_i32_b2(wr[b].qs, kqs + 1);
            const int* xq = reinterpret_cast<const int*>(sq8[b].qs);
            int sumi = STRATA_DP4A(w0, xq[kqs], 0);
            sumi = STRATA_DP4A(w1, xq[kqs + 1], sumi);
            acc += __half2float(wr[b].d) * __low2float(sq8[b].ds) * (float) sumi;
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            const float u = fo[row] + acc * 1.0f;
            float* p = r + (size_t) row;
            const float r0v = p[0], r1v = p[n_embd], r2v = p[2 * n_embd];
            p[0] = mix[0] * r0v + mix[1] * r1v + mix[2] * r2v + wmix[0] * u;
            p[n_embd] = mix[3] * r0v + mix[4] * r1v + mix[5] * r2v + wmix[1] * u;
            p[2 * n_embd] = mix[6] * r0v + mix[7] * r1v + mix[8] * r2v + wmix[2] * u;
        }
    }
}

__global__ void decode_moe_combine_latent_hc3_batch_kernel(
    const float* __restrict__ gpu_out, const int32_t* __restrict__ tok_off, const int32_t* __restrict__ pos_idx,
    const float* __restrict__ pos_w, const float* __restrict__ cpu_out, const float* __restrict__ norm_w,
    const DecQ80Block* __restrict__ latent_w, float* __restrict__ r, const float* __restrict__ fo,
    const float* __restrict__ mix, const float* __restrict__ wmix, int n_tokens, int n_embd, int latent, float eps,
    float* __restrict__ rms_inv_out) {
    __shared__ float sx[1024];
    __shared__ DecQ81Block sq8[32];
    __shared__ float part[kWarp];
    const int tok = (int) blockIdx.y;
    if (tok >= n_tokens) return;
    const int tid = (int) threadIdx.x;
    const int nthreads = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = nthreads >> 5;
    const int p0 = tok_off ? tok_off[tok] : 0;
    const int p1 = tok_off ? tok_off[tok + 1] : 0;
    const float* cpu_t = cpu_out ? cpu_out + (size_t) tok * (size_t) latent : nullptr;
    float ss = 0.0f;
    for (int d = tid; d < latent; d += nthreads) {
        float acc = 0.0f;
        for (int p = p0; p < p1; ++p)
            acc += pos_w[p] * gpu_out[(size_t) pos_idx[p] * (size_t) latent + (size_t) d];
        if (cpu_t) acc = acc + cpu_t[d];
        sx[d] = acc;
        ss += acc * acc;
    }
    ss = block_sum_n(ss, part);
    const float sc = 1.0f / sqrtf(ss / (float) latent + eps);
    if (rms_inv_out && blockIdx.x == 0 && tid == 0) rms_inv_out[tok] = sc;
    for (int d = tid; d < latent; d += nthreads) sx[d] = sx[d] * sc * norm_w[d];
    __syncthreads();
    const int nbk = latent / 32;
    for (int b = warp; b < nbk; b += nw) {
        const float xi = sx[b * 32 + lane];
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float dsc = strata::kernels::q8_1_finite(amax / 127.0f);
        const int8_t q = strata::kernels::q8_1_quant(xi, dsc, amax);
        sq8[b].qs[lane] = q;
        if (lane == 0) sq8[b].ds = strata::kernels::q8_1_ds(dsc, sum);
    }
    __syncthreads();
    const int rows_per_block = (n_embd + (int) gridDim.x - 1) / (int) gridDim.x;
    const int r0 = (int) blockIdx.x * rows_per_block;
    const int r1 = min(n_embd, r0 + rows_per_block);
    const int kqs = 2 * (lane & 3);
    const int b0 = lane >> 2;
    const float* fo_t = fo + (size_t) tok * (size_t) n_embd;
    float* r_t = r + (size_t) tok * 3u * (size_t) n_embd;
    for (int row = r0 + warp; row < r1; row += nw) {
        const DecQ80Block* wr = latent_w + (size_t) row * (size_t) nbk;
        float acc = 0.0f;
        for (int b = b0; b < nbk; b += 8) {
            const int w0 = load_i32_b2(wr[b].qs, kqs);
            const int w1 = load_i32_b2(wr[b].qs, kqs + 1);
            const int* xq = reinterpret_cast<const int*>(sq8[b].qs);
            int sumi = STRATA_DP4A(w0, xq[kqs], 0);
            sumi = STRATA_DP4A(w1, xq[kqs + 1], sumi);
            acc += __half2float(wr[b].d) * __low2float(sq8[b].ds) * (float) sumi;
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            const float u = fo_t[row] + acc;
            float* p = r_t + (size_t) row;
            const float r0v = p[0], r1v = p[n_embd], r2v = p[2 * n_embd];
            p[0] = mix[0] * r0v + mix[1] * r1v + mix[2] * r2v + wmix[0] * u;
            p[n_embd] = mix[3] * r0v + mix[4] * r1v + mix[5] * r2v + wmix[1] * u;
            p[2 * n_embd] = mix[6] * r0v + mix[7] * r1v + mix[8] * r2v + wmix[2] * u;
        }
    }
}

__global__ void hc3_add_deferred_latent_q8_kernel(const float* __restrict__ def_lat, const float* __restrict__ rms_inv,
                                                  const float* __restrict__ norm_w,
                                                  const DecQ80Block* __restrict__ latent_w,
                                                  const float* __restrict__ wmix, float* __restrict__ r, int n_tokens,
                                                  int n_embd, int latent) {
    __shared__ float sx[1024];
    __shared__ DecQ81Block sq8[32];
    const int tok = (int) blockIdx.y;
    if (tok >= n_tokens) return;
    const int tid = (int) threadIdx.x;
    const int nthreads = (int) blockDim.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int nw = nthreads >> 5;
    const float sc = rms_inv[tok];
    const float* d_t = def_lat + (size_t) tok * (size_t) latent;
    for (int d = tid; d < latent; d += nthreads) sx[d] = d_t[d] * sc * norm_w[d];
    __syncthreads();
    const int nbk = latent / 32;
    for (int b = warp; b < nbk; b += nw) {
        const float xi = sx[b * 32 + lane];
        const float amax = warp_max(fabsf(xi));
        const float sum = warp_sum(xi);
        const float dsc = strata::kernels::q8_1_finite(amax / 127.0f);
        const int8_t q = strata::kernels::q8_1_quant(xi, dsc, amax);
        sq8[b].qs[lane] = q;
        if (lane == 0) sq8[b].ds = strata::kernels::q8_1_ds(dsc, sum);
    }
    __syncthreads();
    const int rows_per_block = (n_embd + (int) gridDim.x - 1) / (int) gridDim.x;
    const int r0 = (int) blockIdx.x * rows_per_block;
    const int r1 = min(n_embd, r0 + rows_per_block);
    const int kqs = 2 * (lane & 3);
    const int b0 = lane >> 2;
    float* r_t = r + (size_t) tok * 3u * (size_t) n_embd;
    for (int row = r0 + warp; row < r1; row += nw) {
        const DecQ80Block* wr = latent_w + (size_t) row * (size_t) nbk;
        float acc = 0.0f;
        for (int b = b0; b < nbk; b += 8) {
            const int w0 = load_i32_b2(wr[b].qs, kqs);
            const int w1 = load_i32_b2(wr[b].qs, kqs + 1);
            const int* xq = reinterpret_cast<const int*>(sq8[b].qs);
            int sumi = STRATA_DP4A(w0, xq[kqs], 0);
            sumi = STRATA_DP4A(w1, xq[kqs + 1], sumi);
            acc += __half2float(wr[b].d) * __low2float(sq8[b].ds) * (float) sumi;
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            float* p = r_t + (size_t) row;
            p[0] += wmix[0] * acc;
            p[n_embd] += wmix[1] * acc;
            p[2 * n_embd] += wmix[2] * acc;
        }
    }
}

__global__ void scale_deferred_latent_kernel(const float* __restrict__ def_lat, const float* __restrict__ rms_inv,
                                             const float* __restrict__ norm_w, float* __restrict__ out, int n_tokens,
                                             int latent) {
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int tok = (int) blockIdx.y;
    if (d >= latent || tok >= n_tokens) return;
    const size_t i = (size_t) tok * (size_t) latent + (size_t) d;
    out[i] = def_lat[i] * rms_inv[tok] * norm_w[d];
}

__global__ void hc3_add_update_kernel(float* __restrict__ r, const float* __restrict__ wmix,
                                      const float* __restrict__ update, int n_embd, int rows) {
    const int d = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int t = (int) blockIdx.y;
    if (d >= n_embd || t >= rows) return;
    const float u = update[(size_t) t * (size_t) n_embd + (size_t) d];
    float* p = r + (size_t) t * 3u * (size_t) n_embd + (size_t) d;
    p[0] += wmix[0] * u;
    p[n_embd] += wmix[1] * u;
    p[2 * n_embd] += wmix[2] * u;
}

}  // namespace

void gdp_conv3_silu_decode(const float* q_in, const float* k_in, const float* v_in, float* q_state, float* k_state,
                           float* v_state, const float* q_w, const float* k_w, const float* v_w, float* q_out,
                           float* k_out, float* v_out, int q_channels, int k_channels, int v_channels, void* stream) {
    const int total = q_channels + k_channels + v_channels;
    if (total <= 0) return;
    gdp_conv3_silu_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
        q_in, k_in, v_in, q_state, k_state, v_state, q_w, k_w, v_w, q_out, k_out, v_out, q_channels, k_channels,
        v_channels);
    check_launch("gdp_conv3_silu_decode");
}

void gdp_conv3_silu_batch(const float* q_in, const float* k_in, const float* v_in, float* q_state, float* k_state,
                          float* v_state, const float* q_w, const float* k_w, const float* v_w, float* q_out,
                          float* k_out, float* v_out, int q_channels, int k_channels, int v_channels, int rows,
                          void* stream, void* snap_q, void* snap_k, void* snap_v, size_t snap_stride, unsigned snaps,
                          int snap_fmt, uint32_t* snap_ovf, float* ro_raw_out) {
    const int total = q_channels + k_channels + v_channels;
    if (total <= 0 || rows <= 0) return;
    gdp_conv3_silu_batch_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t) stream>>>(
        q_in, k_in, v_in, q_state, k_state, v_state, q_w, k_w, v_w, q_out, k_out, v_out, q_channels, k_channels,
        v_channels, rows, snap_q, snap_k, snap_v, snap_stride, snaps, snap_fmt, snap_ovf, ro_raw_out);
    check_launch("gdp_conv3_silu_batch");
}

void l2_norm_qk_decode(float* q, float* k, int q_rows, int k_rows, int width, float eps, float q_scale, float k_scale,
                       void* stream) {
    if (q_rows + k_rows <= 0) return;
    l2_norm_qk_kernel<<<q_rows + k_rows, 128, 0, (cudaStream_t) stream>>>(q, k, q_rows, width, eps, q_scale, k_scale);
    check_launch("l2_norm_qk_decode");
}

void gdp_gate_norm_q8(const float* o, const float* gate, const float* ssm_norm, float* y, void* y_q8, int rows,
                      int heads, int v_dim, float eps, void* stream) {
    if (rows <= 0 || heads <= 0) return;
    dim3 grid((unsigned) rows, (unsigned) heads);
    gdp_gate_norm_q8_kernel<<<grid, 128, (size_t) v_dim * sizeof(float), (cudaStream_t) stream>>>(
        o, gate, ssm_norm, y, y_q8, rows, heads, v_dim, eps);
    check_launch("gdp_gate_norm_q8");
}

void sqrelu_q8_1(const float* x, void* x_q8, int n, float limit, void* stream) {
    if (n <= 0) return;
    sqrelu_q8_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t) stream>>>(x, x_q8, n, limit);
    check_launch("sqrelu_q8_1");
}

void decode_moe_combine_norm_q8(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                                const float* norm_w, void* out_q8, int latent, float eps, void* stream) {
    if (latent <= 0) return;
    DecodeMoeWeights w{};
    if (nc > 16) throw std::runtime_error("nemochonk decode_moe_combine_norm_q8: more than 16 experts");
    for (int j = 0; j < nc; ++j) w.w[j] = weights[j];
    decode_moe_combine_norm_q8_kernel<<<1, 256, (size_t) latent * sizeof(float), (cudaStream_t) stream>>>(
        gpu_out, w, nc, cpu_out, norm_w, out_q8, latent, eps);
    check_launch("decode_moe_combine_norm_q8");
}

void decode_moe_combine_norm(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                             const float* norm_w, float* out, int latent, float eps, void* stream) {
    if (latent <= 0) return;
    DecodeMoeWeights w{};
    if (nc > 16) throw std::runtime_error("nemochonk decode_moe_combine_norm: more than 16 experts");
    for (int j = 0; j < nc; ++j) w.w[j] = weights[j];
    decode_moe_combine_norm_f32_kernel<<<1, 256, (size_t) latent * sizeof(float), (cudaStream_t) stream>>>(
        gpu_out, w, nc, cpu_out, norm_w, out, latent, eps);
    check_launch("decode_moe_combine_norm");
}

void gather_q8_1_rows(const void* src_q8, const int32_t* tok_ids, int count, int n_blocks, void* dst_q8, void* stream) {
    if (count <= 0 || n_blocks <= 0) return;
    const int words_per_row = n_blocks * 9;   // 36 bytes / 4 = 9 uint32_t per Q8_1 block
    gather_q8_1_rows_kernel<<<(unsigned) count, 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint32_t*>(src_q8), tok_ids, count, words_per_row, static_cast<uint32_t*>(dst_q8));
    check_launch("gather_q8_1_rows");
}

void decode_moe_combine_norm_batch(const float* gpu_out, const int32_t* tok_off, const int32_t* pos_idx,
                                   const float* pos_w, const float* cpu_out, const float* norm_w, float* out_f32,
                                   void* out_q8, int n_tokens, int latent, float eps, void* stream,
                                   float* rms_inv_out) {
    if (n_tokens <= 0 || latent <= 0) return;
    decode_moe_combine_norm_batch_kernel<<<(unsigned) n_tokens, 256, (size_t) latent * sizeof(float),
                                           (cudaStream_t) stream>>>(gpu_out, tok_off, pos_idx, pos_w, cpu_out, norm_w,
                                                                    out_f32, out_q8, n_tokens, latent, eps, rms_inv_out);
    check_launch("decode_moe_combine_norm_batch");
}

bool decode_moe_combine_latent_hc3(const float* gpu_out, const float* weights, int nc, const float* cpu_out,
                                   const float* norm_w, const void* latent_up_w, float* r, const float* fo,
                                   const float* mix, const float* wmix, void* q8_scratch, int n_embd, int latent,
                                   float eps, void* stream, float* rms_inv_out) {
    (void) q8_scratch;
    if (n_embd <= 0 || latent <= 0 || latent > 1024 || (latent % 32) != 0 || (n_embd % 32) != 0 || nc > 16)
        return false;
    if (!gpu_out || !weights || !norm_w || !latent_up_w || !r || !fo || !mix || !wmix) return false;
    DecodeMoeWeights w{};
    for (int j = 0; j < nc; ++j) w.w[j] = weights[j];
    const int blocks = std::min(64, std::max(1, n_embd / 32));
    decode_moe_combine_latent_hc3_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(
        gpu_out, w, nc, cpu_out, norm_w, (const DecQ80Block*) latent_up_w, r, fo, mix, wmix, n_embd, latent, eps,
        rms_inv_out);
    check_launch("decode_moe_combine_latent_hc3");
    return true;
}

bool decode_moe_combine_latent_hc3_batch(const float* gpu_out, const int32_t* tok_off, const int32_t* pos_idx,
                                         const float* pos_w, const float* cpu_out, const float* norm_w,
                                         const void* latent_up_w, float* r, const float* fo, const float* mix,
                                         const float* wmix, int n_tokens, int n_embd, int latent, float eps,
                                         void* stream, float* rms_inv_out) {
    if (n_tokens <= 0 || n_embd <= 0 || latent <= 0 || latent > 1024 || (latent % 32) != 0 || (n_embd % 32) != 0)
        return false;
    if (!norm_w || !latent_up_w || !r || !fo || !mix || !wmix) return false;
    const int blocks = std::min(64, std::max(1, n_embd / 32));
    const dim3 grid((unsigned) blocks, (unsigned) n_tokens);
    decode_moe_combine_latent_hc3_batch_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        gpu_out, tok_off, pos_idx, pos_w, cpu_out, norm_w, (const DecQ80Block*) latent_up_w, r, fo, mix, wmix, n_tokens,
        n_embd, latent, eps, rms_inv_out);
    check_launch("decode_moe_combine_latent_hc3_batch");
    return true;
}

bool hc3_add_deferred_latent_q8(const float* def_lat, const float* rms_inv, const float* norm_w,
                                const void* latent_up_w, const float* wmix, float* r, int n_tokens, int n_embd,
                                int latent, void* stream) {
    if (n_tokens <= 0 || n_embd <= 0 || latent <= 0 || latent > 1024 || (latent % 32) != 0 || (n_embd % 32) != 0)
        return false;
    if (!def_lat || !rms_inv || !norm_w || !latent_up_w || !wmix || !r) return false;
    const int blocks = std::min(64, std::max(1, n_embd / 32));
    const dim3 grid((unsigned) blocks, (unsigned) n_tokens);
    hc3_add_deferred_latent_q8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
        def_lat, rms_inv, norm_w, (const DecQ80Block*) latent_up_w, wmix, r, n_tokens, n_embd, latent);
    check_launch("hc3_add_deferred_latent_q8");
    return true;
}

void scale_deferred_latent(const float* def_lat, const float* rms_inv, const float* norm_w, float* out, int n_tokens,
                           int latent, void* stream) {
    if (n_tokens <= 0 || latent <= 0) return;
    dim3 grid((unsigned) ((latent + 255) / 256), (unsigned) n_tokens);
    scale_deferred_latent_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(def_lat, rms_inv, norm_w, out, n_tokens,
                                                                          latent);
    check_launch("scale_deferred_latent");
}

void hc3_add_update(float* r, const float* wmix, const float* update, int n_embd, int rows, void* stream) {
    if (rows <= 0 || n_embd <= 0) return;
    dim3 grid((unsigned) ((n_embd + 255) / 256), (unsigned) rows);
    hc3_add_update_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, wmix, update, n_embd, rows);
    check_launch("hc3_add_update");
}

bool decode_router_latent(const void* gate_f32, const void* latent_q8, const float* shortcut,
                          const void* shortcut_q8, float* out, int n_embd, int n_expert, int latent, void* stream,
                          int n_tokens) {
    if (!gate_f32 || !latent_q8 || !shortcut || !shortcut_q8 || !out || n_embd <= 0 || (n_embd % 32) != 0 ||
        n_expert <= 0 || latent <= 0 || n_tokens <= 0)
        return false;
    const dim3 grid((unsigned) (n_expert + latent), (unsigned) n_tokens);
    decode_router_latent_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(
        (const float*) gate_f32, (const DecQ80Block*) latent_q8, shortcut, (const DecQ81Block*) shortcut_q8, out,
        n_embd, n_expert, latent, n_tokens);
    check_launch("decode_router_latent");
    return true;
}

void store_f16_3_decode(const float* k, const float* v, const float* idx_k, uint16_t* k_cache, uint16_t* v_cache,
                        uint16_t* idx_keys, int kv_dim, int idx_dim, int64_t pos, void* stream, int rows) {
    const int total = 2 * kv_dim + idx_dim;
    if (total <= 0 || rows <= 0) return;
    dim3 grid((unsigned) ((total + 255) / 256), (unsigned) rows);
    store_f16_3_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(k, v, idx_k, k_cache, v_cache, idx_keys, kv_dim,
                                                                idx_dim, (long long) pos);
    check_launch("store_f16_3_decode");
}

void layer_norm_q8_decode(const float* x, const float* w, const float* b, float* y, void* y_q8, int n, float eps,
                          void* stream, int rows) {
    if (n <= 0 || rows <= 0) return;
    layer_norm_q8_decode_kernel<<<(unsigned) rows, 128, (size_t) n * sizeof(float), (cudaStream_t) stream>>>(
        x, w, b, y, y_q8, n, eps);
    check_launch("layer_norm_q8_decode");
}

void hc3_pre_norm(const float* r, const float* wa, const float* attn_norm, const float* wm, const float* moe_norm,
                  float* xn, float* shortcut, void* xq, int n_embd, int rows, float eps, void* stream,
                  void* xq_short) {
    if (rows <= 0) return;
    const int threads = sum_threads_n(n_embd);
    if (shortcut && wm) {
        hc3_pre_norm_kernel<true><<<rows, threads, 0, (cudaStream_t) stream>>>(r, wa, attn_norm, wm, moe_norm, xn,
                                                                              shortcut, xq, xq_short, n_embd, rows,
                                                                              eps);
    } else {
        hc3_pre_norm_kernel<false><<<rows, threads, 0, (cudaStream_t) stream>>>(r, wa, attn_norm, nullptr, nullptr,
                                                                               xn, nullptr, xq, nullptr, n_embd, rows,
                                                                               eps);
    }
    check_launch("hc3_pre_norm");
}

void hc3_write_ffn_norm(float* r, const float* mix, const float* w, const float* update, const float* w_ffn_read,
                        const float* ffn_norm, float* xn, void* xq, int n_embd, int rows, float eps, void* stream) {
    if (rows <= 0) return;
    hc3_write_ffn_norm_kernel<<<rows, sum_threads_n(n_embd), 0, (cudaStream_t) stream>>>(
        r, mix, w, update, w_ffn_read, ffn_norm, xn, xq, n_embd, rows, eps);
    check_launch("hc3_write_ffn_norm");
}

void hc3_head_norm(const float* r, const float* w_head_read, const float* out_norm, float* h, int n_embd, int rows,
                   float eps, void* stream) {
    if (rows <= 0) return;
    hc3_head_norm_kernel<<<rows, sum_threads_n(n_embd), 0, (cudaStream_t) stream>>>(r, w_head_read, out_norm, h,
                                                                                   n_embd, rows, eps);
    check_launch("hc3_head_norm");
}

void hc3_sum(const float* r, const float* w, float* cur, int n_embd, int rows, void* stream) {
    if (rows <= 0) return;
    dim3 grid((n_embd + 255) / 256, (unsigned) rows);
    hc3_sum_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, w, cur, n_embd, rows);
    check_launch("hc3_sum");
}

void hc3_write(float* r, const float* mix, const float* w, const float* update, int n_embd, int rows, void* stream,
               const float* extra) {
    if (rows <= 0) return;
    dim3 grid((n_embd + 255) / 256, (unsigned) rows);
    hc3_write_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(r, mix, w, update, extra, n_embd, rows);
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
                    int rows, int heads, int dim, int v_dim, int r, float eps, void* stream,
                    void* snap, size_t snap_stride, unsigned snaps, int snap_fmt, uint32_t* snap_ovf,
                    bool fuse_l2_norm, bool read_only, float* ro_kc_out) {
    const int nw = 8;
    const int cols_per_head = (v_dim + nw * 2 - 1) / (nw * 2);
    const unsigned blocks = (unsigned) (heads * cols_per_head);
    const size_t sh = (size_t) 2 * (size_t) dim * sizeof(float);
    auto launch = [&](auto per_tag) {
        constexpr int PER = decltype(per_tag)::value;
        if (fuse_l2_norm && read_only)
            gdp_recurrence_kernel<PER, true, true><<<blocks, 256, sh, (cudaStream_t) stream>>>(
                q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r, eps, snap,
                snap_stride, snaps, snap_fmt, snap_ovf, ro_kc_out);
        else if (fuse_l2_norm && !read_only)
            gdp_recurrence_kernel<PER, true, false><<<blocks, 256, sh, (cudaStream_t) stream>>>(
                q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r, eps, snap,
                snap_stride, snaps, snap_fmt, snap_ovf, nullptr);
        else if (!fuse_l2_norm && read_only)
            gdp_recurrence_kernel<PER, false, true><<<blocks, 256, sh, (cudaStream_t) stream>>>(
                q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r, eps, snap,
                snap_stride, snaps, snap_fmt, snap_ovf, ro_kc_out);
        else
            gdp_recurrence_kernel<PER, false, false><<<blocks, 256, sh, (cudaStream_t) stream>>>(
                q_norm, k_norm, v_conv, alpha, beta, dt_bias, ssm_a, state, out, rows, heads, dim, v_dim, r, eps, snap,
                snap_stride, snaps, snap_fmt, snap_ovf, nullptr);
    };
    if (dim == 32) launch(std::integral_constant<int, 1>{});
    else if (dim == 64) launch(std::integral_constant<int, 2>{});
    else if (dim == 128) launch(std::integral_constant<int, 4>{});
    else if (dim == 256) launch(std::integral_constant<int, 8>{});
    else throw std::runtime_error("nemochonk gdp_recurrence: unsupported state dim " + std::to_string(dim));
    check_launch("gdp_recurrence");
}

void gdp_ro_commit_all_layers(const GdpRoLayer* d_layers, int n_layers, int n_keep, int gdp_channels, int heads,
                              int dim, int v_dim, int r, void* stream) {
    if (!d_layers || n_layers <= 0 || n_keep <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    dim3 cgrid((unsigned) ((gdp_channels + 255) / 256), (unsigned) n_layers);
    gdp_ro_commit_conv_all_kernel<<<cgrid, 256, 0, s>>>(d_layers, n_layers, n_keep, gdp_channels);
    check_launch("gdp_ro_commit_conv_all");
    const int nw = 8;
    const int cols_per_head = (v_dim + nw * 2 - 1) / (nw * 2);
    dim3 sgrid((unsigned) (heads * cols_per_head), (unsigned) n_layers);
    const size_t sh = (size_t) dim * sizeof(float);
    if (dim == 32) gdp_ro_commit_state_all_kernel<1><<<sgrid, 256, sh, s>>>(d_layers, n_layers, n_keep, heads, dim, v_dim, r);
    else if (dim == 64) gdp_ro_commit_state_all_kernel<2><<<sgrid, 256, sh, s>>>(d_layers, n_layers, n_keep, heads, dim, v_dim, r);
    else if (dim == 128) gdp_ro_commit_state_all_kernel<4><<<sgrid, 256, sh, s>>>(d_layers, n_layers, n_keep, heads, dim, v_dim, r);
    else if (dim == 256) gdp_ro_commit_state_all_kernel<8><<<sgrid, 256, sh, s>>>(d_layers, n_layers, n_keep, heads, dim, v_dim, r);
    else throw std::runtime_error("nemochonk gdp_ro_commit_all_layers: unsupported state dim " + std::to_string(dim));
    check_launch("gdp_ro_commit_state_all");
}

void gdp_gdn_mma_prep(const float* q_norm, const float* alpha, const float* beta, const float* dt_bias,
                      const float* ssm_a, float* q_exp, float* log_decay, float* beta_act, int rows, int heads, int dim,
                      int r, void* stream) {
    if (rows <= 0) return;
    gdp_gdn_mma_prep_kernel<<<(unsigned) (rows * r), 256, 0, (cudaStream_t) stream>>>(
        q_norm, alpha, beta, dt_bias, ssm_a, q_exp, log_decay, beta_act, rows, heads, dim, r);
    check_launch("gdp_gdn_mma_prep");
}

void gdp_gdn_mma_gather(const float* out_exp, float* out, int rows, int heads, int v_dim, int r, void* stream) {
    if (rows <= 0) return;
    gdp_gdn_mma_gather_kernel<<<(unsigned) rows, 256, 0, (cudaStream_t) stream>>>(out_exp, out, rows, heads * v_dim, r);
    check_launch("gdp_gdn_mma_gather");
}

void idx_score_f16(const float* q, const float* w, const uint16_t* keys, float* score, int score_stride, int dim,
                   int n_head, int64_t pos, int rows, float wscale, void* stream) {
    if (rows <= 0) return;
    const long long n_pool = pos + rows;
    if (n_pool <= 0) return;
    const unsigned blocks = (unsigned) ((n_pool + 255) / 256);
    const dim3 grid(blocks, (unsigned) rows);
    idx_score_f16_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(q, w, keys, score, score_stride, dim, n_head,
                                                                  (long long) pos, rows, wscale);
    check_launch("idx_score_f16");
}

__device__ __forceinline__ uint32_t nemo_idx_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__device__ __forceinline__ int nemo_block_excl_scan(int v, int* part, int* total) {
    const int lane = (int) (threadIdx.x & 31);
    const int wid = (int) (threadIdx.x >> 5);
    const int nw = (int) (blockDim.x >> 5);
    int x = v;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) part[wid] = x;
    __syncthreads();
    if (wid == 0) {
        int wv = lane < nw ? part[lane] : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, wv, o);
            if (lane >= o) wv += y;
        }
        if (lane < nw) part[lane] = wv;
    }
    __syncthreads();
    const int base = wid > 0 ? part[wid - 1] : 0;
    *total = part[nw - 1];
    __syncthreads();
    return base + x - v;
}

// Fast O(N) top-K radix selector for NemoChonk DSA attention (kpool=1, 512 threads, 16 KiB static smem, 0 dynamic smem):
// selects the exact same top-n_top positions as idx_select_kernel (identical tie-breaking: lower position wins) but
// writes directly to sel in ascending position order without the O(n_top^2) re-ranking loop (4.2M compares/token saved)
// and without per-launch cudaFuncSetAttribute calls. Portable CUDA & HIP.
__global__ void __launch_bounds__(512)
idx_select_fast_kernel(const float* __restrict__ score, int score_stride, int32_t* __restrict__ sel, int sel_stride,
                       int n_top, long long pos) {
    __shared__ int hist[16][256];
    __shared__ int part[16];
    __shared__ int pick[2];
    const long long at = pos + (long long) blockIdx.x;
    const int n_pool = (int) (at + 1);
    int32_t* sel_row = sel + (size_t) blockIdx.x * (size_t) sel_stride;
    if (n_pool <= n_top) {
        for (int i = (int) threadIdx.x; i < n_top; i += 512) sel_row[i] = i < n_pool ? i : -1;
        return;
    }
    const float* s = score + (size_t) blockIdx.x * (size_t) score_stride;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    uint32_t cut = 0, mask = 0;
    int want = n_top;
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int d = lane; d < 256; d += 32) hist[wid][d] = 0;
        __syncwarp();
        for (int i = tid; i < n_pool; i += 512) {
            const uint32_t k = nemo_idx_key(s[i]);
            if ((k & mask) == cut) atomicAdd(&hist[wid][(k >> shift) & 255u], 1);
        }
        __syncthreads();
        if (tid < 256) {
            int t = 0;
#pragma unroll
            for (int w = 0; w < 16; ++w) t += hist[w][tid];
            hist[0][tid] = t;
        }
        __syncthreads();
        if (tid == 0) {
            int d = 255, above = 0;
            for (; d > 0 && above + hist[0][d] < want; --d) above += hist[0][d];
            pick[0] = d;
            pick[1] = above;
        }
        __syncthreads();
        cut |= (uint32_t) pick[0] << shift;
        mask |= 255u << shift;
        want -= pick[1];
        __syncthreads();
    }
    const int per = (n_pool + 511) / 512;
    const int lo = tid * per;
    const int hi = min(lo + per, n_pool);
    int g = 0, e = 0;
    for (int i = lo; i < hi; ++i) {
        const uint32_t k = nemo_idx_key(s[i]);
        g += (k > cut);
        e += (k == cut);
    }
    int g_all = 0, e_all = 0;
    const int g0 = nemo_block_excl_scan(g, part, &g_all);
    int e0 = nemo_block_excl_scan(e, part, &e_all);
    const int need = n_top - g_all;
    int out = g0 + min(e0, need);
    for (int i = lo; i < hi; ++i) {
        const uint32_t k = nemo_idx_key(s[i]);
        if (k > cut || (k == cut && e0++ < need)) {
            if (out < n_top) sel_row[out++] = i;
        }
    }
}

void idx_score4(const float* q, const float* w, const uint16_t* keys, float* score, int score_stride, int rows,
                int64_t pos, float wscale, void* stream) {
    if (rows <= 0) return;
    const long long n_pool = pos + rows;
    if (n_pool <= 0) return;
    const cudaStream_t s = (cudaStream_t) stream;
    if (rows == 1) {
        const unsigned blocks = (unsigned) ((n_pool + kIdxTile - 1) / kIdxTile);
        idx_score4_decode_kernel<<<blocks, 256, 0, s>>>(q, w, keys, score, (long long) pos, wscale);
        check_launch("idx_score4 decode");
        return;
    }
    static const bool tc_on = [] {
        const char* v = std::getenv("STRATA_NEMO_IDX4_TC");
        return !(v && v[0] == '0');
    }();
    if (tc_on && rows >= 2 && n_pool >= 64 && nemo_device_is_sm80()) {
        const dim3 grid((unsigned) ((n_pool + 31) / 32), (unsigned) ((rows + 3) / 4));
        idx_score4_tc_kernel<<<grid, 128, 0, s>>>(q, w, keys, score, score_stride, rows, (long long) pos, wscale);
        check_launch("idx_score4 tc");
        return;
    }
    int warps = rows < 16 ? rows : 16;
    const dim3 grid((unsigned) ((n_pool + kIdxTile - 1) / kIdxTile), (unsigned) ((rows + warps - 1) / warps));
    idx_score4_prompt_kernel<<<grid, (unsigned) warps * 32, 0, s>>>(q, w, keys, score, score_stride, rows,
                                                                   (long long) pos, wscale);
    check_launch("idx_score4 prompt");
}

void idx_select_fast(const float* score, int score_stride, int32_t* sel, int sel_stride, int n_top, int64_t pos,
                     int rows, void* stream) {
    if (rows <= 0 || n_top <= 0) return;
    idx_select_fast_kernel<<<(unsigned) rows, 512, 0, (cudaStream_t) stream>>>(score, score_stride, sel, sel_stride,
                                                                               n_top, (long long) pos);
    check_launch("idx_select_fast");
}

void i8_quantize_q8(const float* x, const int32_t* ids, long long ld, int rows, int K, void* xq, void* stream) {
    if (rows <= 0) return;
    uint8_t* q = (uint8_t*) xq;
    float* d = (float*) (q + (size_t) rows * (size_t) K);
    const unsigned gx = (unsigned) (rows < 32768 ? rows : 32768);
    const dim3 grid(gx, (unsigned) ((rows + (int) gx - 1) / (int) gx));
    i8_quantize_q8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, ids, ld, rows, K, q, d);
    check_launch("i8_quantize_q8");
}

void sqrelu_i8_quantize_q8(const float* x, int rows, int K, void* xq, float limit, void* stream) {
    if (rows <= 0) return;
    uint8_t* q = (uint8_t*) xq;
    float* d = (float*) (q + (size_t) rows * (size_t) K);
    const unsigned gx = (unsigned) (rows < 32768 ? rows : 32768);
    const dim3 grid(gx, (unsigned) ((rows + (int) gx - 1) / (int) gx));
    sqrelu_i8_quantize_q8_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(x, rows, K, q, d, limit);
    check_launch("sqrelu_i8_quantize_q8");
}

void gqa_reduce(const float* delta, const int32_t* tok_off, const int32_t* idx, const float* w, int n_tokens,
                int latent, float* out, void* stream) {
    if (n_tokens <= 0) return;
    gqa_reduce_kernel<<<(unsigned) n_tokens, 256, 0, (cudaStream_t) stream>>>(delta, tok_off, idx, w, n_tokens,
                                                                             latent, out);
    check_launch("gqa_reduce");
}

void gdp_gate_norm(const float* o, const float* gate, const float* ssm_norm, float* y, int rows, int heads,
                   int v_dim, float eps, void* stream) {
    if (rows <= 0) return;
    dim3 grid((unsigned) rows, (unsigned) heads);
    gdp_gate_norm_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(o, gate, ssm_norm, y, rows, heads, v_dim, eps);
    check_launch("gdp_gate_norm");
}

bool attend(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* sel, int sel_stride,
            int top_k, int dense_rows, int64_t pos, int rows, int n_head, int head_dim, float scale, float* out,
            float* partial, void* stream, size_t partial_floats, void* out_q8) {
    if (rows <= 0) return false;
    if (head_dim > 256) throw std::runtime_error("nemochonk attend: head_dim over 256");
    const cudaStream_t s = (cudaStream_t) stream;
    const long long at = (long long) pos;
    static const bool split_on = [] {
        const char* v = std::getenv("STRATA_NEMO_ATTN_SPLIT");
        return !(v && v[0] == '0');
    }();
    // Shared-KV batched Split-K MQA path for dense OR sparse decode/verify (n = 1..16, head_dim = 256, n_head = 16):
    // reads K/V once per split into shared memory across all 16 heads (with SM80+ cp.async double-buffering on
    // Ampere+), and optionally fuses Q8_1 quantization of out into out_q8 for wo_a.
    if (head_dim == 256 && n_head == 16 && rows >= 1 && rows <= 16 && partial != nullptr && split_on) {
        const size_t avail = partial_floats > 0 ? partial_floats : ((size_t) n_head * kAttSplits * 258u);
        auto run_dense_split = [&](const float* qp, int64_t p0, int nr, float* op, void* oq8) -> bool {
            const int max_by_buf = (int) (avail / ((size_t) nr * (size_t) n_head * 258u));
            const int max_keys = (int) (p0 + nr);
            if (max_by_buf < 1 || max_keys <= 0) return false;
            const int max_sp = std::min(kAttSplits, max_by_buf);
            const int splits = std::max(1, std::min(max_sp, (max_keys + 63) / 64));
            const int per = (max_keys + splits - 1) / splits;
            const size_t slots = (size_t) nr * (size_t) n_head * (size_t) splits;
            float* pm = partial;
            float* pl = pm + slots;
            float* pacc = pl + slots;
            if (nr == 1) {
                dim3 grid((unsigned) splits, 1u);
                attend_mqa_split_kernel<1><<<grid, 512, 0, s>>>(qp, k_cache, v_cache, (long long) p0, nr, scale, splits,
                                                                per, pm, pl, pacc);
            } else {
                dim3 grid((unsigned) splits, (unsigned) ((nr + 1) / 2));
                attend_mqa_split_kernel<2><<<grid, 512, 0, s>>>(qp, k_cache, v_cache, (long long) p0, nr, scale, splits,
                                                                per, pm, pl, pacc);
            }
            check_launch("attend mqa split");
            dim3 cgrid((unsigned) n_head, (unsigned) nr);
            attend_split_combine_kernel<<<cgrid, 256, 0, s>>>(pm, pl, pacc, n_head, splits, head_dim, op, oq8);
            check_launch("attend mqa combine");
            return true;
        };
        auto run_sparse_split = [&](const float* qp, const int32_t* sp, int64_t p0, int nr, float* op,
                                    void* oq8) -> bool {
            const int max_by_buf = (int) (avail / ((size_t) nr * (size_t) n_head * 258u));
            if (max_by_buf < 1 || top_k <= 0 || sp == nullptr) return false;
            const int max_sp = std::min(kAttSplits, max_by_buf);
            const int splits = std::max(1, std::min(max_sp, (top_k + 63) / 64));
            const int per = (top_k + splits - 1) / splits;
            const size_t slots = (size_t) nr * (size_t) n_head * (size_t) splits;
            float* pm = partial;
            float* pl = pm + slots;
            float* pacc = pl + slots;
            dim3 grid((unsigned) splits, (unsigned) nr);
            attend_mqa_sparse_split_kernel<<<grid, 512, 0, s>>>(qp, k_cache, v_cache, sp, sel_stride, top_k,
                                                                (long long) p0, scale, splits, per, pm, pl, pacc);
            check_launch("attend mqa sparse split");
            dim3 cgrid((unsigned) n_head, (unsigned) nr);
            attend_split_combine_kernel<<<cgrid, 256, 0, s>>>(pm, pl, pacc, n_head, splits, head_dim, op, oq8);
            check_launch("attend mqa sparse combine");
            return true;
        };
        if (dense_rows >= rows) {
            if (run_dense_split(q, pos, rows, out, out_q8)) return out_q8 != nullptr;
        } else if (dense_rows == 0) {
            if (run_sparse_split(q, sel, pos, rows, out, out_q8)) return out_q8 != nullptr;
        } else {
            const size_t row_f = (size_t) n_head * (size_t) head_dim;
            const size_t q8_row = (size_t) (head_dim / 32) * (size_t) n_head * 36u;
            const bool ok_d = run_dense_split(q, pos, dense_rows, out, out_q8);
            const bool ok_s =
                ok_d && run_sparse_split(q + (size_t) dense_rows * row_f, sel + (size_t) dense_rows * sel_stride,
                                         pos + dense_rows, rows - dense_rows, out + (size_t) dense_rows * row_f,
                                         out_q8 ? ((uint8_t*) out_q8 + (size_t) dense_rows * q8_row) : nullptr);
            if (ok_s) return out_q8 != nullptr;
        }
    }
    // Shared-KV sparse MQA prefill (rows > 16, head_dim = 256, n_head = 16, dense_rows == 0):
    // SM80+ uses Tensor Core Flash Sparse MQA (cp.async + ldmatrix + mma.m16n8k16), while HIP / pre-SM80
    // (or STRATA_NEMO_SPARSE_TC=0) uses portable 16-head Shared-KV sparse MQA (16x VRAM bandwidth reduction).
    if (head_dim == 256 && n_head == 16 && rows > 16 && dense_rows == 0 && top_k > 0 && sel != nullptr) {
        static const bool sparse_tc_on = [] {
            const char* v = std::getenv("STRATA_NEMO_SPARSE_TC");
            return !(v && v[0] == '0');
        }();
        if (sparse_tc_on && nemo_device_is_sm80()) {
            attend_mqa_sparse_tc_kernel<<<(unsigned) rows, 128, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, at,
                                                                        scale, out);
            check_launch("attend mqa sparse tc");
        } else {
            attend_mqa_sparse_shared_kernel<<<(unsigned) rows, 512, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k,
                                                                            at, scale, out);
            check_launch("attend mqa sparse shared");
        }
        return false;
    }
    if (rows == 1 && head_dim == 256 && partial != nullptr && split_on) {
        const bool dense = dense_rows > 0;
        const int n_keys = dense ? (int) (pos + 1) : top_k;
        const int splits = std::max(1, std::min(kAttSplits, (n_keys + 63) / 64));
        const int per = (n_keys + splits - 1) / splits;
        float* pm = partial;
        float* pl = pm + (size_t) n_head * splits;
        float* pacc = pl + (size_t) n_head * splits;
        dim3 grid((unsigned) splits, (unsigned) n_head);
        attend_split_kernel<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, n_keys, dense ? 1 : 0, at, n_head, scale,
                                                   splits, per, pm, pl, pacc);
        check_launch("attend split");
        dim3 cgrid((unsigned) n_head, 1u);
        attend_split_combine_kernel<<<cgrid, 256, 0, s>>>(pm, pl, pacc, n_head, splits, head_dim, out, out_q8);
        check_launch("attend combine");
        return out_q8 != nullptr;
    }
    dim3 grid((unsigned) rows, (unsigned) n_head);
    if (head_dim == 256) {
        if (dense_rows >= rows)
            attend_kernel_dense<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, at, rows, n_head,
                                                       head_dim, scale, out);
        else if (dense_rows == 0)
            attend_kernel_sparse<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, at, rows, n_head,
                                                        head_dim, scale, out);
        else {
            // Mixed dense/sparse rows: dispatch each row subset separately.
            if (dense_rows > 0) {
                dim3 gd((unsigned) dense_rows, (unsigned) n_head);
                attend_kernel_dense<<<gd, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, at, dense_rows,
                                                         n_head, head_dim, scale, out);
            }
            const int sparse_rows = rows - dense_rows;
            if (sparse_rows > 0) {
                dim3 gs((unsigned) sparse_rows, (unsigned) n_head);
                attend_kernel_sparse<<<gs, kWarp, 0, s>>>(
                    q + (size_t) dense_rows * (size_t) n_head * (size_t) head_dim, k_cache, v_cache,
                    sel + (size_t) dense_rows * (size_t) sel_stride, sel_stride, top_k, at + dense_rows, sparse_rows,
                    n_head, head_dim, scale, out + (size_t) dense_rows * (size_t) n_head * (size_t) head_dim);
            }
        }
    } else {
        attend_kernel_generic<<<grid, kWarp, 0, s>>>(q, k_cache, v_cache, sel, sel_stride, top_k, dense_rows, at,
                                                     rows, n_head, head_dim, scale, out);
    }
    check_launch("attend");
    return false;
}

// ---------------------------------------------------------------- batched multi-group MXFP4 MMVQ (decode/verify MoE)

namespace {

__device__ __forceinline__ int mxfp4_load_int_b1(const uint8_t* p, int i32) {
    const int o = i32 * 4;
    return (int) ((uint32_t) p[o] | ((uint32_t) p[o + 1] << 8) | ((uint32_t) p[o + 2] << 16) |
                  ((uint32_t) p[o + 3] << 24));
}

__device__ __forceinline__ float mxfp4_e8m0_half(uint8_t e) {
    return __uint_as_float(e == 0 ? 0x00400000u : ((uint32_t) e << 23)) * 0.5f;
}

// Register-immediate codebook lookup for MXFP4 doubled E2M1 values:
// {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12}.
// Low nibbles of 4 bytes -> .x (elements 0..3 / 8..11), high nibbles -> .y (elements 16..19 / 24..27).
__device__ __forceinline__ int2 mxfp4_lookup_q4(int q4) {
    constexpr uint32_t t0 = 0x03020100u;  // 0, 1, 2, 3
    constexpr uint32_t t1 = 0x0c080604u;  // 4, 6, 8, 12
    constexpr uint32_t t2 = 0xfdfeff00u;  // 0, -1, -2, -3
    constexpr uint32_t t3 = 0xf4f8fafcu;  // -4, -6, -8, -12
#if defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    const uint32_t q_even = (uint32_t) q4;
    const uint32_t q_odd = (uint32_t) q4 >> 4;
    const uint32_t el = __builtin_amdgcn_perm(t1, t0, q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(t1, t0, q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(t3, t2, q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(t3, t2, q_odd & 0x07070707u);
    return make_int2((int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1)),
                     (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1)));
#else
    uint32_t tmp[2];
    const uint32_t sel_lh = 0x32103210u | (((uint32_t) q4 & 0x88888888u) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16u * i;
        const uint32_t low = __byte_perm(t0, t1, (uint32_t) q4 >> shift);
        const uint32_t high = __byte_perm(t2, t3, (uint32_t) q4 >> shift);
        tmp[i] = __byte_perm(low, high, sel_lh >> shift);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420u), (int) __byte_perm(tmp[0], tmp[1], 0x7531u));
#endif
}

template <int NC>
__device__ __forceinline__ void mxfp4_group_dot_cols(const uint8_t* __restrict__ w_row,
                                                     const Q81BlockM* __restrict__ x_base, float* __restrict__ y_base,
                                                     int row, int n_out, int nb, int lane, int blk_lane, int iqs,
                                                     int c0, int nc_actual) {
    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    for (int kb = blk_lane; kb < nb; kb += 16) {
        const uint8_t* b = w_row + (size_t) kb * 17u;
        const float dw = mxfp4_e8m0_half(b[0]);
        const uint8_t* qs = b + 1;
        const int2 v0 = mxfp4_lookup_q4(mxfp4_load_int_b1(qs, iqs));
        const int2 v1 = mxfp4_lookup_q4(mxfp4_load_int_b1(qs, iqs + 1));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (c < nc_actual) {
                const Q81BlockM* xb = x_base + (size_t) (c0 + c) * (size_t) nb + (size_t) kb;
                const int* q8 = reinterpret_cast<const int*>(xb->qs) + iqs;
                int sumi = STRATA_DP4A(v0.x, q8[0], 0);
                sumi = STRATA_DP4A(v0.y, q8[4], sumi);
                sumi = STRATA_DP4A(v1.x, q8[1], sumi);
                sumi = STRATA_DP4A(v1.y, q8[5], sumi);
                acc[c] += (dw * __low2float(xb->ds)) * (float) sumi;
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < nc_actual) {
            const float s = warp_sum(acc[c]);
            if (lane == 0) y_base[(size_t) (c0 + c) * (size_t) n_out + (size_t) row] = s;
        }
    }
}

__global__ void __launch_bounds__(128)
    mxfp4_mmvq_groups_kernel(const Mxfp4Group* __restrict__ groups, int n_groups, int n_in, int n_out) {
    const int g = (int) blockIdx.y;
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int row = (int) blockIdx.x * 4 + warp;
    if (g >= n_groups || row >= n_out) return;

    const Mxfp4Group grp = groups[g];
    const int ncols = grp.ncols;
    if (ncols <= 0) return;

    const int nb = n_in >> 5;
    const int blk_lane = lane >> 1;
    const int iqs = 2 * (lane & 1);
    const uint8_t* w_row = static_cast<const uint8_t*>(grp.w) + (size_t) row * (size_t) nb * 17u;
    const Q81BlockM* x_base = static_cast<const Q81BlockM*>(grp.x);
    float* y_base = grp.y;

    if (ncols == 1) {
        mxfp4_group_dot_cols<1>(w_row, x_base, y_base, row, n_out, nb, lane, blk_lane, iqs, 0, 1);
    } else if (ncols == 2) {
        mxfp4_group_dot_cols<2>(w_row, x_base, y_base, row, n_out, nb, lane, blk_lane, iqs, 0, 2);
    } else if (ncols <= 4) {
        mxfp4_group_dot_cols<4>(w_row, x_base, y_base, row, n_out, nb, lane, blk_lane, iqs, 0, ncols);
    } else if (ncols <= 8) {
        mxfp4_group_dot_cols<8>(w_row, x_base, y_base, row, n_out, nb, lane, blk_lane, iqs, 0, ncols);
    } else {
        for (int c0 = 0; c0 < ncols; c0 += 8) {
            const int nc = ncols - c0 < 8 ? (ncols - c0) : 8;
            mxfp4_group_dot_cols<8>(w_row, x_base, y_base, row, n_out, nb, lane, blk_lane, iqs, c0, nc);
        }
    }
}

}  // namespace

void mxfp4_mmvq_groups(const Mxfp4Group* d_groups, int n_groups, int n_in, int n_out, void* stream) {
    if (n_groups <= 0 || n_in <= 0 || n_out <= 0) return;
    dim3 grid((unsigned) ((n_out + 3) / 4), (unsigned) n_groups);
    mxfp4_mmvq_groups_kernel<<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(d_groups, n_groups, n_in, n_out);
    check_launch("mxfp4_mmvq_groups");
}

// ---------------------------------------------------------------- zero-copy indexed IQ4_XS draft head GEMV

namespace {

struct Iq4XsBlockM {
    __half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
static_assert(sizeof(Iq4XsBlockM) == 136, "iq4_xs block size");

// Register-immediate codebook lookup for GGML IQ4_NL/IQ4_XS:
// {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}.
__device__ __forceinline__ int2 iq4nl_lookup_q4(int q4) {
    constexpr uint32_t t0 = 0xbfad9881u;  // -127, -104, -83, -65
    constexpr uint32_t t1 = 0xf6eaddcfu;  // -49, -35, -22, -10
    constexpr uint32_t t2 = 0x26190d01u;  // 1, 13, 25, 38
    constexpr uint32_t t3 = 0x71594535u;  // 53, 69, 89, 113
#if defined(__HIPCC__) || defined(STRATA_HIP_GFX906)
    const uint32_t q_even = (uint32_t) q4;
    const uint32_t q_odd = (uint32_t) q4 >> 4;
    const uint32_t el = __builtin_amdgcn_perm(t1, t0, q_even & 0x07070707u);
    const uint32_t ol = __builtin_amdgcn_perm(t1, t0, q_odd & 0x07070707u);
    const uint32_t eh = __builtin_amdgcn_perm(t3, t2, q_even & 0x07070707u);
    const uint32_t oh = __builtin_amdgcn_perm(t3, t2, q_odd & 0x07070707u);
    return make_int2((int) __builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_even & 0x08080808u) >> 1)),
                     (int) __builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_odd & 0x08080808u) >> 1)));
#else
    uint32_t tmp[2];
    const uint32_t sel_lh = 0x32103210u | (((uint32_t) q4 & 0x88888888u) >> 1);
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t shift = 16u * i;
        const uint32_t low = __byte_perm(t0, t1, (uint32_t) q4 >> shift);
        const uint32_t high = __byte_perm(t2, t3, (uint32_t) q4 >> shift);
        tmp[i] = __byte_perm(low, high, sel_lh >> shift);
    }
    return make_int2((int) __byte_perm(tmp[0], tmp[1], 0x6420u), (int) __byte_perm(tmp[0], tmp[1], 0x7531u));
#endif
}

__global__ void __launch_bounds__(128)
    indexed_iq4_xs_gemv_kernel(const Iq4XsBlockM* __restrict__ w, const int32_t* __restrict__ ids,
                               const Q81BlockM* __restrict__ xq, float* __restrict__ y, int n_in, int count) {
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int out_row = (int) blockIdx.x * 4 + warp;
    if (out_row >= count) return;

    const int src_row = ids[out_row];
    const int nb = n_in >> 8;  // n_in / 256
    const Iq4XsBlockM* w_row = w + (size_t) src_row * (size_t) nb;
    const int total_sb = nb * 8;
    float acc = 0.0f;

    for (int sb = lane; sb < total_sb; sb += 32) {
        const int kb = sb >> 3;
        const int is = sb & 7;
        const Iq4XsBlockM* b = w_row + kb;
        const Q81BlockM* xb = xq + sb;
        const int* q8 = reinterpret_cast<const int*>(xb->qs);
        const uint8_t* qs = b->qs + is * 16;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q4 = mxfp4_load_int_b1(qs, j);
            const int2 v = iq4nl_lookup_q4(q4);
            sumi = STRATA_DP4A(v.x, q8[j], sumi);
            sumi = STRATA_DP4A(v.y, q8[j + 4], sumi);
        }
        const int ls = ((b->scales_l[is >> 1] >> ((is & 1) << 2)) & 0x0f) | (((b->scales_h >> (is << 1)) & 0x03) << 4);
        const float d = __half2float(b->d) * __low2float(xb->ds);
        acc += d * (float) (sumi * (ls - 32));
    }
    const float total = warp_sum(acc);
    if (lane == 0) y[out_row] = total;
}

}  // namespace

void indexed_iq4_xs_gemv(const void* w, const int32_t* ids, const void* xq, float* y, int n_in, int count,
                         void* stream) {
    if (count <= 0 || n_in <= 0) return;
    const unsigned blocks = (unsigned) ((count + 3) / 4);
    indexed_iq4_xs_gemv_kernel<<<blocks, 128, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Iq4XsBlockM*>(w), ids, static_cast<const Q81BlockM*>(xq), y, n_in, count);
    check_launch("indexed_iq4_xs_gemv");
}

}  // namespace strata::poly::nemochonk
