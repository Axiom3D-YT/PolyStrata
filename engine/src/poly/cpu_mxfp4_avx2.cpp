// src/poly/cpu_mxfp4_avx2.cpp - PolyStrata's AVX2+FMA+F16C MXFP4 CPU expert kernels:
//   1. dot_mxfp4_q8_0_rows_avx2 / _scaled: one MXFP4 weight row against M Q8_0 activation rows (weight unpacked once).
//   2. dot_mxfp4_q8_0_x4_avx2: four MXFP4 weight rows against one Q8_0 activation row (activation loaded once).
//
// Compiled with AVX2+FMA+F16C and selected at runtime when the CPU reports AVX2 (without AVX-512).
// Accumulation order matches one-row Strata dot_mxfp4_q8_0 bit for bit.
#include "../quant/x86/tier_common.hpp"

#define MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)

namespace strata::poly::detail {

using strata::quant::e8m0_to_fp32_half;
using strata::quant::h2f;

static inline float hsum_float_8_avx2(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

static inline int hsum_i32_8_avx2(const __m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

#if defined(_MSC_VER) && !defined(__clang__)
#define STRATA_MXFP4_UNROLL
#else
#define STRATA_MXFP4_UNROLL _Pragma("unroll")
#endif

static constexpr int8_t kFp4Avx2[16] = {
    0,  1,  2,  3,  4,  6,  8, 12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

template <int M, bool USE_DY>
static void dot_mxfp4_q8_0_rows_avx2_impl(int n, const void* STRATA_RESTRICT vx, const void* const* STRATA_RESTRICT vy,
                                          const float* const* STRATA_RESTRICT dy, float* STRATA_RESTRICT out) {
    assert(n % QK_MXFP4 == 0);
    const block_mxfp4* STRATA_RESTRICT x = (const block_mxfp4*) vx;
    const int nb = n / QK_MXFP4;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kFp4Avx2));
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    const block_q8_0* y[M];
    const float* dyv[M];
    STRATA_MXFP4_UNROLL
    for (int r = 0; r < M; ++r) {
        y[r] = (const block_q8_0*) vy[r];
        dyv[r] = USE_DY ? dy[r] : nullptr;
    }
    __m256 acc1[M], acc2[M];
    STRATA_MXFP4_UNROLL
    for (int r = 0; r < M; ++r) {
        acc1[r] = _mm256_setzero_ps();
        acc2[r] = _mm256_setzero_ps();
    }

    auto unpack = [&](int ib) -> __m256i {
        const __m128i raw = _mm_loadu_si128((const __m128i*) x[ib].qs);
        const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
        return _mm256_shuffle_epi8(lut, nib);
    };

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (ib + 4 < nb) _mm_prefetch((const char*) &x[ib + 4], _MM_HINT_T0);
        const __m256i w0 = unpack(ib);
        const __m256i a0 = _mm256_abs_epi8(w0);
        const float ex0 = e8m0_to_fp32_half(x[ib].e);
    STRATA_MXFP4_UNROLL
        for (int r = 0; r < M; ++r) {
            const __m256i q0 = _mm256_loadu_si256((const __m256i*) y[r][ib].qs);
            const __m256i sy0 = _mm256_sign_epi8(q0, w0);
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(a0, sy0), ones);
            const float d0 = USE_DY ? dyv[r][ib] : h2f(y[r][ib].d);
            acc1[r] = _mm256_fmadd_ps(_mm256_set1_ps(d0 * ex0), _mm256_cvtepi32_ps(p0), acc1[r]);
        }
        const __m256i w1 = unpack(ib + 1);
        const __m256i a1 = _mm256_abs_epi8(w1);
        const float ex1 = e8m0_to_fp32_half(x[ib + 1].e);
    STRATA_MXFP4_UNROLL
        for (int r = 0; r < M; ++r) {
            const __m256i q1 = _mm256_loadu_si256((const __m256i*) y[r][ib + 1].qs);
            const __m256i sy1 = _mm256_sign_epi8(q1, w1);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(a1, sy1), ones);
            const float d1 = USE_DY ? dyv[r][ib + 1] : h2f(y[r][ib + 1].d);
            acc2[r] = _mm256_fmadd_ps(_mm256_set1_ps(d1 * ex1), _mm256_cvtepi32_ps(p1), acc2[r]);
        }
    }

    int tail_sum[M];
    float tail_d[M];
    const bool has_tail = ib < nb;
    if (has_tail) {
        const __m256i w = unpack(ib);
        const __m256i a = _mm256_abs_epi8(w);
        const float ex = e8m0_to_fp32_half(x[ib].e);
    STRATA_MXFP4_UNROLL
        for (int r = 0; r < M; ++r) {
            const __m256i q = _mm256_loadu_si256((const __m256i*) y[r][ib].qs);
            const __m256i sy = _mm256_sign_epi8(q, w);
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(a, sy), ones);
            tail_sum[r] = hsum_i32_8_avx2(p);
            const float d = USE_DY ? dyv[r][ib] : h2f(y[r][ib].d);
            tail_d[r] = d * ex;
        }
    }
    STRATA_MXFP4_UNROLL
    for (int r = 0; r < M; ++r) {
        float sum = hsum_float_8_avx2(_mm256_add_ps(acc1[r], acc2[r]));
        if (has_tail) sum += tail_d[r] * (float) tail_sum[r];
        out[r] = sum;
    }
}

void dot_mxfp4_q8_0_rows_avx2(int n, int rows, float* s, const void* w, const void* const* a) {
    int r = 0;
    while (rows - r >= 4) {
        dot_mxfp4_q8_0_rows_avx2_impl<4, false>(n, w, a + r, nullptr, s + r);
        r += 4;
    }
    if (rows - r >= 2) {
        dot_mxfp4_q8_0_rows_avx2_impl<2, false>(n, w, a + r, nullptr, s + r);
        r += 2;
    }
    if (rows - r >= 1) dot_mxfp4_q8_0_rows_avx2_impl<1, false>(n, w, a + r, nullptr, s + r);
}

void dot_mxfp4_q8_0_rows_scaled_avx2(int n, int rows, float* s, const void* w, const void* const* a,
                                     const float* const* dy) {
    int r = 0;
    while (rows - r >= 4) {
        dot_mxfp4_q8_0_rows_avx2_impl<4, true>(n, w, a + r, dy + r, s + r);
        r += 4;
    }
    if (rows - r >= 2) {
        dot_mxfp4_q8_0_rows_avx2_impl<2, true>(n, w, a + r, dy + r, s + r);
        r += 2;
    }
    if (rows - r >= 1) dot_mxfp4_q8_0_rows_avx2_impl<1, true>(n, w, a + r, dy + r, s + r);
}

void dot_mxfp4_q8_0_x4_avx2(int n, float out[4], const void* w_base, size_t row_bytes, const void* vy) {
    assert(n % QK_MXFP4 == 0);
    const int nb = n / QK_MXFP4;
    const uint8_t* wb = (const uint8_t*) w_base;
    const block_mxfp4* x0 = (const block_mxfp4*) (wb + 0 * row_bytes);
    const block_mxfp4* x1 = (const block_mxfp4*) (wb + 1 * row_bytes);
    const block_mxfp4* x2 = (const block_mxfp4*) (wb + 2 * row_bytes);
    const block_mxfp4* x3 = (const block_mxfp4*) (wb + 3 * row_bytes);
    const block_q8_0* STRATA_RESTRICT y = (const block_q8_0*) vy;

    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kFp4Avx2));
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);

    __m256 acc1[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};
    __m256 acc2[4] = {_mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps(), _mm256_setzero_ps()};

    auto step_one = [&](const block_mxfp4* xr, int ib, const __m256i q8, float dy, __m256& acc) {
        const __m128i raw = _mm_loadu_si128((const __m128i*) xr[ib].qs);
        const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
        const __m256i w = _mm256_shuffle_epi8(lut, nib);
        const __m256i a = _mm256_abs_epi8(w);
        const __m256i sy = _mm256_sign_epi8(q8, w);
        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(a, sy), ones);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(dy * e8m0_to_fp32_half(xr[ib].e)), _mm256_cvtepi32_ps(p), acc);
    };

    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        const __m256i q0 = _mm256_loadu_si256((const __m256i*) y[ib].qs);
        const float dy0 = h2f(y[ib].d);
        step_one(x0, ib, q0, dy0, acc1[0]);
        step_one(x1, ib, q0, dy0, acc1[1]);
        step_one(x2, ib, q0, dy0, acc1[2]);
        step_one(x3, ib, q0, dy0, acc1[3]);

        const __m256i q1 = _mm256_loadu_si256((const __m256i*) y[ib + 1].qs);
        const float dy1 = h2f(y[ib + 1].d);
        step_one(x0, ib + 1, q1, dy1, acc2[0]);
        step_one(x1, ib + 1, q1, dy1, acc2[1]);
        step_one(x2, ib + 1, q1, dy1, acc2[2]);
        step_one(x3, ib + 1, q1, dy1, acc2[3]);
    }

    float tail[4] = {0.f, 0.f, 0.f, 0.f};
    if (ib < nb) {
        const __m256i q = _mm256_loadu_si256((const __m256i*) y[ib].qs);
        const float dy = h2f(y[ib].d);
        const block_mxfp4* xs[4] = {x0, x1, x2, x3};
        for (int r = 0; r < 4; ++r) {
            const __m128i raw = _mm_loadu_si128((const __m128i*) xs[r][ib].qs);
            const __m256i nib = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(raw, 4), raw), m4b);
            const __m256i w = _mm256_shuffle_epi8(lut, nib);
            const __m256i a = _mm256_abs_epi8(w);
            const __m256i sy = _mm256_sign_epi8(q, w);
            const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(a, sy), ones);
            tail[r] = dy * e8m0_to_fp32_half(xs[r][ib].e) * (float) hsum_i32_8_avx2(p);
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = hsum_float_8_avx2(_mm256_add_ps(acc1[r], acc2[r])) + tail[r];
}

}  // namespace strata::poly::detail
