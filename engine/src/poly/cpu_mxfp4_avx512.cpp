// src/poly/cpu_mxfp4_avx512.cpp - PolyStrata's own MXFP4 CPU expert kernels: a weight row against several Q8_0
// activations, two weight rows sharing prepared activations, and the activation preparation they use.
//
// Compiled with the AVX-512 F/DQ/BW/VL + VNNI flags (the same tier as strata_quant's x86 dots) and only selected at
// runtime when the CPU reports that ISA.  The dot products keep the bits of one-row Strata dot_mxfp4_q8_0.
#include "../quant/x86/tier_common.hpp"

#define MM256_SET_M128I(a, b) _mm256_insertf128_si256(_mm256_castsi128_si256(b), (a), 1)

namespace strata::poly::detail {

using strata::quant::e8m0_to_fp32_half;
using strata::quant::h2f;

static inline float hsum_float_8(const __m256 x) {
    __m128 res = _mm256_extractf128_ps(x, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(x));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));
    return _mm_cvtss_f32(res);
}

// One MXFP4 weight row against M Q8_0 activation rows: the weight blocks are decoded once per pass and shared by
// M activations (M <= 8), with the E2M1 signs moved onto the activation bytes (vpabsb/vpsignb/vpdpbusd) and the
// activation block scale either loaded from precomputed floats (USE_DY) or converted from its half.
static inline int hsum_i32_8_mx(const __m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

template <int M, bool USE_DY>
void dot_mxfp4_q8_0_rows_impl(int n, const void* STRATA_RESTRICT vx, const void* const* STRATA_RESTRICT vy,
                              const float* const* STRATA_RESTRICT dy, float* STRATA_RESTRICT out) {
    assert(n % QK_MXFP4 == 0);
    const block_mxfp4* STRATA_RESTRICT x = (const block_mxfp4*) vx;
    const int nb = n / QK_MXFP4;
    static constexpr int8_t kFp4[16] = {
        0,  1,  2,  3,  4,  6,  8, 12,
        0, -1, -2, -3, -4, -6, -8, -12,
    };
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kFp4));
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const block_q8_0* y[M];
    const float* dyv[M];
#pragma unroll
    for (int r = 0; r < M; ++r) {
        y[r] = (const block_q8_0*) vy[r];
        dyv[r] = USE_DY ? dy[r] : nullptr;
    }
    __m256 acc1[M], acc2[M];
#pragma unroll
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
        const __m256i w1 = unpack(ib + 1);
        const __m256i a0 = _mm256_abs_epi8(w0);
        const __m256i a1 = _mm256_abs_epi8(w1);
        const float ex0 = e8m0_to_fp32_half(x[ib].e);
        const float ex1 = e8m0_to_fp32_half(x[ib + 1].e);
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const __m256i q0 = _mm256_loadu_si256((const __m256i*) y[r][ib].qs);
            const __m256i q1 = _mm256_loadu_si256((const __m256i*) y[r][ib + 1].qs);
            const __m256i p0 = _mm256_dpbusd_epi32(zero, a0, _mm256_sign_epi8(q0, w0));
            const __m256i p1 = _mm256_dpbusd_epi32(zero, a1, _mm256_sign_epi8(q1, w1));
            const float d0 = USE_DY ? dyv[r][ib] : h2f(y[r][ib].d);
            const float d1 = USE_DY ? dyv[r][ib + 1] : h2f(y[r][ib + 1].d);
            const __m256 sc0 = _mm256_set1_ps(d0 * ex0);
            const __m256 sc1 = _mm256_set1_ps(d1 * ex1);
            acc1[r] = _mm256_fmadd_ps(sc0, _mm256_cvtepi32_ps(p0), acc1[r]);
            acc2[r] = _mm256_fmadd_ps(sc1, _mm256_cvtepi32_ps(p1), acc2[r]);
        }
    }
    int tail_sum[M];
    float tail_d[M];
    const bool has_tail = ib < nb;
    if (has_tail) {
        const __m256i w = unpack(ib);
        const __m256i a = _mm256_abs_epi8(w);
        const float ex = e8m0_to_fp32_half(x[ib].e);
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const __m256i q = _mm256_loadu_si256((const __m256i*) y[r][ib].qs);
            const __m256i p = _mm256_dpbusd_epi32(zero, a, _mm256_sign_epi8(q, w));
            tail_sum[r] = hsum_i32_8_mx(p);
            const float d = USE_DY ? dyv[r][ib] : h2f(y[r][ib].d);
            tail_d[r] = d * ex;
        }
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
        float sum = hsum_float_8(_mm256_add_ps(acc1[r], acc2[r]));
        if (has_tail) sum += tail_d[r] * (float) tail_sum[r];
        out[r] = sum;
    }
}

void dot_mxfp4_q8_0_rows(int n, int rows, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT w,
                         const void* const* STRATA_RESTRICT a) {
    int r = 0;
    while (rows - r >= 8) {
        dot_mxfp4_q8_0_rows_impl<8, false>(n, w, a + r, nullptr, s + r);
        r += 8;
    }
    while (rows - r >= 4) {
        dot_mxfp4_q8_0_rows_impl<4, false>(n, w, a + r, nullptr, s + r);
        r += 4;
    }
    if (rows - r >= 2) {
        dot_mxfp4_q8_0_rows_impl<2, false>(n, w, a + r, nullptr, s + r);
        r += 2;
    }
    if (rows - r >= 1) dot_mxfp4_q8_0_rows_impl<1, false>(n, w, a + r, nullptr, s + r);
}

void dot_mxfp4_q8_0_rows_scaled(int n, int rows, float* STRATA_RESTRICT s, const void* STRATA_RESTRICT w,
                                const void* const* STRATA_RESTRICT a, const float* const* STRATA_RESTRICT dy) {
    int r = 0;
    while (rows - r >= 8) {
        dot_mxfp4_q8_0_rows_impl<8, true>(n, w, a + r, dy + r, s + r);
        r += 8;
    }
    while (rows - r >= 4) {
        dot_mxfp4_q8_0_rows_impl<4, true>(n, w, a + r, dy + r, s + r);
        r += 4;
    }
    if (rows - r >= 2) {
        dot_mxfp4_q8_0_rows_impl<2, true>(n, w, a + r, dy + r, s + r);
        r += 2;
    }
    if (rows - r >= 1) dot_mxfp4_q8_0_rows_impl<1, true>(n, w, a + r, dy + r, s + r);
}


// Two weight rows at once, sharing each activation's packed Q8_0 codes and +12 bias seeds between the two rows.
// A 512-bit accumulator holds the even block (low 256 bits) and odd block (high 256 bits) so one vpdpbusd and one
// vfmadd per activation and block pair suffice; low/high are folded before hsum_float_8 like dot_mxfp4_q8_0.
template <int M>
void dot_mxfp4_q8_0_x2_rows_qp_m(int n, const void* STRATA_RESTRICT vw, size_t row_bytes, float* STRATA_RESTRICT out0,
                                 float* STRATA_RESTRICT out1, const void* const* STRATA_RESTRICT qp,
                                 const float* const* STRATA_RESTRICT dy, const void* const* STRATA_RESTRICT sd) {
    assert(n % QK_MXFP4 == 0);
    const int nb = n / QK_MXFP4;
    const uint8_t* STRATA_RESTRICT x0 = (const uint8_t*) vw;
    const uint8_t* STRATA_RESTRICT x1 = x0 + row_bytes;
    static constexpr uint8_t kP12[16] = {
        12, 13, 14, 15, 16, 18, 20, 24,
        12, 11, 10,  9,  8,  6,  4,  0,
    };
    static constexpr int8_t kSgn[16] = {
        0,  1,  2,  3,  4,  6,  8, 12,
        0, -1, -2, -3, -4, -6, -8, -12,
    };
    const __m256i lutp = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kP12));
    const __m256i luts = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kSgn));
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    alignas(64) static constexpr int32_t kRep[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    const __m512i rep = _mm512_load_si512((const __m512i*) kRep);
    const uint8_t* qpv[M];
    const float* dyv[M];
    const uint8_t* sdv[M];
#pragma unroll
    for (int r = 0; r < M; ++r) {
        qpv[r] = (const uint8_t*) qp[r];
        dyv[r] = dy[r];
        sdv[r] = (const uint8_t*) sd[r];
    }
    __m512 acc0[M], acc1[M];
#pragma unroll
    for (int r = 0; r < M; ++r) {
        acc0[r] = _mm512_setzero_ps();
        acc1[r] = _mm512_setzero_ps();
    }
    auto upair = [&](const uint8_t* x, int ib) -> __m512i {
        const __m128i r0 = _mm_loadu_si128((const __m128i*) (x + (size_t) ib * 17 + 1));
        const __m128i r1 = _mm_loadu_si128((const __m128i*) (x + (size_t) (ib + 1) * 17 + 1));
        const __m256i n0 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(r0, 4), r0), m4b);
        const __m256i n1 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(r1, 4), r1), m4b);
        const __m256i u0 = _mm256_shuffle_epi8(lutp, n0);
        const __m256i u1 = _mm256_shuffle_epi8(lutp, n1);
        return _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
    };
    auto scalepair = [](float d0, float d1, __m128 expair, __m512i repv) -> __m512 {
        // (d0 * ex0, d1 * ex1) replicated to 8 lanes each
        __m128 dp = _mm_setr_ps(d0, d1, 0.0f, 0.0f);
        return _mm512_permutexvar_ps(repv, _mm512_castps128_ps512(_mm_mul_ps(dp, expair)));
    };
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (ib + 4 < nb) {
            _mm_prefetch((const char*) (x0 + (size_t) (ib + 4) * 17), _MM_HINT_T0);
            _mm_prefetch((const char*) (x1 + (size_t) (ib + 4) * 17), _MM_HINT_T0);
        }
        const __m512i uz0 = upair(x0, ib);
        const __m512i uz1 = upair(x1, ib);
        const __m128 ex0 = _mm_setr_ps(e8m0_to_fp32_half(x0[(size_t) ib * 17]),
                                       e8m0_to_fp32_half(x0[(size_t) (ib + 1) * 17]), 0.0f, 0.0f);
        const __m128 ex1 = _mm_setr_ps(e8m0_to_fp32_half(x1[(size_t) ib * 17]),
                                       e8m0_to_fp32_half(x1[(size_t) (ib + 1) * 17]), 0.0f, 0.0f);
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const __m512i qz = _mm512_loadu_si512((const void*) (qpv[r] + (size_t) ib * 32));
            const __m512i seed = _mm512_loadu_si512((const void*) (sdv[r] + (size_t) ib * 32));
            const __m512i p0 = _mm512_dpbusd_epi32(seed, uz0, qz);
            const __m512i p1 = _mm512_dpbusd_epi32(seed, uz1, qz);
            const float* dr = dyv[r] + ib;
            const __m512 sc0 = scalepair(dr[0], dr[1], ex0, rep);
            const __m512 sc1 = scalepair(dr[0], dr[1], ex1, rep);
            acc0[r] = _mm512_fmadd_ps(sc0, _mm512_cvtepi32_ps(p0), acc0[r]);
            acc1[r] = _mm512_fmadd_ps(sc1, _mm512_cvtepi32_ps(p1), acc1[r]);
        }
    }
    float tail_d0[M], tail_d1[M];
    int tail_s0[M], tail_s1[M];
    const bool has_tail = ib < nb;
    if (has_tail) {
        const int tb = ib;
        const __m256i w0 = _mm256_shuffle_epi8(luts, _mm256_and_si256(
            MM256_SET_M128I(_mm_srli_epi16(_mm_loadu_si128((const __m128i*) (x0 + (size_t) tb * 17 + 1)), 4),
                            _mm_loadu_si128((const __m128i*) (x0 + (size_t) tb * 17 + 1))), m4b));
        const __m256i w1 = _mm256_shuffle_epi8(luts, _mm256_and_si256(
            MM256_SET_M128I(_mm_srli_epi16(_mm_loadu_si128((const __m128i*) (x1 + (size_t) tb * 17 + 1)), 4),
                            _mm_loadu_si128((const __m128i*) (x1 + (size_t) tb * 17 + 1))), m4b));
        const __m256i a0 = _mm256_abs_epi8(w0), a1 = _mm256_abs_epi8(w1);
        const float ex0 = e8m0_to_fp32_half(x0[(size_t) tb * 17]);
        const float ex1 = e8m0_to_fp32_half(x1[(size_t) tb * 17]);
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const __m256i q = _mm256_loadu_si256((const __m256i*) (qpv[r] + (size_t) tb * 32));
            tail_s0[r] = hsum_i32_8_mx(_mm256_dpbusd_epi32(zero, a0, _mm256_sign_epi8(q, w0)));
            tail_s1[r] = hsum_i32_8_mx(_mm256_dpbusd_epi32(zero, a1, _mm256_sign_epi8(q, w1)));
            tail_d0[r] = dyv[r][tb];
            tail_d1[r] = dyv[r][tb];
            tail_d0[r] *= ex0;
            tail_d1[r] *= ex1;
        }
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
        float s0 = hsum_float_8(_mm256_add_ps(_mm512_castps512_ps256(acc0[r]), _mm512_extractf32x8_ps(acc0[r], 1)));
        float s1 = hsum_float_8(_mm256_add_ps(_mm512_castps512_ps256(acc1[r]), _mm512_extractf32x8_ps(acc1[r], 1)));
        if (has_tail) {
            s0 += tail_d0[r] * (float) tail_s0[r];
            s1 += tail_d1[r] * (float) tail_s1[r];
        }
        out0[r] = s0;
        out1[r] = s1;
    }
}

void dot_mxfp4_q8_0_x2_rows_qp(int n, int rows, float* s0, float* s1, const void* w_base, size_t row_bytes,
                               const void* const* qpack, const float* const* dy, const void* const* seeds) {
    int r = 0;
    for (; rows - r >= 8; r += 8)
        dot_mxfp4_q8_0_x2_rows_qp_m<8>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r, seeds + r);
    switch (rows - r) {
        case 7: dot_mxfp4_q8_0_x2_rows_qp_m<7>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r, seeds + r); break;
        case 6: dot_mxfp4_q8_0_x2_rows_qp_m<6>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r, seeds + r); break;
        case 5: dot_mxfp4_q8_0_x2_rows_qp_m<5>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r, seeds + r); break;
        case 4: dot_mxfp4_q8_0_x2_rows_qp_m<4>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r, seeds + r); break;
        case 3: dot_mxfp4_q8_0_x2_rows_qp_m<3>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r, seeds + r); break;
        case 2: dot_mxfp4_q8_0_x2_rows_qp_m<2>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r, seeds + r); break;
        case 1: dot_mxfp4_q8_0_x2_rows_qp_m<1>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r, seeds + r); break;
        default: break;
    }
}

// Two weight rows at once with the sign trick: packed Q8_0 codes and precomputed float scales only, no +12 bias
// seeds.  Half the activation footprint of the +12 kernel keeps K = 4096 activations in L1 while the 512-bit
// pair-block accumulator still folds even and odd blocks before the final hsum, bit for bit as dot_mxfp4_q8_0.
template <int M>
void dot_mxfp4_q8_0_x2_rows_sign_m(int n, const void* STRATA_RESTRICT vw, size_t row_bytes,
                                   float* STRATA_RESTRICT out0, float* STRATA_RESTRICT out1,
                                   const void* const* STRATA_RESTRICT qp, const float* const* STRATA_RESTRICT dy) {
    assert(n % QK_MXFP4 == 0);
    const int nb = n / QK_MXFP4;
    const uint8_t* STRATA_RESTRICT x0 = (const uint8_t*) vw;
    const uint8_t* STRATA_RESTRICT x1 = x0 + row_bytes;
    static constexpr int8_t kSgn[16] = {
        0,  1,  2,  3,  4,  6,  8, 12,
        0, -1, -2, -3, -4, -6, -8, -12,
    };
    const __m256i luts = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i*) kSgn));
    const __m256i m4b = _mm256_set1_epi8(0x0F);
    const __m256i zero = _mm256_setzero_si256();
    const __m512i z512 = _mm512_setzero_si512();
    alignas(64) static constexpr int32_t kRep[16] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1};
    const __m512i rep = _mm512_load_si512((const __m512i*) kRep);
    const uint8_t* qpv[M];
    const float* dyv[M];
#pragma unroll
    for (int r = 0; r < M; ++r) {
        qpv[r] = (const uint8_t*) qp[r];
        dyv[r] = dy[r];
    }
    __m512 acc0[M], acc1[M];
#pragma unroll
    for (int r = 0; r < M; ++r) {
        acc0[r] = _mm512_setzero_ps();
        acc1[r] = _mm512_setzero_ps();
    }
    auto upair = [&](const uint8_t* x, int ib) -> __m512i {
        const __m128i r0 = _mm_loadu_si128((const __m128i*) (x + (size_t) ib * 17 + 1));
        const __m128i r1 = _mm_loadu_si128((const __m128i*) (x + (size_t) (ib + 1) * 17 + 1));
        const __m256i n0 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(r0, 4), r0), m4b);
        const __m256i n1 = _mm256_and_si256(MM256_SET_M128I(_mm_srli_epi16(r1, 4), r1), m4b);
        const __m256i u0 = _mm256_shuffle_epi8(luts, n0);
        const __m256i u1 = _mm256_shuffle_epi8(luts, n1);
        return _mm512_inserti64x4(_mm512_castsi256_si512(u0), u1, 1);
    };
    auto scalepair = [](float d0, float d1, __m128 expair, __m512i repv) -> __m512 {
        __m128 dp = _mm_setr_ps(d0, d1, 0.0f, 0.0f);
        return _mm512_permutexvar_ps(repv, _mm512_castps128_ps512(_mm_mul_ps(dp, expair)));
    };
    int ib = 0;
    for (; ib + 1 < nb; ib += 2) {
        if (ib + 4 < nb) {
            _mm_prefetch((const char*) (x0 + (size_t) (ib + 4) * 17), _MM_HINT_T0);
            _mm_prefetch((const char*) (x1 + (size_t) (ib + 4) * 17), _MM_HINT_T0);
        }
        const __m512i w0 = upair(x0, ib);
        const __m512i w1 = upair(x1, ib);
        const __m512i aw0 = _mm512_abs_epi8(w0);
        const __m512i aw1 = _mm512_abs_epi8(w1);
        const __mmask64 neg0 = _mm512_movepi8_mask(w0);
        const __mmask64 neg1 = _mm512_movepi8_mask(w1);
        const __m128 ex0 = _mm_setr_ps(e8m0_to_fp32_half(x0[(size_t) ib * 17]),
                                       e8m0_to_fp32_half(x0[(size_t) (ib + 1) * 17]), 0.0f, 0.0f);
        const __m128 ex1 = _mm_setr_ps(e8m0_to_fp32_half(x1[(size_t) ib * 17]),
                                       e8m0_to_fp32_half(x1[(size_t) (ib + 1) * 17]), 0.0f, 0.0f);
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const __m512i qz = _mm512_loadu_si512((const void*) (qpv[r] + (size_t) ib * 32));
            const __m512i sq0 = _mm512_mask_sub_epi8(qz, neg0, z512, qz);
            const __m512i sq1 = _mm512_mask_sub_epi8(qz, neg1, z512, qz);
            const __m512i p0 = _mm512_dpbusd_epi32(z512, aw0, sq0);
            const __m512i p1 = _mm512_dpbusd_epi32(z512, aw1, sq1);
            const float* dr = dyv[r] + ib;
            const __m512 sc0 = scalepair(dr[0], dr[1], ex0, rep);
            const __m512 sc1 = scalepair(dr[0], dr[1], ex1, rep);
            acc0[r] = _mm512_fmadd_ps(sc0, _mm512_cvtepi32_ps(p0), acc0[r]);
            acc1[r] = _mm512_fmadd_ps(sc1, _mm512_cvtepi32_ps(p1), acc1[r]);
        }
    }
    float tail_d0[M], tail_d1[M];
    int tail_s0[M], tail_s1[M];
    const bool has_tail = ib < nb;
    if (has_tail) {
        const int tb = ib;
        const __m256i w0 = _mm256_shuffle_epi8(luts, _mm256_and_si256(
            MM256_SET_M128I(_mm_srli_epi16(_mm_loadu_si128((const __m128i*) (x0 + (size_t) tb * 17 + 1)), 4),
                            _mm_loadu_si128((const __m128i*) (x0 + (size_t) tb * 17 + 1))), m4b));
        const __m256i w1 = _mm256_shuffle_epi8(luts, _mm256_and_si256(
            MM256_SET_M128I(_mm_srli_epi16(_mm_loadu_si128((const __m128i*) (x1 + (size_t) tb * 17 + 1)), 4),
                            _mm_loadu_si128((const __m128i*) (x1 + (size_t) tb * 17 + 1))), m4b));
        const __m256i a0 = _mm256_abs_epi8(w0), a1 = _mm256_abs_epi8(w1);
        const float ex0 = e8m0_to_fp32_half(x0[(size_t) tb * 17]);
        const float ex1 = e8m0_to_fp32_half(x1[(size_t) tb * 17]);
#pragma unroll
        for (int r = 0; r < M; ++r) {
            const __m256i q = _mm256_loadu_si256((const __m256i*) (qpv[r] + (size_t) tb * 32));
            tail_s0[r] = hsum_i32_8_mx(_mm256_dpbusd_epi32(zero, a0, _mm256_sign_epi8(q, w0)));
            tail_s1[r] = hsum_i32_8_mx(_mm256_dpbusd_epi32(zero, a1, _mm256_sign_epi8(q, w1)));
            tail_d0[r] = dyv[r][tb] * ex0;
            tail_d1[r] = dyv[r][tb] * ex1;
        }
    }
#pragma unroll
    for (int r = 0; r < M; ++r) {
        float s0 = hsum_float_8(_mm256_add_ps(_mm512_castps512_ps256(acc0[r]), _mm512_extractf32x8_ps(acc0[r], 1)));
        float s1 = hsum_float_8(_mm256_add_ps(_mm512_castps512_ps256(acc1[r]), _mm512_extractf32x8_ps(acc1[r], 1)));
        if (has_tail) {
            s0 += tail_d0[r] * (float) tail_s0[r];
            s1 += tail_d1[r] * (float) tail_s1[r];
        }
        out0[r] = s0;
        out1[r] = s1;
    }
}

void dot_mxfp4_q8_0_x2_rows_sign(int n, int rows, float* s0, float* s1, const void* w_base, size_t row_bytes,
                                 const void* const* qpack, const float* const* dy) {
    int r = 0;
    for (; rows - r >= 8; r += 8)
        dot_mxfp4_q8_0_x2_rows_sign_m<8>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r);
    switch (rows - r) {
        case 7: dot_mxfp4_q8_0_x2_rows_sign_m<7>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r); break;
        case 6: dot_mxfp4_q8_0_x2_rows_sign_m<6>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r); break;
        case 5: dot_mxfp4_q8_0_x2_rows_sign_m<5>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r); break;
        case 4: dot_mxfp4_q8_0_x2_rows_sign_m<4>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r); break;
        case 3: dot_mxfp4_q8_0_x2_rows_sign_m<3>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r); break;
        case 2: dot_mxfp4_q8_0_x2_rows_sign_m<2>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r); break;
        case 1: dot_mxfp4_q8_0_x2_rows_sign_m<1>(n, w_base, row_bytes, s0 + r, s1 + r, qpack + r, dy + r); break;
        default: break;
    }
}

void mxfp4_q8_0_prep_sign(int n, int rows, const void* const* a, uint8_t* const* qpack, float* const* dy) {
    const int nb = n / QK_MXFP4;
    for (int r = 0; r < rows; ++r) {
        const block_q8_0* y = (const block_q8_0*) a[r];
        uint8_t* qp = qpack[r];
        float* dp = dy[r];
        for (int b = 0; b < nb; ++b) {
            const __m256i q = _mm256_loadu_si256((const __m256i*) y[b].qs);
            _mm256_storeu_si256((__m256i*) (qp + (size_t) b * 32), q);
            dp[b] = h2f(y[b].d);
        }
    }
}

void mxfp4_q8_0_prep(int n, int rows, const void* const* a, uint8_t* const* qpack, float* const* dy,
                     void* const* seeds) {
    const int nb = n / QK_MXFP4;
    const __m256i c12 = _mm256_set1_epi8(12);
    const __m256i zero = _mm256_setzero_si256();
    for (int r = 0; r < rows; ++r) {
        const block_q8_0* y = (const block_q8_0*) a[r];
        uint8_t* qp = qpack[r];
        float* dp = dy[r];
        __m256i* sp = (__m256i*) seeds[r];
        for (int b = 0; b < nb; ++b) {
            const __m256i q = _mm256_loadu_si256((const __m256i*) y[b].qs);
            _mm256_storeu_si256((__m256i*) (qp + (size_t) b * 32), q);
            dp[b] = h2f(y[b].d);
            const __m256i bias = _mm256_dpbusd_epi32(zero, c12, q);
            _mm256_storeu_si256(sp + b, _mm256_sub_epi32(zero, bias));
        }
    }
}
}  // namespace strata::poly::detail
