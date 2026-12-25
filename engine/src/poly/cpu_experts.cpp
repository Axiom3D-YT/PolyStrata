// src/poly/cpu_experts.cpp - see the header.
#include "cpu_experts.hpp"
#include "cpu_iq_avx2_8row.hpp"

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

#include "strata/platform/cpu_relax.hpp"
#include "strata/quant/act.hpp"
#include "strata/quant/dot.hpp"
#include "strata/quant/fp16.hpp"
#include "strata/quant/isa.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <numeric>
#include <utility>

namespace strata::poly {
#ifdef STRATA_POLY_HAVE_IQ2XS_AVX2
namespace detail {
void cpu_iq2xs_avx2_dot_rows(int n, int rows, float* s, const void* w, const void* const* a);
}  // namespace detail
#endif

#ifdef STRATA_POLY_HAVE_CPU_MXFP4_AVX512
namespace detail {
void dot_mxfp4_q8_0_rows(int n, int rows, float* s, const void* w, const void* const* a);
void dot_mxfp4_q8_0_rows_scaled(int n, int rows, float* s, const void* w, const void* const* a,
                                const float* const* dy);
void dot_mxfp4_q8_0_x2_rows_qp(int n, int rows, float* s0, float* s1, const void* w_base, size_t row_bytes,
                               const void* const* qpack, const float* const* dy, const void* const* seeds);
void mxfp4_q8_0_prep(int n, int rows, const void* const* a, uint8_t* const* qpack, float* const* dy,
                     void* const* seeds);
void dot_mxfp4_q8_0_x2_rows_sign(int n, int rows, float* s0, float* s1, const void* w_base, size_t row_bytes,
                                 const void* const* qpack, const float* const* dy);
void mxfp4_q8_0_prep_sign(int n, int rows, const void* const* a, uint8_t* const* qpack, float* const* dy);
}  // namespace detail
#endif

#ifdef STRATA_POLY_HAVE_CPU_MXFP4_AVX2
namespace detail {
void dot_mxfp4_q8_0_rows_avx2(int n, int rows, float* s, const void* w, const void* const* a);
void dot_mxfp4_q8_0_rows_scaled_avx2(int n, int rows, float* s, const void* w, const void* const* a,
                                     const float* const* dy);
void dot_mxfp4_q8_0_x4_avx2(int n, float out[4], const void* w_base, size_t row_bytes, const void* vy);
void dot_mxfp4_q8_0_x2_m2_avx2(int n, float s0[2], float s1[2], const void* w_base, size_t row_bytes,
                               const void* const a[2], const float* const dy[2]);
}  // namespace detail
#endif

quant::DotRowsFn cpu_dot_rows(quant::Type type, quant::Arith arith) noexcept {
#ifdef STRATA_POLY_HAVE_CPU_MXFP4_AVX512
    if (type == quant::Type::MXFP4 && arith == quant::Arith::Avx2 && quant::isa_ok(quant::Isa::Avx512))
        return detail::dot_mxfp4_q8_0_rows;
#endif
#ifdef STRATA_POLY_HAVE_CPU_MXFP4_AVX2
    if (type == quant::Type::MXFP4 && arith == quant::Arith::Avx2 && quant::isa_ok(quant::Isa::Avx2))
        return detail::dot_mxfp4_q8_0_rows_avx2;
#endif
#ifdef STRATA_POLY_HAVE_IQ2XS_AVX2
    if (type == quant::Type::IQ2_XS && arith == quant::Arith::Avx2 && quant::isa_ok(quant::Isa::Avx2))
        return detail::cpu_iq2xs_avx2_dot_rows;
#endif
    return quant::dot_rows_kernel(type, arith);
}

Mxfp4RowsScalesFn cpu_dot_rows_scales(quant::Type type, quant::Arith arith) noexcept {
#ifdef STRATA_POLY_HAVE_CPU_MXFP4_AVX512
    if (type == quant::Type::MXFP4 && arith == quant::Arith::Avx2 && quant::isa_ok(quant::Isa::Avx512))
        return detail::dot_mxfp4_q8_0_rows_scaled;
#endif
#ifdef STRATA_POLY_HAVE_CPU_MXFP4_AVX2
    if (type == quant::Type::MXFP4 && arith == quant::Arith::Avx2 && quant::isa_ok(quant::Isa::Avx2))
        return detail::dot_mxfp4_q8_0_rows_scaled_avx2;
#endif
    (void) type, (void) arith;
    return nullptr;
}

Mxfp4X2RowsPrepFn cpu_x2_rows_prep(quant::Type type, quant::Arith arith) noexcept {
#ifdef STRATA_POLY_HAVE_CPU_MXFP4_AVX512
    if (type == quant::Type::MXFP4 && arith == quant::Arith::Avx2 && quant::isa_ok(quant::Isa::Avx512))
        return detail::dot_mxfp4_q8_0_x2_rows_qp;
#endif
    (void) type, (void) arith;
    return nullptr;
}

Mxfp4PrepFn cpu_mxfp4_prep(quant::Arith arith) noexcept {
#ifdef STRATA_POLY_HAVE_CPU_MXFP4_AVX512
    if (arith == quant::Arith::Avx2 && quant::isa_ok(quant::Isa::Avx512))
        return detail::mxfp4_q8_0_prep;
#endif
    (void) arith;
    return nullptr;
}

Mxfp4X2RowsSignFn cpu_x2_rows_sign(quant::Type type, quant::Arith arith) noexcept {
#ifdef STRATA_POLY_HAVE_CPU_MXFP4_AVX512
    if (type == quant::Type::MXFP4 && arith == quant::Arith::Avx2 && quant::isa_ok(quant::Isa::Avx512))
        return detail::dot_mxfp4_q8_0_x2_rows_sign;
#endif
    (void) type, (void) arith;
    return nullptr;
}

Mxfp4PrepSignFn cpu_mxfp4_prep_sign(quant::Arith arith) noexcept {
#ifdef STRATA_POLY_HAVE_CPU_MXFP4_AVX512
    if (arith == quant::Arith::Avx2 && quant::isa_ok(quant::Isa::Avx512))
        return detail::mxfp4_q8_0_prep_sign;
#endif
    (void) arith;
    return nullptr;
}

namespace {

// Rows of gate and up, and of down, a task.  With fewer tasks than several a thread, the last round left threads
// idle at the end of every layer: 64 rows gave Tiel's 512-row experts 8 tasks each, and its down products 32 tasks.
constexpr int kRowsPerTask = 32;
constexpr int kRowsStep = 4;   // a gate and up task's rows are a multiple of this, from it up to kRowsPerTask
constexpr int kRowsPerDownTask = 16;
constexpr int kRowsOnCaller = 4;   // up to this many rows' activations are quantized by the caller's thread
constexpr int kSpinsBeforeSleep = 20000;   // legacy fallback (~0.3-1 ms of pause instructions)
constexpr int kSpinCheckBatch = 256;       // check steady_clock every 256 pauses (~5-10 us, negligible overhead)

// Time-based hybrid spin-wait budget in microseconds (STRATA_POLY_CPU_SPIN_US).
// Bridges GPU layer/draft gaps (0.5-2.0 ms) so Windows 11 workers avoid OS WaitOnAddress wake jitter across 40 layers/step.
// Set STRATA_POLY_CPU_SPIN_US=0 to revert to legacy fixed kSpinsBeforeSleep.
int64_t cpu_spin_us() noexcept {
    static const int64_t us = []() -> int64_t {
        const char* v = std::getenv("STRATA_POLY_CPU_SPIN_US");
        if (v && *v) {
            const long long n = std::atoll(v);
            if (n <= 0) return 0;
            return n > 20000 ? 20000 : static_cast<int64_t>(n);
        }
#if defined(_WIN32)
        return 2500;
#else
        return 0;
#endif
    }();
    return us;
}

namespace Q = strata::quant;

// A weight type's rows: its dot product and the quantizer of the activations that product reads, from Strata's quant
// layer (src/quant) in the arithmetic this CPU's ggml-cpu build runs, so the products are the ones ggml-cpu gave.
// The layer has no rows for the float types (F32, F16, BF16): those are multiplied here, a value at a time, with the
// activations left as floats and the sum kept in a double.  That is not ggml-cpu's order of additions.
using ActFn = void (*)(const float* x, void* y, int64_t n);
using DotFn = void (*)(int n, float* s, const void* w, const void* a);

void act_floats(const float* x, void* y, int64_t n) { std::memcpy(y, x, (size_t) n * sizeof(float)); }

void dot_f32(int n, float* s, const void* w, const void* a) {
    const float* wf = (const float*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) wf[i] * af[i];
    *s = (float) acc;
}

void dot_f16(int n, float* s, const void* w, const void* a) {
    const uint16_t* wh = (const uint16_t*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) Q::fp16_to_fp32(wh[i]) * af[i];
    *s = (float) acc;
}

void dot_bf16(int n, float* s, const void* w, const void* a) {
    const uint16_t* wb = (const uint16_t*) w;
    const float* af = (const float*) a;
    double acc = 0.0;
    for (int i = 0; i < n; ++i) acc += (double) Q::f32_from_bits((uint32_t) wb[i] << 16) * af[i];
    *s = (float) acc;
}

using Mxfp4X2M2Fn = void (*)(int n, float s0[2], float s1[2], const void* w_base, size_t row_bytes,
                             const void* const a[2], const float* const dy[2]);

struct Rows {
    DotFn dot = nullptr;
    Q::DotRowsFn dots = nullptr;   // the same products for several activation rows at once, where there is one
    Mxfp4RowsScalesFn dots_sc = nullptr;   // dots with precomputed activation block scales, where there is one
    Mxfp4X2RowsPrepFn x2prep = nullptr;    // two weight rows sharing prepared activations, where there is one
    Mxfp4X2RowsSignFn x2sign = nullptr;    // two weight rows, sign trick, packed codes + scales only
    Mxfp4X2M2Fn x2_m2 = nullptr;           // two weight rows against two activation rows (AVX2 MXFP4)
    Q::DotX4Fn x4 = nullptr;       // four weight rows against one activation row, each value dot's bits, where there is one
    ActFn act = nullptr;
    int weight_type = 0;   // GGML weight type id (for opt-in STRATA_POLY_CPU_IQ8=1 8-token AVX2/VNNI dispatch)
    int blck = 1;          // values a block of the weights
    int act_blck = 1;      // values a block of the activations
    size_t act_block = 4;  // bytes a block of the activations
    int act_type = 0;      // which activations: two types with the same one share a row of them
    size_t row(int64_t n) const { return (size_t) (n / act_blck) * act_block; }
};

Rows rows_of(int type) {
    Rows r;
    r.weight_type = type;
    const Q::TypeInfo* t = Q::type_info(type);
    if (t == nullptr) return r;
    if (t->type == Q::Type::F32 || t->type == Q::Type::F16 || t->type == Q::Type::BF16) {
        r.dot = t->type == Q::Type::F32 ? dot_f32 : t->type == Q::Type::F16 ? dot_f16 : dot_bf16;
        r.act = act_floats;
        return r;
    }
    const Q::TypeInfo* a = t->has_dot ? Q::type_info(t->act) : nullptr;
    if (a == nullptr) return r;
    const Q::Arith arith = Q::default_arith();
    const Q::DotKernel* dot = Q::dot_kernel(t->type, arith);
    const Q::ActKernel* act = Q::act_kernel(t->act, arith);
    if (dot == nullptr || act == nullptr) return r;
    r.dot = dot->fn;
    r.dots = cpu_dot_rows(t->type, arith);
    r.dots_sc = cpu_dot_rows_scales(t->type, arith);
    r.x2prep = cpu_x2_rows_prep(t->type, arith);
    r.x2sign = cpu_x2_rows_sign(t->type, arith);
    // the layer's four-row kernel of dot's own level only: one of another level (AVX-512 beside the AVX2 Q4_K the
    // table keeps) need not give dot's bits.  cpu_x4_test checks that each one taken here does.
    const Q::DotX4Kernel* x4 = Q::dot_x4_kernel(t->type, arith, dot->isa);
    if (x4 != nullptr && x4->isa == dot->isa) r.x4 = x4->fn;
#ifdef STRATA_POLY_HAVE_CPU_MXFP4_AVX2
    if (r.x4 == nullptr && t->type == Q::Type::MXFP4 && arith == Q::Arith::Avx2 && Q::isa_ok(Q::Isa::Avx2))
        r.x4 = detail::dot_mxfp4_q8_0_x4_avx2;
    if (r.x2prep == nullptr && t->type == Q::Type::MXFP4 && arith == Q::Arith::Avx2 && Q::isa_ok(Q::Isa::Avx2))
        r.x2_m2 = detail::dot_mxfp4_q8_0_x2_m2_avx2;
#endif
    r.act = act->fn;
    r.blck = t->blck;
    r.act_blck = a->blck;
    r.act_block = a->bytes;
    r.act_type = (int) t->act;
    return r;
}

thread_local bool in_task = false;   // this thread is running a task of a batch

constexpr int kUses = 16;   // an expert's uses taken together by the gate and up products (covers M<=15 verify windows)

bool cpu_x2_enabled() noexcept {
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_CPU_X2");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

bool cpu_prof_enabled() noexcept {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_CPU_PROFILE");
        return v != nullptr && v[0] != '0';
    }();
    return on;
}

std::atomic<int> g_cpu_iq8_override{-1};

// s[q][k] = weight row q of the nr rows at w (row_bytes apart) times activation row a[k], for k < m: four rows a call
// where the format has a four-row kernel and no several-activations kernel covers the uses, else a row a call.  Every
// value is the bits of t.dot's for that pair, whichever way it is taken.
int cpu_iq8_min_m(int type, bool has_dots) noexcept {
    static const int env_min_m = [] {
        const char* v = std::getenv("STRATA_POLY_CPU_IQ8_MIN_M");
        if (v && *v) {
            const int n = std::atoi(v);
            if (n >= 1 && n <= kUses) return n;
        }
        return 0;
    }();
    if (env_min_m > 0) return env_min_m;
    // Types without a 4-row dot_rows_kernel (IQ2_XS, IQ3_S) or whose dot_rows_kernel tiles by <=2 / is slower
    // than 8-row AVX2/VNNI (Q4_K, Q5_K, Q6_K, IQ4_XS) win starting at m >= 2; types with a fast 4-row dot_rows_kernel
    // (Q3_K, IQ2_XXS, IQ3_XXS, IQ2_S) use t.dots for m=2..4 and switch to single-pass 8-row at m >= 5.
    if (!has_dots || type == 12 || type == 13 || type == 14 || type == 17 || type == 21 || type == 23) return 2;
    return 5;
}

void products(const Rows& t, int n, int nr, int m, float (*s)[kUses], const uint8_t* w, size_t row_bytes,
              const void* const* a, const float* const* dy = nullptr, const void* const* qp = nullptr,
              const void* const* sd = nullptr) {
    if (m >= cpu_iq8_min_m(t.weight_type, t.dots != nullptr) && (n % 256) == 0 && cpu_iq8_enabled() &&
        cpu_iq8_supported(t.weight_type)) {
        for (int q = 0; q < nr; ++q) {
            cpu_iq8_dot_rows(t.weight_type, n, m, s[q], w + (size_t) q * row_bytes, a);
        }
        return;
    }
    if (m > 1 && qp && sd && dy && t.x2prep) {
        int q = 0;
        for (; q + 1 < nr; q += 2)
            t.x2prep(n, m, s[q], s[q + 1], w + (size_t) q * row_bytes, row_bytes, qp, dy, sd);
        if (q < nr) {
            if (t.dots_sc) t.dots_sc(n, m, s[q], w + (size_t) q * row_bytes, a, dy);
            else if (t.dots) t.dots(n, m, s[q], w + (size_t) q * row_bytes, a);
            else for (int k = 0; k < m; ++k) t.dot(n, s[q] + k, w + (size_t) q * row_bytes, a[k]);
        }
        return;
    }
    const bool scaled = dy != nullptr && t.dots_sc != nullptr;
    if (m == 2 && dy != nullptr && t.x2_m2 != nullptr) {
        int q = 0;
        for (; q + 1 < nr; q += 2) t.x2_m2(n, s[q], s[q + 1], w + (size_t) q * row_bytes, row_bytes, a, dy);
        if (q < nr) t.dots_sc(n, 2, s[q], w + (size_t) q * row_bytes, a, dy);
        return;
    }
    if (nr == 4 && t.x4 && !(m > 1 && (t.dots || scaled))) {
        for (int k = 0; k < m; ++k) {
            float o[4];
            t.x4(n, o, w, row_bytes, a[k]);
            for (int q = 0; q < 4; ++q) s[q][k] = o[q];
        }
        return;
    }
    for (int q = 0; q < nr; ++q) {
        const uint8_t* row = w + (size_t) q * row_bytes;
        if (m > 1 && scaled) t.dots_sc(n, m, s[q], row, a, dy);
        else if (m > 1 && t.dots) t.dots(n, m, s[q], row, a);
        else for (int k = 0; k < m; ++k) t.dot(n, s[q] + k, row, a[k]);
    }
}

}  // namespace

bool cpu_iq8_enabled() noexcept {
    const int ov = g_cpu_iq8_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        const char* v = std::getenv("STRATA_POLY_CPU_IQ8");
        return !(v != nullptr && v[0] == '0');
    }();
    return env_on;
}

void cpu_iq8_override(int mode) noexcept {
    g_cpu_iq8_override.store(mode, std::memory_order_relaxed);
}

bool cpu_iq8_supported(int type) noexcept {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
    if (!Q::isa_ok(Q::Isa::Avx2)) return false;
    switch (type) {
        case 11:  // Q3_K
        case 12:  // Q4_K
        case 13:  // Q5_K
        case 14:  // Q6_K
        case 16:  // IQ2_XXS
        case 17:  // IQ2_XS
        case 18:  // IQ3_XXS
        case 21:  // IQ3_S
        case 22:  // IQ2_S
        case 23:  // IQ4_XS
            return true;
        default:
            return false;
    }
#else
    (void) type;
    return false;
#endif
}

void cpu_iq8_dot_rows(int type, int n, int m, float* out, const uint8_t* w_row, const void* const* act_rows) noexcept {
#ifdef STRATA_POLY_HAVE_CPU_IQ8
#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
    if (Q::isa_ok(Q::Isa::AvxVnni)) {
        detail::cpu_iq8_dot_rows_avxvnni(type, n, m, out, w_row, act_rows);
        return;
    }
#endif
    detail::cpu_iq8_dot_rows_avx2(type, n, m, out, w_row, act_rows);
#else
    (void) type; (void) n; (void) m; (void) out; (void) w_row; (void) act_rows;
#endif
}

CpuDotX4 cpu_dot_x4(int type) {
    const Rows r = rows_of(type);
    CpuDotX4 out;
    if (r.x4 != nullptr) out.one = r.dot, out.four = r.x4;
    return out;
}

Workers::Workers(int threads) : busy_((size_t) std::max(threads - 1, 0)) {
    for (int i = 1; i < threads; ++i) th_.emplace_back([this, i] { loop(i - 1); });
}

int Workers::pin(const std::vector<int>& cpus) {
    if (cpus.empty()) return 0;
#if defined(__linux__)
    int done = 0;
    for (size_t i = 0; i < th_.size(); ++i) {
        const int c = cpus[i % cpus.size()];
        if (c < 0 || c >= CPU_SETSIZE) continue;
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(c, &set);
        if (pthread_setaffinity_np(th_[i].native_handle(), sizeof set, &set) == 0) ++done;
    }
    return done;
#else
    return 0;
#endif
}

bool parse_cpu_list(const std::string& s, std::vector<int>& out) {
    out.clear();
    size_t i = 0;
    const auto number = [&](int& v) {
        if (i >= s.size() || s[i] < '0' || s[i] > '9') return false;
        long n = 0;
        for (; i < s.size() && s[i] >= '0' && s[i] <= '9'; ++i) {
            n = n * 10 + (s[i] - '0');
            if (n > 1 << 20) return false;
        }
        v = (int) n;
        return true;
    };
    while (i < s.size()) {
        int a = 0, b = 0;
        if (!number(a)) return false;
        b = a;
        if (i < s.size() && s[i] == '-') {
            ++i;
            if (!number(b) || b < a) return false;
        }
        for (int c = a; c <= b; ++c) out.push_back(c);
        if (i < s.size()) {
            if (s[i] != ',' || i + 1 == s.size()) return false;
            ++i;
        }
    }
    return !out.empty();
}

std::vector<int> worker_cpu_order(std::vector<CpuSlot> cpus) {
    std::vector<int> order;
    if (cpus.empty()) return order;
    std::sort(cpus.begin(), cpus.end(), [](const CpuSlot& a, const CpuSlot& b) { return a.cpu < b.cpu; });
    // the first performance core (or the first core of all where there is none): the caller's
    int first = -1;
    for (const CpuSlot& c : cpus)
        if (!c.efficient) {
            first = c.core;
            break;
        }
    if (first < 0) first = cpus.front().core;
    std::vector<int> seen, firsts, efficient, seconds, own;
    for (const CpuSlot& c : cpus) {
        if (c.core == first) {
            own.push_back(c.cpu);
        } else if (c.efficient) {
            efficient.push_back(c.cpu);
        } else if (std::find(seen.begin(), seen.end(), c.core) == seen.end()) {
            seen.push_back(c.core);
            firsts.push_back(c.cpu);
        } else {
            seconds.push_back(c.cpu);
        }
    }
    for (const std::vector<int>* v : {&firsts, &efficient, &seconds, &own}) order.insert(order.end(), v->begin(), v->end());
    return order;
}

std::vector<CpuSlot> cpu_slots() {
    std::vector<CpuSlot> out;
#if defined(__linux__)
    cpu_set_t may;
    if (sched_getaffinity(0, sizeof may, &may) != 0) return out;
    const auto read_int = [](const std::string& path, int& v) {
        FILE* f = std::fopen(path.c_str(), "r");
        if (!f) return false;
        const bool ok = std::fscanf(f, "%d", &v) == 1;
        std::fclose(f);
        return ok;
    };
    std::vector<int> atom;   // a hybrid Intel CPU's efficiency cores (the cpu_atom PMU's CPUs)
    if (FILE* f = std::fopen("/sys/devices/cpu_atom/cpus", "r")) {
        char buf[512] = {};
        if (std::fgets(buf, sizeof buf, f)) {
            std::string s(buf);
            while (!s.empty() && (s.back() == '\n' || s.back() == ' ')) s.pop_back();
            if (!parse_cpu_list(s, atom)) atom.clear();
        }
        std::fclose(f);
    }
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &may)) continue;
        const std::string dir = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology/";
        int core = c, pkg = 0;
        read_int(dir + "core_id", core);
        read_int(dir + "physical_package_id", pkg);
        out.push_back({c, pkg * 65536 + core, std::find(atom.begin(), atom.end(), c) != atom.end()});
    }
#endif
    return out;
}

Workers::~Workers() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    for (auto& t : th_) t.join();
}

// Whether it ran a task.  next is read before it is counted up, so it stops near n however often a worker comes
// back to a batch whose tasks are taken.  The tasks it ran come off left together, once it finds no more.
bool Workers::drain(Batch& b) {
    int ran = 0;
    while (b.next.load(std::memory_order_relaxed) < b.n) {
        const int i = b.next.fetch_add(1, std::memory_order_relaxed);
        if (i >= b.n) break;
        in_task = true;
        (*b.fn)(i);
        in_task = false;
        ++ran;
    }
    if (ran) b.left.fetch_sub(ran, std::memory_order_release);
    return ran > 0;
}

// A worker with nothing to do only reads posted_: a write by each of them, every turn of the loop, kept run() from
// ever seeing its Batch free for long.  When a batch has been posted since the worker last looked, it raises its
// Busy mark and reads cur_ again before it uses it, so run() can tell when nobody holds its Batch any more: the mark
// is stored and cur_ loaded in that order, and run() stores cur_ and loads the marks in that order (all seq_cst), so
// either the worker finds cur_ empty or run() finds the mark up.
//
// A batch stays posted after its last task is taken, until run() takes it down, and run() cannot while it has no
// CPU.  That happens with more threads than the system runs: a laptop that parks cores under load makes that of
// any count.  So a worker that found no task in what is posted leaves it alone: it pauses, then sleeps, until
// posted_ moves.  Going round the finished batch instead, the workers kept run() off the CPU for the rest of
// their time slices, every batch.
void Workers::loop(int i) {
    // Keep Workers at normal priority: Workers::run() busy-spins at normal priority waiting on b.left,
    // so demoting workers to THREAD_PRIORITY_BELOW_NORMAL causes priority inversion on Windows.
    std::atomic<int>& busy = busy_[(size_t) i].on;
    const int64_t spin_us = cpu_spin_us();
    int idle = 0;
    std::chrono::steady_clock::time_point idle_t0{};
    uint32_t seen = posted_.load() - 1;   // the count at which this worker last found nothing to do
    while (!quit_.load(std::memory_order_relaxed)) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (now != seen) {
            // cur_ is set before posted_ counts: the batch of `now` is there, or a later one, or it is done
            bool ran = false;
            if (cur_.load(std::memory_order_acquire)) {
                busy.store(1);
                Batch* b = cur_.load();
                if (b) ran = drain(*b);
                busy.store(0, std::memory_order_release);
            }
            if (ran) {
                idle = 0;
                continue;
            }
            seen = now;
        }
        if (spin_us > 0) {
            if (idle == 0) idle_t0 = std::chrono::steady_clock::now();
            ++idle;
            if ((idle & (kSpinCheckBatch - 1)) != 0) {
                strata_cpu_pause();
                continue;
            }
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - idle_t0).count();
            if (elapsed < spin_us) {
                strata_cpu_pause();
                continue;
            }
        } else if (++idle < kSpinsBeforeSleep) {
            strata_cpu_pause();
            continue;
        }
        // run() counts posted_ up before it reads sleepers_, and wait() returns at once when posted_ has moved
        sleepers_.fetch_add(1);
        if (!quit_.load()) posted_.wait(seen);
        sleepers_.fetch_sub(1);
        idle = 0;
    }
}

void Workers::run(int n, const std::function<void(int)>& fn) {
    if (n <= 0) return;
    // One task is nothing to share out.  And a task that shares out work of its own does it alone: there is one
    // batch at a time, and a worker that waited below for the others to let go of theirs would wait for itself.
    if (n == 1 || in_task) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    const std::lock_guard<std::mutex> one(one_);
    Batch b;
    b.fn = &fn;
    b.n = n;
    b.left.store(n);
    cur_.store(&b);
    posted_.fetch_add(1);
    if (sleepers_.load() > 0) posted_.notify_all();
    drain(b);
    cur_.store(nullptr);   // every task is taken: a worker that comes now has nothing to find
    while (b.left.load(std::memory_order_acquire) != 0) strata_cpu_pause();
    for (Busy& w : busy_)
        while (w.on.load() != 0) strata_cpu_pause();
}

Aside::Aside() : th_([this] { loop(); }) {}

Aside::~Aside() {
    quit_.store(true);
    posted_.fetch_add(1);
    posted_.notify_all();
    th_.join();
}

// It pauses between functions, as an idle worker does, and sleeps once that has gone on for long: the next comes a
// few hundred microseconds after the last while a model answers.
void Aside::loop() {
    // Keep Aside at normal priority: Aside::finish() busy-spins at normal priority waiting on done_.
    const int64_t spin_us = cpu_spin_us();
    uint32_t seen = 0;
    int idle = 0;
    std::chrono::steady_clock::time_point idle_t0{};
    while (true) {
        const uint32_t now = posted_.load(std::memory_order_acquire);
        if (quit_.load(std::memory_order_relaxed)) return;
        if (now != seen) {
            seen = now;
            try {
                (*fn_)();
            } catch (...) {
                failed_ = std::current_exception();
            }
            done_.store(now, std::memory_order_release);
            idle = 0;
            continue;
        }
        if (spin_us > 0) {
            if (idle == 0) idle_t0 = std::chrono::steady_clock::now();
            ++idle;
            if ((idle & (kSpinCheckBatch - 1)) != 0) {
                strata_cpu_pause();
                continue;
            }
            const auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now() - idle_t0).count();
            if (elapsed < spin_us) {
                strata_cpu_pause();
                continue;
            }
        } else if (++idle < kSpinsBeforeSleep) {
            strata_cpu_pause();
            continue;
        }
        // start() counts posted_ up before it reads sleeping_, and wait() returns at once when posted_ has moved
        sleeping_.store(true);
        posted_.wait(seen);
        sleeping_.store(false);
        idle = 0;
    }
}

void Aside::start(const std::function<void()>& fn) {
    finish();   // one function at a time: the one before is done first
    fn_ = &fn;
    posted_.fetch_add(1);
    if (sleeping_.load()) posted_.notify_one();
}

void Aside::finish() {
    const uint32_t want = posted_.load(std::memory_order_relaxed);
    while (done_.load(std::memory_order_acquire) != want) strata_cpu_pause();
    if (failed_) std::rethrow_exception(std::exchange(failed_, nullptr));
}

bool cpu_expert_types_ok(int gu_type, int d_type, int n_embd, int n_ff, std::string& err) {
    for (const int type : {gu_type, d_type}) {
        const Rows t = rows_of(type);
        if (t.dot == nullptr) {
            err = "the CPU has no dot product for tensor type " + std::to_string(type);
            return false;
        }
        const int n = type == gu_type ? n_embd : n_ff;
        if (n % t.blck || n % t.act_blck) {
            err = "a row of " + std::to_string(n) + " values is not whole blocks of tensor type " + std::to_string(type);
            return false;
        }
    }
    return true;
}

double nemo_now_ms_local() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void cpu_experts(Workers& workers, const CpuExpert* experts, int n, int rows, int gu_type, int u_type, int d_type,
                 int n_embd, int n_ff, const float* x, float limit, bool gelu, float* out,
                 const std::function<void()>* meanwhile, const uint8_t* late, const std::function<void(int)>* wait,
                 float situ_beta, float situ_lb, bool ungated_sqrelu) {
    const Rows tg = rows_of(gu_type), tu = rows_of(u_type), td = rows_of(d_type);
    const size_t gu_row = Q::row_bytes(gu_type, n_embd);
    const size_t u_row = Q::row_bytes(u_type, n_embd);
    const size_t d_row = Q::row_bytes(d_type, n_ff);
    const size_t a_bytes = tg.row(n_embd);
    const size_t au_bytes = tu.row(n_embd);
    const size_t h_bytes = td.row(n_ff);
    const bool own_act = tu.act_type != tg.act_type;   // up's dot product takes another quantization

    bool any_lut_gu = false, any_lut_d = false, any_raw_gu = false, any_raw_d = false;
    int lut_g_grp = 0, lut_u_grp = 0, lut_d_grp = 0;
    for (int i = 0; i < n; ++i) {
        if (!ungated_sqrelu && experts[i].tmac_gate && experts[i].tmac_up) {
            any_lut_gu = true;
            lut_g_grp = experts[i].tmac_gu_fmt.group_size;
            lut_u_grp = experts[i].tmac_u_fmt.group_size;
        } else {
            any_raw_gu = true;
        }
        if (!ungated_sqrelu && experts[i].tmac_down) {
            any_lut_d = true;
            lut_d_grp = experts[i].tmac_d_fmt.group_size;
        } else {
            any_raw_d = true;
        }
    }
    // MXFP4 prompt/MTP paths with Q8_0 activations: precompute each activation block's float scale once, then
    // the several-activations kernel loads it instead of converting the half for every weight row.
    const bool use_scales = rows > 1 && !own_act && !any_lut_gu && !any_lut_d && tg.dots_sc && tu.dots_sc &&
                            td.dots_sc && tg.act_type == (int) Q::Type::Q8_0 && tu.act_type == (int) Q::Type::Q8_0 &&
                            td.act_type == (int) Q::Type::Q8_0 && tg.act_blck == 32 && td.act_blck == 32 &&
                            tg.act_block == 34 && td.act_block == 34 && (n_embd % 32) == 0 && (n_ff % 32) == 0;
    const Q::Arith arith = Q::default_arith();
    const Mxfp4PrepFn prep = use_scales ? cpu_mxfp4_prep(arith) : nullptr;
    const Mxfp4PrepSignFn prep_sign = use_scales ? cpu_mxfp4_prep_sign(arith) : nullptr;
    // The +12 seed kernel wins for the small K = latent width (few bytes of seed per row); the sign-trick kernel
    // halves the prepared footprint for the wide K = n_ff down products, keeping K = 4096 activations in L1.
    const bool use_x2_up = use_scales && prep && tg.x2prep && tu.x2prep && n_embd <= 1024 && cpu_x2_enabled();
    const bool use_x2_down = use_scales && prep_sign && td.x2sign && n_ff > 1024 && cpu_x2_enabled();
    const double prof_t0 = cpu_prof_enabled() ? nemo_now_ms_local() : 0.0;
    const int nb_lat = n_embd / 32, nb_hid = n_ff / 32;
    const Q::TmacIsa tmac_isa = (any_lut_gu || any_lut_d) ? Q::tmac_best_isa() : Q::TmacIsa::Scalar;
    const bool own_lut_u = any_lut_gu && (lut_u_grp != lut_g_grp);
    const size_t x_lut_b = any_lut_gu ? Q::tmac_lut_bytes(n_embd) : 0;
    const size_t x_blk_g = any_lut_gu ? Q::tmac_lut_blocks(n_embd, lut_g_grp) : 0;
    const size_t x_blk_u = own_lut_u ? Q::tmac_lut_blocks(n_embd, lut_u_grp) : 0;
    const size_t h_lut_b = any_lut_d ? Q::tmac_lut_bytes(n_ff) : 0;
    const size_t h_blk_d = any_lut_d ? Q::tmac_lut_blocks(n_ff, lut_d_grp) : 0;

    // The workers get these through the pointers below: a thread_local named in their code would be their own.
    static thread_local std::vector<uint8_t> act, act_u, hq;
    static thread_local std::vector<uint8_t> x_lut, x_lut_u, h_lut;
    static thread_local std::vector<float> x_lsc, x_lxs, x_lsc_u, x_lxs_u, h_lsc, h_lxs;
    static thread_local std::vector<float> h;
    static thread_local std::vector<float> dy_lat, dy_hid;
    static thread_local std::vector<uint8_t> qp_lat, qp_hid, sd_lat;
    static thread_local std::vector<int> by, run;
    if (any_raw_gu) {
        act.resize((size_t) rows * a_bytes);
        if (own_act) act_u.resize((size_t) rows * au_bytes);
    }
    if (any_raw_d) hq.resize((size_t) n * h_bytes);
    if (use_scales) {
        dy_lat.resize((size_t) rows * (size_t) nb_lat);
        dy_hid.resize((size_t) n * (size_t) nb_hid);
    }
    if (use_x2_up) {
        qp_lat.resize((size_t) rows * (size_t) nb_lat * 32);
        sd_lat.resize((size_t) rows * (size_t) nb_lat * 32);
    }
    if (use_x2_down) qp_hid.resize((size_t) n * (size_t) nb_hid * 32);
    if (any_lut_gu) {
        x_lut.resize((size_t) rows * x_lut_b);
        x_lsc.resize((size_t) rows * x_blk_g);
        x_lxs.resize((size_t) rows * x_blk_g);
        if (own_lut_u) {
            x_lut_u.resize((size_t) rows * x_lut_b);
            x_lsc_u.resize((size_t) rows * x_blk_u);
            x_lxs_u.resize((size_t) rows * x_blk_u);
        }
    }
    if (any_lut_d) {
        h_lut.resize((size_t) n * h_lut_b);
        h_lsc.resize((size_t) n * h_blk_d);
        h_lxs.resize((size_t) n * h_blk_d);
    }
    h.resize((size_t) n * n_ff);
    // Quantizing the activations (or building T-MAC LUTs) takes ~1 us a row.  A few rows are done here: sharing
    // them out cost a round of the workers, more than the rows.  Many rows on one thread kept the others waiting.
    uint8_t* actp = any_raw_gu ? act.data() : nullptr;
    uint8_t* actup = any_raw_gu ? (own_act ? act_u.data() : actp) : nullptr;
    uint8_t* xlutp = any_lut_gu ? x_lut.data() : nullptr;
    float* xlscp = any_lut_gu ? x_lsc.data() : nullptr;
    float* xlxsp = any_lut_gu ? x_lxs.data() : nullptr;
    uint8_t* xlutup = any_lut_gu ? (own_lut_u ? x_lut_u.data() : xlutp) : nullptr;
    float* xlscup = any_lut_gu ? (own_lut_u ? x_lsc_u.data() : xlscp) : nullptr;
    float* xlxsup = any_lut_gu ? (own_lut_u ? x_lxs_u.data() : xlxsp) : nullptr;
    const ActFn act_from = tg.act, au_from = tu.act;
    const auto quantize = [&](int t) {
        const float* xt = x + (size_t) t * n_embd;
        if (any_raw_gu) {
            act_from(xt, actp + (size_t) t * a_bytes, n_embd);
            if (own_act) au_from(xt, actup + (size_t) t * au_bytes, n_embd);
        }
        if (any_lut_gu) {
            Q::tmac_build_lut(xt, n_embd, lut_g_grp, xlutp + (size_t) t * x_lut_b, xlscp + (size_t) t * x_blk_g,
                              xlxsp + (size_t) t * x_blk_g, tmac_isa);
            if (own_lut_u) {
                Q::tmac_build_lut(xt, n_embd, lut_u_grp, xlutup + (size_t) t * x_lut_b,
                                  xlscup + (size_t) t * x_blk_u, xlxsup + (size_t) t * x_blk_u, tmac_isa);
            }
        }
    };
    if (rows <= kRowsOnCaller)
        for (int t = 0; t < rows; ++t) quantize(t);
    else
        workers.run(rows, quantize);
    const size_t au_step = own_act ? au_bytes : a_bytes;
    float* const dylp = use_scales ? dy_lat.data() : nullptr;
    float* const dyhp = use_scales ? dy_hid.data() : nullptr;
    uint8_t* const qplp = use_x2_up ? qp_lat.data() : nullptr;
    uint8_t* const qphp = use_x2_down ? qp_hid.data() : nullptr;
    uint8_t* const sdlp = use_x2_up ? sd_lat.data() : nullptr;
    const auto fill_dy = [](const uint8_t* blocks, int nb, float* dst) {
        for (int b = 0; b < nb; ++b) {
            uint16_t h;
            std::memcpy(&h, blocks + (size_t) b * 34, 2);
            dst[b] = Q::fp16_to_fp32(h);
        }
    };
    const auto prep_one = [&](const uint8_t* blocks, int nb, uint8_t* qp, float* dy, uint8_t* sd) {
        const void* ap = blocks;
        uint8_t* qpp = qp;
        float* dyp = dy;
        void* sdp = sd;
        prep(nb * 32, 1, &ap, &qpp, &dyp, &sdp);
    };
    const auto prep_one_sign = [&](const uint8_t* blocks, int nb, uint8_t* qp, float* dy) {
        const void* ap = blocks;
        uint8_t* qpp = qp;
        float* dyp = dy;
        prep_sign(nb * 32, 1, &ap, &qpp, &dyp);
    };
    if (use_scales) {
        const auto fill_row = [&](int t) {
            const int nb = nb_lat;
            if (use_x2_up)
                prep_one(actp + (size_t) t * a_bytes, nb, qplp + (size_t) t * (size_t) nb * 32,
                         dylp + (size_t) t * (size_t) nb, sdlp + (size_t) t * (size_t) nb * 32);
            else
                fill_dy(actp + (size_t) t * a_bytes, nb, dylp + (size_t) t * (size_t) nb);
        };
        if (rows <= kRowsOnCaller)
            for (int t = 0; t < rows; ++t) fill_row(t);
        else
            workers.run(rows, fill_row);
    }

    const double prof_t1 = cpu_prof_enabled() ? nemo_now_ms_local() : 0.0;
    // The uses of one expert next to each other (by), and where each expert's run of them starts (run).
    by.resize((size_t) n);
    std::iota(by.begin(), by.end(), 0);
    std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return experts[a].gate < experts[b].gate; });
    run.clear();
    for (int i = 0; i < n; ++i)
        if (i == 0 || experts[by[(size_t) i]].gate != experts[by[(size_t) i - 1]].gate) run.push_back(i);
    const int n_run = (int) run.size();
    run.push_back(n);
    // the runs in the order their products are taken: the late experts' last, so their reads go on meanwhile
    static thread_local std::vector<int> order;
    order.resize((size_t) n_run);
    std::iota(order.begin(), order.end(), 0);
    if (late)
        std::stable_partition(order.begin(), order.end(), [&](int u) { return !late[by[(size_t) run[(size_t) u]]]; });

    float* hp = h.data();
    const int* byp = by.data();
    const int* runp = run.data();
    const int* orderp = order.data();
    // Rows a task: about four tasks a thread, so the last round leaves few threads idle.  When T-MAC tiles are
    // present, align task boundaries to 32-row tiles (kTmacTileM).
    const int threads = std::max(workers.threads(), 1);
    int per;
    if (any_lut_gu) {
        per = Q::kTmacTileM;
    } else {
        per = (n_run * n_ff) / (4 * threads);
        per = std::clamp(per - per % kRowsStep, kRowsStep, kRowsPerTask);
    }
    const int gu_tasks = (n_ff + per - 1) / per;
    // The task that finishes an expert's run quantizes its uses' rows (or builds down LUTs) for the down products:
    // a round of the workers less than doing it after all of them.
    uint8_t* hqp = any_raw_d ? hq.data() : nullptr;
    uint8_t* hlutp = any_lut_d ? h_lut.data() : nullptr;
    float* hlscp = any_lut_d ? h_lsc.data() : nullptr;
    float* hlxsp = any_lut_d ? h_lxs.data() : nullptr;
    const ActFn hq_from = td.act;
    static thread_local std::vector<std::atomic<int>> left_of;
    if (left_of.size() < (size_t) n_run) left_of = std::vector<std::atomic<int>>((size_t) n_run);
    for (int u = 0; u < n_run; ++u) left_of[(size_t) u].store(gu_tasks, std::memory_order_relaxed);
    std::atomic<int>* leftp = left_of.data();
    const int first = meanwhile ? 1 : 0;   // task 0, so it is taken at once
    workers.run(first + n_run * gu_tasks, [&](int t) {
        if (t < first) return (*meanwhile)();
        t -= first;
        const int u = orderp[t / gu_tasks], i0 = runp[u], i1 = runp[u + 1];
        if (late && late[byp[i0]]) (*wait)(byp[i0]);
        const CpuExpert& e = experts[byp[i0]];
        const int r0 = (t % gu_tasks) * per, r1 = std::min(n_ff, r0 + per);
        if (!ungated_sqrelu && e.tmac_gate && e.tmac_up) {
            const size_t g_tile_b = Q::tmac_tile_bytes(n_embd, e.tmac_gu_fmt);
            const size_t u_tile_b = Q::tmac_tile_bytes(n_embd, e.tmac_u_fmt);
            const size_t u_blk_step = own_lut_u ? x_blk_u : x_blk_g;
            for (int r = r0; r < r1; r += Q::kTmacTileM) {
                const int nr = std::min(Q::kTmacTileM, r1 - r);
                const size_t tile_idx = (size_t) (r / Q::kTmacTileM);
                const uint8_t* g_tile = e.tmac_gate + tile_idx * g_tile_b;
                const uint8_t* u_tile = e.tmac_up + tile_idx * u_tile_b;
                for (int i = i0; i < i1;) {
                    const int m = std::min(kUses, i1 - i);
                    const uint8_t *gluts[kUses], *uluts[kUses];
                    const float *gscs[kUses], *gxss[kUses], *uscs[kUses], *uxss[kUses];
                    alignas(32) float gbuf[kUses][Q::kTmacTileM], ubuf[kUses][Q::kTmacTileM];
                    float *gout[kUses], *uout[kUses];
                    for (int k = 0; k < m; ++k) {
                        const size_t row_id = (size_t) experts[byp[i + k]].row;
                        gluts[k] = xlutp + row_id * x_lut_b;
                        gscs[k] = xlscp + row_id * x_blk_g;
                        gxss[k] = xlxsp + row_id * x_blk_g;
                        uluts[k] = xlutup + row_id * x_lut_b;
                        uscs[k] = xlscup + row_id * u_blk_step;
                        uxss[k] = xlxsup + row_id * u_blk_step;
                        gout[k] = gbuf[k];
                        uout[k] = ubuf[k];
                    }
                    Q::tmac_gemv_tile(g_tile, n_embd, e.tmac_gu_fmt, gluts, gscs, gxss, m, gout, tmac_isa);
                    Q::tmac_gemv_tile(u_tile, n_embd, e.tmac_u_fmt, uluts, uscs, uxss, m, uout, tmac_isa);
                    for (int k = 0; k < m; ++k, ++i) {
                        const int j = byp[i];
                        float* dst = hp + (size_t) j * n_ff + r;
                        for (int q = 0; q < nr; ++q) {
                            float g = gbuf[k][q] * e.gate_scale, uv = ubuf[k][q] * e.up_scale;
                            if (situ_beta > 0.f) {
                                if (situ_lb > 0.f) uv = situ_lb * std::tanh(uv / situ_lb);
                                dst[q] = situ_beta * std::tanh(g / situ_beta) / (1.f + std::exp(-g)) * uv;
                                continue;
                            }
                            if (gelu) {
                                dst[q] = 0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * uv;
                                continue;
                            }
                            g = std::min(g, limit);
                            uv = std::clamp(uv, -limit, limit);
                            dst[q] = g / (1.f + std::exp(-g)) * uv;
                        }
                    }
                }
            }
        } else {
            // Stream each task's contiguous gate rows first and then its contiguous up rows (instead of ping-ponging
            // between gate and up ~1 MB apart every 4 rows), keeping each matrix on a sequential prefetcher stream and
            // hoisting the activation mode branch outside the inner row loop.
            const int span = r1 - r0;
            for (int i = i0; i < i1;) {
                const int m = std::min(kUses, i1 - i);
                float gs_tile[kRowsPerTask][kUses], us_tile[kRowsPerTask][kUses];
                const void *as[kUses], *aus[kUses];
                const float* dys[kUses];
                const void* qps[kUses];
                const void* sds[kUses];
                for (int k = 0; k < m; ++k) {
                    const int row = experts[byp[i + k]].row;
                    as[k] = actp + (size_t) row * a_bytes;
                    aus[k] = actup + (size_t) row * au_step;
                    dys[k] = use_scales ? dylp + (size_t) row * nb_lat : nullptr;
                    qps[k] = use_x2_up ? qplp + (size_t) row * (size_t) nb_lat * 32 : nullptr;
                    sds[k] = use_x2_up ? sdlp + (size_t) row * (size_t) nb_lat * 32 : nullptr;
                }
                if (!ungated_sqrelu) {
                    for (int q = 0; q < span;) {
                        const int nr = q + 4 <= span ? 4 : 1;
                        products(tg, n_embd, nr, m, gs_tile + q, e.gate + (size_t) (r0 + q) * gu_row, gu_row, as,
                                 use_scales ? dys : nullptr, use_x2_up ? qps : nullptr, use_x2_up ? sds : nullptr);
                        q += nr;
                    }
                }
                for (int q = 0; q < span;) {
                    const int nr = q + 4 <= span ? 4 : 1;
                    products(tu, n_embd, nr, m, us_tile + q, e.up + (size_t) (r0 + q) * u_row, u_row, aus,
                             use_scales ? dys : nullptr, use_x2_up ? qps : nullptr, use_x2_up ? sds : nullptr);
                    q += nr;
                }
                for (int k = 0; k < m; ++k, ++i) {
                    const int j = byp[i];
                    float* dst = hp + (size_t) j * n_ff + r0;
                    if (ungated_sqrelu) {
                        for (int q = 0; q < span; ++q) {
                            const float s = us_tile[q][k] * e.up_scale;
                            const float t = std::tanh(s / limit);
                            const float z = t > 0.f ? t * limit : 0.f;
                            dst[q] = z * z;
                        }
                    } else if (situ_beta > 0.f) {
                        if (situ_lb > 0.f) {
                            for (int q = 0; q < span; ++q) {
                                const float g = gs_tile[q][k] * e.gate_scale;
                                const float uv = situ_lb * std::tanh((us_tile[q][k] * e.up_scale) / situ_lb);
                                dst[q] = situ_beta * std::tanh(g / situ_beta) / (1.f + std::exp(-g)) * uv;
                            }
                        } else {
                            for (int q = 0; q < span; ++q) {
                                const float g = gs_tile[q][k] * e.gate_scale;
                                const float uv = us_tile[q][k] * e.up_scale;
                                dst[q] = situ_beta * std::tanh(g / situ_beta) / (1.f + std::exp(-g)) * uv;
                            }
                        }
                    } else if (gelu) {
                        for (int q = 0; q < span; ++q) {
                            const float g = gs_tile[q][k] * e.gate_scale;
                            const float uv = us_tile[q][k] * e.up_scale;
                            dst[q] = 0.5f * g * (1.f + std::tanh(0.7978845608f * g * (1.f + 0.044715f * g * g))) * uv;
                        }
                    } else {
                        for (int q = 0; q < span; ++q) {
                            const float g = std::min(gs_tile[q][k] * e.gate_scale, limit);
                            const float uv = std::clamp(us_tile[q][k] * e.up_scale, -limit, limit);
                            dst[q] = g / (1.f + std::exp(-g)) * uv;
                        }
                    }
                }
            }
        }
        // the last of the run's tasks sees every other one's rows (release by each, acquire by the last)
        if (leftp[u].fetch_sub(1, std::memory_order_acq_rel) == 1)
            for (int i = i0; i < i1; ++i) {
                const int j = byp[i];
                if (!ungated_sqrelu && e.tmac_down) {
                    Q::tmac_build_lut(hp + (size_t) j * n_ff, n_ff, e.tmac_d_fmt.group_size,
                                      hlutp + (size_t) j * h_lut_b, hlscp + (size_t) j * h_blk_d,
                                      hlxsp + (size_t) j * h_blk_d, tmac_isa);
                } else {
                    hq_from(hp + (size_t) j * n_ff, hqp + (size_t) j * h_bytes, n_ff);
                    if (use_x2_down)
                        prep_one_sign(hqp + (size_t) j * h_bytes, nb_hid,
                                      qphp + (size_t) j * (size_t) nb_hid * 32,
                                      dyhp + (size_t) j * (size_t) nb_hid);
                    else if (use_scales)
                        fill_dy(hqp + (size_t) j * h_bytes, nb_hid, dyhp + (size_t) j * (size_t) nb_hid);
                }
            }
    });

    const double prof_t2 = cpu_prof_enabled() ? nemo_now_ms_local() : 0.0;
    static const bool multirow_down = [] {
        const char* v = std::getenv("STRATA_EXPERIMENT_DOWN_MULTIROW");
        return !(v && v[0] == '0');
    }();
    const int d_per = any_lut_d ? Q::kTmacTileM : kRowsPerDownTask;
    const int d_tasks = (n_embd + d_per - 1) / d_per;
    workers.run(d_tasks, [&](int t) {
        const int r0 = t * d_per, r1 = std::min(n_embd, r0 + d_per);
        const int span = r1 - r0;
        if (any_lut_d) {
            static thread_local std::vector<float> tile_one;
            tile_one.resize((size_t) Q::kTmacTileM * (size_t) n);
            const size_t tile_idx = (size_t) (r0 / Q::kTmacTileM);
            for (int u = 0; u < n_run; ++u) {
                const int i0 = runp[u], i1 = runp[u + 1];
                const CpuExpert& e = experts[byp[i0]];
                if (e.tmac_down) {
                    const size_t d_tile_b = Q::tmac_tile_bytes(n_ff, e.tmac_d_fmt);
                    const uint8_t* d_tile = e.tmac_down + tile_idx * d_tile_b;
                    for (int i = i0; i < i1;) {
                        const int m = std::min(kUses, i1 - i);
                        const uint8_t* dluts[kUses];
                        const float *dscs[kUses], *dxss[kUses];
                        alignas(32) float dbuf[kUses][Q::kTmacTileM];
                        float* dout[kUses];
                        for (int k = 0; k < m; ++k) {
                            const size_t j = (size_t) byp[i + k];
                            dluts[k] = hlutp + j * h_lut_b;
                            dscs[k] = hlscp + j * h_blk_d;
                            dxss[k] = hlxsp + j * h_blk_d;
                            dout[k] = dbuf[k];
                        }
                        Q::tmac_gemv_tile(d_tile, n_ff, e.tmac_d_fmt, dluts, dscs, dxss, m, dout, tmac_isa);
                        for (int k = 0; k < m; ++k, ++i) {
                            const int j = byp[i];
                            for (int q = 0; q < span; ++q) tile_one[(size_t) q * n + j] = dbuf[k][q];
                        }
                    }
                } else {
                    const int run_len = i1 - i0;
                    for (int r = r0; r < r1;) {
                        const int nr = td.x4 && r + 4 <= r1 ? 4 : 1;
                        const uint8_t* down = e.down + (size_t) r * d_row;
                        if (multirow_down && rows > 1 && td.dots && run_len > 1) {
                            for (int q = 0; q < nr; ++q) {
                                const uint8_t* drow = down + (size_t) q * d_row;
                                float* dst = tile_one.data() + (size_t) (r - r0 + q) * n;
                                for (int i = i0; i < i1;) {
                                    const int m = std::min(kUses, i1 - i);
                                    const void* a[kUses];
                                    const float* dys[kUses];
                                    float o[kUses];
                                    for (int k = 0; k < m; ++k) {
                                        const int j = byp[i + k];
                                        a[k] = hqp + (size_t) j * h_bytes;
                                        dys[k] = use_scales ? dyhp + (size_t) j * nb_hid : nullptr;
                                    }
                                    if (use_scales) td.dots_sc(n_ff, m, o, drow, a, dys);
                                    else td.dots(n_ff, m, o, drow, a);
                                    for (int k = 0; k < m; ++k) dst[(size_t) byp[i + k]] = o[k];
                                    i += m;
                                }
                            }
                        } else {
                            for (int i = i0; i < i1; ++i) {
                                const int j = byp[i];
                                const uint8_t* hj = hqp + (size_t) j * h_bytes;
                                if (nr == 4) {
                                    float o[4];
                                    td.x4(n_ff, o, down, d_row, hj);
                                    for (int q = 0; q < 4; ++q) tile_one[(size_t) (r - r0 + q) * n + j] = o[q];
                                } else {
                                    float o1 = 0.f;
                                    td.dot(n_ff, &o1, down, hj);
                                    tile_one[(size_t) (r - r0) * n + j] = o1;
                                }
                            }
                        }
                        r += nr;
                    }
                }
            }
            for (int q = 0; q < span; ++q) {
                const float* s = tile_one.data() + (size_t) q * n;
                int j = 0;
                for (int row = 0; row < rows; ++row) {
                    float acc = 0.f;
                    for (; j < n && experts[j].row == row; ++j) acc += experts[j].weight * s[j];
                    out[(size_t) row * n_embd + r0 + q] = acc;
                }
            }
            return;
        }

        static thread_local std::vector<float> one;   // an output value of every use across this task's rows [r0, r1)
        one.resize((size_t) span * (size_t) n);
        const bool iq8_down = (n_ff % 256) == 0 && cpu_iq8_enabled() && cpu_iq8_supported(d_type);
        // Stream all `span` contiguous weight rows of one expert u before moving to expert u + 1, keeping u's
        // quantized hidden vector(s) hot in L1d and avoiding cross-expert DRAM page thrashing when td.x4 is null.
        for (int u = 0; u < n_run; ++u) {
            const uint8_t* down_base = experts[byp[runp[u]]].down;
            const int i0 = runp[u], i1 = runp[u + 1];
            for (int r = r0; r < r1;) {
                const int nr = td.x4 && r + 4 <= r1 ? 4 : 1;
                const int q0 = r - r0;
                const uint8_t* down = down_base + (size_t) r * d_row;
                if (iq8_down && i1 - i0 >= cpu_iq8_min_m(d_type, td.dots != nullptr)) {
                    for (int i = i0; i < i1;) {
                        const int m = std::min(kUses, i1 - i);
                        const void* a[kUses];
                        for (int k = 0; k < m; ++k) a[k] = hqp + (size_t) byp[i + k] * h_bytes;
                        for (int q = 0; q < nr; ++q) {
                            float o[kUses];
                            cpu_iq8_dot_rows(d_type, n_ff, m, o, down + (size_t) q * d_row, a);
                            for (int k = 0; k < m; ++k) one[(size_t) (q0 + q) * n + (size_t) byp[i + k]] = o[k];
                        }
                        i += m;
                    }
                    r += nr;
                    continue;
                }
                if (multirow_down && rows > 1 && td.dots && i1 - i0 > 1) {
                    for (int i = i0; i < i1;) {
                        const int m = std::min(kUses, i1 - i);
                        const void* a[kUses];
                        const float* dys[kUses];
                        const void* qps[kUses];
                        for (int k = 0; k < m; ++k) {
                            const int j = byp[i + k];
                            a[k] = hqp + (size_t) j * h_bytes;
                            dys[k] = use_scales ? dyhp + (size_t) j * nb_hid : nullptr;
                            qps[k] = use_x2_down ? qphp + (size_t) j * (size_t) nb_hid * 32 : nullptr;
                        }
                        if (use_x2_down) {
                            int q = 0;
                            for (; q + 1 < nr; q += 2) {
                                float o0[kUses], o1[kUses];
                                td.x2sign(n_ff, m, o0, o1, down + (size_t) q * d_row, d_row, qps, dys);
                                for (int k = 0; k < m; ++k) {
                                    const int j = byp[i + k];
                                    one[(size_t) (q0 + q) * n + (size_t) j] = o0[k];
                                    one[(size_t) (q0 + q + 1) * n + (size_t) j] = o1[k];
                                }
                            }
                            for (; q < nr; ++q) {
                                float o[kUses];
                                td.dots_sc(n_ff, m, o, down + (size_t) q * d_row, a, dys);
                                for (int k = 0; k < m; ++k) one[(size_t) (q0 + q) * n + (size_t) byp[i + k]] = o[k];
                            }
                        } else {
                            for (int q = 0; q < nr; ++q) {
                                float o[kUses];
                                if (use_scales) td.dots_sc(n_ff, m, o, down + (size_t) q * d_row, a, dys);
                                else td.dots(n_ff, m, o, down + (size_t) q * d_row, a);
                                for (int k = 0; k < m; ++k) one[(size_t) (q0 + q) * n + (size_t) byp[i + k]] = o[k];
                            }
                        }
                        i += m;
                    }
                    r += nr;
                    continue;
                }
                for (int i = i0; i < i1; ++i) {
                    const int j = byp[i];
                    const uint8_t* hj = hqp + (size_t) j * h_bytes;
                    if (nr == 4) {
                        float o[4];
                        td.x4(n_ff, o, down, d_row, hj);
                        for (int q = 0; q < 4; ++q) one[(size_t) (q0 + q) * n + j] = o[q];
                    } else {
                        td.dot(n_ff, one.data() + (size_t) q0 * n + j, down, hj);
                    }
                }
                r += nr;
            }
        }
        // a token's sum in the order its experts were given: the order it has in a call of its own
        for (int q = 0; q < span; ++q) {
            const float* s = one.data() + (size_t) q * n;
            int j = 0;
            for (int row = 0; row < rows; ++row) {
                float acc = 0.f;
                for (; j < n && experts[j].row == row; ++j) acc += experts[j].weight * s[j];
                out[(size_t) row * n_embd + r0 + q] = acc;
            }
        }
    });
    if (cpu_prof_enabled() && rows > 1) {
        const double prof_t3 = nemo_now_ms_local();
        int total_uses = 0, max_uses = 0;
        for (int u = 0; u < n_run; ++u) {
            const int uses = runp[u + 1] - runp[u];
            total_uses += uses;
            if (uses > max_uses) max_uses = uses;
        }
        std::vector<int> lens((size_t) n_run);
        for (int u = 0; u < n_run; ++u) lens[(size_t) u] = runp[u + 1] - runp[u];
        std::sort(lens.begin(), lens.end(), std::greater<int>());
        int cum[5] = {0}, cov[5] = {0};
        const int cuts[5] = {32, 64, 128, 192, 256};
        long long sum = 0;
        size_t li = 0;
        for (int k = 0; k < 5; ++k) {
            while (li < lens.size() && (int) li < cuts[k]) sum += lens[li++];
            cov[k] = total_uses ? (int) (100.0 * (double) sum / (double) total_uses) : 0;
        }
        std::fprintf(stderr,
                     "cpu_prof rows=%d n=%d runs=%d uses=%d max=%d x2=%d: prep=%.2f up=%.2f down=%.2f total=%.2f ms "
                     "cov32=%d%% cov64=%d%% cov128=%d%% cov192=%d%% cov256=%d%%\n",
                     rows, n, n_run, total_uses, max_uses, (int) (use_x2_up || use_x2_down), prof_t1 - prof_t0,
                     prof_t2 - prof_t1, prof_t3 - prof_t2, prof_t3 - prof_t0, cov[0], cov[1], cov[2], cov[3], cov[4]);
    }
}

}  // namespace strata::poly
