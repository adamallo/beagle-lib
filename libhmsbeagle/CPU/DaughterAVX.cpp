// Four patterns per AVX vector. This file alone is compiled with -mavx.
#include "DaughterKernels.h"
#include <immintrin.h>

namespace beagle::cpu {
namespace {
struct Quartet {
    static constexpr int lanes = 4;
    static constexpr int width = daughterBlockWidth;

    // Duplicate a row probability in all four lanes.
    static __m256d broadcast(double w) { return _mm256_set1_pd(w); }

    // The scratch allocator need not provide vector alignment.
    static __m256d load(const double* x) { return _mm256_loadu_pd(x); }

    // Join two adjacent states from patterns p and p+2 into the two AVX halves.
    static __m256d halves(const double* x, int stride) {
        return _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(x)),
                                    _mm_loadu_pd(x + 2*stride), 1);
    }

    // Unpack within halves to get pattern order 0,1,2,3 for each state.
    static void pack(const double* src, double* out, int states, int stride) {
        int i = 0;
        for (; i + 1 < states; i += 2) {
            const auto x = halves(src + i, stride), y = halves(src + stride + i, stride);
            _mm256_storeu_pd(out + width*i, _mm256_unpacklo_pd(x, y));
            _mm256_storeu_pd(out + width*(i+1), _mm256_unpackhi_pd(x, y));
        }
        if (i < states)
            _mm256_storeu_pd(out + width*i, _mm256_set_pd(src[3*stride+i], src[2*stride+i], src[stride+i], src[i]));
    }

    // Write one parent state per pattern without reading neighboring partials.
    static void scatter(double* dest, int stride, __m256d value) {
        const auto lo = _mm256_castpd256_pd128(value), hi = _mm256_extractf128_pd(value, 1);
        _mm_storel_pd(dest, lo);
        _mm_storeh_pd(dest + stride, lo);
        _mm_storel_pd(dest + 2*stride, hi);
        _mm_storeh_pd(dest + 3*stride, hi);
    }
};
} // namespace

// Use the saved per-pattern divisors only on a fixed-scale read.
void daughterAVX(const JointTable& table, int states, int stride,
                 double* a, double* b, double* dest, const double* divisor) {
    if (divisor) combineDaughters<Quartet, true>(table, states, stride, a, b, dest, divisor);
    else combineDaughters<Quartet, false>(table, states, stride, a, b, dest, nullptr);
}
} // namespace beagle::cpu
