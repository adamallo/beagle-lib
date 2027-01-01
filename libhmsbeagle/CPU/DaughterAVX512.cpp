// Experimental eight-pattern sum. Only this translation unit needs AVX-512F.
#include "DaughterKernels.h"
#include <immintrin.h>

namespace beagle::cpu {
namespace {
struct Octet {
    static constexpr int lanes = 8;
    static constexpr int width = lanes;

    // All eight patterns use the same conditional daughter probability.
    static __m512d broadcast(double w) { return _mm512_set1_pd(w); }

    // Neither scratch nor the first scale factor needs 64-byte alignment.
    static __m512d load(const double* x) { return _mm512_loadu_pd(x); }

    // Load two adjacent states from four alternate patterns into 128-bit lanes.
    static __m512d alternate(const double* x, int stride) {
        const auto lo = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(x)),
                                             _mm_loadu_pd(x + 2*stride), 1);
        const auto hi = _mm256_insertf128_pd(_mm256_castpd128_pd256(_mm_loadu_pd(x + 4*stride)),
                                             _mm_loadu_pd(x + 6*stride), 1);
        return _mm512_insertf64x4(_mm512_castpd256_pd512(lo), hi, 1);
    }

    // Offsets in doubles from one state to that state in all eight patterns.
    static __m256i offsets(int stride) {
        return _mm256_setr_epi32(0, stride, 2*stride, 3*stride, 4*stride, 5*stride, 6*stride, 7*stride);
    }

    // Interleave even and odd patterns in order. For odd K read only the last
    // real state. The sparse row loop can then use contiguous eight-lane loads.
    static void pack(const double* src, double* out, int states, int stride) {
        int i = 0;
        for (; i + 1 < states; i += 2) {
            const auto even = alternate(src + i, stride);
            const auto odd = alternate(src + stride + i, stride);
            _mm512_storeu_pd(out + width*i, _mm512_unpacklo_pd(even, odd));
            _mm512_storeu_pd(out + width*(i+1), _mm512_unpackhi_pd(even, odd));
        }
        if (i < states)
            _mm512_storeu_pd(out + width*i, _mm512_i32gather_pd(offsets(stride), src + i, 8));
    }

    // Return the eight parent partials to their own pattern-major rows.
    static void scatter(double* dest, int stride, __m512d value) {
        _mm512_i32scatter_pd(dest, offsets(stride), value, 8);
    }
};
} // namespace

// Keep factor reuse outside the sparse loop, as in SSE2 and AVX.
void daughterAVX512(const JointTable& table, int states, int stride,
                    double* a, double* b, double* dest, const double* divisor) {
    if (divisor) combineDaughters<Octet, true>(table, states, stride, a, b, dest, divisor);
    else combineDaughters<Octet, false>(table, states, stride, a, b, dest, nullptr);
}
} // namespace beagle::cpu
