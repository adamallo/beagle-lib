// Two patterns per SSE2 or NEON vector, independent of the parity of the state count.
#include "DaughterKernels.h"
#if defined(__aarch64__)
#include "sse2neon.h"
#else
#include <emmintrin.h>
#endif

namespace beagle::cpu {
namespace {
struct Pair {
    static constexpr int width = 2;

    // Duplicate a row probability in both lanes.
    static __m128d broadcast(double w) { return _mm_set1_pd(w); }

    // The scratch allocator need not provide vector alignment.
    static __m128d load(const double* x) { return _mm_loadu_pd(x); }

    // Transpose two states at once. Read the final state separately for odd K.
    static void pack(const double* src, double* out, int states, int stride) {
        int i = 0;
        for (; i + 1 < states; i += 2) {
            const auto x = load(src + i), y = load(src + stride + i);
            _mm_storeu_pd(out + 2*i, _mm_unpacklo_pd(x, y));
            _mm_storeu_pd(out + 2*i + 2, _mm_unpackhi_pd(x, y));
        }
        if (i < states)
            _mm_storeu_pd(out + 2*i, _mm_set_pd(src[stride + i], src[i]));
    }

    // Put each parent partial back into its own BEAGLE pattern.
    static void scatter(double* dest, int stride, __m128d value) {
        _mm_storel_pd(dest, value);
        _mm_storeh_pd(dest + stride, value);
    }
};
} // namespace

// Use the saved per-pattern divisors only on a fixed-scale read.
void daughterSSE2(const JointTable& table, int states, int stride,
                  double* a, double* b, double* dest, const double* divisor) {
    if (divisor) combineDaughters<Pair, true>(table, states, stride, a, b, dest, divisor);
    else combineDaughters<Pair, false>(table, states, stride, a, b, dest, nullptr);
}
} // namespace beagle::cpu
