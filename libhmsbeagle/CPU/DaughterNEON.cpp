// ARM64 processes sixteen patterns using eight independent two-lane sums.
#include "DaughterKernels.h"
#if defined(__aarch64__)
#include <arm_neon.h>

namespace beagle::cpu {
namespace {
constexpr int width = daughterBlockWidth;

// Interleave pairs of states from consecutive patterns into state-major rows.
inline void interleave(const double* input, double* out, int n, int stride) {
    for (int i = 0; i < n; i += 2) {
        for (int p = 0; p < width; p += 2) {
            const double* a = input + p * stride + i;
            if (i + 1 < n) {
                const auto x = vld1q_f64(a), y = vld1q_f64(a + stride);
                vst1q_f64(out + i * width + p, vzip1q_f64(x, y));
                vst1q_f64(out + (i+1) * width + p, vzip2q_f64(x, y));
            } else {
                // Leave the padding of an odd final state unread.
                vst1q_f64(out + i * width + p, (float64x2_t{a[0], a[stride]}));
            }
        }
    }
}

// Each sparse entry contributes to all sixteen patterns. Independent sums
// across pairs hide FMA latency without reducing across entries or patterns.
template<bool Scaled>
void contract(const JointTable& table, int n, int stride, double* x, double* y,
              double* dest, const double* divisor) {
    constexpr int groups = width / 2;
    double* left = x + width * stride;
    double* right = y + width * stride;
    interleave(x, left, n, stride);
    interleave(y, right, n, stride);
    for (int i = 0; i < n; ++i) {
        float64x2_t sums[groups] = {};
        for (int r = table.offsets[i]; r < table.offsets[i+1]; ++r) {
            const double* a = left + width * table.left[r];
            const double* b = right + width * table.right[r];
            const auto w = vdupq_n_f64(table.probabilities[r]);
            for (int g = 0; g < groups; ++g) {
                const auto u = vmulq_f64(w, vld1q_f64(a + 2*g));
                sums[g] = vfmaq_f64(sums[g], u, vld1q_f64(b + 2*g));
            }
        }
        // Return each lane to its own BEAGLE pattern, with its own scale.
        for (int g = 0; g < groups; ++g) {
            auto value = sums[g];
            if (Scaled) value = vdivq_f64(value, vld1q_f64(divisor + 2*g));
            vst1q_lane_f64(dest + 2*g*stride + i, value, 0);
            vst1q_lane_f64(dest + (2*g+1)*stride + i, value, 1);
        }
    }
    for (int i = n; i < stride; ++i)
        for (int p = 0; p < width; ++p) dest[p*stride + i] = 0;
}
} // namespace

// Select the scaling path once per block.
void daughterNEON(const JointTable& table, int n, int stride, double* x, double* y,
                  double* dest, const double* divisor) {
    if (divisor) contract<true>(table, n, stride, x, y, dest, divisor);
    else contract<false>(table, n, stride, x, y, dest, nullptr);
}
} // namespace beagle::cpu
#endif
