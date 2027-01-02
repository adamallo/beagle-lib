// ARM64 shares sparse entries across pairs of patterns in blocks up to 32.
#include "DaughterKernels.h"
#if defined(__aarch64__)
#include <arm_neon.h>

namespace beagle::cpu {
namespace {

// Interleave pairs of states from consecutive patterns into state-major rows.
template<int width>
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

// Each sparse entry contributes to all patterns in this block. Independent sums
// across pairs hide FMA latency without reducing across entries or patterns.
template<int width, bool Scaled>
void contract(const JointTable& table, int n, int stride, double* x, double* y,
              double* dest, const double* divisor) {
    constexpr int groups = width / 2;
    double* left = x + width * stride;
    double* right = y + width * stride;
    interleave<width>(x, left, n, stride);
    interleave<width>(y, right, n, stride);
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

// Select the scaling path once per block.
template<int width>
void block(const JointTable& table, int n, int stride, double* x, double* y,
           double* dest, const double* divisor) {
    if (divisor) contract<width, true>(table, n, stride, x, y, dest, divisor);
    else contract<width, false>(table, n, stride, x, y, dest, nullptr);
}

// Consume the last W patterns first. Packing immediately after the inputs
// overwrites only scratch or previously consumed patterns, never a live input.
template<int W>
void takeBlock(const JointTable& table, int n, int stride, double* x, double* y,
               double* dest, const double* divisor, int& remaining) {
    if (remaining < W) return;
    remaining -= W;
    const int offset = remaining * stride;
    block<W>(table, n, stride, x + offset, y + offset, dest + offset,
             divisor ? divisor + remaining : nullptr);
}
} // namespace

// Preserve the 16-pattern preference for existing callers.
void daughterNEON(const JointTable& table, int n, int stride, double* x, double* y,
                  double* dest, const double* divisor) {
    block<daughterBlockWidth>(table, n, stride, x, y, dest, divisor);
}

// Process a full block using sixteen independent two-lane sums.
void daughterNEON32(const JointTable& table, int n, int stride, double* x, double* y,
                    double* dest, const double* divisor) {
    block<neonBlockWidth>(table, n, stride, x, y, dest, divisor);
}

// Each bit in the even remainder selects one smaller block. An odd last
// pattern stays in the caller's original one-pattern loop.
void daughterNEONTail(const JointTable& table, int n, int stride, double* x, double* y,
                      double* dest, const double* divisor, int count) {
    takeBlock<16>(table, n, stride, x, y, dest, divisor, count);
    takeBlock<8>(table, n, stride, x, y, dest, divisor, count);
    takeBlock<4>(table, n, stride, x, y, dest, divisor, count);
    takeBlock<2>(table, n, stride, x, y, dest, divisor, count);
}
} // namespace beagle::cpu
#endif
