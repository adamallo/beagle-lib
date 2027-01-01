// Ordered joint distributions and the CPU-SSE plugin's pattern-wise contractions.
#pragma once

#include <vector>

namespace beagle::cpu {

// Rows are conditional on a parent state. Never reorder a row during evaluation.
struct JointTable {
    std::vector<int> offsets, left, right;
    std::vector<double> probabilities;
};

// Each branch supplies W consecutive vectors of 'stride' doubles, followed by
// W * stride doubles for interleaving. A null divisor means no factor reuse.
using DaughterKernel = void(const JointTable& table, int states, int stride,
                            double* a, double* b, double* dest, const double* divisor);
constexpr int neonDaughterWidth = 16;
DaughterKernel daughterNEON;
DaughterKernel daughterSSE2;
DaughterKernel daughterAVX;
DaughterKernel daughterAVX512;

// Contract one block. Each lane follows the scalar (weight * left) * right
// order. Specialize factor reuse outside the row loop to omit unused divides.
template<class Ops, bool Scaled>
inline void combineDaughters(const JointTable& table, int states, int stride,
                             double* a, double* b, double* dest, const double* divisor) {
    constexpr int width = Ops::width;
    double* left = a + width * stride;
    double* right = b + width * stride;
    Ops::pack(a, left, states, stride);
    Ops::pack(b, right, states, stride);
    const auto scale = Scaled ? Ops::load(divisor) : Ops::broadcast(1.0);
    for (int i = 0; i < states; ++i) {
        auto sum = Ops::broadcast(0.0);
        for (int r = table.offsets[i]; r < table.offsets[i + 1]; ++r) {
            const auto w = Ops::broadcast(table.probabilities[r]);
            sum += (w * Ops::load(left + width * table.left[r]))
                      * Ops::load(right + width * table.right[r]);
        }
        Ops::scatter(dest + i, stride, Scaled ? sum / scale : sum);
    }
    for (int i = states; i < stride; ++i)
        Ops::scatter(dest + i, stride, Ops::broadcast(0.0));
}

} // namespace beagle::cpu
