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
constexpr int daughterBlockWidth = 16;
constexpr int neonBlockWidth = 32;
DaughterKernel daughterNEON;
DaughterKernel daughterNEON32;
// Consume an even remainder smaller than neonBlockWidth in worker-local scratch.
void daughterNEONTail(const JointTable&, int, int, double*, double*, double*, const double*, int);
DaughterKernel daughterSSE2;
DaughterKernel daughterAVX;
DaughterKernel daughterAVX512;

// Transpose one vector group at a time into contiguous rows of width patterns.
template<class Ops>
inline double* packDaughters(double* src, int states, int stride) {
    double* packed = src + Ops::width * stride;
    for (int p = 0; p < Ops::width; p += Ops::lanes)
        Ops::pack(src + p * stride, packed + p, states, stride);
    return packed;
}

// Share each sparse entry across the block. Each lane keeps one running sum
// in row order. Specialize factor reuse so unscaled calls omit the divides.
template<class Ops, bool Scaled>
inline void combineDaughters(const JointTable& table, int states, int stride,
                             double* a, double* b, double* dest, const double* divisor) {
    constexpr int width = Ops::width, lanes = Ops::lanes, groups = width / lanes;
    static_assert(width % lanes == 0 && width <= daughterBlockWidth);
    const double* left = packDaughters<Ops>(a, states, stride);
    const double* right = packDaughters<Ops>(b, states, stride);
    for (int i = 0; i < states; ++i) {
        decltype(Ops::broadcast(0.0)) sums[groups] = {};
        for (int r = table.offsets[i]; r < table.offsets[i + 1]; ++r) {
            const auto w = Ops::broadcast(table.probabilities[r]);
            const double* x = left + width * table.left[r];
            const double* y = right + width * table.right[r];
            for (int g = 0; g < groups; ++g)
                sums[g] += (w * Ops::load(x + lanes*g)) * Ops::load(y + lanes*g);
        }
        for (int g = 0; g < groups; ++g) {
            auto value = sums[g];
            if constexpr (Scaled) value /= Ops::load(divisor + lanes*g);
            Ops::scatter(dest + i + lanes*g*stride, stride, value);
        }
    }
    for (int i = states; i < stride; ++i)
        for (int p = 0; p < width; ++p)
            dest[p*stride + i] = 0;
}

} // namespace beagle::cpu
