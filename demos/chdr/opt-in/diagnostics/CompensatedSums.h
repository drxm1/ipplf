/** @file CompensatedSums.h
 * @brief A fixed number of independent compensated sums, usable as the value of a Kokkos
 * reduction and as plain doubles in MPI.
 */
#pragma once

#include <Kokkos_Macros.hpp>

namespace chdr::diagnostics {

    /** @brief Count independent sums, each stored as its leading value and its residual.
     * @tparam Count Number of independent sums (slots).
     * @details Slot \f$c\f$ holds the rounded running sum in values_m[2c] and the sum of the
     * rounding errors of its additions in values_m[2c+1]. The interleaved array is the only
     * member, so an object is \f$2\,\mathrm{Count}\f$ contiguous doubles and MPI can transfer it
     * as plain doubles. add() forms the rounded sum with TwoSum, which also gives the exact
     * rounding error of that addition [ogita2005AccurateSumDot, Algorithm 3.1], and adds the
     * error to the residual. A sequence of add() calls is the cascaded summation Sum2s
     * [ogita2005AccurateSumDot, Algorithm 4.1], and value() is its final sum of the leading value
     * and the residual. merge() adds, for each slot, the leading value and then the residual of
     * another object with add(), so that the partial sums of a parallel reduction combine in the
     * same compensated form. Compensation reduces, but does not remove, the dependence of the
     * result on the partition and on the order of the merges.
     */
    template <unsigned Count>
    struct CompensatedSums {
        double values_m[2 * Count]{};
        /// Add one term to slot c with TwoSum.
        KOKKOS_INLINE_FUNCTION void add(unsigned c, double value) {
            const double old = values_m[2 * c], sum = old + value, back = sum - old;
            values_m[2 * c + 1] += (old - (sum - back)) + (value - back);
            values_m[2 * c] = sum;
        }
        /// Add the leading value and then the residual of every slot of other.
        KOKKOS_INLINE_FUNCTION void merge(const CompensatedSums& other) {
            for (unsigned c = 0; c < Count; ++c) {
                add(c, other.values_m[2 * c]);
                add(c, other.values_m[2 * c + 1]);
            }
        }
        /// Compensated value of slot c: the leading value plus the residual.
        double value(unsigned c) const { return values_m[2 * c] + values_m[2 * c + 1]; }
    };
}  // namespace chdr::diagnostics
