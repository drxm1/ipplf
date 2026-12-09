/** @file test_compensated_sums.cpp
 * @brief Exact sums with cancellation in CompensatedSums.
 * @details The terms \f$1\f$, \f$10^{100}\f$, \f$1\f$ and \f$-10^{100}\f$ sum to zero in plain
 * binary64 addition. CompensatedSums gives exactly 2, because TwoSum recovers each lost one as a
 * rounding error [ogita2005AccurateSumDot, Algorithm 3.1]. merge() of two partial sums of
 * these terms gives the same value, and a second slot with other terms keeps its own exact sum.
 * Reference: self-consistency (the exact sum of the terms).
 *
 * CTest: chdr.diagnostics.compensated-sums.serial.
 */
#include <gtest/gtest.h>

#include "opt-in/diagnostics/CompensatedSums.h"

namespace chdr::diagnostics::test {
    constexpr double LARGE = 1e100;

    /// The plain sum loses both ones; the compensated sum keeps them.
    TEST(CompensatedSums, CancellationIsExact) {
        CompensatedSums<1> sums;
        double plain = 0;
        for (double term : {1.0, LARGE, 1.0, -LARGE}) {
            sums.add(0, term);
            plain += term;
        }
        EXPECT_EQ(plain, 0.0);
        EXPECT_EQ(sums.value(0), 2.0);
    }

    /// Two partial sums merge to the value over all terms; the second slot stays separate.
    TEST(CompensatedSums, MergeEqualsSumOverAllTerms) {
        CompensatedSums<2> first, second;
        first.add(0, 1.0);
        first.add(0, LARGE);
        first.add(1, 0.5);
        second.add(0, 1.0);
        second.add(0, -LARGE);
        second.add(1, -0.25);
        second.add(1, 3.0);
        first.merge(second);
        EXPECT_EQ(first.value(0), 2.0);
        EXPECT_EQ(first.value(1), 3.25);
    }
}  // namespace chdr::diagnostics::test
