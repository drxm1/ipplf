/** @file OwnerTestSupport.h
 * @brief Non-cubic grids and independent host observations of complete material allocations.
 * @details makeGrid() builds the 12 by 14 by 16 grid with spacing (0.125, 0.25, 0.5) and
 * origin (-0.5, 1, 2), split along one chosen axis. IndexMap supplies three deterministic maps.
 * mismatches() counts, over all ranks, the allocated cells whose bits differ from an expected
 * value, or whose value differs from it by more than a tolerance. The tests of this directory
 * and formulation/test_scalar_bound.cpp use these helpers.
 */
#pragma once
#include <cmath>

#include "FELFieldContainer.hpp"
#include "core/material/MaterialOwner.h"

namespace chdr::material::test {
    inline const CellIndex Cells(12, 14, 16);

    /// Select one decomposition axis while exercising nonzero origins and unequal spacings. The
    /// number of cells can differ from Cells only for tests that use no expected values.
    template <class Periodicity>
    inline FELFieldContainer<double, 3> makeGrid(unsigned axis, Periodicity periodic,
                                                 CellIndex cells = Cells) {
        Position h(0.125, 0.25, 0.5), lower(-0.5, 1.0, 2.0), upper;
        ippl::NDIndex<3> domain;
        std::array<bool, 3> decomposition{false, false, false};
        decomposition[axis] = true;
        for (unsigned d = 0; d < 3; ++d) {
            domain[d] = ippl::Index(cells[d]);
            upper[d]  = lower[d] + h[d] * cells[d];
        }
        return FELFieldContainer<double, 3>(h, lower, upper, decomposition, domain, lower,
                                            periodic);
    }

    /** @brief Deterministic index map for halo and coefficient observations.
     * @details mode 0 produces unique integer IDs, mode 1 a reproducible two-value
     * map (2.13 or 4), mode 2 values in \f$[1, 16)\f$. No production indexing or hashing
     * helper is used.
     */
    struct IndexMap {
        int mode_m = 0;
        KOKKOS_INLINE_FUNCTION double operator()(CellIndex g) const {
            const unsigned id     = (g[0] * 14 + g[1]) * 16 + g[2];
            const unsigned random = (id * 1664525U + 1013904223U) ^ (id * 22695477U);
            if (mode_m == 0)
                return 1 + id;
            if (mode_m == 1)
                return (random >> 12) % 2 ? 2.13 : 4.0;
            return 1 + 15.0 * (random % 65536) / 65536;
        }
        KOKKOS_INLINE_FUNCTION double operator()(CellIndex g, Position, bool& marked) const {
            const double value = (*this)(g);
            marked             = value < 3;
            return value;
        }
    };

    /** @brief Check every allocated cell on the host against an independently supplied value.
     * @details Expected takes the unwrapped global index; the oracle chooses its
     * source cell. The default tolerance zero compares the bits. Return one rank-global count so
     * all ranks observe test failures.
     */
    template <class Expected>
    std::uint64_t mismatches(ScalarFieldConstView view, Layout& layout, Expected expected,
                             double tolerance = 0) {
        const auto host      = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), view);
        const auto local     = layout.getLocalNDIndex();
        std::uint64_t errors = 0;
        for (int i = 0; i < int(view.extent(0)); ++i)
            for (int j = 0; j < int(view.extent(1)); ++j)
                for (int k = 0; k < int(view.extent(2)); ++k) {
                    const CellIndex global(i + local[0].first() - 1, j + local[1].first() - 1,
                                           k + local[2].first() - 1);
                    const double value = host(i, j, k), reference = expected(global);
                    errors += tolerance > 0 ? !(std::abs(value - reference) <= tolerance)
                                            : Kokkos::bit_cast<std::uint64_t>(value)
                                                  != Kokkos::bit_cast<std::uint64_t>(reference);
                }
        MPI_Allreduce(MPI_IN_PLACE, &errors, 1, MPI_UINT64_T, MPI_SUM, layout.comm);
        return errors;
    }
}  // namespace chdr::material::test
