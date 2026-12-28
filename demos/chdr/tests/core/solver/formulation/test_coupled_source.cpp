/** @file test_coupled_source.cpp
 * @brief Exact contributions of one coupled block to the four sources of the O1-VS update.
 * @details The spacings are 1, 2 and 4. Move the block across the boundary of two ranks
 * and up to the margin of an open axis. Each time check all four components, also where
 * a cell face has no factor.
 *
 * CTest entries: chdr.solver.formulation.o1vs.serial and chdr.solver.formulation.o1vs.mpi2.
 */
#include <bit>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>

#include "core/solver/BoxSetup.h"
#include "core/solver/formulation/CoupledEffectiveSource.h"
#include "tests/core/material/UniformMap.h"

namespace {
    using namespace chdr;

    using material::CellIndex;
    using material::CoupledAction;
    using material::CoupledBlock;
    using material::FaceIndex;

    /** @brief One black block on its lower x and upper y cell faces.
     * @details With \f$B=2I\f$ the eigenvalue 1/2 along the difference p of the two cell faces
     * gives \f$M=2I-3pp^T/4\f$ and \f$M^{-1}=I/2+3pp^T/4\f$ (material::CoupledBlock).
     * On a rank below the block the upper ghost holds the factor. The list of cell faces
     * contains only the owned components.
     */
    CoupledAction oneBlock(const material::MaterialOwner& owner, CellIndex cell) {
        const auto cells = owner.layout().getLocalNDIndex();
        const int i = cell[0] + 1 - cells[0].first(), end = int(cells[0].length()) + 1;
        const auto e = owner.epsilon();
        if (i < 1 || i > end)
            return {{e, e, e}, {}, {}, {}, false};
        const CoupledBlock block{i, cell[1] + 1,   cell[2] + 1,    -.5,
                                 1, {0, -1, 0, 1}, {0, -.5, 0, .5}};
        Kokkos::View<CoupledBlock*> blocks("One black factor", 1);
        Kokkos::deep_copy(blocks, block);
        Kokkos::View<FaceIndex*> faces("Owned cell faces", (i < end ? 5 : 0) + (i > 1));
        auto host = Kokkos::create_mirror_view(faces);
        int count = 0;
        for (unsigned f = 0; f < 6; ++f)
            if (block.face(f).i_m > 0 && block.face(f).i_m < end)
                host(count++) = block.face(f);
        Kokkos::deep_copy(faces, host);
        return {{e, e, e}, blocks, {}, faces, false};
    }

    /// At rest both inputs vanish. Otherwise set the scalar potential at the center and
    /// the lower x cell-face potential to one, and the upper y cell-face current to -2.
    void impulses(AJFourFieldsType& potential, AJFourFieldsType& source, CellIndex cell,
                  bool atRest) {
        potential = 0.;
        source    = 0.;
        if (!atRest) {
            const auto x = potential.getLayout().getLocalNDIndex()[0];
            auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), potential.getView());
            auto j = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), source.getView());
            const int row = cell[1] + 1, plane = cell[2] + 1, i = cell[0] + 1 - x.first();
            if (x.first() <= cell[0] && cell[0] <= x.last()) {
                a(i, row, plane)[0] = 1;
                j(i, row, plane)[2] = -2;
            }
            if (x.first() <= cell[0] - 1 && cell[0] - 1 <= x.last())
                a(i - 1, row, plane)[1] = 1;
            Kokkos::deep_copy(potential.getView(), a);
            Kokkos::deep_copy(source.getView(), j);
        }
        potential.fillHalo();
    }

    /// The three nonzero entries of \f$w=D^-p\f$ in coordinates relative to the block.
    double divergence(int i, int j, int k) {
        if (k != 0)
            return 0;
        if (i == -1 && j == 0)
            return 1;
        if (i == 0 && j == 1)
            return 0.5;
        return i == 0 && j == 0 ? -1.5 : 0;
    }

    /** @brief The four corrections in closed form.
     * @details Deduction from the three terms of CoupledEffectiveSource. Here
     * \f$\chi=4\f$, \f$p^TG\phi=3/2\f$, \f$p^TA=1\f$ and
     * \f$p^T(LA-GD^-A+J)=-21/8+5/2+2=15/8\f$ on these data. So the scalar correction is
     * \f$-9w/32\f$ and the vector correction is \f$45p/32-3Gw/16\f$. The gradient has ten
     * nonzero components outside the six cell faces of the block.
     */
    double correction(int i, int j, int k, unsigned c) {
        // Use the nearest periodic image along y, also for the block in the last of six cells.
        j              = int(std::remainder(j, 6));
        const double w = divergence(i, j, k);
        if (c == 0)
            return -9 * w / 32;
        const double p =
            (c == 1 && i == -1 && j == 0 && k == 0) - (c == 2 && i == 0 && j == 0 && k == 0);
        const double upper = divergence(i + (c == 1), j + (c == 2), k + (c == 3));
        return 45 * p / 32 - 3 * (upper - w) / (16 * (1u << (c - 1)));
    }

    /// Where no term changes an entry, a zero must keep its sign.
    void checkSources(const AJFourFieldsType& source, CellIndex cell, double initial, bool atRest) {
        const auto host =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), source.getView());
        const auto cells = source.getLayout().getLocalNDIndex();
        for (int i = 1; i <= int(cells[0].length()); ++i)
            for (int j = 1; j <= int(cells[1].length()); ++j)
                for (int k = 1; k <= int(cells[2].length()); ++k)
                    for (unsigned c = 0; c < 4; ++c) {
                        const double a = atRest ? 0.
                                                : correction(i + cells[0].first() - cell[0] - 1,
                                                             j - cell[1] - 1, k - cell[2] - 1, c);
                        EXPECT_EQ(std::bit_cast<std::uint64_t>(host(i, j, k)[c]),
                                  std::bit_cast<std::uint64_t>(a == 0 ? initial : initial + a));
                    }
    }

    /// Repeat with zero inputs to detect entries left over from the previous call.
    void checkBlock(CellIndex cell, bool periodicX, double initial) {
        auto fields =
            solver::makeBoxFieldContainer({12, 6, 6}, {12, 12, 24}, 0, {periodicX, true, true});
        initializeFieldStorage(fields);
        const material::MaterialOwner owner(fields.getMesh(), fields.getFL(),
                                            material::test::UniformMap{2});
        auto& source = fields.getJ();
        AJFourFieldsType potential(owner.mesh(), owner.layout()),
            output(owner.mesh(), owner.layout());
        solver::CoupledEffectiveSource coupling(owner, oneBlock(owner, cell));
        const solver::O1VSOperator op(potential, owner, 1);
        const auto& layout = owner.layout();
        const ippl::InteriorBounds bounds(layout.getDomain(),
                                          ippl::FDTDBoundary::fromLayout(layout));
        for (const bool atRest : {false, true}) {
            impulses(potential, source, cell, atRest);
            output = initial;
            coupling.add(op, source, output, bounds);
            checkSources(output, cell, initial, atRest);
        }
    }

    /** @brief With two ranks the split is between x = 5 and x = 6.
     * @details At x = 6 the lower x cell face belongs to the first rank. With y = 5
     * the gradient at (5,0,3) reads a ghost across both boundaries. At x = 7 the first
     * rank has no active cell face but the gradient at x = 5 is nonzero. At x = 3 the
     * gradient reaches x = 1 and leaves the Mur row at x = 0 unchanged.
     */
    TEST(CoupledEffectiveSource, OneBlock) {
        checkBlock(CellIndex(6, 5, 3), true, -0.);
        checkBlock(CellIndex(7, 3, 2), false, 1.);
        checkBlock(CellIndex(3, 3, 2), false, 1.);
    }
}  // namespace
