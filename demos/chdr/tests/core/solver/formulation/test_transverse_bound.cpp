/** @file test_transverse_bound.cpp
 * @brief A coupled permittivity for which a transverse wave attains the stability bound.
 * @details The test prescribes the factors directly. Thus it tests the estimate independently
 * of the reconstruction of an interface. The mesh is periodic, with 6 cells along each axis and
 * spacings 1, 1 and 2 in Sharp and InvalidRatio. Two ranks meet after three cells along x.
 * - Sharp compares a periodic transverse wave with both a black and a white factor.
 * - OpenAxis checks all 32 products on three layers with an open z axis.
 * - InvalidRatio checks the collective refusal of a single invalid component.
 *
 * CTest entries: chdr.solver.formulation.o1vs.serial and chdr.solver.formulation.o1vs.mpi2.
 */
#include <cmath>
#include <gtest/gtest.h>
#include <limits>

#include "core/solver/BoxSetup.h"
#include "core/solver/formulation/CoupledTransverseBound.h"
#include "tests/core/material/UniformMap.h"

namespace {
    using namespace chdr;
    using material::CoupledAction;
    using material::CoupledBlock;

    /** @brief Factors on the positive x and y cell faces.
     * @details With \f$B=2I\f$ the two vectors of CoupledBlock are
     * \f$p=(1,\pm1,0,0,0,0)^T\f$ and \f$q=p/2\f$. On black cells the sign is minus and the
     * eigenvalue is 1/2. On white cells the sign is plus and the eigenvalue is 2.
     * Only the two positive cell faces have nonzero
     * weights. No factor of a ghost cell acts on an owned cell face.
     */
    CoupledAction::Blocks factors(const material::Layout& layout, bool black) {
        const auto cells = layout.getLocalNDIndex();
        Kokkos::View<CoupledBlock*> blocks("Factors", cells.size() / 2);
        auto host        = Kokkos::create_mirror_view(blocks);
        const auto first = cells.first();
        int count        = 0;
        for (int i = 1; i <= int(cells[0].length()); ++i)
            for (int j = 1; j <= int(cells[1].length()); ++j)
                for (int k = 1; k <= int(cells[2].length()); ++k)
                    if ((i + j + k + first[0] + first[1] + first[2]) % 2 == int(black))
                        host(count++) = black ? CoupledBlock{i, j, k, -0.5, 1, {1, -1}, {0.5, -0.5}}
                                              : CoupledBlock{i, j, k, 1, -0.5, {1, 1}, {0.5, 0.5}};
        Kokkos::deep_copy(blocks, host);
        return blocks;
    }

    /** @brief The first comparison gives 2 and every later one gives 5/4.
     * @details Deduction from the comparison in coupledTransverseBound(). Let the x and y
     * components have the value b in black cells and w in white cells. The matrix
     * \f$\lvert L\rvert/\kappa^2\f$ gives their mean on both colors. The rows of
     * \f$\lvert S^{-1}\rvert\f$ sum to 2 on the two coupled faces. The two rows of
     * \f$H^{-1}\f$ on the white cells have entries 3/4 and -1/4, with a sum of magnitudes
     * of one. With the two black factors and the division by 2 the next pair is therefore
     * \f$(b+w,(b+w)/4)\f$. The z component halves in every step. Starting with ones gives the
     * two ratios above.
     *
     * The upper bound is attained. Take the vector \f$(1,-1,0)^T\f$ times 4 on black cells
     * and times -1 on white cells. Its backward divergence vanishes since the spacings along
     * x and y agree. Then \f$K=-L\f$ on this vector (O1VSUpdate::maxStableTimeStep()). With
     * alternating signs the Laplacian gives the same mean of the magnitudes, and
     * \f$M^{-1}K\f$ has eigenvalue \f$5\kappa^2/4\f$.
     */
    TEST(CoupledTransverseBound, Sharp) {
        auto fields = solver::makeBoxFieldContainer({6, 6, 6}, {6, 6, 12});

        const material::MaterialOwner owner(fields.getMesh(), fields.getFL(),
                                            material::test::UniformMap{2});
        const auto e = owner.epsilon();
        const CoupledAction law({e, e, e}, factors(owner.layout(), true),
                                factors(owner.layout(), false), {}, false);
        EXPECT_NEAR(solver::coupledTransverseBound(owner, law), 1.25, 1e-13);
    }

    /** @brief The comparison on three layers with zero exterior values along z.
     * @details The spacings are 1, 1 and 1/2. Prescribe the positive matrix \f$M=I/2\f$
     * to make the estimate exceed one. This tests the matrix product alone. The solver
     * does not admit this permittivity.
     *
     * Deduction from the absolute Standard stencil (laplacian()). Each component has the
     * layer values \f$(a,b,a)\f$. One comparison product maps \f$(a,b)\f$ to
     * \f$((4a+b)/3,(4b+2a)/3)\f$. Its eigenvectors \f$(1,\pm\sqrt2)\f$ have eigenvalues
     * \f$\lambda_\pm=(4\pm\sqrt2)/3\f$. From the initial pair (1,1) the middle value after
     * n products is \f$b_n=((\sqrt2+1)\lambda_+^n-(\sqrt2-1)\lambda_-^n)/2\f$.
     * The ratio on the middle layer decreases towards the larger eigenvalue from above.
     * The other two approach it from below. The minimum upper bound is therefore the last
     * middle ratio. It tests the finite iteration, and gives no stability result for Mur.
     */
    TEST(CoupledTransverseBound, OpenAxis) {
        auto fields = solver::makeBoxFieldContainer({6, 6, 3}, {6, 6, 1.5}, 0, {true, true, false});

        const material::MaterialOwner owner(fields.getMesh(), fields.getFL(),
                                            material::test::UniformMap{0.5});
        const auto e = owner.epsilon();
        const CoupledAction law({e, e, e}, {}, {}, {}, true);
        const auto middle = [](int n) {
            const double root = std::sqrt(2.);
            return ((root + 1) * std::pow((4 + root) / 3, n)
                    - (root - 1) * std::pow((4 - root) / 3, n))
                   / 2;
        };
        EXPECT_NEAR(solver::coupledTransverseBound(owner, law), middle(32) / middle(31), 1e-13);
    }

    /// An invalid ratio on one cell face must not be lost in the maximum over three components.
    TEST(CoupledTransverseBound, InvalidRatio) {
        auto fields = solver::makeBoxFieldContainer({6, 6, 6}, {6, 6, 12});

        const material::MaterialOwner owner(fields.getMesh(), fields.getFL(),
                                            material::test::UniformMap{2});
        const auto e = owner.epsilon();
        material::ScalarField y(owner.mesh(), owner.layout());
        y = 2.;
        const CoupledAction law({e, y.getView(), e}, {}, {}, {}, true);
        EXPECT_EQ(solver::coupledTransverseBound(owner, law), 1);
        for (double invalid : {-2., std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()}) {
            if (ippl::Comm->rank() == ippl::Comm->size() - 1)
                Kokkos::deep_copy(Kokkos::subview(y.getView(), 1, 1, 1), invalid);
            EXPECT_THROW(solver::coupledTransverseBound(owner, law), IpplException);
        }
    }
}  // namespace
