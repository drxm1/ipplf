/** @file test_scalar_bound.cpp
 * @brief Check the cellwise bound of the scalar O1-VS stiffness.
 * @details The grid of OwnerTestSupport.h with 12 x 14 x 16 cells of the widths (1/8, 1/4, 1/2),
 * and the maps of InterfaceMaps.h.
 * - Majorant: \f$\phi^TG^TMG\phi\le\kappa^2\sum_{\mathbf i}d_{\mathbf i}\phi_{\mathbf i}^2\f$ in
 *   the periodic grid with each split axis, for ten random vectors and for
 *   \f$\phi=(-1)^{i+j+k}/\varepsilon\f$. For the harmonic face permittivity of any map the last
 *   vector gives equality, checked to 1e-13.
 * - ShiftedSlab: the closed form of \f$d\f$ in every cell, for cell faces above and below their
 *   harmonic mean.
 * - UnchangedCells: \f$d\f$ has the bits of the permittivity in every cell for a map without a cut
 *   cell, and in the two outermost layers of an open grid for a tilted slab that reaches them.
 *
 * CTest entries: chdr.solver.formulation.o1vs.serial and chdr.solver.formulation.o1vs.mpi2.
 */
#include <gtest/gtest.h>

#include "core/solver/formulation/ScalarStiffnessBound.h"
#include "tests/core/material/InterfaceMaps.h"

namespace {
    using namespace chdr;
    using namespace chdr::material;
    using namespace chdr::material::test;
    using solver::ScalarStiffnessBound;
    using Faces = Kokkos::Array<ScalarFieldConstView, 3>;

    /** @brief Random values from the global index, or \f$(-1)^{i+j+k}/\varepsilon\f$ for a
     * negative seed.
     * @details Deduction for the latter: at a cell face between the cells a and b with the
     * harmonic mean \f$H=2\varepsilon_a\varepsilon_b/(\varepsilon_a+\varepsilon_b)\f$,
     * \f[
     *   H\Bigl(\frac1{\varepsilon_a}+\frac1{\varepsilon_b}\Bigr)^2
     *     = \frac2{\varepsilon_a}+\frac2{\varepsilon_b}
     *     = 2\varepsilon_a\phi_a^2+2\varepsilon_b\phi_b^2 ,
     * \f]
     * which is equality in the estimate that ScalarStiffnessBound uses.
     */
    struct TrialVector {
        ScalarField::view_type phi_m;
        ScalarFieldConstView epsilon_m;
        detail::Coordinates coordinates_m;
        int seed_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            const CellIndex g = coordinates_m.global(i, j, k);
            const double sign = 1 - 2 * ((g[0] + g[1] + g[2]) % 2);
            const auto bits   = detail::hash(coordinates_m.id(g) + 100000 * (seed_m + 1));
            phi_m(i, j, k) =
                seed_m < 0 ? sign / epsilon_m(i, j, k) : double(bits % 10007) / 10007 - 0.5;
        }
    };

    /// Contributions of one owned cell to the two sides of the inequality.
    struct QuadraticForms {
        ScalarFieldConstView phi_m;
        Faces face_m;
        ScalarStiffnessBound bound_m;
        Position spacing_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, double& stiffness,
                                               double& bound) const {
            const double phi = phi_m(i, j, k);
            double kappa2    = 0;
            for (unsigned d = 0; d < 3; ++d) {
                const double gradient =
                    (phi_m(i + (d == 0), j + (d == 1), k + (d == 2)) - phi) / spacing_m[d];
                stiffness += face_m[d](i, j, k) * gradient * gradient;
                kappa2 += 4 / (spacing_m[d] * spacing_m[d]);
            }
            bound += kappa2 * bound_m(i, j, k) * phi * phi;
        }
    };

    /// Ratio of the two sides for one trial vector.
    double stiffnessOverBound(const MaterialOwner& owner, const Faces& faces, int seed) {
        ScalarField phi(owner.mesh(), owner.layout());
        const auto cells       = phi.getFieldRangePolicy();
        const auto coordinates = detail::coordinates(owner.mesh(), owner.layout());
        Kokkos::parallel_for("Trial vector", cells,
                             TrialVector{phi.getView(), owner.epsilon(), coordinates, seed});
        phi.fillHalo();
        const QuadraticForms forms{phi.getView(), faces, {owner, faces}, coordinates.spacing_m};
        double sums[2] = {0, 0};
        Kokkos::parallel_reduce("Quadratic forms", cells, forms, sums[0], sums[1]);
        MPI_Allreduce(MPI_IN_PLACE, sums, 2, MPI_DOUBLE, MPI_SUM, owner.layout().comm);
        return sums[0] / sums[1];
    }

    TEST(ScalarStiffnessBound, Majorant) {
        for (unsigned split = 0; split < 3; ++split) {
            auto grid = makeGrid(split, true);
            for (Body body : {Body::ShiftedSlab, Body::TiltedSlab, Body::Ellipsoid}) {
                const MaterialOwner owner(grid.getMesh(), grid.getFL(), InterfaceMap{body});
                const ProjectedMap projected(owner, {body});
                for (int seed = -1; seed < 10; ++seed)
                    EXPECT_LE(stiffnessOverBound(owner, projected.views(), seed), 1);
            }
            const MaterialOwner owner(grid.getMesh(), grid.getFL(), IndexMap{2});
            EXPECT_NEAR(stiffnessOverBound(owner, facePermittivity(owner), -1), 1, 1e-13);
        }
    }

    /// Store the bound of every owned cell.
    struct StoreBound {
        ScalarField::view_type value_m;
        ScalarStiffnessBound bound_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            value_m(i, j, k) = bound_m(i, j, k);
        }
    };

    /** @brief Closed form of the bound in every cell, for a slab normal to each axis in turn.
     * @details With \f$\kappa^2=336\f$ the weights \f$2/(\kappa^2h_d^2)\f$ are 8/21, 2/21 and
     * 1/42. The four cell faces of a cut cell that are parallel to the axis had the permittivity of
     * its center. The two normal to it had the harmonic mean, and only the upper one changes. The
     * permittivity increases at the cell faces of the lower cut cell and decreases at those of the
     * upper one. The cell above the latter reads its lower cell face across the periodic seam,
     * which is also a rank seam on two ranks.
     */
    TEST(ScalarStiffnessBound, ShiftedSlab) {
        const double weight[3] = {8. / 21, 2. / 21, 1. / 42};
        for (unsigned axis = 0; axis < 3; ++axis) {
            auto grid = makeGrid(axis, true);
            const InterfaceMap map{Body::ShiftedSlab, axis};
            const MaterialOwner owner(grid.getMesh(), grid.getFL(), map);
            const ProjectedMap projected(owner, map);
            ScalarField bound(owner.mesh(), owner.layout());
            Kokkos::parallel_for("Store the bound", bound.getFieldRangePolicy(),
                                 StoreBound{bound.getView(), {owner, projected.views()}});
            bound.fillHalo();
            const double across = weight[(axis + 1) % 3] + weight[(axis + 2) % 3];
            const auto link     = [&](int index) {
                const double harmonic = harmonicMean(ShiftedSlabFaces::center(index),
                                                         ShiftedSlabFaces::center(index + 1));
                return weight[axis] * std::abs(ShiftedSlabFaces::link(index) - harmonic);
            };
            const auto expected = [&](CellIndex g) {
                const int index     = ShiftedSlabFaces::fromLowerCut(g[axis], axis);
                const double center = ShiftedSlabFaces::center(index);
                return center + 2 * across * std::abs(ShiftedSlabFaces::parallel(index) - center)
                       + link(index) + link(index - 1);
            };
            EXPECT_EQ(mismatches(bound.getView(), owner.layout(), expected, 1e-10), 0U);
        }
    }

    /// Count the owned cells that must keep the bits of the permittivity and do not.
    struct ChangedCells {
        ScalarFieldConstView epsilon_m;
        ScalarStiffnessBound bound_m;
        detail::Coordinates coordinates_m;
        bool everyCell_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, std::uint64_t& wrong) const {
            const CellIndex g = coordinates_m.global(i, j, k);
            bool required     = everyCell_m;
            for (unsigned d = 0; d < 3; ++d)
                required = required || g[d] < 2 || g[d] >= coordinates_m.count_m[d] - 2;
            wrong += required && bound_m(i, j, k) != epsilon_m(i, j, k);
        }
    };

    TEST(ScalarStiffnessBound, UnchangedCells) {
        for (unsigned split = 0; split < 3; ++split)
            for (Body body : {Body::AlignedSlab, Body::TiltedSlab}) {
                auto grid = makeGrid(split, false);
                const MaterialOwner owner(grid.getMesh(), grid.getFL(), InterfaceMap{body});
                const ProjectedMap projected(owner, {body});
                const ChangedCells changed{owner.epsilon(),
                                           {owner, projected.views()},
                                           detail::coordinates(owner.mesh(), owner.layout()),
                                           body == Body::AlignedSlab};
                std::uint64_t wrong = 0;
                Kokkos::parallel_reduce("Count changed cells",
                                        projected.face_m[0]->getFieldRangePolicy(), changed, wrong);
                MPI_Allreduce(MPI_IN_PLACE, &wrong, 1, MPI_UINT64_T, MPI_SUM, owner.layout().comm);
                EXPECT_EQ(wrong, 0U);
            }
    }
}  // namespace
