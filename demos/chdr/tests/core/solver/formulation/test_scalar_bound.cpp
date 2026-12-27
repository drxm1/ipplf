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
 * The same inequality and the same unchanged cells are checked for the bound of the coupled
 * permittivity matrix (CoupledStiffnessBound), and:
 * - TwoFactors: \f$d\f$ of a law with one black and one white factor equals its definition, a
 *   product of small matrices, to 1e-12 in every allocated cell. The permittivity and the diagonal
 *   B differ from cell to cell. The eigenvalues lie above and below one, the black cell lies
 *   beside a rank seam and beside a periodic seam, and each of its cell faces is the shared one.
 *
 * CTest entries: chdr.solver.formulation.o1vs.serial and chdr.solver.formulation.o1vs.mpi2.
 */
#include <gtest/gtest.h>
#include <vector>

#include "core/solver/formulation/CoupledStiffnessBound.h"
#include "core/solver/formulation/O1VSUpdate.h"
#include "tests/core/material/CoupledProblem.h"
#include "tests/core/material/OwnerOracles.h"

namespace {
    using namespace chdr;
    using namespace chdr::material;
    using namespace chdr::material::test;
    using solver::CellValue;
    using solver::CoupledStiffnessBound;
    using solver::ScalarStiffnessBound;
    static_assert(CellValue<CoupledStiffnessBound>);
    static_assert(CellValue<ScalarStiffnessBound>);
    /// \f$\kappa^2=4\sum_dh_d^{-2}\f$ of the grid.
    constexpr double KAPPA2 = 336;
    using Faces             = Kokkos::Array<ScalarFieldConstView, 3>;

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
    template <CellValue Bound>
    struct StoreBound {
        ScalarField::view_type value_m;
        Bound bound_m;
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
            Kokkos::parallel_for(
                "Store the bound", bound.getFieldRangePolicy(),
                StoreBound<ScalarStiffnessBound>{bound.getView(), {owner, projected.views()}});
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
    template <CellValue Bound>
    struct ChangedCells {
        ScalarFieldConstView epsilon_m;
        Bound bound_m;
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

    /// Changed cells of the whole domain, in the two outermost layers of an axis or everywhere.
    template <CellValue Bound>
    std::uint64_t changedCells(const MaterialOwner& owner, const Bound& bound, bool everyCell) {
        const ScalarField cells(owner.mesh(), owner.layout());
        const ChangedCells<Bound> changed{
            owner.epsilon(), bound, detail::coordinates(owner.mesh(), owner.layout()), everyCell};
        std::uint64_t wrong = 0;
        Kokkos::parallel_reduce("Count changed cells", cells.getFieldRangePolicy(), changed, wrong);
        MPI_Allreduce(MPI_IN_PLACE, &wrong, 1, MPI_UINT64_T, MPI_SUM, owner.layout().comm);
        return wrong;
    }

    TEST(ScalarStiffnessBound, UnchangedCells) {
        for (unsigned split = 0; split < 3; ++split)
            for (Body body : {Body::AlignedSlab, Body::TiltedSlab}) {
                auto grid = makeGrid(split, false);
                const MaterialOwner owner(grid.getMesh(), grid.getFL(), InterfaceMap{body});
                const ProjectedMap projected(owner, {body});
                const ScalarStiffnessBound bound(owner, projected.views());
                EXPECT_EQ(changedCells(owner, bound, body == Body::AlignedSlab), 0U);
            }
    }

    /// The forward gradient of a scalar on the owned cell faces.
    struct ForwardGradient {
        ScalarFieldConstView phi_m;
        EMFieldsType::view_type gradient_m;
        Position spacing_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            for (unsigned d = 0; d < 3; ++d)
                gradient_m(i, j, k)[d] =
                    (phi_m(i + (d == 0), j + (d == 1), k + (d == 2)) - phi_m(i, j, k))
                    / spacing_m[d];
        }
    };

    /// \f$\kappa^2\sum_{\mathbf i}d_{\mathbf i}\phi_{\mathbf i}^2\f$ of the owned cells.
    struct BoundForm {
        ScalarFieldConstView phi_m;
        CoupledStiffnessBound bound_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, double& sum) const {
            sum += KAPPA2 * bound_m(i, j, k) * phi_m(i, j, k) * phi_m(i, j, k);
        }
    };

    /// Ratio of \f$\phi^TG^TMG\phi\f$ to its bound for one trial vector.
    double coupledStiffnessOverBound(const CoupledProblem& problem,
                                     const CoupledStiffnessBound& bound, int seed) {
        const auto& owner = problem.owner_m;
        ScalarField phi(owner.mesh(), owner.layout());
        const auto cells = phi.getFieldRangePolicy();
        Kokkos::parallel_for(
            "Trial vector", cells,
            TrialVector{phi.getView(), owner.epsilon(), problem.coordinates_m, seed});
        phi.fillHalo();
        auto gradient = problem.zero(), product = problem.zero();
        for (const auto& field : {gradient->getView(), product->getView()})
            Kokkos::parallel_for(
                "Forward gradient", cells,
                ForwardGradient{phi.getView(), field, problem.coordinates_m.spacing_m});
        problem.law_m.action_m.apply(MaterialProduct::Permittivity, *product);
        double form = 0;
        Kokkos::parallel_reduce("Bound", cells, BoundForm{phi.getView(), bound}, form);
        MPI_Allreduce(MPI_IN_PLACE, &form, 1, MPI_DOUBLE, MPI_SUM, owner.layout().comm);
        return problem.inner(*gradient, *product) / form;
    }

    TEST(CoupledStiffnessBound, Majorant) {
        for (unsigned split = 0; split < 3; ++split)
            for (Body body : {Body::ShiftedSlab, Body::TiltedSlab, Body::Ellipsoid}) {
                const CoupledProblem problem(split, {body});
                const CoupledStiffnessBound bound(problem.owner_m, problem.law_m.action_m);
                for (int seed = -1; seed < 10; ++seed)
                    EXPECT_LE(coupledStiffnessOverBound(problem, bound, seed), 1);
            }
    }

    TEST(CoupledStiffnessBound, UnchangedCells) {
        for (unsigned split = 0; split < 3; ++split)
            for (Body body : {Body::AlignedSlab, Body::TiltedSlab}) {
                const CoupledProblem problem(split, {body}, {false, false, false});
                const CoupledStiffnessBound bound(problem.owner_m, problem.law_m.action_m);
                EXPECT_EQ(changedCells(problem.owner_m, bound, body == Body::AlignedSlab), 0U);
            }
    }

    /** @brief A law with one black and one white factor that share a cell face.
     * @details The permittivity and the diagonal B differ from cell to cell. The unit vectors of
     * the two factors are \f$(1,-1,2,1,1,1)/3\f$ and \f$(2,1,1,-1,1,1)/3\f$.
     */
    struct TwoFactors {
        static constexpr double BLACK[6] = {1. / 3, -1. / 3, 2. / 3, 1. / 3, 1. / 3, 1. / 3};
        static constexpr double WHITE[6] = {2. / 3, 1. / 3, 1. / 3, -1. / 3, 1. / 3, 1. / 3};
        double black_m, white_m;  ///< Eigenvalues.
        CellIndex blackCell_m, whiteCell_m;

        /** @brief Place the two cells.
         * @param split The split axis. The black cell is the first one above the rank seam of two
         * ranks. On the next axis it lies in the lowest layer of the periodic box, and the sum of
         * its indices is even.
         * @param side The shared cell face of the black cell, in the order of CoupledBlock.
         */
        TwoFactors(double black, double white, unsigned split, unsigned side)
            : black_m(black)
            , white_m(white) {
            const int seam               = Cells[split] / 2;
            blackCell_m[split]           = seam;
            blackCell_m[(split + 1) % 3] = 0;
            blackCell_m[(split + 2) % 3] = 4 + seam % 2;
            whiteCell_m                  = blackCell_m;
            whiteCell_m[side % 3] += side < 3 ? 1 : -1;
            whiteCell_m = wrapped(whiteCell_m);
        }

        static CellIndex wrapped(const CellIndex& cell) {
            return sourceCell(cell, Cells, {true, true, true});
        }
        static bool same(const CellIndex& a, const CellIndex& b) {
            return a[0] == b[0] && a[1] == b[1] && a[2] == b[2];
        }
        /// The cell below the cell face f of a cell, in the order of CoupledBlock.
        static CellIndex lowerCell(CellIndex cell, unsigned f) {
            cell[f % 3] -= f / 3;
            return wrapped(cell);
        }
        static double permittivity(CellIndex cell) { return IndexMap{2}(wrapped(cell)); }
        /// B at the cell face above a cell. Two neighboring cells have different values.
        static double diagonal(CellIndex lower, unsigned axis) {
            const double base[3] = {2, 0.5, 5};
            lower                = wrapped(lower);
            return base[axis] * (1 + (lower[0] + 2 * lower[1] + 4 * lower[2]) % 8 / 8.);
        }
        static double harmonic(CellIndex lower, unsigned axis) {
            CellIndex upper = lower;
            ++upper[axis];
            return harmonicMean(permittivity(lower), permittivity(upper));
        }

        /// Position of a cell face in the order of CoupledBlock, or -1 if the cell does not have
        /// it.
        static int position(const CellIndex& cell, const CellIndex& lower, unsigned axis) {
            for (unsigned f = axis; f < 6; f += 3)
                if (same(lowerCell(cell, f), wrapped(lower)))
                    return f;
            return -1;
        }
        /// \f$u_f\f$ of the cell face above a cell. The magnitudes of WHITE have the sum 7/3.
        double whiteBound(const CellIndex& lower, unsigned axis) const {
            const int f = position(whiteCell_m, lower, axis);
            return f < 0 ? 1 : 1 + std::max(0., white_m - 1) * std::abs(WHITE[f]) * 7 / 3;
        }
        /// One entry of \f$N=B^{1/2}S\operatorname{diag}(u)SB^{1/2}\f$ as this matrix product.
        double entry(unsigned f, unsigned g) const {
            const auto s = [&](unsigned a, unsigned b) {
                return (a == b) + (black_m - 1) * BLACK[a] * BLACK[b];
            };
            double sum = 0;
            for (unsigned e = 0; e < 6; ++e)
                sum += s(f, e) * whiteBound(lowerCell(blackCell_m, e), e % 3) * s(e, g);
            return std::sqrt(diagonal(lowerCell(blackCell_m, f), f % 3)
                             * diagonal(lowerCell(blackCell_m, g), g % 3))
                   * sum;
        }
        /// \f$r_f\f$ of the cell face above a cell.
        double rowSum(const CellIndex& lower, unsigned axis) const {
            const double weight[3] = {std::sqrt(8. / 21), std::sqrt(2. / 21), std::sqrt(1. / 42)};
            const int f            = position(blackCell_m, lower, axis);
            if (f < 0)
                return weight[axis] * weight[axis]
                       * std::abs(diagonal(lower, axis) * whiteBound(lower, axis)
                                  - harmonic(lower, axis));
            double sum = 0;
            for (unsigned g = 0; g < 6; ++g)
                sum += weight[axis] * weight[g % 3]
                       * std::abs(entry(f, g) - (int(g) == f ? harmonic(lower, axis) : 0));
            return sum;
        }
        /// \f$d_{\mathbf i}\f$ of a cell.
        double operator()(CellIndex cell) const {
            double sum = permittivity(cell);
            for (unsigned axis = 0; axis < 3; ++axis)
                sum += rowSum(cell, axis) + rowSum(lowerCell(cell, axis + 3), axis);
            return sum;
        }
    };

    /// The factor of a cell with the unit vector v, in the scaled form of CoupledBlock.
    CoupledBlock scaledBlock(int i, int j, int k, const CellIndex& cell, const double (&v)[6],
                             double eigenvalue) {
        CoupledBlock block{};
        block.i_m = i, block.j_m = j, block.k_m = k;
        block.forward_m = eigenvalue - 1, block.inverse_m = 1 / eigenvalue - 1;
        for (unsigned f = 0; f < 6; ++f) {
            const double root =
                std::sqrt(TwoFactors::diagonal(TwoFactors::lowerCell(cell, f), f % 3));
            block.p_m[f] = root * v[f];
            block.q_m[f] = v[f] / root;
        }
        return block;
    }

    /** @brief The factor of one cell as the list of this rank.
     * @details As in the setup of a law, the list has the cell if it is owned, and every image of
     * it in an upper ghost layer of one axis.
     */
    CoupledAction::Blocks oneFactor(const MaterialOwner& owner, const CellIndex& cell,
                                    const double (&v)[6], double eigenvalue) {
        const auto coordinates = detail::coordinates(owner.mesh(), owner.layout());
        const auto view        = owner.epsilon();
        const int end[3]       = {int(view.extent(0)) - 1, int(view.extent(1)) - 1,
                                  int(view.extent(2)) - 1};
        std::vector<CoupledBlock> list;
        for (int i = 1; i <= end[0]; ++i)
            for (int j = 1; j <= end[1]; ++j)
                for (int k = 1; k <= end[2]; ++k)
                    if ((i == end[0]) + (j == end[1]) + (k == end[2]) < 2
                        && TwoFactors::same(TwoFactors::wrapped(coordinates.global(i, j, k)), cell))
                        list.push_back(scaledBlock(i, j, k, cell, v, eigenvalue));
        const Kokkos::View<CoupledBlock*> blocks("One factor", list.size());
        Kokkos::deep_copy(
            blocks, Kokkos::View<const CoupledBlock*, Kokkos::HostSpace>(list.data(), list.size()));
        return blocks;
    }

    /// The two factors as an action. The three fields receive the diagonal B.
    CoupledAction twoFactorAction(const TwoFactors& factors, const MaterialOwner& owner,
                                  std::array<ScalarField, 3>& base) {
        const auto coordinates = detail::coordinates(owner.mesh(), owner.layout());
        CoupledAction::Faces views;
        for (unsigned d = 0; d < 3; ++d) {
            base[d].initialize(owner.mesh(), owner.layout());
            const auto host = Kokkos::create_mirror_view(base[d].getView());
            for (int i = 0; i < int(host.extent(0)); ++i)
                for (int j = 0; j < int(host.extent(1)); ++j)
                    for (int k = 0; k < int(host.extent(2)); ++k)
                        host(i, j, k) = TwoFactors::diagonal(coordinates.global(i, j, k), d);
            Kokkos::deep_copy(base[d].getView(), host);
            views[d] = base[d].getView();
        }
        return {views,
                oneFactor(owner, factors.blackCell_m, TwoFactors::BLACK, factors.black_m),
                oneFactor(owner, factors.whiteCell_m, TwoFactors::WHITE, factors.white_m),
                {},
                false};
    }

    /// Compare the bound of two factors with its definition in every allocated cell.
    void expectDefinition(const MaterialOwner& owner, const TwoFactors& factors) {
        std::array<ScalarField, 3> base;
        const CoupledStiffnessBound stiffness(owner, twoFactorAction(factors, owner, base));
        ScalarField bound(owner.mesh(), owner.layout());
        Kokkos::parallel_for("Store the bound", bound.getFieldRangePolicy(),
                             StoreBound<CoupledStiffnessBound>{bound.getView(), stiffness});
        bound.fillHalo();
        EXPECT_EQ(mismatches(bound.getView(), owner.layout(), factors, 1e-12), 0U);
    }

    TEST(CoupledStiffnessBound, TwoFactors) {
        for (unsigned split = 0; split < 3; ++split) {
            auto grid = makeGrid(split, true);
            const MaterialOwner owner(grid.getMesh(), grid.getFL(), IndexMap{2});
            for (double black : {3., 0.6})
                for (double white : {2., 0.5})
                    for (unsigned side = 0; side < 6; ++side)
                        expectDefinition(owner, TwoFactors(black, white, split, side));
        }
    }
}  // namespace
