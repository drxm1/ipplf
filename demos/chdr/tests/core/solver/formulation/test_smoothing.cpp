/** @file test_smoothing.cpp
 * @brief Check the selection of a smoothing treatment in MaterialOwner, ChdrSolver and
 * ChDRSimulationManager.
 * @details The box has 16 x 8 x 8 cells of the widths (1, 3/2, 3/4) / 16 and is periodic unless
 * a test says otherwise. A slab is normal to x unless a test names another axis. Its sides lie
 * on cell faces or at a chosen fraction of a cell width.
 * - DisabledTagAddsNothing: the tag Disabled gives the owner, the face permittivity and the
 *   time step of the constructor without a tag, also for a sampler without a position
 *   overload.
 * - NoCutCellIsDisabled: with both sides on cell faces, Diagonal has the bits of Disabled.
 * - ScalarBoundOfShiftedSlab: the scalar bound of the solver and its time-step bound against
 *   a closed form for a slab normal to each axis, and the memory of the owner against that of
 *   Disabled.
 * - ScalarBoundUsesGaugeCoefficient: the same bound for a gauge parameter above one.
 * - FlaggedCellsAreCounted: a sheet inside one cell layer gives flagged cells and no cut
 *   cell.
 * - BoundIsAtLeastOne: without a vacuum cell the bound is one and the time-step bound is that
 *   of the vacuum.
 * - InvalidBoundIsRefused: largestPositive() throws on every rank for a value that is not
 *   positive and finite in one cell.
 * - BaseDefaultStepIsRefused: a solver whose base default step exceeds its bound refuses to
 *   use it and accepts a step from setSafetyFactor().
 * - OpenBox: a slab that reaches Mur faces is accepted, and the outer layers stay uncut.
 * - BelowOneBetweenCenters: the solver refuses a permittivity below one that only the
 *   interface reconstruction meets.
 *
 * CTest entries: chdr.solver.formulation.o1vs.serial and chdr.solver.formulation.o1vs.mpi2.
 */
#include <cmath>
#include <concepts>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

#include "core/material/PlanarSlab.h"
#include "core/material/Smoothing.h"
#include "core/simulation/ChDRSimulationManager.h"
#include "core/solver/BoxSetup.h"
#include "tests/core/material/UniformMap.h"

namespace {
    using namespace chdr;
    using material::MaterialOwner;
    using material::SmoothingTreatment;
    using material::test::UniformMap;
    using Diagonal = material::Smoothing<SmoothingTreatment::Diagonal>;
    using Disabled = material::Smoothing<SmoothingTreatment::Disabled>;
    using Manager  = simulation::ChDRSimulationManager<>;
    using Slab     = material::TwoMaterialMap<material::PlanarSlab>;

    // UniformMap has no position overload. Only a treatment that reconstructs needs one. A type
    // that is no sampler is refused for every treatment.
    static_assert(!material::PermittivityFunction<UniformMap>);
    static_assert(!material::PermittivitySamplerFor<int, SmoothingTreatment::Disabled>);
    static_assert(std::constructible_from<MaterialOwner, material::Mesh&, material::Layout&,
                                          const UniformMap&, Disabled>);
    static_assert(!std::constructible_from<MaterialOwner, material::Mesh&, material::Layout&,
                                           const UniformMap&, Diagonal>);
    // ChDRSimulationManager states the same requirement and does not defer it to its body.
    static_assert(std::constructible_from<Manager, simulation::ChdrCartesianGridSettings,
                                          UniformMap, simulation::ChdrSolverSettings, Disabled>);
    static_assert(!std::constructible_from<Manager, simulation::ChdrCartesianGridSettings,
                                           UniformMap, simulation::ChdrSolverSettings, Diagonal>);

    constexpr std::array<int, 3> CELLS{16, 8, 8};
    constexpr double WIDTH = 1.0 / 16;
    constexpr std::array<double, 3> SPACING{WIDTH, 1.5 * WIDTH, 0.75 * WIDTH};

    simulation::ChdrCartesianGridSettings box(bool periodic = true) {
        return {CELLS, SPACING, 0, {periodic, periodic, periodic}};
    }

    /// Slab normal to one axis from lower to upper, in cell widths along that axis.
    Slab slab(double lower, double upper, double epsilon = 4, double outside = 1,
              unsigned axis = 0) {
        const double width = SPACING[axis];
        return {material::PlanarSlab{axis, lower * width, upper * width}, epsilon, outside};
    }

    /// Weight \f$2/(\kappa^2h_d^2)\f$ of one cell face normal to axis d in the scalar majorant.
    double weight(unsigned d) {
        double kappa2 = 0;
        for (double h : SPACING)
            kappa2 += 4 / (h * h);
        return 2 / (kappa2 * SPACING[d] * SPACING[d]);
    }

    /// Stability bound of the vacuum [fallahi2020mithra20fullwavesimulation, Eq. (3.20), p. 14].
    double vacuumBound() {
        double sum = 0;
        for (double h : SPACING)
            sum += 1 / (h * h);
        return 1 / std::sqrt(sum);
    }

    /// Count the entries of two face fields of one axis that differ in a bit, on this rank.
    template <unsigned d>
    std::uint64_t differingFaces(const MaterialOwner& a, const MaterialOwner& b) {
        const auto first    = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                                  material::facePermittivity<d>(a));
        const auto second   = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                                  material::facePermittivity<d>(b));
        std::uint64_t count = 0;
        for (std::size_t i = 0; i < first.extent(0); ++i)
            for (std::size_t j = 0; j < first.extent(1); ++j)
                for (std::size_t k = 0; k < first.extent(2); ++k)
                    count += Kokkos::bit_cast<std::uint64_t>(first(i, j, k))
                             != Kokkos::bit_cast<std::uint64_t>(second(i, j, k));
        return count;
    }

    std::uint64_t differingFaces(const MaterialOwner& a, const MaterialOwner& b) {
        return differingFaces<0>(a, b) + differingFaces<1>(a, b) + differingFaces<2>(a, b);
    }

    /// The marked count and both checksums describe the cell centers for every treatment.
    void expectSameCenters(const MaterialOwner& a, const MaterialOwner& b) {
        EXPECT_EQ(a.statistics().marked_m, b.statistics().marked_m);
        EXPECT_EQ(a.statistics().markedChecksum_m, b.statistics().markedChecksum_m);
        EXPECT_EQ(a.statistics().mapChecksum_m, b.statistics().mapChecksum_m);
    }

    TEST(Smoothing, DisabledTagAddsNothing) {
        Manager plain(box(), slab(4.3, 10.3)), tagged(box(), slab(4.3, 10.3), {}, Disabled{});
        const auto &a = plain.material(), &b = tagged.material();
        EXPECT_EQ(b.requestedTreatment(), SmoothingTreatment::Disabled);
        EXPECT_EQ(b.effectiveTreatment(), SmoothingTreatment::Disabled);
        EXPECT_EQ(b.interfaceCounts().cut_m, 0u);
        EXPECT_THROW(b.diagonalFace(0), std::out_of_range);
        expectSameCenters(a, b);
        EXPECT_EQ(a.statistics().minimum_m, b.statistics().minimum_m);
        EXPECT_EQ(differingFaces(a, b), 0u);
        EXPECT_EQ(plain.solver().getDt(), tagged.solver().getDt());
        EXPECT_EQ(tagged.solver().materialLaw().scalarBound_m, 1);
        EXPECT_NO_THROW(Manager(box(), UniformMap{2}, {}, Disabled{}));
    }

    TEST(Smoothing, NoCutCellIsDisabled) {
        Manager plain(box(), slab(4, 10)), tagged(box(), slab(4, 10), {}, Diagonal{});
        const auto& law = tagged.solver().materialLaw();
        EXPECT_EQ(law.requested_m, SmoothingTreatment::Diagonal);
        EXPECT_EQ(law.effective_m, SmoothingTreatment::Disabled);
        EXPECT_EQ(law.cells_m.cut_m, 0u);
        EXPECT_EQ(law.cells_m.flagged_m, 0u);
        EXPECT_EQ(law.scalarBound_m, 1);
        expectSameCenters(plain.material(), tagged.material());
        EXPECT_EQ(differingFaces(plain.material(), tagged.material()), 0u);
        EXPECT_EQ(plain.material().allocatedBytes(), tagged.material().allocatedBytes());
        EXPECT_EQ(plain.solver().getDt(), tagged.solver().getDt());
        EXPECT_EQ(plain.solver().maxStableTimeStep(), tagged.solver().maxStableTimeStep());
    }

    /** @brief The scalar bound of a slab with one cut side, normal to one axis, in closed form.
     * @details Lower side at 0.3 of a layer whose centers lie in the slab: the largest ratio is
     * that of the vacuum layer below. Only its upper cell face changes, from the harmonic mean
     * 8/5 of 1 and 4 to the inverse mean over the link, \f$1/(1/2+(0.6+0.4/4)/2)=1/0.85\f$.
     * Upper side at 0.3 of a layer whose centers lie in the vacuum: its four cell faces parallel
     * to the normal change from 1 to \f$1+3\cdot0.3\f$, and its lower cell face from 8/5 to
     * \f$1/((1/4+0.6/4+0.4)/2)=5/2\f$. The three axes have different weights, so the closed
     * form of one axis does not hold for the face field of another.
     */
    double closedBound(unsigned axis, bool upperSide) {
        const unsigned b = (axis + 1) % 3, c = (axis + 2) % 3;
        return upperSide ? 1 + weight(axis) * 0.9 + 2 * (weight(b) + weight(c)) * 0.9
                         : 1 + weight(axis) * (1.6 - 1 / 0.85);
    }

    /** @brief The scalar bound of the solver and its time step for six slabs.
     * @details Each slab has one side at 0.3 of the layer 2 or 5 of its axis and the other on a
     * cell face. The sampled points lie at \f$1-10^{-6}\f$ of the distance from the cell
     * center, which the tolerance covers. The owner holds the three face fields of the
     * treatment in the place of the three harmonic ones, so it allocates what the owner of
     * Disabled allocates.
     */
    TEST(Smoothing, ScalarBoundOfShiftedSlab) {
        for (unsigned axis = 0; axis < 3; ++axis)
            for (const bool upperSide : {false, true}) {
                const Slab body = slab(upperSide ? 2 : 2.3, upperSide ? 5.3 : 5, 4, 1, axis);
                Manager run(box(), body, {}, Diagonal{}), plain(box(), body);
                const auto& law = run.solver().materialLaw();
                const int cut   = CELLS[(axis + 1) % 3] * CELLS[(axis + 2) % 3];
                EXPECT_EQ(law.effective_m, SmoothingTreatment::Diagonal);
                EXPECT_EQ(law.cells_m.cut_m, std::uint64_t(cut));
                EXPECT_EQ(law.cells_m.margin_m, 0u);
                EXPECT_NEAR(law.scalarBound_m, closedBound(axis, upperSide), 1e-5);
                const double bound = vacuumBound() / std::sqrt(law.scalarBound_m);
                EXPECT_DOUBLE_EQ(run.solver().maxStableTimeStep(), bound);
                EXPECT_DOUBLE_EQ(run.solver().getDt(), 0.9 * bound);
                EXPECT_EQ(run.material().allocatedBytes(), plain.material().allocatedBytes());
                expectSameCenters(run.material(), plain.material());
            }
    }

    /** @brief The bound is the ratio to the gauge coefficient \f$\chi=\alpha\varepsilon^2\f$.
     * @details With \f$\alpha=5/4\f$ the vacuum cell of the largest ratio has
     * \f$\chi=5/4\f$, and the bound is the closed form of \f$\alpha=1\f$ divided by 5/4. It
     * stays above one.
     */
    TEST(Smoothing, ScalarBoundUsesGaugeCoefficient) {
        simulation::ChdrSolverSettings settings;
        settings.formulation_m =
            solver::FormulationParameters{solver::MaterialFormulation::O1VS, 1.25};
        Manager run(box(), slab(2, 5.3), settings, Diagonal{});
        ASSERT_GT(closedBound(0, true) / 1.25, 1);
        EXPECT_NEAR(run.solver().materialLaw().scalarBound_m, closedBound(0, true) / 1.25, 1e-5);
    }

    /** @brief A sheet inside one cell layer gives flagged cells and no cut cell.
     * @details The sheet contains the cell centers of the layer 4 and none of its corners. Such
     * a cell has two interfaces with opposite normals. It is flagged, keeps the permittivity of
     * its center, and no treatment is in effect.
     */
    TEST(Smoothing, FlaggedCellsAreCounted) {
        Manager run(box(), slab(4.25, 4.75), {}, Diagonal{}), plain(box(), slab(4.25, 4.75));
        const auto& law = run.solver().materialLaw();
        EXPECT_EQ(law.cells_m.cut_m, 0u);
        EXPECT_EQ(law.cells_m.flagged_m, std::uint64_t(CELLS[1] * CELLS[2]));
        EXPECT_EQ(law.effective_m, SmoothingTreatment::Disabled);
        EXPECT_EQ(differingFaces(plain.material(), run.material()), 0u);
    }

    /** @brief A slab of the permittivity 4 in a medium of the permittivity 3.
     * @details The ratio of the majorant to the gauge coefficient is below one in every cell: it
     * is at most \f$(\varepsilon+1)/\varepsilon^2\f$, because the six weights of a cell sum to
     * one and no cell face differs from its harmonic mean by more than 1. The recorded bound is
     * one and not this ratio.
     */
    TEST(Smoothing, BoundIsAtLeastOne) {
        Manager run(box(), slab(4.3, 10.3, 4, 3), {}, Diagonal{});
        EXPECT_EQ(run.solver().materialLaw().effective_m, SmoothingTreatment::Diagonal);
        EXPECT_EQ(run.solver().materialLaw().scalarBound_m, 1);
        EXPECT_EQ(run.solver().materialLaw().transverseBound_m, 1);
        EXPECT_DOUBLE_EQ(run.solver().maxStableTimeStep(), vacuumBound());
    }

    /// One chosen value in the first owned cell of the last rank and two in every other cell.
    struct OneCell {
        double value_m;
        bool last_m = ippl::Comm->rank() == ippl::Comm->size() - 1;
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            return last_m && i == 1 && j == 1 && k == 1 ? value_m : 2.0;
        }
    };
    static_assert(solver::CellValue<OneCell>);

    /// A value that is not positive and finite in one cell of one rank stops every rank.
    TEST(Smoothing, InvalidBoundIsRefused) {
        auto fields = solver::makeBoxFieldContainer(CELLS, box().lengths(), 0);
        initializeFieldStorage(fields);
        const auto& level = fields.getJ();
        EXPECT_EQ(solver::largestPositive(level, OneCell{3}), 3);
        EXPECT_EQ(solver::largestPositive(level, OneCell{1}), 2);
        for (const double invalid : {std::numeric_limits<double>::quiet_NaN(),
                                     std::numeric_limits<double>::infinity(), 0.0, -1.0})
            EXPECT_THROW(solver::largestPositive(level, OneCell{invalid}), IpplException);
    }

    /// With a permittivity of 10 the step of the base solver exceeds the reduced bound.
    TEST(Smoothing, BaseDefaultStepIsRefused) {
        auto fields = solver::makeBoxFieldContainer(CELLS, box().lengths(), 0);
        initializeFieldStorage(fields);
        const MaterialOwner owner(fields.getMesh(), fields.getFL(), slab(4, 10.3, 10), Diagonal{});
        solver::ChdrSolver<solver::StandardSolverPeriodic> solver(
            fields.getJ(), fields.getE(), fields.getB(), EBReconstructionConvention::R2,
            SpatialDiscretization::Staggered, owner,
            solver::FormulationParameters{solver::MaterialFormulation::O1VS, 1});
        ASSERT_FALSE(solver.admitsTimeStep(solver.getDt()));
        EXPECT_THROW(solver.markHistoryLoaded(), IpplException);
        EXPECT_THROW(solver.evaluateInitialFields(), IpplException);
        EXPECT_THROW(solver.step(), IpplException);
        EXPECT_THROW(solver.solve(), IpplException);
        EXPECT_FALSE(solver.timeStepLocked());
        EXPECT_EQ(solver.completedSolves(), 0);
        solver.setSafetyFactor(0.98);
        EXPECT_NO_THROW(solver.markHistoryLoaded());
        EXPECT_NO_THROW(solver.solve());
        EXPECT_EQ(solver.completedSolves(), 1);
    }

    /** @brief A slab that reaches the Mur faces of an open box is accepted.
     * @details The lower side of the first slab cuts the 8 x 8 cells of the layer 4. The three
     * outermost layers of y and of z are left uncut, so 2 x 2 cut cells remain. The vacuum
     * cell below each of them has the ratio of ScalarBoundOfShiftedSlab. No other cell has a
     * larger one: every other cell with a changed cell face has the permittivity 4.
     * The lower side of the second slab cuts the layer 1, which is an outer layer of x. No cut
     * cell remains, and the owner is that of Disabled.
     */
    TEST(Smoothing, OpenBox) {
        Manager inner(box(false), slab(4.3, 10), {}, Diagonal{});
        const auto& law = inner.solver().materialLaw();
        EXPECT_EQ(law.effective_m, SmoothingTreatment::Diagonal);
        EXPECT_EQ(law.cells_m.cut_m, 64u);
        EXPECT_EQ(law.cells_m.margin_m, 60u);
        EXPECT_NEAR(law.scalarBound_m, closedBound(0, false), 1e-5);
        Manager outer(box(false), slab(1.3, 10), {}, Diagonal{}), plain(box(false), slab(1.3, 10));
        EXPECT_EQ(outer.solver().materialLaw().cells_m.margin_m, 64u);
        EXPECT_EQ(outer.solver().materialLaw().effective_m, SmoothingTreatment::Disabled);
        EXPECT_EQ(differingFaces(plain.material(), outer.material()), 0u);
        EXPECT_EQ(outer.solver().maxStableTimeStep(), plain.solver().maxStableTimeStep());
    }

    /** @brief A permittivity below one that only the interface reconstruction meets.
     * @details The plate contains the cell face between the layers 4 and 5 and no cell center.
     * So the owner without a treatment holds the vacuum, and the solver accepts it. The
     * reconstruction evaluates the corners of the cells of both layers. Its owner has the
     * smallest permittivity 1/2, and the solver refuses it.
     *
     * The second plate contains the cell face between the layers 0 and 1 of an open box. Both
     * layers belong to the margin, so no cut cell remains and no treatment is in effect. The
     * extrema still cover the evaluated positions, and the solver refuses this owner too.
     */
    TEST(Smoothing, BelowOneBetweenCenters) {
        EXPECT_NO_THROW(Manager(box(), slab(4.8, 5.2, 0.5)));
        EXPECT_THROW(Manager(box(), slab(4.8, 5.2, 0.5), {}, Diagonal{}), IpplException);
        EXPECT_NO_THROW(Manager(box(false), slab(0.8, 1.2, 0.5)));
        EXPECT_THROW(Manager(box(false), slab(0.8, 1.2, 0.5), {}, Diagonal{}), IpplException);
    }
}  // namespace
