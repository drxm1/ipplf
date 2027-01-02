/** @file test_smoothing.cpp
 * @brief Check the selection of a smoothing treatment in MaterialOwner, ChdrSolver and
 * ChDRSimulationManager.
 * @details The box has 16 x 8 x 8 cells of the widths (1, 3/2, 3/4) / 16 and is periodic unless
 * a test says otherwise. A slab is normal to x unless a test names another axis. Its sides lie
 * on cell faces or at a chosen fraction of a cell width.
 * - DisabledTagAddsNothing: the tag Disabled gives the owner, the face permittivity and the
 *   time step of the constructor without a tag, also for a sampler without a position
 *   overload.
 * - NoCutCellIsDisabled: with both sides on cell faces, Diagonal and TwoColor have the
 *   bits of Disabled, even with an odd number of cells on a periodic axis. A cut on this
 *   grid is refused for TwoColor.
 * - CutWithoutFactor: a cut changes the diagonal B but has no factor.
 * - CoupledFaceIsNotAScalar: the pointwise coefficient accessors refuse a coupled law.
 *   Compare its B with the projected coefficients of an axis-parallel slab.
 * - CoupledBounds: both time-step estimates on an ellipsoid, with both gauge policies.
 * - ScalarBoundOfShiftedSlab: the scalar bound of the solver and its time-step bound against
 *   a closed form for a slab normal to each axis, and the memory of the owner against that of
 *   Disabled.
 * - ScalarBoundUsesGaugeCoefficient: the same bound for a gauge parameter above one.
 * - RaisedGaugeOfShiftedSlab: with GaugeCoefficient::RaisedForStability the cut layer gets
 *   the gauge coefficient of its closed form, every other cell keeps the bits of the uniform
 *   coefficient, and the time-step bound is that of the vacuum. One slab lies in the vacuum
 *   and one in a medium of the permittivity 5/4, with a second cut layer that is not raised.
 * - RaisedGaugeWithoutRaise: if no cell needs a raise, the solver is that of the uniform
 *   coefficient in every bit. The homogeneous update refuses the policy, and O1-VS refuses a
 *   value that is no policy.
 * - FlaggedCellsAreCounted: a sheet inside one cell layer gives flagged cells and no cut
 *   cell.
 * - BoundIsAtLeastOne: without a vacuum cell the bound is one and the time-step bound is that
 *   of the vacuum.
 * - InvalidBoundIsRefused: largestPositive() throws on every rank for a value that is not
 *   positive and finite in one cell.
 * - BaseDefaultStepIsRefused: a solver whose base default step exceeds its bound refuses to
 *   use it and accepts a step from setSafetyFactor().
 * - OpenBox: a slab that reaches Mur faces is accepted, and the outer layers stay uncut. Under
 *   RaisedForStability exactly the vacuum cells below the remaining cut cells are raised,
 *   also in the innermost layer of the uncut margin.
 * - BelowOneBetweenCenters: the solver refuses a permittivity below one that only the
 *   interface reconstruction meets.
 *
 * CTest entries: chdr.solver.formulation.o1vs.serial and chdr.solver.formulation.o1vs.mpi2.
 */
#include <array>
#include <cmath>
#include <concepts>
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>

#include "core/material/PlanarSlab.h"
#include "core/material/Smoothing.h"
#include "core/simulation/ChDRSimulationManager.h"
#include "core/solver/BoxSetup.h"
#include "tests/core/material/InterfaceMaps.h"
#include "tests/core/material/UniformMap.h"

namespace {
    using namespace chdr;
    using material::MaterialOwner;
    using material::SmoothingTreatment;
    using material::test::UniformMap;
    using Diagonal = material::Smoothing<SmoothingTreatment::Diagonal>;
    using Disabled = material::Smoothing<SmoothingTreatment::Disabled>;
    using TwoColor = material::Smoothing<SmoothingTreatment::TwoColor>;
    using Manager  = simulation::ChDRSimulationManager<>;
    using Slab     = material::TwoMaterialMap<material::PlanarSlab>;

    constexpr auto UNIFORM = solver::GaugeCoefficient::Uniform;
    constexpr auto RAISED  = solver::GaugeCoefficient::RaisedForStability;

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

    /// A periodic axis with odd length needs no coloring if the slab lies on cell faces.
    template <SmoothingTreatment Treatment>
    void expectNoCuts() {
        auto grid       = box();
        grid.cells_m[1] = 9;
        Manager plain(grid, slab(4, 10)),
            tagged(grid, slab(4, 10), {}, material::Smoothing<Treatment>{});
        const auto& law = tagged.solver().materialLaw();
        EXPECT_EQ(law.requested_m, Treatment);
        EXPECT_EQ(law.effective_m, SmoothingTreatment::Disabled);
        EXPECT_EQ(law.cells_m.cut_m, 0u);
        EXPECT_EQ(law.cells_m.flagged_m, 0u);
        EXPECT_EQ(law.scalarBound_m, 1);
        EXPECT_EQ(law.transverseBound_m, 1);
        EXPECT_EQ(tagged.solver().coupledAction(), nullptr);
        expectSameCenters(plain.material(), tagged.material());
        EXPECT_EQ(differingFaces(plain.material(), tagged.material()), 0u);
        EXPECT_EQ(plain.material().allocatedBytes(), tagged.material().allocatedBytes());
        EXPECT_EQ(plain.solver().getDt(), tagged.solver().getDt());
        EXPECT_EQ(plain.solver().maxStableTimeStep(), tagged.solver().maxStableTimeStep());
    }

    TEST(Smoothing, NoCutCellIsDisabled) {
        expectNoCuts<SmoothingTreatment::Diagonal>();
        expectNoCuts<SmoothingTreatment::TwoColor>();
        auto grid       = box();
        grid.cells_m[1] = 9;
        EXPECT_THROW(Manager(grid, slab(4.3, 10), {}, TwoColor{}), std::invalid_argument);
    }

    /** @brief A cut cell can change the diagonal B without giving a factor.
     * @details The plane through the cell centers gives a zero vector a of
     * material::FactorVectors. The scale of the distance error after EDGE_HALVINGS is
     * \f$2^{-40}h_x\f$. A jump of \f$2^{-14}\f$ exceeds JUMP_TOLERANCE and gives
     * components of order \f$2^{-54}\f$ in \f$a\f$ (material::planeMeans()), below
     * material::NEGLIGIBLE (\f$10^{-14}\f$). B on the y cell faces differs from HarmonicFace.
     */
    TEST(Smoothing, CutWithoutFactor) {
        const auto map = slab(4.5, 10, 1 + 1. / 16384);
        Manager plain(box(), map), tagged(box(), map, {}, TwoColor{});
        EXPECT_EQ(tagged.material().effectiveTreatment(), SmoothingTreatment::TwoColor);
        ASSERT_EQ(tagged.material().coupledAction(), nullptr);
        EXPECT_EQ(tagged.solver().coupledAction(), nullptr);
        std::uint64_t changed = differingFaces<1>(plain.material(), tagged.material());
        MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_UINT64_T, MPI_SUM,
                      tagged.material().layout().comm);
        EXPECT_GT(changed, 0u);
    }

    /** @brief B and the projected law for an interface normal to x in cell layer 4.
     * @details The cell faces normal to y or z have the area mean of the cut layer for
     * both rules. At the lower x cell face the projected rule uses the inverse mean on
     * the link between centers. B uses the phase at the cell face and the factor acts on
     * the two normal components (material::projectedPermittivity(), material::planeMeans()).
     */
    void checkSlabFaces(const MaterialOwner& owner, const MaterialOwner& projected) {
        const auto x = owner.layout().getLocalNDIndex()[0];
        if (x.first() > 4 || x.last() < 4)
            return;
        for (unsigned d = 0; d < 3; ++d) {
            const int i = 5 - x.first() - (d == 0);
            double base, other;
            Kokkos::deep_copy(base, Kokkos::subview(owner.diagonalFace(d), i, 1, 1));
            Kokkos::deep_copy(other, Kokkos::subview(projected.diagonalFace(d), i, 1, 1));
            if (d == 0) {
                EXPECT_NE(base, other);
            } else {
                EXPECT_NEAR(base, other, 1e-11);
            }
        }
    }

    /// With a factor, neither one diagonal entry nor the three fields of B describe M.
    TEST(Smoothing, CoupledFaceIsNotAScalar) {
        Manager run(box(), slab(4.3, 10), {}, TwoColor{});
        Manager projected(box(), slab(4.3, 10), {}, Diagonal{});
        const auto& owner = run.material();
        checkSlabFaces(owner, projected.material());
        const auto* action = run.solver().coupledAction();
        ASSERT_NE(action, nullptr);
        EXPECT_EQ(action->base()[0].data(), owner.diagonalFace(0).data());
        const auto blocks = action->black().extent(0) + action->white().extent(0);
        const auto bytes  = blocks * sizeof(material::CoupledBlock)
                           + action->activeFaces().extent(0) * sizeof(material::FaceIndex);
        EXPECT_EQ(owner.allocatedBytes(), projected.material().allocatedBytes() + bytes);
        EXPECT_THROW(material::facePermittivity<0>(owner), std::invalid_argument);
        EXPECT_THROW(material::facePermittivity(owner), std::invalid_argument);
    }

    /** @brief Compare the bounds delivered to the solver with those of the action.
     * @details At \f$\alpha=1\f$ the maximum of the local parameter after a raise equals
     * the unraised scalar bound \f$\max(1,\max_i d_i/\varepsilon_i^2)\f$ in exact
     * arithmetic (solver::GaugeCoefficient). The transverse bound is independent of it.
     */
    void expectCoupledBounds(ChDRFieldContainer& fields, const MaterialOwner& owner,
                             solver::GaugeCoefficient gauge, double scalar, double transverse) {
        solver::ChdrSolver<solver::StandardSolverPeriodic> state(
            fields.getJ(), fields.getE(), fields.getB(), EBReconstructionConvention::R2,
            SpatialDiscretization::Staggered, owner,
            solver::FormulationParameters{solver::MaterialFormulation::O1VS, 1, gauge});
        state.initialize();
        const auto& law       = state.materialLaw();
        const double expected = gauge == RAISED ? 1 : scalar;
        EXPECT_DOUBLE_EQ(law.scalarBound_m, expected);
        EXPECT_DOUBLE_EQ(law.largestLocalAlpha_m, gauge == RAISED ? scalar : 1.);
        EXPECT_DOUBLE_EQ(law.transverseBound_m, transverse);
        const double vacuum = solver::maxStableTimeStep(fields.getHr(), solver::Stencil::Standard);
        EXPECT_DOUBLE_EQ(state.maxStableTimeStep(),
                         vacuum / std::sqrt(std::max(expected, transverse)));
        EXPECT_FALSE(state.admitsTimeStep(state.maxStableTimeStep()));
    }

    /** @brief The two bounds of the ellipsoid differ from those of its diagonal B alone.
     * @details Every entry of B for this map is at least one apart from rounding, since
     * coupledBase() averages two means of permittivities of at least one. B alone would
     * therefore give a transverse bound of one. This checks the choice in O1VSUpdate.
     * See test_scalar_bound.cpp and test_transverse_bound.cpp for the two majorants.
     */
    TEST(Smoothing, CoupledBounds) {
        using namespace material::test;
        auto fields = makeGrid(0, std::array{true, true, true});
        initializeFieldStorage(fields);
        const MaterialOwner owner(fields.getMesh(), fields.getFL(), InterfaceMap{Body::Ellipsoid},
                                  TwoColor{});
        ASSERT_NE(owner.coupledAction(), nullptr);
        const auto& action = *owner.coupledAction();
        const auto& level  = fields.getJ();
        const solver::O1VSOperator op(level, owner, 1);
        const double scalar = solver::largestPositive(
            level, solver::RatioToChi{solver::CoupledStiffnessBound(owner, action), op});
        const double base = solver::largestPositive(
            level, solver::RatioToChi{solver::ScalarStiffnessBound(owner, action.base()), op});
        const double transverse = solver::coupledTransverseBound(owner, action);
        EXPECT_GT(scalar, base);
        EXPECT_GT(transverse, 1.);
        for (auto policy : {UNIFORM, RAISED})
            expectCoupledBounds(fields, owner, policy, scalar, transverse);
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

    /// Solver settings of O1-VS with one gauge parameter and one gauge coefficient policy.
    simulation::ChdrSolverSettings o1vs(double alpha, solver::GaugeCoefficient gauge) {
        simulation::ChdrSolverSettings settings;
        settings.formulation_m =
            solver::FormulationParameters{solver::MaterialFormulation::O1VS, alpha, gauge};
        return settings;
    }

    bool sameBits(double a, double b) {
        return Kokkos::bit_cast<std::uint64_t>(a) == Kokkos::bit_cast<std::uint64_t>(b);
    }

    /** @brief Count the cells of this rank, ghosts included, whose \f$\chi^{-1}\f$ a rule
     * rejects.
     * @param accept Called with the global cell index, with \f$\chi^{-1}\f$ as the update of
     * run reads it, and with that of uniform. The index of a ghost cell lies one layer beyond
     * the owned range of this rank; in a periodic box the caller reduces it.
     * @details The product of the factor and the cell field is formed on the host, from the
     * operands that the update kernel multiplies.
     */
    template <std::predicate<std::array<int, 3>, double, double> Accept>
    std::uint64_t rejectedInverseChi(Manager& run, Manager& uniform, Accept accept) {
        const auto a     = run.solver().o1vsOperator(run.solver().A_n);
        const auto b     = uniform.solver().o1vsOperator(uniform.solver().A_n);
        const auto first = run.solver().A_n.getLayout().getLocalNDIndex().first();
        const auto evolved =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), a.inverseChiField_m);
        const auto plain =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), b.inverseChiField_m);
        std::uint64_t rejected = 0;
        for (int i = 0; i < int(evolved.extent(0)); ++i)
            for (int j = 0; j < int(evolved.extent(1)); ++j)
                for (int k = 0; k < int(evolved.extent(2)); ++k)
                    rejected += !accept(
                        std::array<int, 3>{i - 1 + first[0], j - 1 + first[1], k - 1 + first[2]},
                        a.inverseChiFactor_m * evolved(i, j, k),
                        b.inverseChiFactor_m * plain(i, j, k));
        return rejected;
    }

    /** @brief The majorant d in the cut layer of a slab normal to x whose upper side lies at
     * 0.3 of a cell.
     * @details The cell centers of the cut layer lie outside the slab. The link through the
     * cell face below has the share 0.8 inside the slab, and its harmonic mean is that of the
     * two media. The four cell faces parallel to the normal have the share 0.3 inside the slab
     * and the harmonic mean of the outer medium. For the permittivities 4 and 1 this is
     * closedBound(0, true).
     */
    double closedMajorant(double inside, double outside) {
        const double link     = 1 / (0.8 / inside + 0.2 / outside);
        const double harmonic = 2 * inside * outside / (inside + outside);
        return outside + weight(0) * (link - harmonic)
               + 2 * (weight(1) + weight(2)) * 0.3 * (inside - outside);
    }

    /** @brief The raised gauge coefficient of a slab whose upper side lies at 0.3 of the layer 5.
     * @details Only the cut layer 5 has \f$d>\alpha\varepsilon^2\f$. There \f$\chi=d\f$, and
     * the local gauge parameter is d over the square of the outer permittivity. Every other
     * cell, ghosts included, keeps the bits of the uniform coefficient. The scalar bound and
     * the time-step bound are those of the vacuum except for the rounding of
     * \f$d/(1/\chi^{-1})\f$.
     */
    void expectRaisedCutLayer(double lower, double inside, double outside, double alpha) {
        const double d  = closedMajorant(inside, outside);
        const Slab body = slab(lower, 5.3, inside, outside);
        Manager run(box(), body, o1vs(alpha, RAISED), Diagonal{});
        Manager uniform(box(), body, o1vs(alpha, UNIFORM), Diagonal{});
        const auto& law = run.solver().materialLaw();
        ASSERT_GT(d, alpha * outside * outside);
        EXPECT_GT(uniform.solver().materialLaw().scalarBound_m, 1);
        EXPECT_EQ(uniform.solver().materialLaw().largestLocalAlpha_m, alpha);
        EXPECT_TRUE(run.solver().o1vsOperator(run.solver().A_n).storedChi_m);
        EXPECT_NEAR(law.largestLocalAlpha_m, d / (outside * outside), 1e-5);
        EXPECT_DOUBLE_EQ(law.scalarBound_m, 1);
        EXPECT_DOUBLE_EQ(run.solver().maxStableTimeStep(), vacuumBound());
        EXPECT_TRUE(run.solver().admitsTimeStep(0.98 * vacuumBound()));
        const auto accept = [d](std::array<int, 3> cell, double evolved, double plain) {
            return (cell[0] + CELLS[0]) % CELLS[0] == 5 ? std::abs(evolved - 1 / d) < 1e-5
                                                        : sameBits(evolved, plain);
        };
        EXPECT_EQ(rejectedInverseChi(run, uniform, accept), 0u);
    }

    /** @brief The raised gauge coefficient of a slab in the vacuum and of one in a medium.
     * @details The gauge parameter is 11/10. The first slab has its lower side on a cell face.
     * For its permittivity 3.96 the reciprocal that the uniform operator reads,
     * \f$(1/\alpha)(1/\varepsilon^2)\f$, differs in its last bits from
     * \f$1/(\alpha\varepsilon^2)\f$. So a cell that is not raised keeps its bits only if it
     * gets the product of the operator itself.
     *
     * The second slab has the permittivity 5 in a medium of the permittivity 5/4 and its
     * lower side at 0.3 of the layer 2. Its raised cells have a permittivity above one, so
     * their local gauge parameter differs from their gauge coefficient. The cell centers of
     * the layer 2 lie in the slab. Their majorant of about 5.86 lies between
     * \f$\alpha\varepsilon=5.5\f$ and \f$\alpha\varepsilon^2=27.5\f$, so a threshold with the
     * wrong power of the permittivity would change this layer.
     */
    TEST(Smoothing, RaisedGaugeOfShiftedSlab) {
        expectRaisedCutLayer(2, 3.96, 1, 1.1);
        expectRaisedCutLayer(2.3, 5, 1.25, 1.1);
    }

    /** @brief RaisedForStability stores no coefficient if no cell needs a raise.
     * @details A slab on cell faces has no cut cell. For the shifted slab the gauge parameter
     * two exceeds the largest ratio \f$d/\varepsilon^2\f$ of 1.76. In both cases the solver is
     * that of the uniform coefficient in every bit. Homogeneous refuses the policy, and O1-VS
     * refuses a value that is no policy.
     */
    TEST(Smoothing, RaisedGaugeWithoutRaise) {
        const auto same = [](std::array<int, 3>, double evolved, double plain) {
            return sameBits(evolved, plain);
        };
        for (const double upper : {5.0, 5.3}) {
            Manager run(box(), slab(2, upper), o1vs(2, RAISED), Diagonal{});
            Manager uniform(box(), slab(2, upper), o1vs(2, UNIFORM), Diagonal{});
            EXPECT_FALSE(run.solver().o1vsOperator(run.solver().A_n).storedChi_m);
            EXPECT_EQ(run.solver().materialLaw().scalarBound_m, 1);
            EXPECT_EQ(run.solver().materialLaw().largestLocalAlpha_m, 2);
            EXPECT_EQ(run.solver().maxStableTimeStep(), uniform.solver().maxStableTimeStep());
            EXPECT_EQ(rejectedInverseChi(run, uniform, same), 0u);
        }
        simulation::ChdrSolverSettings homogeneous;
        homogeneous.formulation_m =
            solver::FormulationParameters{solver::MaterialFormulation::Homogeneous, 1, RAISED};
        EXPECT_THROW(Manager(box(), UniformMap{2}, homogeneous), IpplException);
        const auto unknown = static_cast<solver::GaugeCoefficient>(2);
        EXPECT_THROW(Manager(box(), slab(2, 5), o1vs(1, unknown), Diagonal{}), IpplException);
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

    /** @brief Accept a cell of rejectedInverseChi() for slab(3.3, 10) in the open box.
     * @details The cut cells that remain have the x index 3 and the y and z indices 3 or 4. The
     * vacuum cell below each of them lies in the layer 2 of x, the innermost layer of the
     * uncut margin, and is raised to closedBound(0, false). Every other cell keeps the bits of
     * the uniform coefficient. This includes the cut cells and their neighbors inside the slab,
     * whose majorant lies between \f$\varepsilon\f$ and \f$\varepsilon^2\f$, and the two
     * outermost layers of every axis with the ghosts beyond them.
     */
    bool raisedBelowCutCells(std::array<int, 3> cell, double evolved, double plain) {
        const bool central = (cell[1] == 3 || cell[1] == 4) && (cell[2] == 3 || cell[2] == 4);
        return cell[0] == 2 && central ? std::abs(1 / evolved - closedBound(0, false)) < 1e-5
                                       : sameBits(evolved, plain);
    }

    /** @brief A slab that reaches the Mur faces of an open box is accepted.
     * @details The lower side of the first slab cuts the 8 x 8 cells of the layer 4. The three
     * outermost layers of y and of z are left uncut, so 2 x 2 cut cells remain. The vacuum
     * cell below each of them has the ratio of ScalarBoundOfShiftedSlab. No other cell has a
     * larger one: every other cell with a changed cell face has the permittivity 4.
     * The second slab cuts the layer 3, the first layer of x inside the margin. With
     * RaisedForStability exactly the four vacuum cells below its cut cells are raised, and
     * their local gauge parameter is that ratio (raisedBelowCutCells()).
     * The lower side of the third slab cuts the layer 1, which is an outer layer of x. No cut
     * cell remains, and the owner is that of Disabled.
     */
    TEST(Smoothing, OpenBox) {
        Manager inner(box(false), slab(4.3, 10), {}, Diagonal{});
        const auto& law = inner.solver().materialLaw();
        EXPECT_EQ(law.effective_m, SmoothingTreatment::Diagonal);
        EXPECT_EQ(law.cells_m.cut_m, 64u);
        EXPECT_EQ(law.cells_m.margin_m, 60u);
        EXPECT_NEAR(law.scalarBound_m, closedBound(0, false), 1e-5);
        Manager raised(box(false), slab(3.3, 10), o1vs(1, RAISED), Diagonal{});
        Manager uniform(box(false), slab(3.3, 10), o1vs(1, UNIFORM), Diagonal{});
        EXPECT_NEAR(raised.solver().materialLaw().largestLocalAlpha_m, closedBound(0, false), 1e-5);
        EXPECT_EQ(rejectedInverseChi(raised, uniform, raisedBelowCutCells), 0u);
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
