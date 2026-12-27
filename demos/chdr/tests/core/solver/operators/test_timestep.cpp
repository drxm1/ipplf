/** @file test_timestep.cpp
 * @brief Check time-step selection and stable or unstable evolution, in vacuum and in a
 * homogeneous dielectric.
 * @details Bounds are derived in Operators.h from fallahi2020mithra20fullwavesimulation, Eqs.
 * (3.17), (3.19)-(3.20), (3.24). Tests compare the same initial data below and above the spectral
 * stability bound.
 *
 * The meshes are Standard 16 by 16 by 16 (unit box), Standard 20 by 24 by 16 (box 1 by 0.96
 * by 1) and NonStandard 16 by 16 by 24 (unit box), split along x. The histories hold
 * deterministic hash values in the scalar potential, with the global mean removed. The
 * vacuum suites use R1 and compare with a host bound: \f$(\sum_d h_d^{-2})^{-1/2}\f$ for
 * Standard, \f$h_z\f$ for NonStandard.
 * - TimeStep: the safety factors 0.2, 0.9 and 0.98 give \f$\Delta t=S\,\Delta t_{\max}\f$ to
 *   \f$10^{-15}\f$ relative. The factors 0, -1, 1.02 and NaN throw; Standard also refuses
 *   1.0. admitsTimeStep() accepts the next double below the bound and refuses the next one
 *   above it, zero, a negative step, infinity and NaN. It accepts the bound for NonStandard
 *   only. A new solver has the selection BaseDefault and keeps the step of its base through
 *   initialize(). timeStepSelection() is SafetyFactor after setSafetyFactor() and Explicit
 *   after setTimeStepUnchecked(). initialize() keeps a chosen step with its selection, and a
 *   refused setter changes neither.
 *   A step change after a solve or after a history load throws. At
 *   \f$1.02\,\Delta t_{\max}\f$, the maximum of \f$\lvert\phi\rvert\f$ over solves 2 to 60
 *   must be at least \f$10^3\f$ times its value after solve 1.
 * - TimeStepLong: at \f$0.98\,\Delta t_{\max}\f$, the maximum of \f$\lvert\phi\rvert\f$ over
 *   the last 1000 of 10000 solves must be at most twice the maximum over the first 1000.
 * - MediumTimeStep and MediumTimeStepLong: the same factor, growth and envelope rules for
 *   \f$\varepsilon=2.13\f$ and 4 on the two Standard meshes, with R2 and the Homogeneous
 *   update, against the medium bound of mediumMaxStableTimeStep in MediumOracles.h.
 *   admitsTimeStep() applies its endpoint rule at the bound of the Homogeneous update.
 *
 * The vacuum runs also require the final identities at \f$10^{-12}\f$ after the last solve.
 * The bounds are exact lattice values; the refusals and the envelope rules are
 * self-consistency checks. CTest entries, each serial and mpi2: chdr.solver.timestep,
 * chdr.solver.long.timestep.{StandardBounded,AnisotropicBounded,NonStandardBounded},
 * chdr.solver.medium.TimeStep and chdr.solver.medium.long.TimeStep.
 */
#include <cmath>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <type_traits>

#include "core/base/SpatialDimension.h"
#include "core/solver/BoxSetup.h"
#include "testing/Util.h"
#include "tests/core/solver/accuracy/MediumOracles.h"
#include "tests/core/solver/support/CoreTestSupport.h"
#include "tests/core/solver/support/MonitorTestSupport.h"

static_assert(
    chdr::SpatialDim == 3,
    "test_timestep.cpp requires three spatial dimensions for its Cartesian implementation");

namespace {
    using namespace chdr;
    using namespace chdr::solver;
    using namespace chdr::diagnostics;
    using namespace chdr::solver::coreTest;
    using chdr::testing::util::preparePotentialHalo;

    struct ZeroSamples {
        KOKKOS_INLINE_FUNCTION double operator()(double, double, double, double, unsigned) const {
            return 0.0;
        }
    };

    /// @brief Compare accepted factors with an independently evaluated host bound.
    template <class SolverType>
    void checkAllowedFactors(SolverType& solver, double bound) {
        for (double safety : {0.2, 0.9, 0.98}) {
            solver.setSafetyFactor(safety);
            EXPECT_LE(std::abs(solver.getDt() / (safety * bound) - 1), 1e-15);
            EXPECT_LE(std::abs(solver.safetyFactor() / safety - 1), 1e-15);
        }
    }

    /// @brief Exercise shared invalid inputs and the two distinct equality rules.
    template <class PotentialSolverBase>
    void checkRejectedFactors(ChdrSolver<PotentialSolverBase>& solver, double bound) {
        for (double invalid : {0.0, -1.0, 1.02, std::numeric_limits<double>::quiet_NaN()})
            EXPECT_THROW(solver.setSafetyFactor(invalid), IpplException);
        if constexpr (std::is_same_v<PotentialSolverBase, StandardSolverPeriodic>) {
            EXPECT_THROW(solver.setSafetyFactor(1.0), IpplException);
        } else {
            EXPECT_THROW(solver.setSafetyFactor(1.0 + std::ldexp(1.0, -50)), IpplException);
            solver.setSafetyFactor(1.0);
            EXPECT_EQ(solver.getDt(), bound);
        }
    }

    /// @brief A reset retains the explicit step; evolved histories refuse any later change.
    template <class SolverType>
    void checkResetAndLock(SolverType& solver, double bound) {
        for (double invalid : {0.0, -1.0, std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()})
            EXPECT_THROW(solver.setTimeStepUnchecked(invalid), IpplException);
        solver.setSafetyFactor(0.98);
        solver.initialize();
        EXPECT_EQ(solver.getDt(), 0.98 * bound);
        EXPECT_EQ(solver.timeStepSelection(), TimeStepSelection::SafetyFactor);
        solver.solve();
        EXPECT_THROW(solver.setSafetyFactor(0.9), IpplException);
        EXPECT_THROW(solver.setTimeStepUnchecked(bound), IpplException);
    }

    /// @brief The solver admits the steps below its bound, the bound itself for NonStandard
    /// only, and no step that is zero, negative or not finite.
    template <class PotentialSolverBase>
    void checkAdmittedSteps(const ChdrSolver<PotentialSolverBase>& solver) {
        const double bound = solver.maxStableTimeStep();
        EXPECT_TRUE(solver.admitsTimeStep(std::nextafter(bound, 0.0)));
        EXPECT_EQ(solver.admitsTimeStep(bound),
                  (std::is_same_v<PotentialSolverBase, NonStandardSolverPeriodic>));
        EXPECT_FALSE(solver.admitsTimeStep(std::nextafter(bound, 2 * bound)));
        for (double invalid : {0.0, -bound, std::numeric_limits<double>::infinity(),
                               std::numeric_limits<double>::quiet_NaN()})
            EXPECT_FALSE(solver.admitsTimeStep(invalid));
    }

    /// @brief A new solver keeps the step of its base through initialize(). Afterwards the
    /// selection names the last setter, initialize() keeps a chosen step with its selection,
    /// and a refused setter changes neither. The solver must be new.
    template <class PotentialSolverBase>
    void checkSelection(ChdrSolver<PotentialSolverBase>& solver) {
        const double inherited = solver.getDt();
        solver.initialize();
        EXPECT_EQ(solver.getDt(), inherited);
        EXPECT_EQ(solver.timeStepSelection(), TimeStepSelection::BaseDefault);
        solver.setSafetyFactor(0.9);
        EXPECT_EQ(solver.timeStepSelection(), TimeStepSelection::SafetyFactor);
        const double chosen = 0.5 * solver.getDt();
        solver.setTimeStepUnchecked(chosen);
        EXPECT_THROW(solver.setSafetyFactor(2.0), IpplException);
        solver.initialize();
        EXPECT_EQ(solver.timeStepSelection(), TimeStepSelection::Explicit);
        EXPECT_EQ(solver.getDt(), chosen);
    }

    /// @brief Keep field ownership in this scope while the solver holds mesh/layout references.
    template <class PotentialSolverBase>
    void checkSetters(std::array<int, SpatialDim> cells, std::array<double, SpatialDim> lengths) {
        auto fields = makeBoxFieldContainer(cells, lengths);
        initializeFieldStorage(fields);
        ChdrSolver<PotentialSolverBase> solver(fields.getJ(), fields.getE(), fields.getB(),
                                               EBReconstructionConvention::R1);
        const auto h = fields.getMesh().getMeshSpacing();
        const double bound =
            std::is_same_v<PotentialSolverBase, StandardSolverPeriodic>
                ? 1 / std::sqrt(1 / (h[0] * h[0]) + 1 / (h[1] * h[1]) + 1 / (h[2] * h[2]))
                : h[2];
        checkSelection(solver);
        checkAdmittedSteps(solver);
        checkAllowedFactors(solver, bound);
        checkRejectedFactors(solver, bound);
        checkResetAndLock(solver, bound);
    }

    /** @brief Fill the scalar component with the original deterministic global-index hash.
     * @details Each rank samples the same integer rule at a given global cell.
     * The two history slots have distinct seeds; vector components remain zero.
     * No halo is read here, and the caller synchronizes after removing the mean.
     */
    void fillRandomPotential(AJFourFieldsType& field, unsigned seed) {
        const auto view   = field.getView();
        const auto domain = field.getLayout().getLocalNDIndex();
        const ippl::Vector<int, SpatialDim> first(domain[0].first(), domain[1].first(),
                                                  domain[2].first());
        Kokkos::parallel_for(
            field.getFieldRangePolicy(), KOKKOS_LAMBDA(int i, int j, int k) {
                unsigned hash = static_cast<unsigned>((i + first[0]) * 104729 + (j + first[1]) * 257
                                                      + k + first[2])
                                + seed;
                hash ^= hash >> 16;
                hash *= 0x7feb352dU;
                hash ^= hash >> 15;
                view(i, j, k)    = 0.0;
                view(i, j, k)[0] = static_cast<double>(hash % 10007) / 10007.0 - 0.5;
            });
    }

    /** @brief Remove the globally constant mode from one history before evolution.
     * @details The sum uses owned cells and the field communicator. Subtraction
     * retains the original reduction and arithmetic order; it is followed by a
     * true-copy halo synchronization. A constant spatial mode has zero Laplacian,
     * so unequal history means would produce linear time growth (deduction from
     * fallahi2020mithra20fullwavesimulation, Eqs. (3.11)-(3.15)) unrelated to the stability-bound
     * comparison.
     */
    void removeGlobalMean(AJFourFieldsType& field) {
        const auto view = field.getView();
        double sum      = 0;
        Kokkos::parallel_reduce(
            field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& result) { result += view(i, j, k)[0]; },
            sum);
        MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, field.getLayout().comm);
        const auto global = field.getLayout().getDomain();
        const double mean = sum / (global[0].length() * global[1].length() * global[2].length());
        Kokkos::parallel_for(
            field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k) { view(i, j, k)[0] -= mean; });
        preparePotentialHalo(field);
    }

    /// @brief Initialize both histories independently, retaining the original seed order.
    template <class SolverType>
    void randomSlots(SolverType& solver) {
        for (auto* field : {&solver.A_n, &solver.A_nm1}) {
            fillRandomPotential(*field, field == &solver.A_n ? 4321 : 7890);
            removeGlobalMean(*field);
        }
    }

    /** @brief Compare global scalar-potential amplitudes over fixed observation windows.
     * @details For the bounded run, first_m and last_m are maxima over the first
     * and last 1,000 solves of 10,000. For the unstable run, first_m is the
     * amplitude after the first solve, and last_m is the largest of solves 2--60.
     * These are amplitude envelopes, not energy or a conserved quantity.
     */
    struct Envelope {
        double first_m = 0, last_m = 0;
        void observe(int step, bool bounded, double value) {
            if (step < (bounded ? 1000 : 1))
                first_m = std::max(first_m, value);
            if (step >= (bounded ? 9000 : 1))
                last_m = std::max(last_m, value);
        }
    };

    /// @brief Record the global maximum absolute scalar potential over owned cells.
    /// The value is sampled after each solve.
    template <class SolverType>
    void observeEnvelope(SolverType& solver, bool bounded, Envelope& envelope,
                         bool medium = false) {
        const int steps = bounded ? 10000 : 60;
        std::unique_ptr<Monitors> monitors;
        if (!medium)
            monitors = std::make_unique<Monitors>(solver.sourceField());
        for (int step = 0; step < steps; ++step) {
            if (medium)
                solver.solve();
            else
                chdr::solver::test::advanceWithFinalMonitor(solver, *monitors, step + 1 == steps);
            const auto view    = solver.A_n.getView();
            const double local = localMaximum(
                solver.A_n,
                KOKKOS_LAMBDA(int i, int j, int k) { return Kokkos::abs(view(i, j, k)[0]); });
            const double maximum = globalMaximum(solver.A_n, local);
            ASSERT_TRUE(std::isfinite(maximum));
            envelope.observe(step, bounded, maximum);
        }
    }

    /// @brief Require last/first at most 2 (bounded) or at least \f$10^3\f$ (unstable).
    void expectEnvelope(const Envelope& envelope, bool bounded) {
        // Rank 0 prints the envelope ratio last/first to the test log.
        if (ippl::Comm->rank() == 0)
            std::cout << "timestep bounded=" << bounded
                      << " ratio=" << envelope.last_m / envelope.first_m << '\n';
        if (bounded) {
            EXPECT_LE(envelope.last_m, 2 * envelope.first_m);
        } else {
            EXPECT_GE(envelope.last_m, 1e3 * envelope.first_m);
        }
    }

    /// @brief Set 0.98 or 1.02 times maxStableTimeStep with the unchecked setter, load the
    /// random histories and compare the envelope.
    template <class PotentialSolverBase>
    void stability(std::array<int, SpatialDim> cells, std::array<double, SpatialDim> lengths,
                   bool bounded) {
        auto fields = makeBoxFieldContainer(cells, lengths);
        initializeFieldStorage(fields);
        ChdrSolver<PotentialSolverBase> solver(fields.getJ(), fields.getE(), fields.getB(),
                                               EBReconstructionConvention::R1);
        solver.setTimeStepUnchecked((bounded ? 0.98 : 1.02) * solver.maxStableTimeStep());
        randomSlots(solver);
        Envelope envelope;
        observeEnvelope(solver, bounded, envelope);
        expectEnvelope(envelope, bounded);
    }

    /// On the three meshes, the selection of the step is named, admitsTimeStep() follows the
    /// endpoint rule of the stencil, the accepted factors match the host bound to
    /// \f$10^{-15}\f$, the invalid factors and steps throw, and after a solve every step change
    /// throws.
    TEST(TimeStep, ValidatesRangesAndInitialization) {
        checkSetters<StandardSolverPeriodic>({16, 16, 16}, {1, 1, 1});
        checkSetters<StandardSolverPeriodic>({20, 24, 16}, {1, 0.96, 1});
        checkSetters<NonStandardSolverPeriodic>({16, 16, 24}, {1, 1, 1});
    }
    /// On 8 by 8 by 8 cells with R2, loadHistory and evaluateInitialFields lock the step, and
    /// initialize() unlocks it.
    TEST(TimeStep, LoadedAndReconstructedHistoriesLockStep) {
        auto fields = makeBoxFieldContainer({8, 8, 8}, {1, 1, 1});
        initializeFieldStorage(fields);
        ChdrSolver<StandardSolverPeriodic> solver(fields.getJ(), fields.getE(), fields.getB(),
                                                  EBReconstructionConvention::R2);
        const auto revision = solver.historyRevision();
        loadHistory(solver, ZeroSamples{});
        EXPECT_GT(solver.historyRevision(), revision);
        EXPECT_THROW(solver.setSafetyFactor(0.9), IpplException);
        EXPECT_THROW(solver.setTimeStepUnchecked(solver.getDt()), IpplException);
        solver.initialize();
        EXPECT_NO_THROW(solver.setSafetyFactor(0.9));
        solver.evaluateInitialFields();
        EXPECT_THROW(solver.setSafetyFactor(0.8), IpplException);
        solver.initialize();
        EXPECT_NO_THROW(solver.setSafetyFactor(0.8));
    }
    /// At \f$1.02\,\Delta t_{\max}\f$ on each of the three meshes, the maximum of
    /// \f$\lvert\phi\rvert\f$ grows at least \f$10^3\f$-fold from solve 1 to solves 2 to 60.
    TEST(TimeStep, GrowsAboveBound) {
        stability<StandardSolverPeriodic>({16, 16, 16}, {1, 1, 1}, false);
        stability<StandardSolverPeriodic>({20, 24, 16}, {1, 0.96, 1}, false);
        stability<NonStandardSolverPeriodic>({16, 16, 24}, {1, 1, 1}, false);
    }
    /// Standard 16 by 16 by 16 at \f$0.98\,\Delta t_{\max}\f$: over 10000 solves, the late
    /// maximum is at most twice the early maximum.
    TEST(TimeStepLong, StandardBounded) {
        stability<StandardSolverPeriodic>({16, 16, 16}, {1, 1, 1}, true);
    }
    /// As StandardBounded on Standard 20 by 24 by 16 cells (box 1 by 0.96 by 1).
    TEST(TimeStepLong, AnisotropicBounded) {
        stability<StandardSolverPeriodic>({20, 24, 16}, {1, 0.96, 1}, true);
    }
    /// As StandardBounded on NonStandard 16 by 16 by 24 cells.
    TEST(TimeStepLong, NonStandardBounded) {
        stability<NonStandardSolverPeriodic>({16, 16, 24}, {1, 1, 1}, true);
    }

    /** @brief Check the medium step API and then compare deterministic growth envelopes.
     * @details The expected bound comes from mediumMaxStableTimeStep, independently
     * of the solver's bound. The bounded run uses the production safety-factor
     * setter; the unstable run bypasses its refusal to exercise a step above the bound.
     * randomSlots seeds the current and previous scalar-potential histories with
     * 4321 and 7890, then removes each global mean. This excites many spatial modes
     * without the constant-mode growth described by removeGlobalMean.
     * The anisotropic case changes spacings as well as cell counts.
     */
    void mediumStability(double eps, bool anisotropic, bool bounded) {
        auto fields = makeBoxFieldContainer(
            anisotropic ? std::array<int, 3>{20, 24, 16} : std::array<int, 3>{16, 16, 16},
            {1, anisotropic ? 0.96 : 1, 1}, 0);
        initializeFieldStorage(fields);
        auto handle = makeTestSolver<StandardSolverPeriodic>(
            fields.getJ(), fields.getE(), fields.getB(), EBReconstructionConvention::R2,
            SpatialDiscretization::Collocated, eps);
        auto& solver       = *handle;
        const double bound = mediumMaxStableTimeStep(eps, fields.getHr());
        checkAdmittedSteps(solver);
        checkAllowedFactors(solver, bound);
        checkRejectedFactors(solver, bound);
        if (bounded)
            solver.setSafetyFactor(0.98);
        else
            solver.setTimeStepUnchecked(1.02 * bound);
        randomSlots(solver);
        Envelope envelope;
        observeEnvelope(solver, bounded, envelope, true);
        std::cout << "medium stability epsilon=" << eps << " anisotropic=" << anisotropic
                  << " formulation=" << solver.formulationName()
                  << " alpha=" << solver.formulationParameters().alpha_m << '\n';
        expectEnvelope(envelope, bounded);
    }
    /// For \f$\varepsilon=2.13,4\f$ on both Standard meshes: the setter matches the medium
    /// bound to \f$10^{-15}\f$, invalid factors throw, and at 1.02 times the bound the maximum
    /// of \f$\lvert\phi\rvert\f$ grows at least \f$10^3\f$-fold within 60 solves.
    TEST(MediumTimeStep, BoundAndUnstableGrowth) {
        for (double eps : {2.13, 4.0})
            for (bool anisotropic : {false, true})
                mediumStability(eps, anisotropic, false);
    }
    /// The same four cases at safety factor 0.98: over 10000 solves, the late maximum is at
    /// most twice the early maximum.
    TEST(MediumTimeStepLong, Bounded) {
        for (double eps : {2.13, 4.0})
            for (bool anisotropic : {false, true})
                mediumStability(eps, anisotropic, true);
    }
}  // namespace
