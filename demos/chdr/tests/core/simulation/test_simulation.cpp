/** @file test_simulation.cpp
 * @brief Call contract of ChDRSimulationManager: observer calls, solve counts, solver
 * selection, time step, observation schedules and refusals.
 * @details Most tests use an 8 by 2 by 8 box of unit spacing with zero potentials. For
 * advance(0), advance(2) and two run(1) calls (observer set for the first, cleared for the
 * second), the manager must record the states 0, 0, 1, 2, 103 and 4 completed solves. It must
 * keep the open-periodic-open layout and the safety factor 0.7 (within \f$10^{-15}\f$), select
 * the vacuum update without a material owner, use an explicit step 0.5, and keep two
 * observation schedules independent (frames 0, 2, 4, 5 and samples 1, 2, 3, 4 over 5 steps).
 * It must throw for advance(-1), for \f$\varepsilon = 2.13\f$ on the vacuum path, for a step
 * equal to the stability bound or equal to \f$-1\f$, and for a 4 by 2 by 2 box whose seam at
 * cell 1 or 3 leaves one rank one cell. These tests compare no field value.
 * SourceBeforeEverySolve compares field values: three solves with a source from setSourceSampler()
 * must give the same bits in both potential slots as three solves with writeSource() called by hand
 * before each solve, and the potentials must not be zero.
 *
 * Reference: self-consistency (call contract, refusal). CTest entries:
 * chdr.simulation.unit.serial and chdr.simulation.unit.mpi2. RejectsThinSeamCollectively
 * requires two ranks and skips on one rank.
 */
#include <bit>
#include <cstdint>
#include <gtest/gtest.h>
#include <optional>
#include <vector>

#include "core/simulation/ChDRSimulationManager.h"
#include "core/simulation/ObservationSchedule.h"

namespace {
    using namespace chdr;
    using Simulation = simulation::ChDRSimulationManager<>;

    /// Supply a uniform material independently of box and solver choices.
    struct UniformMaterial {
        double epsilon_m = 1.0;
        KOKKOS_INLINE_FUNCTION double operator()(material::CellIndex, material::Position,
                                                 bool& marked) const {
            marked = false;
            return epsilon_m;
        }
    };

    /// Exercise lifecycle transitions with zero initial potentials in every component.
    struct ZeroPotential {
        KOKKOS_INLINE_FUNCTION double operator()(double, double, double, double, unsigned) const {
            return 0.0;
        }
    };

    /// A charge and current density that change in space and time, so that a source written at
    /// the wrong time or for the wrong solve changes the potentials.
    struct TravellingSource {
        KOKKOS_INLINE_FUNCTION double operator()(double x, double, double z, double t,
                                                 unsigned c) const {
            const double wave = Kokkos::cos(0.7 * x + 0.9 * z - 0.5 * t);
            return c == 0 ? wave : (c == 3 ? 0.5 * wave : 0.0);
        }
    };

    static_assert(solver::FieldComponentSampler<TravellingSource>);

    /** @brief Count the owned components of two potential fields on one rank.
     * @return The number of components whose bits differ, and the number of nonzero
     * components of the first field. Halo cells are not counted.
     */
    std::array<long long, 2> countComponents(AJFourFieldsType& first, AJFourFieldsType& second) {
        const auto a = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), first.getView());
        const auto b = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), second.getView());
        const auto local = first.getLayout().getLocalNDIndex();
        std::array<long long, 2> counts{0, 0};
        for (int i = 1; i <= static_cast<int>(local[0].length()); ++i)
            for (int j = 1; j <= static_cast<int>(local[1].length()); ++j)
                for (int k = 1; k <= static_cast<int>(local[2].length()); ++k)
                    for (unsigned c = 0; c < 4; ++c) {
                        counts[0] += std::bit_cast<std::uint64_t>(a(i, j, k)[c])
                                     != std::bit_cast<std::uint64_t>(b(i, j, k)[c]);
                        counts[1] += a(i, j, k)[c] != 0.0;
                    }
        return counts;
    }

    /// Sum countComponents() over both potential slots and over all ranks.
    std::array<long long, 2> compareSlots(Simulation& first, Simulation& second) {
        const auto current  = countComponents(first.solver().A_n, second.solver().A_n);
        const auto previous = countComponents(first.solver().A_nm1, second.solver().A_nm1);
        std::array<long long, 2> counts{current[0] + previous[0], current[1] + previous[1]};
        MPI_Allreduce(MPI_IN_PLACE, counts.data(), 2, MPI_LONG_LONG, MPI_SUM,
                      first.solver().A_n.getLayout().comm);
        return counts;
    }

    /// Check initial observation, exact solve counts, observer restoration and empty observers.
    void checkObservations(Simulation& run) {
        std::vector<long long> states;
        const auto record = [&](long long k, auto&, const auto&) {
            states.push_back(k);
        };
        run.setObserver([&](long long k, auto&, const auto&) {
            states.push_back(100 + k);
        });
        run.advance(0, record);
        run.advance(2, record);
        run.run(1);
        run.setObserver({});
        run.run(1);
        EXPECT_EQ(states, (std::vector<long long>{0, 0, 1, 2, 103}));
        EXPECT_EQ(run.solver().completedSolves(), 4);
        EXPECT_THROW(run.advance(-1, record), std::invalid_argument);
    }

    /// Box open in x and z, periodic in y, split along z: layout, safety factor 0.7 and the
    /// observer call sequence of checkObservations().
    TEST(Simulation, OpenBoxObserver) {
        const simulation::ChdrCartesianGridSettings box{
            {8, 2, 8}, {1, 1, 1}, 0, {false, true, false}, 2};
        const simulation::ChdrSolverSettings settings{
            .safetyFactor_m   = 0.7,
            .reconstruction_m = EBReconstructionConvention::R1,
            .spatial_m        = SpatialDiscretization::Collocated,
            .formulation_m =
                solver::FormulationParameters{solver::MaterialFormulation::Homogeneous, 1}};
        Simulation run(box, UniformMaterial{}, settings);
        run.load(ZeroPotential{});
        const auto& layout = run.solver().A_n.getLayout();
        EXPECT_FALSE(layout.isPeriodic(0));
        EXPECT_TRUE(layout.isPeriodic(1));
        EXPECT_FALSE(layout.isPeriodic(2));
        EXPECT_EQ(layout.getLocalNDIndex()[0].length(), 8);
        EXPECT_EQ(layout.getLocalNDIndex()[1].length(), 2);
        EXPECT_NEAR(run.solver().safetyFactor(), 0.7, 1e-15);
        checkObservations(run);
    }

    /// Without a formulation the solver has no material owner and completes 1 solve for run(1);
    /// a permittivity of 2.13 on this vacuum path throws std::invalid_argument.
    TEST(Simulation, VacuumSelection) {
        const simulation::ChdrCartesianGridSettings box{{8, 2, 8}, {1, 1, 1}};
        const simulation::ChdrSolverSettings settings{.formulation_m = std::nullopt};
        Simulation run(box, UniformMaterial{}, settings);
        EXPECT_FALSE(run.solver().hasMaterial());
        run.load(ZeroPotential{});
        run.run(1);
        EXPECT_EQ(run.solver().completedSolves(), 1);
        EXPECT_THROW((Simulation{box, UniformMaterial{2.13}, settings}), std::invalid_argument);
    }

    /** @brief Reject collectively when either rank owns a one-cell partition.
     * @details The automatic two-by-two split is valid. Moving its seam makes only one
     * rank invalid, so validation must follow repartitioning and communicate the failure.
     * The expected runtime_error identifies the pre-allocation field-container guard;
     * the later MaterialOwner validation uses invalid_argument.
     */
    TEST(Simulation, RejectsThinSeamCollectively) {
        if (ippl::Comm->size() != 2)
            GTEST_SKIP() << "The asymmetric seam check requires two ranks";
        for (int seam : {1, 3}) {
            const simulation::ChdrCartesianGridSettings box{{4, 2, 2}, {1, 1, 1}, seam};
            EXPECT_THROW((Simulation{box, UniformMaterial{}}), std::runtime_error);
        }
    }

    /// The solver uses the explicit step 0.5, and the manager's E field is the solver's E field;
    /// a step equal to the stability bound or equal to -1 throws std::invalid_argument.
    TEST(Simulation, ExplicitStep) {
        const simulation::ChdrCartesianGridSettings box{{8, 2, 8}, {1, 1, 1}};
        simulation::ChdrSolverSettings settings{.formulation_m = std::nullopt, .timeStep_m = 0.5};
        Simulation run(box, UniformMaterial{}, settings);
        EXPECT_DOUBLE_EQ(run.solver().getDt(), 0.5);
        EXPECT_EQ(&run.fields().getE(), &run.solver().electricField());
        settings.timeStep_m = run.solver().maxStableTimeStep();
        EXPECT_THROW((Simulation{box, UniformMaterial{}, settings}), std::invalid_argument);
        settings.timeStep_m = -1;
        EXPECT_THROW((Simulation{box, UniformMaterial{}, settings}), std::invalid_argument);
    }

    /** @brief setSourceSampler() writes the source of each solve before that solve.
     * @details The second run calls writeSource() by hand with the index of the next solve,
     * which is the contract of setSourceSampler(). A source written after the solve, or with
     * another index, changes the potentials of TravellingSource and makes the bits differ.
     */
    TEST(Simulation, SourceBeforeEverySolve) {
        const simulation::ChdrCartesianGridSettings box{{8, 2, 8}, {1, 1, 1}};
        const simulation::ChdrSolverSettings settings{.formulation_m = std::nullopt};
        Simulation withHook(box, UniformMaterial{}, settings),
            byHand(box, UniformMaterial{}, settings);
        withHook.load(ZeroPotential{});
        byHand.load(ZeroPotential{});
        withHook.setSourceSampler(TravellingSource{});
        withHook.run(3);
        for (int step = 0; step < 3; ++step) {
            solver::writeSource(byHand.solver(), TravellingSource{},
                                byHand.solver().completedSolves());
            byHand.run(1);
        }
        const auto [differing, nonzero] = compareSlots(withHook, byHand);
        EXPECT_EQ(differing, 0);
        EXPECT_GT(nonzero, 0);
    }

    /// Over 5 steps, a field schedule (every 2, final included) selects 0, 2, 4, 5 and a
    /// diagnostics schedule (first 1, last 4) selects 1, 2, 3, 4.
    TEST(Simulation, IndependentObservationSchedules) {
        Simulation run({{8, 2, 8}, {1, 1, 1}}, UniformMaterial{});
        run.load(ZeroPotential{});
        const simulation::ObservationSchedule fields{.every_m = 2, .includeFinal_m = true};
        const simulation::ObservationSchedule diagnostics{.first_m = 1, .last_m = 4};
        std::vector<long long> frames, samples;
        run.advance(5, [&](long long k, auto&, const auto&) {
            if (fields.selects(k, 5))
                frames.push_back(k);
            if (diagnostics.selects(k, 5))
                samples.push_back(k);
        });
        EXPECT_EQ(frames, (std::vector<long long>{0, 2, 4, 5}));
        EXPECT_EQ(samples, (std::vector<long long>{1, 2, 3, 4}));
    }
}  // namespace
