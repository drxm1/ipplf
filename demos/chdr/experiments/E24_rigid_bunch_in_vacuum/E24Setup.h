/** @file E24Setup.h
 * @brief The box, the material, the solver configuration, the inputs and the schedules of
 * E24.typ.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <cmath>
#include <mpi.h>
#include <set>
#include <stdexcept>
#include <string>

#include "core/input/RunInput.h"
#include "core/material/MaterialOwner.h"
#include "core/simulation/ChDRSimulationManager.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Bunch.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Fourier.h"

namespace chdr::experiments::e24 {
    /// O1VS over the Standard stencil, the solver of E24.typ, section "solver configuration".
    using Simulation = simulation::ChDRSimulationManager<>;
    using Solver     = Simulation::Solver;

    /// The levels: number p of cells per millimeter.
    inline constexpr std::array<int, 4> LEVELS{2, 4, 8, 12};

    /// Vacuum, \f$\varepsilon_r = 1\f$ in every cell.
    struct Vacuum {
        KOKKOS_INLINE_FUNCTION double operator()(material::CellIndex, material::Position,
                                                 bool& marked) const {
            marked = false;
            return 1.0;
        }
    };
    static_assert(material::PermittivitySampler<Vacuum>);

    /** @brief The periodic box of E24.typ with p cells per millimeter.
     * @details The cells are cubes of the width 1/p. The MPI decomposition is along z, so
     * every rank owns whole planes z = const.
     * @throws std::invalid_argument If p is not one of LEVELS.
     */
    inline simulation::ChdrCartesianGridSettings makeGrid(int cellsPerMillimeter) {
        bool known = false;
        for (int level : LEVELS)
            known = known || level == cellsPerMillimeter;
        if (!known)
            throw std::invalid_argument("E24 has the levels 2, 4, 8 and 12 cells per millimeter");
        std::array<int, 3> cells{};
        for (unsigned d = 0; d < 3; ++d)
            cells[d] = static_cast<int>(std::lround(BOX_LENGTH[d] * cellsPerMillimeter));
        const double h = 1.0 / cellsPerMillimeter;
        return {cells, {h, h, h}, 0, {true, true, true}, 2};
    }

    /** @brief O1VS with \f$\alpha = 1\f$, staggered placement, R2 and the safety factor 0.99.
     * @details The manager selects the time step with ChdrSolver::setSafetyFactor() before the
     * start is loaded, as in E16-S. The other values are the defaults of ChdrSolverSettings,
     * which E24.typ names explicitly. requireConfiguration() checks them after construction.
     */
    inline simulation::ChdrSolverSettings solverSettings() {
        return {
            .safetyFactor_m   = 0.99,
            .reconstruction_m = EBReconstructionConvention::R2,
            .spatial_m        = SpatialDiscretization::Staggered,
            .formulation_m = solver::FormulationParameters{solver::MaterialFormulation::O1VS, 1}};
    }

    /// Refuse a solver whose configuration differs from E24.typ.
    inline void requireConfiguration(const Solver& solver) {
        if (Solver::stencil() != solver::Stencil::Standard || !solver.hasMaterial()
            || solver.formulationParameters().formulation_m != solver::MaterialFormulation::O1VS
            || solver.formulationParameters().alpha_m != 1.0
            || solver.ebReconstructionConvention() != EBReconstructionConvention::R2
            || solver.spatialDiscretization() != SpatialDiscretization::Staggered
            || solver.homogeneousPermittivity() != 1.0)
            throw std::invalid_argument("E24 needs O1VS, alpha 1, Standard, R2, staggered, vacuum");
    }

    /// Passes of a short run, observations of E24.meas01 and E24.meas03, frames per pass.
    inline constexpr int PASSES = 16, OBSERVATIONS = 32, FRAMES_PER_PASS = 48;
    /// Last step and stride of the observations of a long run.
    inline constexpr int LONG_STEPS = 1000000, LONG_STRIDE = 10000;

    /// A case of E24.typ: its source and its start.
    struct CasePlan {
        std::string name_m;
        SourceKind source_m;
        bool continuumStart_m;
    };

    /// What an input selects.
    struct RunPlan {
        CasePlan case_m;
        int level_m, ranks_m;
        bool long_m, slice_m;
    };

    /// E24 (amounts, mesh start), E24-P (point values, mesh start), E24-C (amounts, continuum).
    inline CasePlan casePlan(const std::string& name) {
        if (name == "E24")
            return {name, SourceKind::Amounts, false};
        if (name == "E24-P")
            return {name, SourceKind::PointValues, false};
        if (name == "E24-C")
            return {name, SourceKind::Amounts, true};
        throw std::invalid_argument("The E24 cases are E24, E24-P and E24-C");
    }

    /// A positive integer parameter of the input.
    inline int integerParameter(const input::ChdrYamlRunInput& request, const char* name) {
        if (request.parameters_m.has_path(name)) {
            const auto node = request.parameters_m[name];
            if (node.dtype().is_number() && node.number_of_elements() == 1) {
                const double value = node.to_float64();
                if (value >= 1 && value == std::floor(value))
                    return static_cast<int>(value);
            }
        }
        throw std::invalid_argument(std::string("E24 needs a positive integer parameter ") + name);
    }

    /** @brief The slice is the only observation; an input may enable it, nothing else.
     * @details E24.typ fixes the frames, so the schedule keys are refused.
     */
    inline bool sliceEnabled(const input::ChdrYamlRunInput& request) {
        input::validateObservationNames(request, {"slice"});
        const auto found = request.observations_m.find("slice");
        if (found == request.observations_m.end())
            return false;
        const auto& slice = found->second;
        if (slice.every_m || slice.first_m || slice.last_m || slice.includeFinal_m)
            throw std::invalid_argument("E24.typ fixes the frames of the slice");
        return slice.enabled_m.value_or(true);
    }

    /// Check an input before any field is allocated.
    inline RunPlan validateInput(const input::ChdrYamlRunInput& request) {
        input::validateParameters(request, {"cells_per_mm", "ranks"});
        if (request.units_m.system_m != "normalized" || request.outputDirectory_m.empty()
            || request.duration_m)
            throw std::invalid_argument("E24 needs normalized units, an output and no duration");
        const RunPlan plan{casePlan(request.caseName_m), integerParameter(request, "cells_per_mm"),
                           integerParameter(request, "ranks"),
                           request.steps_m && *request.steps_m == LONG_STEPS,
                           sliceEnabled(request)};
        makeGrid(plan.level_m);
        if (plan.long_m && plan.level_m != LEVELS[0])
            throw std::invalid_argument("The long E24 runs use 2 cells per millimeter");
        return plan;
    }

    /// Refuse a run on another number of ranks than the input names.
    inline void requireRanks(const Solver& solver, int ranks) {
        int size = 0;
        MPI_Comm_size(solver.A_n.getLayout().comm, &size);
        if (size != ranks)
            throw std::invalid_argument("The E24 input names another number of ranks");
    }

    /// Steps of one pass, \f$L_z/(\beta h_t)\f$.
    inline double stepsPerPass(const Solver& solver) {
        return BOX_LENGTH[2] / (beta() * solver.getDt());
    }

    /** @brief The last step: \f$10^6\f$ for a long run, otherwise the first step whose R2
     * fields have a time of at least 16 passes.
     * @details The time of the R2 fields after n solves is LevelContract::labelTime(Electric,
     * n), so \f$n_T = \lceil(T - t_E(0))/h_t\rceil\f$ with \f$T = 16L_z/\beta\f$.
     * @throws std::invalid_argument If the input names another number of steps.
     */
    inline int lastStep(const Solver& solver, const RunPlan& plan,
                        const input::ChdrYamlRunInput& request) {
        if (plan.long_m)
            return LONG_STEPS;
        const double end = PASSES * BOX_LENGTH[2] / beta();
        const int steps  = static_cast<int>(
            std::ceil((end - solver.labelTime(Quantity::Electric, 0)) / solver.getDt()));
        if (request.steps_m && *request.steps_m != steps)
            throw std::invalid_argument("E24 run.steps must equal the last step of E24.typ");
        return steps;
    }

    /// Steps of E24.meas01 and E24.meas03: 0 and \f$\lfloor jn_T/32\rfloor\f$, or every 10000th.
    inline std::set<long long> observationSteps(int last, bool longRun) {
        std::set<long long> steps{0};
        if (longRun)
            for (long long step = LONG_STRIDE; step <= last; step += LONG_STRIDE)
                steps.insert(step);
        else
            for (long long j = 1; j <= OBSERVATIONS; ++j)
                steps.insert(j * last / OBSERVATIONS);
        return steps;
    }

    /// The integer closest to one 48th of a pass.
    inline int frameStride(const Solver& solver) {
        return static_cast<int>(std::lround(stepsPerPass(solver) / FRAMES_PER_PASS));
    }
}  // namespace chdr::experiments::e24
