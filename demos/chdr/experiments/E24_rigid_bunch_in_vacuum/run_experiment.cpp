/** @file run_experiment.cpp
 * @brief Move the lattice of Gaussian bunches through the periodic vacuum box and record the
 * measurements of E24.typ.
 */
#include <chrono>
#include <iostream>
#include <memory>
#include <set>
#include <string>
#include <utility>

#include "core/input/Application.h"
#include "core/output/RunRecord.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Measurements.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Output.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24PlaneModes.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Setup.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Slice.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Start.h"

namespace chdr::experiments::e24 {
    /** @brief Write the source of the case before every solve.
     * @details Both sources need the final time step, so the start must be loaded first.
     * @return The writer of the same source for the residuals of E24.meas01.
     */
    SourceWriter installSource(Simulation& simulation, SourceKind kind) {
        if (kind == SourceKind::Amounts) {
            const auto amounts = makeAmounts(simulation.solver());
            simulation.setSourceSampler(amounts);
            return makeSourceWriter(amounts);
        }
        const auto points = makePointValues(simulation.solver());
        simulation.setSourceSampler(points);
        return makeSourceWriter(points);
    }

    /** @brief The measurements of one run and their files.
     * @details E24.meas02 runs after every solve, E24.meas01 and E24.meas03 at the
     * observation steps, the slice at every multiple of the frame stride. All ranks observe
     * every step in the same order.
     */
    class Observation {
    public:
        Observation(Simulation& simulation, const RunPlan& plan, int lastStep,
                    const PlaneWaveSolution& meshState, SourceWriter writer,
                    const std::string& directory)
            : meshState_m(meshState)
            , residuals_m(simulation.solver(), std::move(writer))
            , modes_m(simulation.solver(), continuum_m)
            , observed_m(observationSteps(lastStep, plan.long_m))
            , lastStep_m(lastStep)
            , frameStride_m(e24::frameStride(simulation.solver()))
            , residualTable_m(directory, "residuals.csv", "step,quantity,time,r_max,r_2",
                              comm(simulation))
            , historyTable_m(directory, "plane_history.csv", "step,time,component,n_y,m,c_re,c_im",
                             comm(simulation))
            , errorTable_m(directory, "field_errors.csv", "step,time,r_M,r_C,U", comm(simulation)) {
            if (plan.slice_m)
                slice_m = std::make_unique<Slice>(simulation.solver(), meshState_m, continuum_m,
                                                  directory);
        }

        void observe(Solver& solver) {
            const long long step = solver.completedSolves();
            const auto& modes    = modes_m.sample(solver);
            if (observed_m.count(step))
                observeFields(solver, step, modes);
            if (slice_m && step % frameStride_m == 0)
                slice_m->sample(solver);
            if (step % 1000 == 0)
                progress(solver, step);
        }

        /// Close every file; plane_modes.csv needs the whole history.
        void finish(const std::string& directory, MPI_Comm communicator) {
            writePlaneModes(directory, modes_m, communicator);
            for (auto* table : {&residualTable_m, &historyTable_m, &errorTable_m})
                table->finish();
            if (slice_m)
                slice_m->finish();
        }

        const Slice* slice() const { return slice_m.get(); }
        int frameStride() const { return frameStride_m; }
        int observationCount() const { return static_cast<int>(observed_m.size()); }

    private:
        static MPI_Comm comm(Simulation& simulation) {
            return simulation.solver().A_n.getLayout().comm;
        }

        /// E24.meas01, E24.meas03 and the history of E24.meas02 at an observation step.
        void observeFields(Solver& solver, long long step, const std::vector<Complex>& modes) {
            const double time = solver.labelTime(Quantity::Electric, step);
            writeResiduals(residualTable_m, step, residuals_m.evaluate(solver));
            writePlaneHistory(historyTable_m, step, time, modes);
            const auto errors = fieldErrors(solver, meshState_m, continuum_m);
            errorTable_m.row(step, time, errors.meshState_m, errors.continuum_m, errors.energy_m);
            for (auto* table : {&residualTable_m, &historyTable_m, &errorTable_m})
                table->flush();
        }

        /// Print the step and the wall time since the first observation on rank zero.
        void progress(Solver& solver, long long step) const {
            int rank = 0;
            MPI_Comm_rank(solver.A_n.getLayout().comm, &rank);
            const std::chrono::duration<double> elapsed =
                std::chrono::steady_clock::now() - begin_m;
            if (rank == 0)
                std::cout << "E24 step " << step << '/' << lastStep_m << " after "
                          << elapsed.count() << " s" << std::endl;
        }

        PlaneWaveSolution meshState_m, continuum_m = PlaneWaveSolution::continuum();
        Residuals residuals_m;
        PlaneModes modes_m;
        std::set<long long> observed_m;
        int lastStep_m, frameStride_m;
        RootTable residualTable_m, historyTable_m, errorTable_m;
        std::unique_ptr<Slice> slice_m;
        std::chrono::steady_clock::time_point begin_m = std::chrono::steady_clock::now();
    };

    /** @brief Load the start of the case, install its source and record the smallest
     * denominator of the steady state of the mesh.
     */
    SmallestDenominator prepare(Simulation& simulation, const RunPlan& plan,
                                const PlaneWaveSolution& meshState) {
        auto& solver = simulation.solver();
        requireConfiguration(solver);
        requireRanks(solver, plan.ranks_m);
        const auto start = smallestDenominator(LatticeSpectrum{}, meshSymbols(solver));
        loadStart(simulation,
                  plan.case_m.continuumStart_m ? PlaneWaveSolution::continuum() : meshState);
        return start;
    }

    /** @brief One run of E24.typ.
     * @details The manager selects the time step with the safety factor 0.99 before the start
     * is loaded. The start freezes the time step, which the source then copies.
     */
    void run(const input::ChdrYamlRunInput& request) {
        const auto plan = validateInput(request);
        const auto grid = makeGrid(plan.level_m);
        Simulation simulation(grid, Vacuum{}, solverSettings());
        auto& solver = simulation.solver();
        const auto meshState =
            PlaneWaveSolution::meshState(meshSymbols(solver), plan.case_m.source_m);
        const auto start      = prepare(simulation, plan, meshState);
        auto writer           = installSource(simulation, plan.case_m.source_m);
        const int steps       = lastStep(solver, plan, request);
        const auto& directory = request.outputDirectory_m;
        output::prepareRunDirectory(directory, solver.A_n.getLayout().comm);
        Observation observation(simulation, plan, steps, meshState, std::move(writer), directory);
        simulation.advance(steps, [&](long long, Solver& state, const auto&) {
            observation.observe(state);
        });
        observation.finish(directory, solver.A_n.getLayout().comm);
        recordRun(simulation, request, grid,
                  {plan.case_m.name_m, stepsPerPass(solver), steps, observation.observationCount(),
                   start, observation.slice(), observation.frameStride()});
    }
}  // namespace chdr::experiments::e24

int main(int argc, char** argv) {
    return chdr::input::runApplication(argc, argv, chdr::experiments::e24::run);
}
