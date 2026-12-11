/** @file run_experiment.cpp
 * @brief Move the Gaussian bunch of E28.typ past the edge of the dielectric and save the
 * field of the compared window at T, the frames and the whole box.
 */
#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <mpi.h>
#include <string>

#include "core/input/Application.h"
#include "core/output/RunRecord.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Bunch.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Output.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Setup.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Start.h"

namespace chdr::experiments::e28 {
    /** @brief The outputs of one run: the frames after every solve that is a multiple of
     * FRAME_STRIDE p, and snapshot.csv and the whole box after the solve M.
     * @details All ranks observe every solve in the same order.
     */
    class Observation {
    public:
        Observation(Solver& solver, const std::array<SampleWindow, 3>& windows, const RunPlan& plan,
                    int lastSolve, const simulation::ChdrCartesianGridSettings& grid,
                    const std::string& directory)
            : windows_m(windows)
            , lastSolve_m(lastSolve)
            , frameStride_m(FRAME_STRIDE * plan.level_m)
            , directory_m(directory)
            , frames_m(directory, communicator(solver))
            , wholeBox_m(wholeBoxWriter(directory, grid, plan, communicator(solver))) {}

        /// Write the outputs that belong to the completed solve of the solver.
        void observe(Solver& solver) {
            const long long solve = solver.completedSolves();
            if (solve % frameStride_m == 0)
                frames_m.write(solver, windows_m);
            if (solve == lastSolve_m) {
                writeSnapshot(solver, windows_m, directory_m);
                if (wholeBox_m)
                    writeWholeBox(*wholeBox_m, solver);
            }
            if (solve % 50 == 0 || solve == lastSolve_m)
                progress(solver, solve);
        }

        void finish() { frames_m.finish(); }

        /// The layout of frames.bin and, if written, the series file of the whole box.
        void record(conduit_cpp::Node& effective) const {
            recordFrames(effective, windows_m, frameStride_m, frames_m.count());
            if (wholeBox_m)
                recordWholeBox(effective);
        }

    private:
        static MPI_Comm communicator(const Solver& solver) { return solver.A_n.getLayout().comm; }

        /// Print the completed solve and the wall time since the construction on rank zero.
        void progress(const Solver& solver, long long solve) const {
            int rank = 0;
            MPI_Comm_rank(communicator(solver), &rank);
            const std::chrono::duration<double> elapsed =
                std::chrono::steady_clock::now() - begin_m;
            if (rank == 0)
                std::cout << "E28 solve " << solve << '/' << lastSolve_m << " after "
                          << elapsed.count() << " s" << std::endl;
        }

        std::array<SampleWindow, 3> windows_m;
        long long lastSolve_m;
        int frameStride_m;
        std::string directory_m;
        FrameWriter frames_m;
        std::unique_ptr<output::FieldOutput> wholeBox_m;
        std::chrono::steady_clock::time_point begin_m = std::chrono::steady_clock::now();
    };

    /// Write run.json with the keys of E28.typ under `effective`, after every other file.
    void recordRun(Simulation& simulation, const input::ChdrYamlRunInput& request,
                   const simulation::ChdrCartesianGridSettings& grid, const RunPlan& plan,
                   const Observation& observation, int lastSolve, double integralError) {
        auto& solver = simulation.solver();
        auto description =
            output::describeRun("chdr-experiment-e28", grid, solver, lastSolve, plan.case_m.name_m);
        // A copy of a conduit Node is a deep copy, so the keys go through a reference.
        auto& effective = description.effective_m;
        recordCase(effective, request.units_m, plan);
        recordRunKeys(effective, solver, plan, lastSolve, integralError);
        observation.record(effective);
        output::writeRunRecord(request.outputDirectory_m, request, description,
                               solver.A_n.getLayout().comm);
    }

    /** @brief One run of E28.typ.
     * @details ChDRSimulationManager sets the time step \f$T/(M - 1/2)\f$ before the start is
     * loaded. The start freezes the time step, which the source then copies. The compared
     * windows are checked against the box before the start is computed and before the output
     * directory exists. The output directory is prepared before the writers, because the
     * writer of the whole box needs its own folder in it.
     */
    void run(const input::ChdrYamlRunInput& request) {
        const auto plan = validateInput(request);
        const auto grid = makeGrid(plan.level_m, plan.case_m.box_m);
        Simulation simulation(grid, materialMap(plan),
                              e25::solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m)));
        auto& solver = simulation.solver();
        requireConfiguration(solver);
        const int lastSolve        = requireTimeStep(solver, plan.bunch_m.beta_m);
        const auto windows         = sampleWindows(solver, plan);
        const double integralError = loadStart(simulation, plan);
        simulation.setSourceSampler(makeAmounts(solver, plan));
        output::prepareRunDirectory(request.outputDirectory_m, solver.A_n.getLayout().comm);
        Observation observation(solver, windows, plan, lastSolve, grid, request.outputDirectory_m);
        simulation.advance(lastSolve,
                           [&](long long, Solver& state, const material::MaterialOwner&) {
                               observation.observe(state);
                           });
        observation.finish();
        recordRun(simulation, request, grid, plan, observation, lastSolve, integralError);
    }
}  // namespace chdr::experiments::e28

int main(int argc, char** argv) {
    return chdr::input::runApplication(argc, argv, chdr::experiments::e28::run);
}
