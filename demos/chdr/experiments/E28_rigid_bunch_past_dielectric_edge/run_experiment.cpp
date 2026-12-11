/** @file run_experiment.cpp
 * @brief Move the Gaussian bunch of E28.typ past the edge of the dielectric and save the
 * field of the compared window at T, the frames, the residuals, the planes and the whole box.
 */
#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <mpi.h>
#include <string>
#include <utility>
#include <vector>

#include "core/input/Application.h"
#include "core/output/RunRecord.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Measurements.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Residuals.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Bunch.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Output.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Planes.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Setup.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Start.h"

namespace chdr::experiments::e28 {
    /// The samples of every output, fixed before the start is computed.
    struct OutputPlaces {
        std::array<SampleWindow, 3> windows_m;
        std::vector<PlaneArray> planes_m;
    };

    /// The samples of every output, each checked against the box, and the check that the box
    /// has cells for the residuals.
    OutputPlaces outputPlaces(const Solver& solver, const RunPlan& plan) {
        e25::requireInteriorCells(solver.A_n);
        return {sampleWindows(solver, plan),
                planeArrays(boxCells(solver), meshSpacing(solver), plan, solver.levelContract())};
    }

    /** @brief The outputs of one run: the frames after every solve that is a multiple of
     * FRAME_STRIDE p, the residuals of E28.meas03 at step 0, after every solve that is a
     * multiple of RESIDUAL_STRIDE p and after the solve M, and snapshot.csv, the planes and the
     * whole box after the solve M.
     * @details All ranks observe every solve in the same order.
     */
    class Observation {
    public:
        Observation(Solver& solver, const material::MaterialOwner& owner, e24::SourceWriter writer,
                    OutputPlaces places, const RunPlan& plan, int lastSolve,
                    const simulation::ChdrCartesianGridSettings& grid, const std::string& directory)
            : places_m(std::move(places))
            , lastSolve_m(lastSolve)
            , frameStride_m(FRAME_STRIDE * plan.level_m)
            , residualStride_m(RESIDUAL_STRIDE * plan.level_m)
            , directory_m(directory)
            , frames_m(directory, communicator(solver))
            , wholeBox_m(wholeBoxWriter(directory, grid, plan, communicator(solver)))
            , residuals_m(solver, owner, std::move(writer))
            , residualTable_m(directory, "residuals.csv", "step,quantity,time,r_max,r_2",
                              communicator(solver), "E28") {}

        /// Write the outputs that belong to the completed solve of the solver.
        void observe(Solver& solver) {
            const long long solve = solver.completedSolves();
            if (solve % frameStride_m == 0)
                frames_m.write(solver, places_m.windows_m);
            if (solve % residualStride_m == 0 || solve == lastSolve_m) {
                e24::writeResiduals(residualTable_m, solve, residuals_m.evaluate(solver));
                residualTable_m.flush();
            }
            if (solve == lastSolve_m)
                writeFieldAtEnd(solver);
            if (solve % 50 == 0 || solve == lastSolve_m)
                progress(solver, solve);
        }

        void finish() {
            frames_m.finish();
            residualTable_m.finish();
        }

        /// The layout of frames.bin, the residual stride and, if written, the whole box.
        void record(conduit_cpp::Node& effective) const {
            recordFrames(effective, places_m.windows_m, frameStride_m, frames_m.count());
            effective["residuals/stride"] = residualStride_m;
            if (wholeBox_m)
                recordWholeBox(effective);
        }

    private:
        static MPI_Comm communicator(const Solver& solver) { return solver.A_n.getLayout().comm; }

        /// snapshot.csv, planes.bin with planes.json and the whole box after the solve M.
        void writeFieldAtEnd(Solver& solver) {
            writeSnapshot(solver, places_m.windows_m, directory_m);
            writePlanes(solver, places_m.planes_m, directory_m);
            if (wholeBox_m)
                writeWholeBox(*wholeBox_m, solver);
        }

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

        OutputPlaces places_m;
        long long lastSolve_m;
        int frameStride_m, residualStride_m;
        std::string directory_m;
        FrameWriter frames_m;
        std::unique_ptr<output::FieldOutput> wholeBox_m;
        e25::Residuals residuals_m;
        RootTable residualTable_m;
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

    /** @brief Write the source of the run before every solve.
     * @details The source needs the final time step, so the start must be loaded first.
     * @return The writer of the same source for the residuals of E28.meas03.
     */
    e24::SourceWriter installSource(Simulation& simulation, const RunPlan& plan) {
        const auto amounts = makeAmounts(simulation.solver(), plan);
        simulation.setSourceSampler(amounts);
        return e24::makeSourceWriter(amounts);
    }

    /** @brief One run of E28.typ.
     * @details ChDRSimulationManager sets the time step \f$T/(M - 1/2)\f$ before the start is
     * loaded. The start freezes the time step, which the source then copies. The samples of the
     * outputs are checked against the box before the start is computed and before the output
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
        auto places                = outputPlaces(solver, plan);
        const double integralError = loadStart(simulation, plan);
        auto writer                = installSource(simulation, plan);
        output::prepareRunDirectory(request.outputDirectory_m, solver.A_n.getLayout().comm);
        Observation observation(solver, simulation.material(), std::move(writer), std::move(places),
                                plan, lastSolve, grid, request.outputDirectory_m);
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
