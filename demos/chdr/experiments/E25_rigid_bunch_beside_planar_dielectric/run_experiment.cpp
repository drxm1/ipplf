/** @file run_experiment.cpp
 * @brief Move the train of Gaussian bunches beside the planar dielectric of E25.typ and record
 * the measurements of E25.typ.
 */
#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <mpi.h>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/input/Application.h"
#include "core/output/RunRecord.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Bunch.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Energy.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Fields.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Gates.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Output.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Residuals.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Setup.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Start.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Video.h"

namespace chdr::experiments::e25 {
    /** @brief The files of the field measurements of a main run, or none for a control run.
     * @details A control run has no transmitted field to compare (E25.typ, "saved output").
     */
    std::unique_ptr<FieldFiles> makeFieldFiles(const RunPlan& plan,
                                               const input::ChdrYamlRunInput& request,
                                               MPI_Comm communicator) {
        if (!plan.gap_m)
            return nullptr;
        return std::make_unique<FieldFiles>(request.outputDirectory_m, fieldPlaces(plan),
                                            request.units_m, communicator);
    }

    /// The frames of a run that the run table of E25.typ marks, or none.
    std::unique_ptr<Video> makeVideo(Solver& solver, const RunPlan& plan,
                                     const input::ChdrYamlRunInput& request, int stepsPerPass) {
        const auto layer = videoLayer(plan);
        if (!layer)
            return nullptr;
        return std::make_unique<Video>(solver, *layer, plan, request.outputDirectory_m,
                                       stepsPerPass);
    }

    /** @brief The measurements of one run and their files.
     * @details The probes of a gate are constructed at its first solve and released after its
     * last solve, so only the probes of one gate hold memory. The residuals of E25.meas08 are
     * evaluated at step 0 and after every solve that is a multiple of M. A run with a video
     * also writes its frames. All ranks observe every solve in the same order.
     */
    class Observation {
    public:
        Observation(Solver& solver, const material::MaterialOwner& owner, SourceWriter writer,
                    const RunPlan& plan, int stepsPerPass, long long lastSolve,
                    const input::ChdrYamlRunInput& request)
            : plan_m(plan)
            , units_m(request.units_m)
            , stepsPerPass_m(stepsPerPass)
            , lastSolve_m(lastSolve)
            , gates_m(gates(stepsPerPass))
            , residuals_m(solver, owner, std::move(writer))
            , energyTable_m(request.outputDirectory_m, "energy.csv",
                            "gate,gap_mm,m,f_Hz,quantity,J_per_m_per_Hz", communicator(solver),
                            "E25")
            , residualTable_m(request.outputDirectory_m, "residuals.csv",
                              "step,quantity,time,r_max,r_2", communicator(solver), "E25")
            , fieldFiles_m(makeFieldFiles(plan, request, communicator(solver)))
            , video_m(makeVideo(solver, plan, request, stepsPerPass)) {}

        /// Open, sample and close the gates, write the frame and evaluate the residuals at the
        /// completed solve.
        void observe(Solver& solver) {
            const long long solve = solver.completedSolves();
            for (const auto& gate : gates_m) {
                if (solve == gate.firstSolve_m)
                    openGate(solver, gate);
                if (solve >= gate.firstSolve_m && solve < gate.firstSolve_m + gate.solves_m)
                    sampleGate(solver, gate, solve);
            }
            if (video_m)
                video_m->observe(solver);
            if (solve % stepsPerPass_m == 0) {
                e24::writeResiduals(residualTable_m, solve, residuals_m.evaluate(solver));
                residualTable_m.flush();
            }
            if (solve % 1000 == 0)
                progress(solver, solve);
        }

        void finish() {
            energyTable_m.finish();
            residualTable_m.finish();
            if (fieldFiles_m)
                fieldFiles_m->finish();
            if (video_m)
                video_m->finish();
        }

        /// The frames of the run, or none.
        const Video* video() const { return video_m.get(); }

    private:
        static MPI_Comm communicator(const Solver& solver) { return solver.A_n.getLayout().comm; }

        /// Construct the probes of every measured gap for one gate, and of the field
        /// measurements of a main run.
        void openGate(Solver& solver, const Gate& gate) {
            energy_m.clear();
            for (double gap : measuredGaps(plan_m))
                energy_m.push_back(std::make_unique<EnergyProbes>(solver, energyPlaces(plan_m, gap),
                                                                  gate, stepsPerPass_m));
            if (fieldFiles_m)
                fields_m = std::make_unique<FieldProbes>(solver, fieldFiles_m->places(), gate,
                                                         stepsPerPass_m);
        }

        /// Sample the probes of the gate, and write and release them after its last solve.
        void sampleGate(Solver& solver, const Gate& gate, long long solve) {
            for (auto& probes : energy_m)
                probes->sample();
            if (fields_m)
                fields_m->sample();
            if (solve != gate.firstSolve_m + gate.solves_m - 1)
                return;
            for (auto& probes : energy_m)
                writeEnergy(energyTable_m, gate.index_m, probes->gap(), probes->finish(),
                            stepsPerPass_m, solver.getDt(), units_m);
            energy_m.clear();
            if (fields_m)
                fieldFiles_m->write(gate.index_m, *fields_m);
            fields_m.reset();
        }

        /// Print the completed solve and the wall time since the construction on rank zero.
        void progress(const Solver& solver, long long solve) const {
            int rank = 0;
            MPI_Comm_rank(communicator(solver), &rank);
            const std::chrono::duration<double> elapsed =
                std::chrono::steady_clock::now() - begin_m;
            if (rank == 0)
                std::cout << "E25 solve " << solve << '/' << lastSolve_m << " after "
                          << elapsed.count() << " s" << std::endl;
        }

        RunPlan plan_m;
        input::UnitSystem units_m;
        int stepsPerPass_m;
        long long lastSolve_m;
        std::array<Gate, GATE_COUNT> gates_m;
        Residuals residuals_m;
        RootTable energyTable_m, residualTable_m;
        std::unique_ptr<FieldFiles> fieldFiles_m;
        std::vector<std::unique_ptr<EnergyProbes>> energy_m;
        std::unique_ptr<FieldProbes> fields_m;
        std::unique_ptr<Video> video_m;
        std::chrono::steady_clock::time_point begin_m = std::chrono::steady_clock::now();
    };

    /** @brief The last solve: \f$50M\f$, or fewer solves if the input names them.
     * @details A shorter run, such as the run on a GPU of E25.typ, section "runs", writes the
     * gates that it completes.
     * @throws std::invalid_argument If the input names fewer than one or more than \f$50M\f$
     * solves.
     */
    long long runSolves(const input::ChdrYamlRunInput& request, int stepsPerPass) {
        const long long full = lastSolve(stepsPerPass);
        if (request.steps_m && (*request.steps_m < 1 || *request.steps_m > full))
            throw std::invalid_argument("E25 run.steps must lie between one step and 50 passes");
        return request.steps_m ? *request.steps_m : full;
    }

    /// Write run.json with the keys of E25.typ under `effective`, after every other file.
    void recordRun(Simulation& simulation, const input::ChdrYamlRunInput& request,
                   const simulation::ChdrCartesianGridSettings& grid, const RunPlan& plan,
                   int stepsPerPass, long long lastSolve, double integralError,
                   const Video* video) {
        auto& solver     = simulation.solver();
        auto description = output::describeRun("chdr-experiment-e25", grid, solver,
                                               static_cast<int>(lastSolve), plan.case_m.name_m);
        // A copy of a conduit Node is a deep copy, so the keys go through a reference.
        auto& effective = description.effective_m;
        recordCase(effective, request.units_m, plan);
        recordPasses(effective, solver, stepsPerPass, lastSolve, integralError);
        if (plan.gap_m)
            effective["interface_epsilon_x"] = facePermittivityX(
                simulation.material(),
                interfaceSampleCell(fieldPlaces(plan), solver.levelContract(), plan.level_m));
        if (video)
            video->record(effective["video"]);
        output::writeRunRecord(request.outputDirectory_m, request, description,
                               solver.A_n.getLayout().comm);
    }

    /// The grid of a run, after a check that it holds the places of every measured gap and the
    /// field places of a main run.
    simulation::ChdrCartesianGridSettings checkedGrid(const RunPlan& plan) {
        const auto grid = makeGrid(plan.level_m, plan.case_m.box_m);
        for (double gap : measuredGaps(plan))
            requireEnergyPlaces(energyPlaces(plan, gap), grid.cells_m);
        if (plan.gap_m)
            requireFieldPlaces(fieldPlaces(plan), grid.cells_m);
        return grid;
    }

    /** @brief Refuse a solver whose configuration differs from E25.typ, and a main run without
     * a sample of \f$E_x\f$ on the interface, before the start.
     * @details run.json records \f$\varepsilon_x\f$ of that sample after the last solve.
     */
    void requireSolver(const Solver& solver, const RunPlan& plan) {
        requireConfiguration(solver);
        if (plan.gap_m)
            interfaceSampleCell(fieldPlaces(plan), solver.levelContract(), plan.level_m);
    }

    /** @brief Write the source of the run before every solve.
     * @details The source needs the final time step, so the start must be loaded first.
     * @return The writer of the same source for the residuals of E25.meas08.
     */
    SourceWriter installSource(Simulation& simulation, const RunPlan& plan) {
        const auto amounts = makeAmounts(simulation.solver(), plan);
        simulation.setSourceSampler(amounts);
        return e24::makeSourceWriter(amounts);
    }

    /** @brief One run of E25.typ.
     * @details The manager sets the time step \f$L_z/(\beta M)\f$ before the start is loaded.
     * The start freezes the time step, which the source then copies.
     */
    void run(const input::ChdrYamlRunInput& request) {
        const auto plan = validateInput(request);
        const auto grid = checkedGrid(plan);
        Simulation simulation(grid, materialMap(plan),
                              solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m)));
        auto& solver = simulation.solver();
        requireSolver(solver, plan);
        const int stepsPerPass     = requireTimeStep(solver, plan.bunch_m.beta_m);
        const long long solves     = runSolves(request, stepsPerPass);
        const double integralError = loadStart(simulation, plan);
        auto writer                = installSource(simulation, plan);
        output::prepareRunDirectory(request.outputDirectory_m, solver.A_n.getLayout().comm);
        Observation observation(solver, simulation.material(), std::move(writer), plan,
                                stepsPerPass, solves, request);
        simulation.advance(static_cast<int>(solves),
                           [&](long long, Solver& state, const material::MaterialOwner&) {
                               observation.observe(state);
                           });
        observation.finish();
        recordRun(simulation, request, grid, plan, stepsPerPass, solves, integralError,
                  observation.video());
    }
}  // namespace chdr::experiments::e25

int main(int argc, char** argv) {
    return chdr::input::runApplication(argc, argv, chdr::experiments::e25::run);
}
