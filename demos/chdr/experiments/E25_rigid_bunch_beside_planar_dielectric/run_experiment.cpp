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
#include <vector>

#include "core/input/Application.h"
#include "core/output/RunRecord.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Bunch.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Energy.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Gates.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Output.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Setup.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Start.h"

namespace chdr::experiments::e25 {
    /** @brief The gated measurements of one run and their files.
     * @details The probes of a gate are constructed at its first solve and released after its
     * last solve, so only the probes of one gate hold memory. All ranks observe every solve in
     * the same order.
     */
    class Observation {
    public:
        Observation(Solver& solver, const RunPlan& plan, int stepsPerPass, long long lastSolve,
                    const input::ChdrYamlRunInput& request)
            : plan_m(plan)
            , units_m(request.units_m)
            , stepsPerPass_m(stepsPerPass)
            , lastSolve_m(lastSolve)
            , gates_m(gates(stepsPerPass))
            , energyTable_m(request.outputDirectory_m, "energy.csv",
                            "gate,gap_mm,m,f_Hz,quantity,J_per_m_per_Hz", communicator(solver),
                            "E25") {}

        /// Open, sample and close the gates at the completed solve of the solver.
        void observe(Solver& solver) {
            const long long solve = solver.completedSolves();
            for (const auto& gate : gates_m) {
                if (solve == gate.firstSolve_m)
                    openGate(solver, gate);
                if (solve >= gate.firstSolve_m && solve < gate.firstSolve_m + gate.solves_m)
                    sampleGate(solver, gate, solve);
            }
            if (solve % 1000 == 0)
                progress(solver, solve);
        }

        void finish() { energyTable_m.finish(); }

    private:
        static MPI_Comm communicator(const Solver& solver) { return solver.A_n.getLayout().comm; }

        /// Construct the probes of every measured gap for one gate.
        void openGate(Solver& solver, const Gate& gate) {
            energy_m.clear();
            for (double gap : measuredGaps(plan_m))
                energy_m.push_back(std::make_unique<EnergyProbes>(solver, energyPlaces(plan_m, gap),
                                                                  gate, stepsPerPass_m));
        }

        /// Sample the probes of the gate, and write and release them after its last solve.
        void sampleGate(Solver& solver, const Gate& gate, long long solve) {
            for (auto& probes : energy_m)
                probes->sample();
            if (solve != gate.firstSolve_m + gate.solves_m - 1)
                return;
            for (auto& probes : energy_m)
                writeEnergy(energyTable_m, gate.index_m, probes->gap(), probes->finish(),
                            stepsPerPass_m, solver.getDt(), units_m);
            energy_m.clear();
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
        RootTable energyTable_m;
        std::vector<std::unique_ptr<EnergyProbes>> energy_m;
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
                   int stepsPerPass, long long lastSolve, double integralError) {
        auto& solver     = simulation.solver();
        auto description = output::describeRun("chdr-experiment-e25", grid, solver,
                                               static_cast<int>(lastSolve), plan.case_m.name_m);
        // A copy of a conduit Node is a deep copy, so the keys go through a reference.
        auto& effective = description.effective_m;
        recordCase(effective, request.units_m, plan);
        recordPasses(effective, solver, stepsPerPass, lastSolve, integralError);
        output::writeRunRecord(request.outputDirectory_m, request, description,
                               solver.A_n.getLayout().comm);
    }

    /** @brief One run of E25.typ.
     * @details The manager sets the time step \f$L_z/(\beta M)\f$ before the start is loaded.
     * The start freezes the time step, which the source then copies.
     */
    void run(const input::ChdrYamlRunInput& request) {
        const auto plan = validateInput(request);
        const auto grid = makeGrid(plan.level_m, plan.case_m.box_m);
        for (double gap : measuredGaps(plan))
            requireEnergyPlaces(energyPlaces(plan, gap), grid.cells_m);
        Simulation simulation(grid, materialMap(plan),
                              solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m)));
        auto& solver = simulation.solver();
        requireConfiguration(solver);
        const int stepsPerPass     = requireTimeStep(solver, plan.bunch_m.beta_m);
        const long long solves     = runSolves(request, stepsPerPass);
        const double integralError = loadStart(simulation, plan);
        simulation.setSourceSampler(makeAmounts(solver, plan));
        output::prepareRunDirectory(request.outputDirectory_m, solver.A_n.getLayout().comm);
        Observation observation(solver, plan, stepsPerPass, solves, request);
        simulation.advance(static_cast<int>(solves),
                           [&](long long, Solver& state, const material::MaterialOwner&) {
                               observation.observe(state);
                           });
        observation.finish();
        recordRun(simulation, request, grid, plan, stepsPerPass, solves, integralError);
    }
}  // namespace chdr::experiments::e25

int main(int argc, char** argv) {
    return chdr::input::runApplication(argc, argv, chdr::experiments::e25::run);
}
