/** @file run_experiment.cpp
 * @brief Propagate the six guided slab modes and record the measurements of E22.typ.
 */
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#include "core/input/Application.h"
#include "core/output/RunRecord.h"
#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Output.h"
#include "experiments/E22_guided_modes_of_dielectric_slab/E22Measurements.h"
#include "experiments/E22_guided_modes_of_dielectric_slab/E22Mode.h"
#include "experiments/E22_guided_modes_of_dielectric_slab/E22Setup.h"

namespace chdr::experiments::e22 {
    namespace csv = e18e19::outputDetail;

    /** @brief Stream the observation table with collective propagation of file failures.
     * @details All ranks call the constructor, row() and finish() in the same order.
     * Only rank zero writes. A completed run record is published after finish().
     */
    class ObservationCsv {
    public:
        ObservationCsv(const std::string& directory, MPI_Comm communicator)
            : communicator_m(communicator) {
            csv::onRoot(
                communicator_m,
                [&] {
                    csv::openCsv(file_m, directory, "observations.csv",
                                 "step,time,c_E_re,c_E_im,c_B_re,c_B_im,U,U_reference,r");
                },
                "E22");
        }

        /// Write the measured values without changing their normalization or time labels.
        void row(const nlohmann::json& values) {
            csv::onRoot(
                communicator_m,
                [&] {
                    file_m << values.at("step").get<long long>();
                    for (const char* name : {"time", "c_E_re", "c_E_im", "c_B_re", "c_B_im", "U",
                                             "U_reference", "r"}) {
                        const double value = values.at(name).get<double>();
                        if (!std::isfinite(value))
                            throw std::runtime_error("Nonfinite value in observations.csv");
                        file_m << ',' << value;
                    }
                    file_m << '\n';
                    file_m.flush();
                },
                "E22");
        }

        /// Close the table on rank zero before any rank publishes run.json.
        void finish() {
            csv::onRoot(
                communicator_m,
                [&] {
                    file_m.close();
                },
                "E22");
        }

    private:
        MPI_Comm communicator_m;
        std::ofstream file_m;
    };

    /// Store the continuum mode that supplied both initial potential histories.
    void recordReference(conduit_cpp::Node node, const Mode& mode) {
        node["mode"]           = mode.modeName();
        node["parity"]         = mode.parity();
        node["omega"]          = mode.omega_m;
        node["q"]              = mode.q_m;
        node["kappa"]          = mode.kappa_m;
        node["angle_degrees"]  = mode.angleDegrees();
        node["slab_thickness"] = SlabThickness;
        node["box_length"]     = BoxLength;
    }

    /// Append the exact observation indices and profile sampling stride to the solver record.
    void recordRun(Simulation& simulation, const input::ChdrYamlRunInput& request,
                   const simulation::ChdrCartesianGridSettings& grid, const Mode& mode, int steps,
                   int every, int profileSamples) {
        auto description = output::describeRun("chdr-experiment-e22", grid, simulation.solver(),
                                               steps, "E22 " + mode.modeName() + " guided mode");
        recordReference(description.effective_m["analytic_reference"], mode);
        description.effective_m["observations/every"]             = every;
        description.effective_m["observations/last_step"]         = steps;
        description.effective_m["profile/every"]                  = grid.cells_m[0] / 8;
        description.effective_m["profile/samples"]                = profileSamples;
        description.effective_m["material/relative_permittivity"] = Epsilon;
        description.effective_m["material/slab_cell_count"] =
            simulation.material().statistics().marked_m;
        output::writeRunRecord(request.outputDirectory_m, request, description,
                               simulation.solver().A_n.getLayout().comm);
    }

    /** @brief Select observations and profile contributions solely by the completed step index.
     * @details Long runs record fields every 64th step and sample the profile every third step.
     * E22.meas02 requires that dense mean to avoid temporal aliasing of other mesh modes.
     * sample() derives the reconstructed field times from the solver's LevelContract.
     */
    void advance(Simulation& simulation, Measurements& measurements, ObservationCsv& output,
                 int cells, int steps, int every) {
        int rank = 0;
        MPI_Comm_rank(simulation.solver().A_n.getLayout().comm, &rank);
        simulation.advance(steps, [&](long long step, Solver&, const auto&) {
            const bool observe        = step % every == 0;
            const bool averageProfile = step % (cells / 8) == 0;
            if (observe || averageProfile) {
                const auto values = measurements.sample(step, observe, averageProfile);
                if (observe)
                    output.row(values);
            }
            if (rank == 0 && step > 0 && step % 10000 == 0)
                std::cout << "E22 step " << step << '/' << steps << std::endl;
        });
    }

    /// Complete both CSV files before publishing the completed common run record.
    void observeRun(Simulation& simulation, const input::ChdrYamlRunInput& request,
                    const simulation::ChdrCartesianGridSettings& grid, const Mode& mode,
                    int steps) {
        auto& solver            = simulation.solver();
        const auto communicator = solver.A_n.getLayout().comm;
        const int cells         = grid.cells_m[0];
        const int every         = steps == LongSteps ? 64 : cells / 8;
        output::prepareRunDirectory(request.outputDirectory_m, communicator);
        Measurements measurements(solver, simulation.material(), mode, cells);
        ObservationCsv observations(request.outputDirectory_m, communicator);
        advance(simulation, measurements, observations, cells, steps, every);
        measurements.writeProfile(std::filesystem::path(request.outputDirectory_m) / "profile.csv");
        observations.finish();
        recordRun(simulation, request, grid, mode, steps, every, measurements.profileSamples());
    }

    /** @brief Load a continuum mode in the periodic slab using the shared history loader.
     * @details E22.typ fixes the slab to the cell centers between z=7.5 and z=8.5.
     * The shared manager selects the checked safety factor before sampling either history.
     * loadHistory supplies every component position and slot time from LevelContract.
     */
    void run(const input::ChdrYamlRunInput& request) {
        const int cells = validateInput(request);
        const Mode mode(modeName(request));
        const auto grid   = e18e19::makeGrid(cells, static_cast<int>(BoxLength));
        const auto medium = e18e19::materialMap((BoxLength - SlabThickness) / 2,
                                                (BoxLength + SlabThickness) / 2, Epsilon);
        Simulation simulation(grid, medium, {.safetyFactor_m = 0.99});
        const int steps = selectedSteps(request, simulation.solver(), cells);
        simulation.load(mode);
        observeRun(simulation, request, grid, mode, steps);
    }
}  // namespace chdr::experiments::e22

int main(int argc, char** argv) {
    return chdr::input::runApplication(argc, argv, chdr::experiments::e22::run);
}
