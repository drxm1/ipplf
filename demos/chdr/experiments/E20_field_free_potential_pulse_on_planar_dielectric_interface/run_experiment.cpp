/** @file run_experiment.cpp
 * @brief Measure a field-free potential pulse at a planar dielectric interface (E20).
 */
#include <array>

#include "core/input/Application.h"
#include "experiments/E20_field_free_potential_pulse_on_planar_dielectric_interface/Measurements.h"
#include "experiments/E20_field_free_potential_pulse_on_planar_dielectric_interface/Output.h"
#include "experiments/E20_field_free_potential_pulse_on_planar_dielectric_interface/Setup.h"

namespace chdr::experiments::e20 {
    /// Write E20.meas01 and E20.meas02 at one step, each at the time of its samples.
    void observeHistory(Solver& solver, const material::MaterialOwner& material,
                        const Reference& reference, MeasurementCsv& csv, const char* checkpoint,
                        double target, long long step) {
        const auto field       = measureFieldCancellation(solver);
        const auto weightedPhi = measureSidePhiWeightedSums(solver, material, reference.zf_m);
        const double fieldTime = solver.labelTime(Quantity::Electric, step);
        const double phiTime   = solver.labelTime(Quantity::Phi, step);
        csv.row("E_square_sum", checkpoint, target, step, fieldTime, field[0]);
        csv.row("gradient_phi_square_sum", checkpoint, target, step, fieldTime, field[1]);
        csv.row("B_max", checkpoint, target, step, solver.labelTime(Quantity::Magnetic, step),
                field[2]);
        csv.row("phi_weighted_square_sum_side1", checkpoint, target, step, phiTime, weightedPhi[0]);
        csv.row("phi_weighted_square_sum_side2", checkpoint, target, step, phiTime, weightedPhi[1]);
    }

    /// Save the error and reference sums of E20.meas03 before taking their ratio.
    void observePhiErrors(Solver& solver, const Reference& reference, MeasurementCsv& csv,
                          const Checkpoint& point, long long step) {
        constexpr std::array names{"phi_error_side1", "phi_reference_side1", "phi_error_side2",
                                   "phi_reference_side2"};
        const auto sums   = measureSidePhiErrorSums(solver, reference, step);
        const double time = solver.labelTime(Quantity::Phi, step);
        for (std::size_t i = 0; i < sums.size(); ++i)
            csv.row(names[i], point.name_m, point.target_m, step, time, sums[i]);
    }

    /** @brief Select all quantities at the step chosen for the reconstructed fields.
     * @details A named observation on the history cadence contributes only once.
     * E20.typ uses the step-zero fields for the initial observation.
     */
    void observe(Solver& solver, const material::MaterialOwner& material,
                 const Reference& reference, const std::array<Checkpoint, 3>& points,
                 long long step, int stride, MeasurementCsv& csv, ProfileCsv& profiles) {
        for (const auto& point : points) {
            if (step == point.fieldStep_m) {
                observeHistory(solver, material, reference, csv, point.name_m, point.target_m,
                               step);
                observePhiErrors(solver, reference, csv, point, step);
                observeProfiles(solver, profiles, point, step);
                return;
            }
        }
        if (step % stride == 0)
            observeHistory(solver, material, reference, csv, "history",
                           solver.labelTime(Quantity::Electric, step), step);
    }

    /// Close both CSV files before publishing the completed run record.
    void evolve(Simulation& simulation, const input::ChdrYamlRunInput& request,
                const simulation::ChdrCartesianGridSettings& grid, const Reference& reference,
                int pulseCells) {
        auto& solver      = simulation.solver();
        const auto points = checkpoints(solver, reference);
        const int steps   = selectedSteps(request, points);
        const int stride  = pulseCells / 16;
        const auto comm   = solver.A_n.getLayout().comm;
        output::prepareRunDirectory(request.outputDirectory_m, comm);
        MeasurementCsv csv(request.outputDirectory_m, comm);
        ProfileCsv profiles(request.outputDirectory_m, reference, solver.levelContract(), comm);
        simulation.advance(steps, [&](long long step, Solver& state, const auto& material) {
            observe(state, material, reference, points, step, stride, csv, profiles);
        });
        csv.finish();
        profiles.finish();
        recordRun(simulation, request, grid, reference, points, steps, stride);
    }

    /// Construct the E16 geometry and load the difference histories specified in E20.typ.
    void run(const input::ChdrYamlRunInput& request) {
        validateInput(request);
        const auto reference = makeReference(request);
        const int pulseCells = cellsPerPulse(request);
        const auto grid      = makeGrid(pulseCells);
        Simulation simulation(grid, materialMap(reference), solverSettings(request, grid));
        simulation.load(makeInitialHistory(simulation.solver(), reference));
        evolve(simulation, request, grid, reference, pulseCells);
    }
}  // namespace chdr::experiments::e20

int main(int argc, char** argv) {
    return chdr::input::runApplication(argc, argv, chdr::experiments::e20::run);
}
