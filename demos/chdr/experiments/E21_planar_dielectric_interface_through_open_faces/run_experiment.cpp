/** @file run_experiment.cpp
 * @brief Compare two open boxes at the same physical cells and completed solve in E21.
 */
#include <array>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "core/input/Application.h"
#include "experiments/E21_planar_dielectric_interface_through_open_faces/E21Box.h"
#include "experiments/E21_planar_dielectric_interface_through_open_faces/E21Measurements.h"
#include "experiments/E21_planar_dielectric_interface_through_open_faces/E21MoviePlane.h"
#include "experiments/E21_planar_dielectric_interface_through_open_faces/E21Output.h"

namespace chdr::experiments::e21 {
    /// The three measurements and reference step size needed after releasing the larger mesh.
    struct ReferenceRecord {
        int firstNonzeroStep_m = -1;
        double initialEnergy_m = 0, peakDensity_m = 0, timeStep_m = 0;
    };

    /// Save the energies of the two cell sets as separate rows at one R2 time.
    void writeSides(MeasurementCsv& csv, const std::array<double, 2>& energies, int step,
                    double time, const char* side1, const char* side2) {
        csv.row(side1, step, time, energies[0]);
        csv.row(side2, step, time, energies[1]);
    }

    /// Save the six energies at one paired observation. Step zero also gives both normalizations.
    void saveComparison(const ComparisonMeasurement& sums, int step, double time,
                        MeasurementCsv& csv, ReferenceRecord& record) {
        if (step == 0) {
            record.initialEnergy_m = sums.reference_m[0] + sums.reference_m[1];
            record.peakDensity_m   = sums.peakReferenceDensity_m;
        }
        writeSides(csv, sums.difference_m, step, time, "D_side1", "D_side2");
        writeSides(csv, sums.reference_m, step, time, "U_reference_side1", "U_reference_side2");
        writeSides(csv, sums.small_m, step, time, "U_side1", "U_side2");
    }

    /** @brief Observe both R2 states at the completed solve count of the small box.
     * @details E21.typ defines the reference energy on the cells of the small box.
     * The map starts with step one. The boundary scan includes the loaded histories.
     * The optional plane output for a video reads the same two R2 states.
     */
    void observePair(Simulation& small, Simulation& reference, int margin, const DifferenceMap& map,
                     MeasurementCsv& csv, ReferenceRecord& record, MoviePlane& movie) {
        auto& state    = small.solver();
        auto& other    = reference.solver();
        const int step = static_cast<int>(state.completedSolves());
        if (step != other.completedSolves())
            throw std::logic_error("E21 small and reference boxes reached different steps");
        const auto sums = measureComparison(
            state.electricField(), state.magneticField(), other.electricField(),
            other.magneticField(), small.material(), margin, meshInterfaceX(false), map, step > 0);
        saveComparison(sums, step, state.labelTime(Quantity::Electric, step), csv, record);
        movie.observe(small, reference, margin);
        if (record.firstNonzeroStep_m < 0 && boundaryPotentialsNonzero(other.A_n, other.A_nm1))
            record.firstNonzeroStep_m = step;
    }

    /** @brief Advance the two boxes together to the last comparison.
     * @details The elapsed time covers both solves, their observations and CSV output.
     * Allocation and sampling of the initial conditions precede the timing.
     */
    void advancePair(Simulation& small, Simulation& reference, int margin, int comparisonSteps,
                     const DifferenceMap& map, MeasurementCsv& csv, ReferenceRecord& record,
                     MoviePlane& movie) {
        observePair(small, reference, margin, map, csv, record, movie);
        Kokkos::Timer timer;
        for (int step = 1; step <= comparisonSteps; ++step) {
            small.advance();
            reference.advance();
            observePair(small, reference, margin, map, csv, record, movie);
        }
        std::cout << "E21 paired seconds/step " << timer.seconds() / comparisonSteps
                  << ", comparison_steps " << comparisonSteps << ", first_nonzero_boundary_step "
                  << record.firstNonzeroStep_m << std::endl;
        csv.flush();
    }

    /// Release the reference after its last observation. Only the slice and four scalars survive.
    ReferenceRecord compareBoxes(Simulation& small, const input::ChdrYamlRunInput& request,
                                 const StepSchedule& steps, MeasurementCsv& csv,
                                 MoviePlane& movie) {
        const int level = cellsPerW(request);
        auto reference  = makeBox(level, true, request.caseName_m);
        ReferenceRecord record;
        record.timeStep_m = reference->solver().getDt();
        if (small.solver().getDt() != record.timeStep_m)
            throw std::runtime_error(
                "E21 small and reference solvers selected different time steps");
        auto map = makeDifferenceMap(small.solver().electricField());
        advancePair(small, *reference, MARGIN_WIDTHS * level, steps.comparisonSteps_m, map, csv,
                    record, movie);
        reference.reset();
        writeDifferenceMap(request.outputDirectory_m, map, level);
        std::cout << "E21 initial_energy " << record.initialEnergy_m
                  << ", peak_initial_energy_density " << record.peakDensity_m << std::endl;
        if (record.firstNonzeroStep_m < 0)
            throw std::runtime_error(
                "E21 reference boundary remained zero throughout the comparison");
        return record;
    }

    /// Advance the small box and write E21.meas03 at the integer steps of E21.typ.
    void finishSmallBox(Simulation& small, const StepSchedule& steps, MeasurementCsv& csv) {
        auto& state = small.solver();
        Kokkos::Timer timer;
        for (int step = steps.comparisonSteps_m + 1; step <= steps.finalSteps_m; ++step) {
            small.advance();
            if (steps.selectsEnergy(step)) {
                const auto energy = measureRemaining(state.electricField(), state.magneticField(),
                                                     small.material(), meshInterfaceX(false));
                writeSides(csv, energy, step, state.labelTime(Quantity::Electric, step), "U_side1",
                           "U_side2");
                if (step > steps.lateSteps_m)
                    csv.flush();
            }
            if (step == steps.lateSteps_m) {
                csv.flush();
                std::cout << "E21 small-box seconds/step "
                          << timer.seconds() / (step - steps.comparisonSteps_m) << ", late_steps "
                          << step << std::endl;
            }
        }
    }

    /// Select the case, initialize both meshes and publish the record after the last observation.
    void run(const input::ChdrYamlRunInput& request) {
        requireSingleRank(MPI_COMM_WORLD);
        validateInput(request);
        output::prepareRunDirectory(request.outputDirectory_m, MPI_COMM_WORLD);
        auto small       = makeBox(cellsPerW(request), false, request.caseName_m);
        const auto steps = stepSchedule(request, small->solver());
        MeasurementCsv csv(request.outputDirectory_m, MPI_COMM_WORLD);
        std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
        MoviePlane movie(request, small->solver().electricField(), steps.comparisonSteps_m);
        const auto record = compareBoxes(*small, request, steps, csv, movie);
        movie.finish();
        finishSmallBox(*small, steps, csv);
        csv.finish();
        recordRun(request, makeGrid(cellsPerW(request), false), small->solver(), steps,
                  record.firstNonzeroStep_m, record.initialEnergy_m, record.peakDensity_m,
                  record.timeStep_m, movie);
    }
}  // namespace chdr::experiments::e21

int main(int argc, char** argv) {
    return chdr::input::runApplication(argc, argv, chdr::experiments::e21::run);
}
