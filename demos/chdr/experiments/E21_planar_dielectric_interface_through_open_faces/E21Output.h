/** @file E21Output.h
 * @brief Persist the measurements and effective configuration specified in E21.typ.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <cmath>
#include <fstream>
#include <mpi.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/output/RunRecord.h"
#include "experiments/E16E17_normal_incidence_on_planar_dielectric_interface/E16E17Output.h"
#include "experiments/E21_planar_dielectric_interface_through_open_faces/E21Box.h"
#include "experiments/E21_planar_dielectric_interface_through_open_faces/E21Input.h"
#include "experiments/E21_planar_dielectric_interface_through_open_faces/E21MoviePlane.h"

namespace chdr::experiments::e21 {
    /** @brief Write one energy per step with its R2 field time.
     * @pre The output directory is prepared and the communicator contains one rank.
     * @details Reuse the E16/E17 CSV opening helper for round-trip precision and the
     * classic locale. The column names are those consumed by the E21 report scripts.
     */
    class MeasurementCsv {
    public:
        MeasurementCsv(const std::string& directory, MPI_Comm communicator) {
            requireSingleRank(communicator);
            e16e17::outputDetail::openCsv(file_m, directory, "measurements.csv",
                                          "quantity,step,time,value");
        }

        /// Preserve the measured nonnegative energy and the solver's field time label.
        void row(const char* quantity, int step, double time, double value) {
            if (!std::isfinite(value) || value < 0 || !std::isfinite(time))
                throw std::runtime_error("E21 measurement contains an invalid energy or time");
            file_m << quantity << ',' << step << ',' << time << ',' << value << '\n';
        }

        /// Make each completed observation visible to run monitoring.
        void flush() { file_m.flush(); }

        /// Close the table before publishing the completed run record.
        void finish() { file_m.close(); }

    private:
        std::ofstream file_m;
    };

    /** @brief Save the already measured maximum difference density at each slice cell.
     * @details Only the two-dimensional map is copied to the host. Its indices start
     * at zero in the small box, whose physical lower x and y bounds are both -4 w.
     * E21.meas02 defines the values. This function does no field reconstruction.
     */
    template <class Map>
    void writeDifferenceMap(const std::string& directory, const Map& map, int level) {
        const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, map);
        std::ofstream file;
        e16e17::outputDetail::openCsv(file, directory, "difference_map.csv", "i,j,x,y,value");
        const double spacing     = makeGrid(level, false).spacing_m[0];
        const double translation = meshTranslation(false);
        for (int j = 0; j < static_cast<int>(host.extent(1)); ++j) {
            for (int i = 0; i < static_cast<int>(host.extent(0)); ++i) {
                if (!std::isfinite(host(i, j)) || host(i, j) < 0)
                    throw std::runtime_error("E21 difference map contains an invalid density");
                file << i << ',' << j << ',' << (i + 0.5) * spacing - translation << ','
                     << (j + 0.5) * spacing - translation << ',' << host(i, j) << '\n';
            }
        }
        file.close();
    }

    /// Preserve the target indices so analysis selects observations without comparing times.
    template <class Solver>
    void recordSchedule(output::RunRecordDescription& description, const Solver& solver,
                        const StepSchedule& schedule) {
        auto node              = description.effective_m["observations"];
        node["twenty_steps"]   = schedule.observation20Steps_m;
        node["late_steps"]     = schedule.lateSteps_m;
        node["final_steps"]    = schedule.finalSteps_m;
        node["long_run_every"] = 16;
        node["twenty_time"]   = solver.labelTime(Quantity::Electric, schedule.observation20Steps_m);
        node["late_time"]     = solver.labelTime(Quantity::Electric, schedule.lateSteps_m);
        node["final_time"]    = solver.labelTime(Quantity::Electric, schedule.finalSteps_m);
        node["initial_time"]  = solver.labelTime(Quantity::Electric, 0);
        node["quantity_time"] = "R2 fields from solver LevelContract";
    }

    /// Record the shared physical coordinate system and the observed reference boundary step.
    inline void recordReferenceBox(output::RunRecordDescription& description, int level,
                                   const StepSchedule& schedule, int firstNonzeroBoundaryStep,
                                   double referenceTimeStep) {
        auto node                = description.effective_m["reference_box"];
        const auto referenceGrid = makeGrid(level, true);
        output::run_record_detail::geometryRecord(description.effective_m["reference_box"],
                                                  referenceGrid);
        node["physical_origin"].set(std::vector<double>(3, -meshTranslation(true)));
        node["margin_cells"] = (referenceGrid.cells_m[0] - makeGrid(level, false).cells_m[0]) / 2;
        node["comparison_steps"]            = schedule.comparisonSteps_m;
        node["first_nonzero_boundary_step"] = firstNonzeroBoundaryStep;
        node["time_step"]                   = referenceTimeStep;
        description.effective_m["box/physical_origin"].set(
            std::vector<double>(3, -meshTranslation(false)));
        description.effective_m["box/cells_per_w"] = level;
    }

    /// Save the case choices and identify the measured quantities and their normalization.
    inline void recordMeasurements(output::RunRecordDescription& description,
                                   const input::ChdrYamlRunInput& request, double initialEnergy,
                                   double peakInitialEnergyDensity) {
        auto& node                                        = description.effective_m;
        const auto map                                    = materialMap(false, request.caseName_m);
        node["normalization/initial_energy"]              = initialEnergy;
        node["normalization/peak_initial_energy_density"] = peakInitialEnergyDensity;
        node["measurements/file"]                         = "measurements.csv";
        node["measurements/identifiers"]                  = "E21.meas01,E21.meas02,E21.meas03";
        node["difference_map/file"]                       = "difference_map.csv";
        node["material/interface_x"]   = map.geometry_m.lower_m - meshTranslation(false);
        node["material/epsilon_side1"] = map.outside_m;
        node["material/epsilon_side2"] = map.inside_m;
        node["boundary/mur_speed"] =
            solverSettings(request.caseName_m).murSpeed_m.isLocal() ? "local" : "matched";
        node["pulse/vacuum_speed"] = INITIAL_PULSE.v_m;
        node["pulse/physical_center"].set(std::vector<double>(3, INITIAL_PULSE.centre_m));
        auto pulseNode = node["pulse"];
        INITIAL_PULSE.profile_m.record(pulseNode);
    }

    /// Publish the common run identity and E21 metadata after all output files have closed.
    template <class Solver>
    void recordRun(const input::ChdrYamlRunInput& request,
                   const simulation::ChdrCartesianGridSettings& smallGrid, const Solver& solver,
                   const StepSchedule& schedule, int firstNonzeroBoundaryStep, double initialEnergy,
                   double peakInitialEnergyDensity, double referenceTimeStep,
                   const MoviePlane& movie) {
        if (firstNonzeroBoundaryStep < 0 || !std::isfinite(initialEnergy) || initialEnergy <= 0
            || !std::isfinite(peakInitialEnergyDensity) || peakInitialEnergyDensity <= 0)
            throw std::runtime_error("E21 has no valid boundary step or initial normalization");
        auto description = output::describeRun("chdr-experiment-e21", smallGrid, solver,
                                               schedule.finalSteps_m, request.caseName_m);
        recordSchedule(description, solver, schedule);
        recordReferenceBox(description, cellsPerW(request), schedule, firstNonzeroBoundaryStep,
                           referenceTimeStep);
        recordMeasurements(description, request, initialEnergy, peakInitialEnergyDensity);
        movie.record(description);
        output::writeRunRecord(request.outputDirectory_m, request, description,
                               solver.A_n.getLayout().comm);
    }
}  // namespace chdr::experiments::e21
