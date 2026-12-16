/** @file E24Output.h
 * @brief The files of E24.typ, section "saved output": residuals.csv, plane_modes.csv,
 * plane_history.csv, field_errors.csv and the keys of run.json.
 * @details Rank zero writes every file. All ranks call every function in the same order, and
 * a failure of rank zero is broadcast before any rank continues (E18E19Output.h, onRoot).
 * Doubles are written with enough digits to recover them exactly.
 */
#pragma once

#include <mpi.h>
#include <string>
#include <vector>

#include "core/input/RunInput.h"
#include "core/output/RunRecord.h"
#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Output.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Measurements.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24PlaneModes.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Slice.h"

namespace chdr::experiments::e24 {
    /// A CSV table that rank zero writes. Every rank calls row() in the same order.
    class RootTable {
    public:
        /// Open the table on rank zero. A failure message begins with the name `experiment`.
        RootTable(const std::string& directory, const char* name, const char* header,
                  MPI_Comm communicator, const char* experiment = "E24")
            : communicator_m(communicator)
            , experiment_m(experiment) {
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    e18e19::outputDetail::openCsv(file_m, directory, name, header);
                },
                experiment_m);
        }

        template <class First, class... Rest>
        void row(const First& first, const Rest&... rest) {
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    file_m << first;
                    ((file_m << ',' << rest), ...);
                    file_m << '\n';
                },
                experiment_m);
        }

        /// Make the rows of an observation visible while the run continues.
        void flush() {
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    file_m.flush();
                },
                experiment_m);
        }

        void finish() {
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    file_m.close();
                },
                experiment_m);
        }

    private:
        MPI_Comm communicator_m;
        const char* experiment_m;
        std::ofstream file_m;
    };

    /// The rows of E24.meas01 at one observation.
    inline void writeResiduals(RootTable& table, long long step,
                               const std::vector<ResidualRow>& rows) {
        for (const auto& row : rows)
            table.row(step, row.quantity_m, row.time_m, row.rMax_m, row.r2_m);
    }

    /// The rows of plane_history.csv at one observation.
    inline void writePlaneHistory(RootTable& table, long long step, double time,
                                  const std::vector<Complex>& coefficients) {
        const auto lines = planeLines();
        for (std::size_t n = 0; n < lines.size(); ++n)
            table.row(step, time, lines[n].component_m, lines[n].ny_m, lines[n].m_m,
                      coefficients[n].real(), coefficients[n].imag());
    }

    /// plane_modes.csv: the mean, the spread and the reference magnitude of every line.
    inline void writePlaneModes(const std::string& directory, const PlaneModes& modes,
                                MPI_Comm communicator) {
        RootTable table(directory, "plane_modes.csv",
                        "component,n_y,m,c_re,c_im,spread,reference_abs", communicator);
        const auto lines = planeLines();
        for (std::size_t n = 0; n < lines.size(); ++n) {
            const Complex mean = modes.mean(n);
            table.row(lines[n].component_m, lines[n].ny_m, lines[n].m_m, mean.real(), mean.imag(),
                      modes.spread(n), modes.referenceAbs(n));
        }
        table.finish();
    }

    /// What a run did, for run.json.
    struct RunSummary {
        std::string case_m;
        double stepsPerPass_m;
        int lastStep_m, observationCount_m;
        SmallestDenominator start_m;
        const Slice* slice_m;
        int frameStride_m;
    };

    /// The keys of the bunch, the box and the sums under `effective`.
    inline void recordBunch(conduit_cpp::Node& effective) {
        effective["bunch/gamma"]   = GAMMA;
        effective["bunch/sigma_x"] = SIGMA[0];
        effective["bunch/sigma_y"] = SIGMA[1];
        effective["bunch/sigma_z"] = SIGMA[2];
        effective["bunch/a"]       = AXIS_X;
        effective["bunch/charge"]  = CHARGE;
        effective["box/lower_corner"].set(std::vector<double>(BOX_LOWER.begin(), BOX_LOWER.end()));
        const TermIndex M             = LatticeSpectrum{}.largest();
        effective["reference/cutoff"] = SERIES_CUTOFF;
        effective["reference/largest_mode"].set(std::vector<int>(M.begin(), M.end()));
    }

    /// The keys of the slice under `effective.slice`; the argument is the child node itself.
    inline void recordSlice(conduit_cpp::Node slice, const Slice& data, int frameStride, int cellsX,
                            int cellsZ) {
        slice["file"]                          = "slice.bin";
        slice["frames_file"]                   = "slice_frames.csv";
        slice["layer_j"]                       = data.layer();
        slice["cells_x"]                       = cellsX;
        slice["cells_z"]                       = cellsZ;
        slice["frame_stride"]                  = frameStride;
        slice["frame_count"]                   = data.frameCount();
        slice["peak_reference_energy_density"] = data.peakReferenceDensity();
    }

    /// Write run.json after every other file is complete.
    inline void recordRun(Simulation& simulation, const input::ChdrYamlRunInput& request,
                          const simulation::ChdrCartesianGridSettings& grid,
                          const RunSummary& summary) {
        auto& solver     = simulation.solver();
        auto description = output::describeRun("chdr-experiment-e24", grid, solver,
                                               summary.lastStep_m, summary.case_m);
        // A copy of a conduit Node is a deep copy, so the keys go through a reference.
        auto& effective   = description.effective_m;
        effective["case"] = summary.case_m;
        recordBunch(effective);
        effective["passes/steps_per_pass"]            = summary.stepsPerPass_m;
        effective["passes/last_step"]                 = summary.lastStep_m;
        effective["observations/count"]               = summary.observationCount_m;
        effective["start/smallest_denominator_ratio"] = summary.start_m.ratio_m;
        effective["start/smallest_denominator_mode"].set(
            std::vector<int>(summary.start_m.mode_m.begin(), summary.start_m.mode_m.end()));
        if (summary.slice_m)
            recordSlice(effective["slice"], *summary.slice_m, summary.frameStride_m,
                        grid.cells_m[0], grid.cells_m[2]);
        output::writeRunRecord(request.outputDirectory_m, request, description,
                               solver.A_n.getLayout().comm);
    }
}  // namespace chdr::experiments::e24
