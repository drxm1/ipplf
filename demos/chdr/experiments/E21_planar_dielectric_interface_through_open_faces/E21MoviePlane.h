/** @file E21MoviePlane.h
 * @brief Save two energy densities of the central cell layer at selected steps for a video.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/input/RunInput.h"
#include "core/material/O1VSCoefficients.h"
#include "core/output/RunRecord.h"
#include "experiments/E16E17_normal_incidence_on_planar_dielectric_interface/E16E17Output.h"
#include "experiments/E21_planar_dielectric_interface_through_open_faces/E21Box.h"
#include "experiments/E21_planar_dielectric_interface_through_open_faces/E21Measurements.h"

namespace chdr::experiments::e21 {
    /// The two densities of one saved step, indexed like the map of E21.meas02.
    struct PlaneFrame {
        DifferenceMap field_m, difference_m;
    };

    /** @brief Fill one frame with the two energy densities of the central cell layer.
     * @details The field density is \f$u^{\mathrm S}\f$ of the small box. The difference
     * density is \f$u_\Delta\f$ of E21.meas02 at this step, before the maximum over the
     * steps is taken (E21.typ, "Additional output for a video"). Both use the component
     * energy of E19.meas02 with the factor one half
     * [ellingson2020ElectromagneticsVol2, Eqs. (3.20), (3.22)], as measureComparison does.
     * The cell layer, the index offset of the reference box and the permittivity of each
     * component are those of measureComparison. This kernel reads the four fields and
     * writes only the two views of the frame.
     */
    inline void samplePlane(EMFieldsType& electric, EMFieldsType& magnetic,
                            EMFieldsType& referenceElectric, EMFieldsType& referenceMagnetic,
                            const material::MaterialOwner& owner, int marginCells,
                            const PlaneFrame& frame) {
        measurementDetail::checkComparisonGeometry(electric, referenceElectric, marginCells,
                                                   frame.difference_m);
        const auto e = electric.getView(), b = magnetic.getView();
        const auto referenceE = referenceElectric.getView(),
                   referenceB = referenceMagnetic.getView();
        const auto epsilon    = material::facePermittivity(owner);
        const int ghost       = electric.getNghost(),
                  shift       = marginCells + referenceElectric.getNghost() - ghost;
        const int k           = ghost + electric.getLayout().getDomain()[2].length() / 2;
        const auto field = frame.field_m, difference = frame.difference_m;
        using Policy =
            Kokkos::MDRangePolicy<EMFieldsType::view_type::execution_space, Kokkos::Rank<2>>;
        Kokkos::parallel_for(
            "E21 plane frame", Policy({0, 0}, {int(field.extent(0)), int(field.extent(1))}),
            KOKKOS_LAMBDA(int cellI, int cellJ) {
                const int i = cellI + ghost, j = cellJ + ghost;
                const auto smallE = e(i, j, k), smallB = b(i, j, k);
                const auto largeE = referenceE(i + shift, j + shift, k + shift);
                const auto largeB = referenceB(i + shift, j + shift, k + shift);
                double smallSum = 0, differenceSum = 0;
                for (unsigned c = 0; c < 3; ++c) {
                    const double permittivity = epsilon[c](i, j, k);
                    smallSum += diagnostics::alignedEnergyDetail::componentSquares(
                        smallE[c], smallB[c], permittivity);
                    differenceSum += diagnostics::alignedEnergyDetail::componentSquares(
                        smallE[c] - largeE[c], smallB[c] - largeB[c], permittivity);
                }
                field(cellI, cellJ)      = 0.5 * smallSum;
                difference(cellI, cellJ) = 0.5 * differenceSum;
            });
    }

    /** @brief Write the frames of the compared interval for a video.
     * @details E21.typ, "Additional output for a video". The input observation
     * `movie_plane` switches the output on. Without it this class opens no file and
     * observe() returns at once, so the runs of E21.typ are not changed.
     * A saved step appends both densities to movie_plane.bin as float64 values in the
     * byte order of the machine, the index j outer and i inner, and one row to
     * movie_frames.csv. Only the two-dimensional frame is copied to the host.
     * @pre One MPI rank, as required by E21. The output directory is prepared.
     */
    class MoviePlane {
    public:
        /// lastStep is the last compared step, which is saved also off the cadence.
        MoviePlane(const input::ChdrYamlRunInput& request, EMFieldsType& electric, int lastStep)
            : schedule_m(input::observationSchedule(request, "movie_plane",
                                                    {.every_m = 2, .includeFinal_m = true}))
            , enabled_m(input::observationEnabled(request, "movie_plane",
                                                  request.observations_m.contains("movie_plane")))
            , lastStep_m(lastStep) {
            if (enabled_m)
                open(request.outputDirectory_m, electric);
        }

        /// Save the frame of this step if the schedule selects it.
        void observe(Simulation& small, Simulation& reference, int marginCells) {
            auto& state    = small.solver();
            auto& other    = reference.solver();
            const int step = static_cast<int>(state.completedSolves());
            if (!enabled_m || !schedule_m.selects(step, lastStep_m))
                return;
            samplePlane(state.electricField(), state.magneticField(), other.electricField(),
                        other.magneticField(), small.material(), marginCells, frame_m);
            append(frame_m.field_m);
            append(frame_m.difference_m);
            frames_m << frameCount_m++ << ',' << step << ','
                     << state.labelTime(Quantity::Electric, step) << '\n';
        }

        /// Close both files before the run record is published.
        void finish() {
            if (!enabled_m)
                return;
            stream_m.close();
            frames_m.close();
        }

        /// Record the files, the shape of a frame and the number of saved steps.
        void record(output::RunRecordDescription& description) const {
            if (!enabled_m)
                return;
            output::recordObservation(description, "movie_plane", schedule_m, enabled_m);
            auto node            = description.effective_m["movie_plane"];
            node["file"]         = "movie_plane.bin";
            node["frames_file"]  = "movie_frames.csv";
            node["value_type"]   = "float64, byte order of the machine";
            node["frame_layout"] = "u_S then u_Delta, index j outer and i inner";
            node["cells_x"]      = static_cast<int>(frame_m.field_m.extent(0));
            node["cells_y"]      = static_cast<int>(frame_m.field_m.extent(1));
            node["frame_count"]  = frameCount_m;
        }

    private:
        /// Allocate the frame on the device of the small-box field and open the two files.
        void open(const std::string& directory, EMFieldsType& electric) {
            const auto cells = electric.getLayout().getDomain();
            frame_m          = {
                DifferenceMap("E21 frame field density", cells[0].length(), cells[1].length()),
                DifferenceMap("E21 frame difference density", cells[0].length(),
                                       cells[1].length())};
            buffer_m.resize(frame_m.field_m.extent(0) * frame_m.field_m.extent(1));
            stream_m.exceptions(std::ios::failbit | std::ios::badbit);
            stream_m.open(std::filesystem::path(directory) / "movie_plane.bin", std::ios::binary);
            e16e17::outputDetail::openCsv(frames_m, directory, "movie_frames.csv",
                                          "frame,step,time");
        }

        /// Append one density in the order of difference_map.csv and reject invalid values.
        void append(const DifferenceMap& values) {
            const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, values);
            const std::size_t columns = host.extent(0);
            for (std::size_t j = 0; j < host.extent(1); ++j)
                for (std::size_t i = 0; i < columns; ++i) {
                    if (!std::isfinite(host(i, j)) || host(i, j) < 0)
                        throw std::runtime_error("E21 plane frame contains an invalid density");
                    buffer_m[j * columns + i] = host(i, j);
                }
            stream_m.write(reinterpret_cast<const char*>(buffer_m.data()),
                           static_cast<std::streamsize>(buffer_m.size() * sizeof(double)));
        }

        simulation::ObservationSchedule schedule_m;
        bool enabled_m;
        int lastStep_m, frameCount_m = 0;
        PlaneFrame frame_m;
        std::vector<double> buffer_m;
        std::ofstream stream_m, frames_m;
    };
}  // namespace chdr::experiments::e21
