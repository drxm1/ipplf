/** @file E23MoviePlane.h
 * @brief Save optional native field planes on the carrier and exchange timelines.
 */
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Output.h"
#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Setup.h"
#include "experiments/E23_energy_exchange_between_dielectric_slabs/E23Mode.h"

namespace chdr::experiments::e23 {
    namespace movieDetail {
        constexpr int NormalStride = 2;

        /// One saved step can belong to either or both movie timelines.
        struct FrameSelection {
            long long step_m = 0;
            int beatIndex_m = -1, carrierIndex_m = -1;
        };

        /// Select global even-indexed normal layers from one rank's contiguous interval.
        inline std::array<int, 2> selectedLayers(int firstZ, int countZ) {
            const int first = NormalStride * ((firstZ + NormalStride - 1) / NormalStride);
            const int end   = firstZ + countZ;
            return {first, first < end ? (end - first + NormalStride - 1) / NormalStride : 0};
        }

        /** @brief Add nearest native-time samples from one prescribed timeline.
         * @details The native first field time comes from LevelContract. The first
         * frame is the loaded state. The final exchange frame is the prescribed
         * final observation of E23, which can lie after the nearest time to 2T.
         * Distinct indices of one timeline must select distinct completed steps.
         */
        inline void addTimeline(std::map<long long, FrameSelection>& frames, double period,
                                int perPeriod, bool beat, int lastStep, double dt,
                                double firstTime) {
            for (int index = 0; index <= 2 * perPeriod; ++index) {
                long long step =
                    index == 0 ? 0 : std::llround((index * period / perPeriod - firstTime) / dt);
                if (beat && index == 2 * perPeriod)
                    step = lastStep;
                auto& frame        = frames[step];
                int& timelineIndex = beat ? frame.beatIndex_m : frame.carrierIndex_m;
                if (step < 0 || step > lastStep || timelineIndex != -1)
                    throw std::invalid_argument(
                        "E23 movie timeline has an invalid or duplicate step");
                frame.step_m  = step;
                timelineIndex = index;
            }
        }

        /// Return the ordered union of the 241 exchange frames and 49 carrier frames.
        inline std::vector<FrameSelection> frameSchedule(const Pair& pair, int lastStep, double dt,
                                                         double firstTime) {
            const double meanOmega     = (pair.even_m.omega_m + pair.odd_m.omega_m) / 2;
            const double carrierPeriod = 2 * Kokkos::numbers::pi_v<double> / meanOmega;
            std::map<long long, FrameSelection> frames;
            addTimeline(frames, pair.exchangePeriod(), 120, true, lastStep, dt, firstTime);
            addTimeline(frames, carrierPeriod, 24, false, lastStep, dt, firstTime);
            std::vector<FrameSelection> result;
            for (const auto& [step, frame] : frames)
                result.push_back(frame);
            return result;
        }

        /// Keep the two documented timelines fixed while allowing the observer to be disabled.
        inline bool enabled(const input::ChdrYamlRunInput& request, int cells) {
            const auto found = request.observations_m.find("movie_plane");
            if (found == request.observations_m.end())
                return false;
            const auto& options = found->second;
            if (options.every_m || options.first_m || options.last_m || options.includeFinal_m)
                throw std::invalid_argument(
                    "E23 movie_plane accepts enabled only; both timelines are prescribed");
            const bool selected = options.enabled_m.value_or(true);
            if (selected && cells != 96)
                throw std::invalid_argument("E23 movie_plane requires cells_per_period 96");
            return selected;
        }
    }  // namespace movieDetail

    /** @brief Read the instantaneous native scalar field without changing the update state.
     * @details E23's optional movie output saves E_y for TE or reconstructed B_y
     * for TM on global j=0. All x samples and every second global z layer are
     * retained. The observer copies owned samples through the field's Kokkos
     * execution space and gathers them in global z order, as in the E18/E19
     * supplemental movie sampler. Only rank zero converts the values to float32.
     */
    class MoviePlane {
        using Solver = e18e19::Solver;
        using Field  = std::remove_reference_t<decltype(std::declval<Solver&>().electricField())>;
        using Plane =
            Kokkos::View<double**, Kokkos::LayoutRight, typename Field::view_type::device_type>;
        using HostPlane = decltype(Kokkos::create_mirror_view(std::declval<Plane>()));

    public:
        MoviePlane(const input::ChdrYamlRunInput& request, Solver& state, const Pair& pair,
                   int lastStep)
            : enabled_m(
                  movieDetail::enabled(request, state.A_n.getLayout().getDomain()[0].length()))
            , tm_m(pair.even_m.tm_m)
            , communicator_m(state.A_n.getLayout().comm)
            , meanOmega_m((pair.even_m.omega_m + pair.odd_m.omega_m) / 2)
            , exchangePeriod_m(pair.exchangePeriod()) {
            if (!enabled_m)
                return;
            frames_m    = movieDetail::frameSchedule(pair, lastStep, state.getDt(),
                                                     state.labelTime(quantity(), 0));
            auto& field = tm_m ? state.magneticField() : state.electricField();
            initializeLayout(field);
            initializeCoordinates(field, state.levelContract());
            open(request.outputDirectory_m);
        }

        /// Append the next selected frame after the manager has reconstructed its native fields.
        void observe(long long step, Solver& state) {
            if (!enabled_m || nextFrame_m == frames_m.size()
                || frames_m[nextFrame_m].step_m != step)
                return;
            auto& field = tm_m ? state.magneticField() : state.electricField();
            copyOwnedPlane(field);
            MPI_Gatherv(hostPlane_m.data(), static_cast<int>(hostPlane_m.size()), MPI_DOUBLE,
                        gathered_m.data(), counts_m.data(), displacements_m.data(), MPI_DOUBLE, 0,
                        communicator_m);
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    appendFrame(frames_m[nextFrame_m], state.labelTime(quantity(), step));
                },
                "E23 movie");
            ++nextFrame_m;
        }

        /// Close both files and reject an incomplete supplementary timeline.
        void finish() {
            if (!enabled_m)
                return;
            if (nextFrame_m != frames_m.size())
                throw std::runtime_error(
                    "E23 movie finished before every selected frame was saved");
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    samples_m.close();
                    frameTable_m.close();
                },
                "E23 movie");
        }

        /// Preserve the sampling geometry and exact timelines beside the unchanged diagnostics.
        void record(output::RunRecordDescription& description) const {
            if (!enabled_m)
                return;
            auto node            = description.effective_m["movie_plane"];
            node["enabled"]      = true;
            node["file"]         = "movie_plane.f32";
            node["frames_file"]  = "movie_frames.csv";
            node["dtype"]        = "<f4";
            node["array_order"]  = "frame,z,x";
            node["component"]    = tm_m ? "B_R2_y" : "E_y";
            node["value_system"] = "normalized";
            node["frame_count"]  = static_cast<int>(nextFrame_m);
            recordCoordinates(node);
            recordTimelines(node);
        }

    private:
        Quantity quantity() const { return tm_m ? Quantity::Magnetic : Quantity::Electric; }

        /// Require the normal-only decomposition used by the E23 grid on every rank.
        void checkLayout(Field& field) {
            const auto local  = field.getLayout().getLocalNDIndex();
            const auto global = field.getLayout().getDomain();
            int invalid       = local[0].first() != 0 || local[0].length() != global[0].length()
                          || local[1].first() != 0 || local[1].length() != global[1].length()
                          || global[2].first() != 0;
            MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, communicator_m);
            if (invalid)
                throw std::runtime_error(
                    "E23 movie requires the experiment's normal-only MPI decomposition");
        }

        /// Allocate a compact owned plane and gather each rank's destination interval.
        void initializeLayout(Field& field) {
            checkLayout(field);
            const auto local    = field.getLayout().getLocalNDIndex();
            const auto global   = field.getLayout().getDomain();
            cellsX_m            = global[0].length();
            layersZ_m           = movieDetail::selectedLayers(0, global[2].length())[1];
            const auto selected = movieDetail::selectedLayers(local[2].first(), local[2].length());
            firstLocalK_m       = selected[0] - local[2].first() + field.getNghost();
            plane_m             = Plane("E23 movie owned plane", selected[1], cellsX_m);
            hostPlane_m         = Kokkos::create_mirror_view(plane_m);
            int ranks           = 0;
            MPI_Comm_size(communicator_m, &ranks);
            counts_m.resize(ranks);
            displacements_m.resize(ranks);
            const int count        = selected[1] * cellsX_m;
            const int displacement = selected[0] / movieDetail::NormalStride * cellsX_m;
            MPI_Allgather(&count, 1, MPI_INT, counts_m.data(), 1, MPI_INT, communicator_m);
            MPI_Allgather(&displacement, 1, MPI_INT, displacements_m.data(), 1, MPI_INT,
                          communicator_m);
            checkCoverage();
        }

        /// Verify that rank intervals cover each selected sample exactly once.
        void checkCoverage() const {
            std::vector<std::pair<int, int>> intervals;
            for (std::size_t rank = 0; rank < counts_m.size(); ++rank)
                if (counts_m[rank] > 0)
                    intervals.emplace_back(displacements_m[rank], counts_m[rank]);
            std::sort(intervals.begin(), intervals.end());
            int end = 0;
            for (const auto& [first, count] : intervals) {
                if (first != end)
                    throw std::runtime_error(
                        "E23 movie MPI plane has a missing or overlapping interval");
                end += count;
            }
            if (end != cellsX_m * layersZ_m)
                throw std::runtime_error("E23 movie MPI plane has the wrong number of samples");
        }

        /// Preserve the component's native offsets and express z relative to the gap center.
        void initializeCoordinates(Field& field, LevelContract contract) {
            const auto offset  = contract.positionOffset(quantity(), 1);
            const auto spacing = field.get_mesh().getMeshSpacing();
            const auto origin  = field.get_mesh().getOrigin();
            for (unsigned axis = 0; axis < 3; ++axis) {
                componentOffset_m[axis] = offset[axis];
                firstPosition_m[axis]   = origin[axis] + (0.5 + offset[axis]) * spacing[axis];
                sampleSpacing_m[axis]   = spacing[axis];
            }
            firstPosition_m[2] -= BoxLength / 2;
            sampleSpacing_m[2] *= movieDetail::NormalStride;
        }

        /// Open the little-endian float32 stream and its native-time frame table on rank zero.
        void open(const std::string& directory) {
            static_assert(std::endian::native == std::endian::little);
            static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    gathered_m.resize(static_cast<std::size_t>(cellsX_m) * layersZ_m);
                    converted_m.resize(gathered_m.size());
                    samples_m.exceptions(std::ios::failbit | std::ios::badbit);
                    samples_m.open(std::filesystem::path(directory) / "movie_plane.f32",
                                   std::ios::binary);
                    e18e19::outputDetail::openCsv(frameTable_m, directory, "movie_frames.csv",
                                                  "frame,step,time,beat_index,carrier_index,sample_"
                                                  "min,sample_max,sample_sum_squares");
                },
                "E23 movie");
        }

        /// Copy only owned native y-component samples into z-major contiguous storage.
        void copyOwnedPlane(Field& field) {
            const auto view  = field.getView();
            const auto plane = plane_m;
            const int firstK = firstLocalK_m, ghost = field.getNghost(), nx = cellsX_m;
            Kokkos::parallel_for(
                "E23 native movie plane",
                Kokkos::RangePolicy<typename Field::view_type::execution_space>(0, plane.size()),
                KOKKOS_LAMBDA(int index) {
                    plane(index / nx, index % nx) =
                        view(ghost + index % nx, ghost,
                             firstK + movieDetail::NormalStride * (index / nx))[1];
                });
            Kokkos::deep_copy(hostPlane_m, plane_m);
        }

        /// Retain double-sample statistics before the sole storage conversion to float32.
        std::array<double, 3> convertSamples() {
            std::array<double, 3> statistics{std::numeric_limits<double>::infinity(),
                                             -std::numeric_limits<double>::infinity(), 0};
            for (std::size_t index = 0; index < gathered_m.size(); ++index) {
                const double value = gathered_m[index];
                converted_m[index] = static_cast<float>(value);
                if (!std::isfinite(value) || !std::isfinite(converted_m[index]))
                    throw std::runtime_error("E23 movie contains a nonfinite field sample");
                statistics[0] = std::min(statistics[0], value);
                statistics[1] = std::max(statistics[1], value);
                statistics[2] += value * value;
            }
            return statistics;
        }

        /// Write the unchanged instantaneous field with both timeline indices and its R2 time.
        void appendFrame(const movieDetail::FrameSelection& frame, double time) {
            const auto statistics = convertSamples();
            samples_m.write(reinterpret_cast<const char*>(converted_m.data()),
                            static_cast<std::streamsize>(converted_m.size() * sizeof(float)));
            frameTable_m << nextFrame_m << ',' << frame.step_m << ',' << time << ','
                         << frame.beatIndex_m << ',' << frame.carrierIndex_m;
            for (double value : statistics)
                frameTable_m << ',' << value;
            frameTable_m << '\n';
        }

        /// Store enough geometry to locate each saved scalar sample without a cell-center guess.
        void recordCoordinates(conduit_cpp::Node& node) const {
            node["cells_x"]               = cellsX_m;
            node["layers_z"]              = layersZ_m;
            node["normal_stride"]         = movieDetail::NormalStride;
            node["first_global_k"]        = 0;
            node["storage_plane_j"]       = 0;
            node["coordinate_convention"] = "x,y mesh coordinates; z relative to gap center";
            node["component_offset"].set(
                std::vector<double>(componentOffset_m.begin(), componentOffset_m.end()));
            node["first_sample_position"].set(
                std::vector<double>(firstPosition_m.begin(), firstPosition_m.end()));
            node["sample_spacing"].set(
                std::vector<double>(sampleSpacing_m.begin(), sampleSpacing_m.end()));
            node["rank_sample_counts"].set(counts_m);
            node["rank_sample_displacements"].set(displacements_m);
        }

        /// Describe the physical target times whose nearest completed steps were saved.
        void recordTimelines(conduit_cpp::Node& node) const {
            node["beat_frames"]     = 241;
            node["carrier_frames"]  = 49;
            node["mean_omega"]      = meanOmega_m;
            node["carrier_period"]  = 2 * Kokkos::numbers::pi_v<double> / meanOmega_m;
            node["exchange_period"] = exchangePeriod_m;
            node["step_selection"] =
                "nearest native field time, initial step 0, final exchange frame at prescribed "
                "final step";
            node["material_geometry"] = "effective.analytic_reference";
        }

        bool enabled_m, tm_m;
        MPI_Comm communicator_m;
        double meanOmega_m, exchangePeriod_m;
        int cellsX_m = 0, layersZ_m = 0, firstLocalK_m = 0;
        std::size_t nextFrame_m = 0;
        std::vector<movieDetail::FrameSelection> frames_m;
        std::vector<int> counts_m, displacements_m;
        Plane plane_m;
        HostPlane hostPlane_m;
        std::vector<double> gathered_m;
        std::vector<float> converted_m;
        std::array<double, 3> componentOffset_m{}, firstPosition_m{}, sampleSpacing_m{};
        std::ofstream samples_m, frameTable_m;
    };
}  // namespace chdr::experiments::e23
