/** @file E25Video.h
 * @brief The frames of E25.typ, section "Additional output for videos": \f$B_y\f$ on the cell
 * layer \f$j_0\f$ (video_xz.bin), or \f$B_x\f$ and \f$B_y\f$ on the cell layer \f$k_0\f$
 * (video_xy.bin), and video_frames.csv.
 * @details The runs that the run table of E25.typ marks save a frame at step 0 and at every
 * multiple of \f$\lfloor M/31\rfloor\f$ steps up to the end of pass 20. The frame of the solve
 * \f$n\f$ holds \f$\mathbf B^{n-1/2}\f$, the magnetic output of the solver after \f$n\f$ solves,
 * in solver units, each component at its own place in the cell. The time of video_frames.csv is
 * also in solver units, the distance in millimeters that light travels. Each rank copies its owned
 * part of the layer, MPI sums the parts on rank zero, and rank zero appends the frame as 32-bit
 * floating-point numbers in the order [frame][component][second index][i], with the second index
 * k on the layer \f$j_0\f$ and j on the layer \f$k_0\f$.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mpi.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "core/base/LevelContract.h"
#include "core/output/RunRecord.h"
#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Output.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Setup.h"

namespace chdr::experiments::e25 {
    static_assert(std::endian::native == std::endian::little
                      && std::numeric_limits<float>::is_iec559 && sizeof(float) == 4,
                  "The video files hold little-endian 32-bit IEEE floats, written as in memory");

    /// About this many frames per pass, and the passes with frames: the waiting time and gate 1.
    inline constexpr int FRAMES_PER_PASS = 31, VIDEO_PASSES = 20;

    /// The cell layer \f$j_0\f$ (\f$0 < y < h_y\f$) or \f$k_0\f$ (\f$0 < z < h_z\f$).
    enum class VideoLayer {
        J0,
        K0
    };

    /// A run of the run table of E25.typ that saves frames. gap_m is zero for the control.
    struct VideoRun {
        std::string_view case_m;
        double gap_m;
        int level_m;
        VideoLayer layer_m;
    };
    inline constexpr std::array<VideoRun, 5> VIDEO_RUNS{{{"E25", 2.0, 4, VideoLayer::J0},
                                                         {"E25", 8.0, 4, VideoLayer::J0},
                                                         {"E25-C", 0.0, 2, VideoLayer::J0},
                                                         {"E25-C", 0.0, 4, VideoLayer::J0},
                                                         {"E25", 8.0, 2, VideoLayer::K0}}};

    /// The layer of the frames of a run, or none if the run table does not mark the run.
    inline std::optional<VideoLayer> videoLayer(const RunPlan& plan) {
        for (const auto& run : VIDEO_RUNS)
            if (run.case_m == plan.case_m.name_m && plan.level_m == run.level_m
                && std::abs(plan.gap_m.value_or(0.0) - run.gap_m) < 1e-9)
                return run.layer_m;
        return std::nullopt;
    }

    /** @brief The cells of the frames: the axis normal to the layer, the in-plane axis of the
     * second index, the global index of the layer, and the components of \f$\mathbf B\f$.
     * @details \f$j_0\f$ and \f$k_0\f$ are the cells above the mesh coordinates \f$Y\f$ and
     * \f$L_z/2\f$, as for the field probes (E25Fields.h). The first index is i along x.
     */
    struct VideoPlane {
        unsigned normal_m, second_m;
        int layer_m;
        Kokkos::Array<unsigned, 2> components_m;
        int componentCount_m;
    };

    /// The plane of a layer.
    inline VideoPlane videoPlane(VideoLayer layer, const RunPlan& plan) {
        if (layer == VideoLayer::J0)
            return {1, 2, cellCount(plan.case_m.box_m.halfY_m, plan.level_m), {1, 0}, 1};
        return {2, 1, cellCount(0.5 * LENGTH_Z, 2.0 * plan.level_m), {0, 1}, 2};
    }

    /// The steps between two frames, \f$\lfloor M/31\rfloor\f$.
    inline int frameStride(int stepsPerPass) {
        if (stepsPerPass < FRAMES_PER_PASS)
            throw std::invalid_argument("E25 frames need at least 31 steps per pass");
        return stepsPerPass / FRAMES_PER_PASS;
    }

    /** @brief The mesh coordinates of the bunch center at t = 0, the point (a, 0, 0) of
     * E25.typ: \f$(D, Y, L_z/2)\f$ (E25Setup.h).
     */
    inline std::vector<double> bunchCenterMesh(const BoxSize& box) {
        return {box.dielectric_m, box.halfY_m, 0.5 * LENGTH_Z};
    }

    /// The position offsets of the components of the frames from the cell center, in cell
    /// widths, from the LevelContract of the solver: three numbers for each component.
    inline std::vector<double> componentOffsets(const LevelContract& contract,
                                                const VideoPlane& plane) {
        std::vector<double> offsets;
        for (int c = 0; c < plane.componentCount_m; ++c) {
            const auto offset = contract.positionOffset(Quantity::Magnetic, plane.components_m[c]);
            offsets.insert(offsets.end(), {offset[0], offset[1], offset[2]});
        }
        return offsets;
    }

    /** @brief Copy the owned part of the layer from \f$\mathbf B\f$ into
     * part(component, second index, i), in owned indices and as float, and wait for the copy.
     * @param first The first owned global index along x, y and z.
     * @details A rank that does not own the layer leaves `part` unchanged.
     */
    inline void copyLayer(const EMFieldsType& magnetic, const VideoPlane& plane,
                          const std::array<int, 3>& first, Kokkos::View<float***> part) {
        const auto local = magnetic.getLayout().getLocalNDIndex();
        const int normal = plane.layer_m - first[plane.normal_m];
        if (normal < 0 || normal >= static_cast<int>(local[plane.normal_m].length()))
            return;
        const auto view  = magnetic.getView();
        const int ghost  = magnetic.getNghost();
        const auto axes  = Kokkos::Array<unsigned, 2>{plane.normal_m, plane.second_m};
        const auto comps = plane.components_m;
        const int nc = part.extent(0), nb = part.extent(1), na = part.extent(2);
        Kokkos::parallel_for(
            "E25 video layer", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {nc, nb, na}),
            KOKKOS_LAMBDA(int c, int b, int a) {
                int index[3];
                index[0]       = a + ghost;
                index[axes[1]] = b + ghost;
                index[axes[0]] = normal + ghost;
                part(c, b, a)  = static_cast<float>(view(index[0], index[1], index[2])[comps[c]]);
            });
        Kokkos::fence();
    }

    /** @brief Write the frames of one run.
     * @details All ranks call observe() at every solve in the same order. A failure of rank zero
     * to write is broadcast before any rank continues (e18e19::outputDetail::onRoot()).
     */
    class Video {
    public:
        Video(Solver& solver, VideoLayer layer, const RunPlan& plan, const std::string& directory,
              int stepsPerPass)
            : layer_m(layer)
            , plane_m(videoPlane(layer, plan))
            , bunchCenter_m(bunchCenterMesh(plan.case_m.box_m))
            , offsets_m(componentOffsets(solver.levelContract(), plane_m))
            , frameStride_m(frameStride(stepsPerPass))
            , lastFrameStep_m(static_cast<long long>(VIDEO_PASSES) * stepsPerPass)
            , communicator_m(solver.A_n.getLayout().comm) {
            const auto domain = solver.A_n.getLayout().getDomain();
            cells_m           = {static_cast<int>(domain[0].length()),
                                 static_cast<int>(domain[plane_m.second_m].length())};
            onRoot([&] {
                data_m.exceptions(std::ios::failbit | std::ios::badbit);
                data_m.open(std::filesystem::path(directory) / fileName(), std::ios::binary);
                e18e19::outputDetail::openCsv(frames_m, directory, "video_frames.csv",
                                              "frame,step,time");
            });
        }

        /// Append the frame of the current solve if the solve is a frame step.
        void observe(Solver& solver) {
            const long long step = solver.completedSolves();
            if (step > lastFrameStep_m || step % frameStride_m != 0)
                return;
            const auto frame  = gather(solver.magneticField());
            const double time = solver.labelTime(Quantity::Magnetic, step);
            onRoot([&] {
                data_m.write(reinterpret_cast<const char*>(frame.data()),
                             static_cast<std::streamsize>(frame.size() * sizeof(float)));
                frames_m << frameCount_m << ',' << step << ',' << time << '\n';
                data_m.flush();
                frames_m.flush();
            });
            ++frameCount_m;
        }

        /// Close both files on rank zero.
        void finish() {
            onRoot([&] {
                data_m.close();
                frames_m.close();
            });
        }

        /// The keys under `effective.video`; the argument is the child node itself.
        void record(conduit_cpp::Node video) const {
            const bool j0                     = layer_m == VideoLayer::J0;
            video["file"]                     = fileName();
            video["frames_file"]              = std::string("video_frames.csv");
            video["layer"]                    = std::string(j0 ? "j_0" : "k_0");
            video["layer_index"]              = plane_m.layer_m;
            video["components"]               = std::string(j0 ? "By" : "Bx,By");
            video["cells_x"]                  = cells_m[0];
            video[j0 ? "cells_z" : "cells_y"] = cells_m[1];
            video["frame_stride"]             = frameStride_m;
            video["frame_count"]              = frameCount_m;
            video["component_offsets"].set(offsets_m);
            video["bunch_center_mesh_mm"].set(bunchCenter_m);
        }

    private:
        std::string fileName() const {
            return layer_m == VideoLayer::J0 ? "video_xz.bin" : "video_xy.bin";
        }

        template <class Action>
        void onRoot(Action action) {
            e18e19::outputDetail::onRoot(communicator_m, action, "E25");
        }

        /** @brief The whole frame on rank zero, in the order [component][second index][i].
         * @details Every rank places its owned part into a frame of zeros, and one MPI sum forms
         * the frame. Each cell has exactly one owner, so the sum adds zeros only and is exact.
         */
        std::vector<float> gather(const EMFieldsType& magnetic) const {
            const auto local = magnetic.getLayout().getLocalNDIndex();
            const std::array<int, 3> first{local[0].first(), local[1].first(), local[2].first()};
            Kokkos::View<float***> part("E25 video part", plane_m.componentCount_m,
                                        local[plane_m.second_m].length(), local[0].length());
            copyLayer(magnetic, plane_m, first, part);
            const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, part);
            const std::size_t layer = std::size_t(cells_m[0]) * cells_m[1];
            std::vector<float> owned(plane_m.componentCount_m * layer, 0.0f), frame(owned.size());
            for (std::size_t c = 0; c < host.extent(0); ++c)
                for (std::size_t b = 0; b < host.extent(1); ++b)
                    for (std::size_t a = 0; a < host.extent(2); ++a)
                        owned[c * layer + (first[plane_m.second_m] + b) * cells_m[0] + first[0]
                              + a] = host(c, b, a);
            MPI_Reduce(owned.data(), frame.data(), static_cast<int>(owned.size()), MPI_FLOAT,
                       MPI_SUM, 0, communicator_m);
            return frame;
        }

        VideoLayer layer_m;
        VideoPlane plane_m;
        std::vector<double> bunchCenter_m, offsets_m;
        int frameStride_m;
        long long lastFrameStep_m;
        MPI_Comm communicator_m;
        std::array<int, 2> cells_m{};
        std::ofstream data_m, frames_m;
        int frameCount_m = 0;
    };
}  // namespace chdr::experiments::e25
