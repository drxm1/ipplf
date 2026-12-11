/** @file E28Output.h
 * @brief The files of E28.typ, section "saved output", that E28.meas01 and E28.meas02 need:
 * snapshot.csv, frames.bin and frames.csv, the whole box at T and the keys of run.json.
 * @details Rank zero writes every file. All ranks call every function in the same order, and a
 * failure of rank zero is broadcast before any rank continues (e24::RootTable). Field values
 * are in the normalized units of the solver, places in millimeters.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mpi.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/input/RunInput.h"
#include "core/output/FieldOutput.h"
#include "core/output/RunRecord.h"
#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Output.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Output.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Setup.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Start.h"

namespace chdr::experiments::e28 {
    using e24::RootTable;

    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4
                      && std::numeric_limits<float>::is_iec559,
                  "frames.bin is written as little-endian 32-bit IEEE 754 numbers");

    /// The compared window of E28.meas01 begins at x = -20 mm.
    inline constexpr double COMPARED_X_LOW = -20.0;
    /// The compared window ends at x = a + 12 mm.
    inline constexpr double COMPARED_X_BEYOND_TRACK = 12.0;
    /// The compared window begins at \f$z = z_\mathrm M - 12\f$ mm.
    inline constexpr double COMPARED_Z_BEFORE_ENTRY = 12.0;
    /// The compared window ends at \f$z = z_T + 3\sigma_z\f$.
    inline constexpr double COMPARED_Z_BEYOND_END_SIGMAS = 3.0;
    /// frames.bin holds the solves that are multiples of FRAME_STRIDE p.
    inline constexpr int FRAME_STRIDE = 2;
    /// The levels that also save the whole box at T.
    inline constexpr std::array<int, 2> WHOLE_BOX_LEVELS{2, 4};
    /// The folder and the base name of the files of the whole box at T.
    inline constexpr const char* WHOLE_BOX_NAME = "field_T";

    /// True if the level saves the whole box at T.
    inline bool savesWholeBox(int level) {
        return std::find(WHOLE_BOX_LEVELS.begin(), WHOLE_BOX_LEVELS.end(), level)
               != WHOLE_BOX_LEVELS.end();
    }

    /// A component of snapshot.csv: its name, the field that holds it and its index there.
    struct SampledComponent {
        const char* name_m;
        Quantity quantity_m;
        unsigned component_m;
    };

    /// \f$E_x\f$, \f$E_z\f$ and \f$B_y\f$, the components of E28.meas01, which are even in y.
    inline constexpr std::array<SampledComponent, 3> SAMPLED_COMPONENTS{
        {{"Ex", Quantity::Electric, 0},
         {"Ez", Quantity::Electric, 2},
         {"By", Quantity::Magnetic, 1}}};
    /// The components of frames.bin, \f$E_z\f$ and \f$B_y\f$, as indices of SAMPLED_COMPONENTS.
    inline constexpr std::array<int, 2> FRAME_COMPONENTS{1, 2};

    /** @brief The samples of one component in the compared window: the cells
     * \f$(i, j_0, k)\f$ with \f$i\f$ = firstX_m + a, \f$k\f$ = firstZ_m + b,
     * \f$0 \le a <\f$ countX_m and \f$0 \le b <\f$ countZ_m.
     * @details lowerFaces_m are the lower faces of the box, offset_m the place of the sample in
     * its cell in cell widths (LevelContract::positionOffset()).
     */
    struct SampleWindow {
        SampledComponent component_m;
        int firstX_m, countX_m, layerY_m, firstZ_m, countZ_m;
        std::array<double, 3> lowerFaces_m, spacing_m, offset_m;

        /// The physical place of the sample with the global index along the axis d.
        double place(unsigned d, int index) const {
            return lowerFaces_m[d] + (index + 0.5 + offset_m[d]) * spacing_m[d];
        }
    };

    /** @brief The first and the last global index whose sample place lies in [low, high].
     * @details A place within \f$10^{-9}\f$ cell widths of a bound counts as inside, so that a
     * sample on the bound stays in the window on every level despite the rounding of
     * \f$h\f$.
     */
    inline std::array<int, 2> indexRange(double lowerFace, double spacing, double offset,
                                         double low, double high) {
        const double tolerance = 1e-9;
        return {
            static_cast<int>(std::ceil((low - lowerFace) / spacing - 0.5 - offset - tolerance)),
            static_cast<int>(std::floor((high - lowerFace) / spacing - 0.5 - offset + tolerance))};
    }

    /** @brief The window of one component: \f$-20 \le x \le a + 12\f$ mm and
     * \f$z_\mathrm M - 12 \le z \le z_T + 3\sigma_z\f$ mm in the cell layer \f$j_0\f$ with
     * \f$0 < y < h_y\f$ (E28.typ, E28.meas01).
     * @details The places come from the LevelContract of the solver. \f$j_0\f$ is
     * \f$-y_\mathrm{low}/h_y = N_y/2\f$, because the box is symmetric in y (requireBoxOnCells()).
     */
    inline SampleWindow sampleWindow(const RunPlan& plan, const std::array<double, 3>& spacing,
                                     const LevelContract& contract,
                                     const SampledComponent& component) {
        const auto& box   = plan.case_m.box_m;
        const auto offset = contract.positionOffset(component.quantity_m, component.component_m);
        const auto x      = indexRange(box.x_m[0], spacing[0], offset[0], COMPARED_X_LOW,
                                       plan.gap_m + COMPARED_X_BEYOND_TRACK);
        const double endZ = ENTRY_Z + BESIDE_LENGTH;
        const auto z =
            indexRange(box.z_m[0], spacing[2], offset[2], ENTRY_Z - COMPARED_Z_BEFORE_ENTRY,
                       endZ + COMPARED_Z_BEYOND_END_SIGMAS * plan.bunch_m.sigmaZ_m);
        return {component,
                x[0],
                x[1] - x[0] + 1,
                static_cast<int>(std::lround(-box.y_m[0] / spacing[1])),
                z[0],
                z[1] - z[0] + 1,
                {box.x_m[0], box.y_m[0], box.z_m[0]},
                spacing,
                {offset[0], offset[1], offset[2]}};
    }

    /// Refuse a window that is empty or not inside the box.
    inline void requireInsideBox(const SampleWindow& window, const std::array<int, 3>& cells) {
        if (window.countX_m < 1 || window.countZ_m < 1 || window.firstX_m < 0 || window.firstZ_m < 0
            || window.layerY_m < 0 || window.firstX_m + window.countX_m > cells[0]
            || window.firstZ_m + window.countZ_m > cells[2] || window.layerY_m >= cells[1])
            throw std::invalid_argument("The E28 compared window must lie inside the box");
    }

    /// The windows of SAMPLED_COMPONENTS, each checked against the box.
    inline std::array<SampleWindow, 3> sampleWindows(Solver& solver, const RunPlan& plan) {
        const auto domain = solver.A_n.getLayout().getDomain();
        const std::array<int, 3> cells{int(domain[0].length()), int(domain[1].length()),
                                       int(domain[2].length())};
        const auto h = solver.A_n.get_mesh().getMeshSpacing();
        std::array<SampleWindow, 3> windows;
        for (std::size_t c = 0; c < windows.size(); ++c) {
            windows[c] = sampleWindow(plan, {h[0], h[1], h[2]}, solver.levelContract(),
                                      SAMPLED_COMPONENTS[c]);
            requireInsideBox(windows[c], cells);
        }
        return windows;
    }

    /// The reconstructed field of the solver that holds the component of a window.
    inline EMFieldsType& fieldOf(Solver& solver, const SampleWindow& window) {
        return window.component_m.quantity_m == Quantity::Magnetic ? solver.magneticField()
                                                                   : solver.electricField();
    }

    /** @brief The global indices \f$[x_0, x_1)\f$ and \f$[z_0, z_1)\f$ of the window that the
     * rank owns, as \f$\{x_0, x_1, z_0, z_1\}\f$; an empty range if it owns none or not the
     * layer \f$j_0\f$.
     */
    inline std::array<int, 4> ownedRange(const SampleWindow& window,
                                         const ippl::NDIndex<3>& local) {
        if (window.layerY_m < local[1].first() || window.layerY_m > local[1].last())
            return {0, 0, 0, 0};
        const int x0 = std::max(window.firstX_m, local[0].first());
        const int x1 = std::min(window.firstX_m + window.countX_m, local[0].last() + 1);
        const int z0 = std::max(window.firstZ_m, local[2].first());
        const int z1 = std::min(window.firstZ_m + window.countZ_m, local[2].last() + 1);
        return x0 < x1 && z0 < z1 ? std::array<int, 4>{x0, x1, z0, z1}
                                  : std::array<int, 4>{0, 0, 0, 0};
    }

    /// The samples of a window in host memory, in the order [a][b] with b fastest.
    using HostWindow = Kokkos::View<double**, Kokkos::LayoutRight, Kokkos::HostSpace>;

    /** @brief The owned samples of a window in an array of zeros, copied to the host.
     * @details The kernel runs in the memory space of the field over the owned cells of the
     * window. The other entries stay zero, so one MPI sum assembles the window, as for the line
     * of E18E19Output.h. The return type is named, because a function with a device lambda
     * must not deduce its return type for CUDA.
     */
    inline HostWindow ownedWindow(EMFieldsType& field, const SampleWindow& window) {
        using ExecutionSpace = typename EMFieldsType::view_type::execution_space;
        Kokkos::View<double**, Kokkos::LayoutRight, typename EMFieldsType::view_type::device_type>
            values("E28 window samples", window.countX_m, window.countZ_m);
        const auto local = field.getLayout().getLocalNDIndex();
        const auto range = ownedRange(window, local);
        const auto view  = field.getView();
        const int g = field.getNghost(), c = window.component_m.component_m;
        const int j      = window.layerY_m - local[1].first() + g;
        const int shiftX = local[0].first() - g, shiftZ = local[2].first() - g;
        const int firstX = window.firstX_m, firstZ = window.firstZ_m;
        if (range[0] < range[1])
            Kokkos::parallel_for(
                "E28 window samples",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<2>>({range[0], range[2]},
                                                                       {range[1], range[3]}),
                KOKKOS_LAMBDA(int i, int k) {
                    values(i - firstX, k - firstZ) = view(i - shiftX, j, k - shiftZ)[c];
                });
        Kokkos::fence();
        return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, values);
    }

    /** @brief The samples of a window on rank zero, in the order [a][b] with b fastest; an
     * empty vector on the other ranks.
     * @details Every sample belongs to the owned cells of one rank, so the sum is exact.
     */
    inline std::vector<double> gatherWindow(EMFieldsType& field, const SampleWindow& window) {
        const auto owned    = ownedWindow(field, window);
        const MPI_Comm comm = field.getLayout().comm;
        int rank            = 0;
        MPI_Comm_rank(comm, &rank);
        std::vector<double> values(rank == 0 ? owned.size() : 0);
        MPI_Reduce(owned.data(), values.data(), static_cast<int>(owned.size()), MPI_DOUBLE, MPI_SUM,
                   0, comm);
        return values;
    }

    /// Refuse values that are not finite, so that a failed run leaves no plausible file.
    template <std::floating_point Value>
    void requireFinite(const std::vector<Value>& values, const std::string& file) {
        for (const Value value : values)
            if (!std::isfinite(value))
                throw std::runtime_error("A value of the E28 file " + file + " is not finite");
    }

    /// The rows of one window in snapshot.csv: component, x, y, z and value.
    inline void writeWindowRows(std::ofstream& file, const SampleWindow& window,
                                const std::vector<double>& values) {
        requireFinite(values, "snapshot.csv");
        const double y = window.place(1, window.layerY_m);
        for (int a = 0; a < window.countX_m; ++a)
            for (int b = 0; b < window.countZ_m; ++b)
                file << window.component_m.name_m << ',' << window.place(0, window.firstX_m + a)
                     << ',' << y << ',' << window.place(2, window.firstZ_m + b) << ','
                     << values[std::size_t(a) * window.countZ_m + b] << '\n';
    }

    /** @brief snapshot.csv: \f$E_x\f$, \f$E_z\f$ and \f$B_y\f$ of the compared window after the
     * solve M, at the time \f$t_{M-1/2} = T\f$ (E28.meas01, E28.meas02).
     * @details The rows follow SAMPLED_COMPONENTS, then a, then b. frames.bin uses the same
     * order.
     */
    inline void writeSnapshot(Solver& solver, const std::array<SampleWindow, 3>& windows,
                              const std::string& directory) {
        std::array<std::vector<double>, 3> values;
        for (std::size_t c = 0; c < windows.size(); ++c)
            values[c] = gatherWindow(fieldOf(solver, windows[c]), windows[c]);
        e18e19::outputDetail::onRoot(
            solver.A_n.getLayout().comm,
            [&] {
                std::ofstream file;
                e18e19::outputDetail::openCsv(file, directory, "snapshot.csv",
                                              "component,x_mm,y_mm,z_mm,value");
                for (std::size_t c = 0; c < windows.size(); ++c)
                    writeWindowRows(file, windows[c], values[c]);
                file.close();
            },
            "E28");
    }

    /// The values of the components FRAME_COMPONENTS in one frame.
    using FrameValues = std::array<std::vector<double>, FRAME_COMPONENTS.size()>;

    /** @brief frames.bin and frames.csv: \f$E_z\f$ and \f$B_y\f$ of the compared window after
     * every solve that is a multiple of FRAME_STRIDE p (E28.typ, saved output).
     * @details frames.bin holds little-endian 32-bit IEEE 754 numbers in the order
     * [frame][component][a][b], with the components and the samples in the order of
     * snapshot.csv. The two components have different numbers of samples along x and z,
     * because each lies at its own place in the cell. Each frame therefore is the window of
     * \f$E_z\f$, followed by the window of \f$B_y\f$. run.json records both shapes
     * (recordFrames()). frames.csv has one row per frame with its index, the completed solve n
     * and the time \f$t_{n-1/2}\f$ of \f$E\f$ and \f$B\f$. frames.bin is flushed before the row,
     * so frames.csv never names a frame that frames.bin does not hold.
     */
    class FrameWriter {
    public:
        FrameWriter(const std::string& directory, MPI_Comm communicator)
            : communicator_m(communicator)
            , table_m(directory, "frames.csv", "frame,step,time", communicator, "E28") {
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    binary_m.exceptions(std::ios::failbit | std::ios::badbit);
                    binary_m.open(std::filesystem::path(directory) / "frames.bin",
                                  std::ios::binary);
                },
                "E28");
        }

        /// Append the frame of the completed solve of the solver.
        void write(Solver& solver, const std::array<SampleWindow, 3>& windows) {
            const long long step = solver.completedSolves();
            const double time    = solver.labelTime(Quantity::Electric, step);
            if (solver.labelTime(Quantity::Magnetic, step) != time)
                throw std::logic_error("E28 frames need E and B at the same time");
            FrameValues values;
            for (std::size_t c = 0; c < values.size(); ++c) {
                const auto& window = windows[FRAME_COMPONENTS[c]];
                values[c]          = gatherWindow(fieldOf(solver, window), window);
            }
            appendFrame(values);
            table_m.row(frames_m++, step, time);
            table_m.flush();
        }

        /// The number of frames written.
        int count() const { return frames_m; }

        void finish() {
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    binary_m.close();
                },
                "E28");
            table_m.finish();
        }

    private:
        /** @brief Write the values of one frame as 32-bit numbers on rank zero and flush
         * frames.bin.
         * @details The check after the conversion also refuses a value beyond the range of a
         * 32-bit number.
         */
        void appendFrame(const FrameValues& values) {
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    for (const auto& component : values) {
                        const std::vector<float> single(component.begin(), component.end());
                        requireFinite(single, "frames.bin");
                        binary_m.write(reinterpret_cast<const char*>(single.data()),
                                       static_cast<std::streamsize>(single.size() * sizeof(float)));
                    }
                    binary_m.flush();
                },
                "E28");
        }

        MPI_Comm communicator_m;
        RootTable table_m;
        std::ofstream binary_m;
        int frames_m = 0;
    };

    /** @brief The writer of \f$E\f$ and \f$B\f$ of the whole box at T on the levels
     * WHOLE_BOX_LEVELS, in the folder WHOLE_BOX_NAME; none on the other levels.
     * @details FieldOutput names the files WHOLE_BOX_NAME-M.pvti, with one .vti file per rank,
     * and WHOLE_BOX_NAME.pvti.series. The geometry has the physical lower corner of the box as
     * its origin and no scale, so the places are in millimeters and the values in the
     * normalized units, as in snapshot.csv.
     */
    inline std::unique_ptr<output::FieldOutput> wholeBoxWriter(
        const std::string& directory, const simulation::ChdrCartesianGridSettings& grid,
        const RunPlan& plan, MPI_Comm communicator) {
        if (!savesWholeBox(plan.level_m))
            return nullptr;
        const auto& box = plan.case_m.box_m;
        return std::make_unique<output::FieldOutput>(
            std::filesystem::path(directory) / WHOLE_BOX_NAME,
            output::OutputGeometry{
                grid.cells_m, {box.x_m[0], box.y_m[0], box.z_m[0]}, grid.spacing_m},
            communicator, WHOLE_BOX_NAME, true);
    }

    /// The series file of the whole box under `effective.whole_box`, relative to the run.
    inline void recordWholeBox(conduit_cpp::Node& effective) {
        effective["whole_box"] =
            std::string(WHOLE_BOX_NAME) + "/" + WHOLE_BOX_NAME + ".pvti.series";
    }

    /// Write \f$E^{M-1/2}\f$ and \f$B^{M-1/2}\f$ of the whole box and the series file.
    inline void writeWholeBox(output::FieldOutput& writer, Solver& solver) {
        const long long step = solver.completedSolves();
        const std::array fields{
            output::VectorFieldSnapshot{"E", solver.electricField(), Quantity::Electric, 1.0},
            output::VectorFieldSnapshot{"B", solver.magneticField(), Quantity::Magnetic, 1.0}};
        writer.writeFrame(
            {static_cast<int>(step), solver.labelTime(Quantity::Electric, step), solver.getDt()},
            solver.levelContract(), fields);
        writer.writeSeries();
    }

    /// The case, the scales, the bunch and \f$\varepsilon_r\f$ under `effective`, lengths in
    /// millimeters.
    inline void recordCase(conduit_cpp::Node& effective, const input::UnitSystem& units,
                           const RunPlan& plan) {
        effective["case"]                      = plan.case_m.name_m;
        effective["units/length_m"]            = units.lengthFactor();
        effective["units/charge_density_C_m3"] = units.chargeDensityFactor();
        effective["bunch/gamma"]               = plan.bunch_m.gamma_m;
        effective["bunch/sigma_perp"]          = plan.bunch_m.sigmaPerp_m;
        effective["bunch/sigma_z"]             = plan.bunch_m.sigmaZ_m;
        effective["bunch/charge_C"]            = plan.bunch_m.charge_m * units.chargeFactor();
        effective["bunch/a"]                   = plan.gap_m;
        effective["epsilon_r"]                 = plan.epsilonR_m;
    }

    /** @brief M, \f$h_t/h_\mathrm{max}\f$ and the largest error estimate of the integrals of
     * the start under `effective` (E28.typ, saved output).
     */
    inline void recordRunKeys(conduit_cpp::Node& effective, const Solver& solver,
                              const RunPlan& plan, int lastSolve, double integralError) {
        effective["run/last_step"]        = lastSolve;
        effective["run/safety_factor"]    = solver.getDt() / solver.maxStableTimeStep();
        effective["run/end_time"]         = endTime(plan.bunch_m.beta_m);
        effective["start/integral_error"] = integralError;
        effective["start/period"]         = START_PERIOD;
    }

    /** @brief The layout of frames.bin under `effective.frames`: the stride, the number of
     * frames, the number of values in a frame and, for each component, the numbers of samples
     * along x and z and the index of its first value in a frame.
     * @details The keys of run.json do not keep their order, so the index gives the order of
     * the components.
     */
    inline void recordFrames(conduit_cpp::Node& effective,
                             const std::array<SampleWindow, 3>& windows, int stride, int count) {
        effective["frames/file"]   = std::string("frames.bin");
        effective["frames/stride"] = stride;
        effective["frames/count"]  = count;
        int first                  = 0;
        for (int index : FRAME_COMPONENTS) {
            const auto& window     = windows[index];
            const std::string path = std::string("frames/components/") + window.component_m.name_m;
            effective[path + "/count_x"]     = window.countX_m;
            effective[path + "/count_z"]     = window.countZ_m;
            effective[path + "/first_value"] = first;
            first += window.countX_m * window.countZ_m;
        }
        effective["frames/values_per_frame"] = first;
    }
}  // namespace chdr::experiments::e28
