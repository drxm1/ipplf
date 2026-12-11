/** @file E28Output.h
 * @brief The files of E28.typ, section "saved output", that E28.meas01 and E28.meas02 need:
 * snapshot.csv, frames.bin and frames.csv, the whole box at T and the keys of run.json, and
 * the gather of a block of samples that planes.bin also uses (E28Planes.h).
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
                  "frames.bin and planes.bin hold little-endian 32-bit IEEE 754 numbers");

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
    /// residuals.csv holds step 0, the solves that are multiples of RESIDUAL_STRIDE p and M.
    inline constexpr int RESIDUAL_STRIDE = 25;
    /// The levels that also save the whole box at T.
    inline constexpr std::array<int, 2> WHOLE_BOX_LEVELS{2, 4};
    /// The folder and the base name of the files of the whole box at T.
    inline constexpr const char* WHOLE_BOX_NAME = "field_T";

    /// True if the level saves the whole box at T.
    inline bool savesWholeBox(int level) {
        return std::find(WHOLE_BOX_LEVELS.begin(), WHOLE_BOX_LEVELS.end(), level)
               != WHOLE_BOX_LEVELS.end();
    }

    /// A component of snapshot.csv, frames.bin or planes.bin: its name, the field that holds it
    /// and its index there.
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

    /** @brief The samples of one component in a block of cells: the cells with the global
     * indices first_m[d] + a_d along the axis d, \f$0 \le a_d <\f$ count_m[d].
     * @details lowerFaces_m are the lower faces of the box, offset_m the place of the sample in
     * its cell in cell widths (LevelContract::positionOffset()). The compared window of
     * E28.meas01 and each array of planes.bin are one cell layer thick.
     */
    struct SampleWindow {
        SampledComponent component_m;
        std::array<int, 3> first_m, count_m;
        std::array<double, 3> lowerFaces_m, spacing_m, offset_m;

        /// The physical place of the sample with the global index along the axis d.
        double place(unsigned d, int index) const {
            return lowerFaces_m[d] + (index + 0.5 + offset_m[d]) * spacing_m[d];
        }

        /// The number of samples.
        std::size_t size() const { return std::size_t(count_m[0]) * count_m[1] * count_m[2]; }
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
        const int layer = static_cast<int>(std::lround(-box.y_m[0] / spacing[1]));
        return {component,
                {x[0], layer, z[0]},
                {x[1] - x[0] + 1, 1, z[1] - z[0] + 1},
                {box.x_m[0], box.y_m[0], box.z_m[0]},
                spacing,
                {offset[0], offset[1], offset[2]}};
    }

    /// Refuse a window that is empty or not inside the box.
    inline void requireInsideBox(const SampleWindow& window, const std::array<int, 3>& cells) {
        for (unsigned d = 0; d < 3; ++d)
            if (window.count_m[d] < 1 || window.first_m[d] < 0
                || window.first_m[d] + window.count_m[d] > cells[d])
                throw std::invalid_argument("An E28 window must lie inside the box");
    }

    /// The numbers of cells of the solver's box.
    inline std::array<int, 3> boxCells(const Solver& solver) {
        const auto domain = solver.A_n.getLayout().getDomain();
        return {int(domain[0].length()), int(domain[1].length()), int(domain[2].length())};
    }

    /// The cell widths of the solver's mesh.
    inline std::array<double, 3> meshSpacing(const Solver& solver) {
        const auto h = solver.A_n.get_mesh().getMeshSpacing();
        return {h[0], h[1], h[2]};
    }

    /// The windows of SAMPLED_COMPONENTS, each checked against the box.
    inline std::array<SampleWindow, 3> sampleWindows(const Solver& solver, const RunPlan& plan) {
        std::array<SampleWindow, 3> windows;
        for (std::size_t c = 0; c < windows.size(); ++c) {
            windows[c] = sampleWindow(plan, meshSpacing(solver), solver.levelContract(),
                                      SAMPLED_COMPONENTS[c]);
            requireInsideBox(windows[c], boxCells(solver));
        }
        return windows;
    }

    /// The reconstructed field of the solver that holds the component of a window.
    inline EMFieldsType& fieldOf(Solver& solver, const SampleWindow& window) {
        return window.component_m.quantity_m == Quantity::Magnetic ? solver.magneticField()
                                                                   : solver.electricField();
    }

    /** @brief The global indices \f$[\mathrm{low}_d, \mathrm{high}_d)\f$ of the window that the
     * rank owns along each axis d; empty along an axis if the rank owns none of the window.
     */
    using IndexRange = std::array<std::array<int, 2>, 3>;
    inline IndexRange ownedRange(const SampleWindow& window, const ippl::NDIndex<3>& local) {
        IndexRange range;
        for (unsigned d = 0; d < 3; ++d)
            range[d] = {std::max(window.first_m[d], local[d].first()),
                        std::min(window.first_m[d] + window.count_m[d], local[d].last() + 1)};
        return range;
    }

    /// True if the range is empty along one axis.
    inline bool isEmpty(const IndexRange& range) {
        return std::any_of(range.begin(), range.end(), [](const auto& r) {
            return r[0] >= r[1];
        });
    }

    /// The samples of a window in host memory, in the order [a][b][c] with c fastest.
    using HostWindow = Kokkos::View<double***, Kokkos::LayoutRight, Kokkos::HostSpace>;

    /** @brief The owned samples of a window in an array of zeros, copied to the host.
     * @details The kernel runs in the execution space of the field over the owned cells of the
     * window. The other entries stay zero, so one MPI sum assembles the window, as for the line
     * of E18E19Output.h. The return type is named, because a function with a device lambda
     * must not deduce its return type for CUDA.
     */
    inline HostWindow ownedWindow(EMFieldsType& field, const SampleWindow& window) {
        using ExecutionSpace = typename EMFieldsType::view_type::execution_space;
        Kokkos::View<double***, Kokkos::LayoutRight, typename EMFieldsType::view_type::device_type>
            values("E28 window samples", window.count_m[0], window.count_m[1], window.count_m[2]);
        const auto local = field.getLayout().getLocalNDIndex();
        const auto range = ownedRange(window, local);
        const auto view  = field.getView();
        const int g = field.getNghost(), c = window.component_m.component_m;
        const Kokkos::Array<int, 3> shift{local[0].first() - g, local[1].first() - g,
                                          local[2].first() - g},
            first{window.first_m[0], window.first_m[1], window.first_m[2]};
        if (!isEmpty(range))
            Kokkos::parallel_for(
                "E28 window samples",
                Kokkos::MDRangePolicy<ExecutionSpace, Kokkos::Rank<3>>(
                    {range[0][0], range[1][0], range[2][0]},
                    {range[0][1], range[1][1], range[2][1]}),
                KOKKOS_LAMBDA(int i, int j, int k) {
                    values(i - first[0], j - first[1], k - first[2]) =
                        view(i - shift[0], j - shift[1], k - shift[2])[c];
                });
        Kokkos::fence();
        return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, values);
    }

    /** @brief The samples of a window on rank zero, in the order [a][b][c] with c fastest; an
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
        std::size_t n = 0;
        for (int a = 0; a < window.count_m[0]; ++a)
            for (int b = 0; b < window.count_m[1]; ++b)
                for (int c = 0; c < window.count_m[2]; ++c)
                    file << window.component_m.name_m << ','
                         << window.place(0, window.first_m[0] + a) << ','
                         << window.place(1, window.first_m[1] + b) << ','
                         << window.place(2, window.first_m[2] + c) << ',' << values[n++] << '\n';
    }

    /** @brief Append the values to a binary file as 32-bit numbers.
     * @details The check after the conversion refuses a value that is not finite, also one
     * beyond the range of a 32-bit number.
     */
    inline void appendFloats(std::ofstream& file, const std::vector<double>& values,
                             const std::string& name) {
        const std::vector<float> single(values.begin(), values.end());
        requireFinite(single, name);
        file.write(reinterpret_cast<const char*>(single.data()),
                   static_cast<std::streamsize>(single.size() * sizeof(float)));
    }

    /// Open a binary file on rank zero; a failure reaches every rank.
    inline void openBinaryOnRoot(std::ofstream& file, const std::filesystem::path& path,
                                 MPI_Comm communicator) {
        e18e19::outputDetail::onRoot(
            communicator,
            [&] {
                file.exceptions(std::ios::failbit | std::ios::badbit);
                file.open(path, std::ios::binary);
            },
            "E28");
    }

    /// Close a file on rank zero; a failure reaches every rank.
    inline void closeOnRoot(std::ofstream& file, MPI_Comm communicator) {
        e18e19::outputDetail::onRoot(
            communicator,
            [&] {
                file.close();
            },
            "E28");
    }

    /** @brief snapshot.csv: \f$E_x\f$, \f$E_z\f$ and \f$B_y\f$ of the compared window after the
     * solve M, at the time \f$t_{M-1/2} = T\f$ (E28.meas01, E28.meas02).
     * @details The rows follow SAMPLED_COMPONENTS, then the index along x, then the index along
     * z. frames.bin uses the same order.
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

    /** @brief The time of \f$E\f$ and \f$B\f$ after the completed solve n, \f$t_{n-1/2}\f$;
     * refuse a solver whose \f$E\f$ and \f$B\f$ have different times (LevelContract).
     */
    inline double commonTime(const Solver& solver) {
        const long long step = solver.completedSolves();
        const double time    = solver.labelTime(Quantity::Electric, step);
        if (solver.labelTime(Quantity::Magnetic, step) != time)
            throw std::logic_error("E28 frames and planes need E and B at the same time");
        return time;
    }

    /// The values of the components FRAME_COMPONENTS in one frame.
    using FrameValues = std::array<std::vector<double>, FRAME_COMPONENTS.size()>;

    /** @brief frames.bin and frames.csv: \f$E_z\f$ and \f$B_y\f$ of the compared window after
     * every solve that is a multiple of FRAME_STRIDE p (E28.typ, saved output).
     * @details frames.bin holds little-endian 32-bit IEEE 754 numbers in the order
     * [frame][component][i][k], with the components and the samples in the order of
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
            openBinaryOnRoot(binary_m, std::filesystem::path(directory) / "frames.bin",
                             communicator_m);
        }

        /// Append the frame of the completed solve of the solver.
        void write(Solver& solver, const std::array<SampleWindow, 3>& windows) {
            const long long step = solver.completedSolves();
            const double time    = commonTime(solver);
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
            closeOnRoot(binary_m, communicator_m);
            table_m.finish();
        }

    private:
        /// Write the values of one frame as 32-bit numbers on rank zero and flush frames.bin.
        void appendFrame(const FrameValues& values) {
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    for (const auto& component : values)
                        appendFloats(binary_m, component, "frames.bin");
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
            effective[path + "/count_x"]     = window.count_m[0];
            effective[path + "/count_z"]     = window.count_m[2];
            effective[path + "/first_value"] = first;
            first += static_cast<int>(window.size());
        }
        effective["frames/values_per_frame"] = first;
    }
}  // namespace chdr::experiments::e28
