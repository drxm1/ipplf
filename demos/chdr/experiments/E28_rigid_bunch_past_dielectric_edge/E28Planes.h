/** @file E28Planes.h
 * @brief planes.bin and planes.json of E28.typ, section "saved output": all six components of
 * \f$E^{M-1/2}\f$ and \f$B^{M-1/2}\f$ in whole cell layers of the box, for figures and later
 * analysis, not for a measurement.
 * @details planes.bin holds one array for each layer of PLANE_LAYERS and each component of
 * PLANE_COMPONENTS, in this order, as little-endian 32-bit IEEE 754 numbers. Each array spans
 * all cells of the box along the two axes in the layer, with the later axis fastest.
 * planes.json lists the arrays with their shapes and the places of their samples, which come
 * from the LevelContract of the solver.
 */
#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Output.h"

namespace chdr::experiments::e28 {
    /// A whole cell layer: the axis across it and the place of its lower cell faces in mm.
    struct PlaneLayer {
        unsigned axis_m;
        double lowerFace_m;
    };

    /// The layers of E28.typ: y = 0, 4, 8, 16, 32 mm, x = -8, -2, 1 mm, z = 36, 48, 60 mm.
    inline constexpr std::array<PlaneLayer, 11> PLANE_LAYERS{{{1, 0.0},
                                                              {1, 4.0},
                                                              {1, 8.0},
                                                              {1, 16.0},
                                                              {1, 32.0},
                                                              {0, -8.0},
                                                              {0, -2.0},
                                                              {0, 1.0},
                                                              {2, 36.0},
                                                              {2, 48.0},
                                                              {2, 60.0}}};

    /// All six components of \f$E\f$ and \f$B\f$.
    inline constexpr std::array<SampledComponent, 6> PLANE_COMPONENTS{
        {{"Ex", Quantity::Electric, 0},
         {"Ey", Quantity::Electric, 1},
         {"Ez", Quantity::Electric, 2},
         {"Bx", Quantity::Magnetic, 0},
         {"By", Quantity::Magnetic, 1},
         {"Bz", Quantity::Magnetic, 2}}};

    /// The names of the axes in planes.json.
    inline constexpr std::array<const char*, 3> AXIS_NAMES{"x", "y", "z"};

    /// One array of planes.bin: its layer and the samples of its component.
    struct PlaneArray {
        PlaneLayer layer_m;
        SampleWindow window_m;
    };

    /** @brief The index of the cell layer whose lower faces lie at the place; refuse a place
     * that is not on cell faces.
     * @details A place within \f$10^{-9}\f$ cell widths of a cell face counts as on it.
     */
    inline int layerIndex(double lowerFace, double spacing, double place) {
        const double cells = (place - lowerFace) / spacing;
        const double index = std::round(cells);
        if (!std::isfinite(cells) || std::abs(cells - index) > 1e-9)
            throw std::invalid_argument("An E28 plane must lie on cell faces");
        return static_cast<int>(index);
    }

    /// The samples of one component in one layer: all cells of the box along the other axes.
    inline SampleWindow planeWindow(const RunPlan& plan, const std::array<int, 3>& cells,
                                    const std::array<double, 3>& spacing,
                                    const LevelContract& contract,
                                    const SampledComponent& component, const PlaneLayer& layer) {
        const auto& box = plan.case_m.box_m;
        const std::array<double, 3> lower{box.x_m[0], box.y_m[0], box.z_m[0]};
        const auto offset = contract.positionOffset(component.quantity_m, component.component_m);
        SampleWindow window{component, {0, 0, 0}, cells, lower, spacing, {}};
        window.offset_m   = {offset[0], offset[1], offset[2]};
        const unsigned d  = layer.axis_m;
        window.first_m[d] = layerIndex(lower[d], spacing[d], layer.lowerFace_m);
        window.count_m[d] = 1;
        return window;
    }

    /// The arrays of planes.bin in the order of the file, each checked against the box.
    inline std::vector<PlaneArray> planeArrays(const std::array<int, 3>& cells,
                                               const std::array<double, 3>& spacing,
                                               const RunPlan& plan, const LevelContract& contract) {
        std::vector<PlaneArray> arrays;
        for (const auto& layer : PLANE_LAYERS)
            for (const auto& component : PLANE_COMPONENTS) {
                arrays.push_back(
                    {layer, planeWindow(plan, cells, spacing, contract, component, layer)});
                requireInsideBox(arrays.back().window_m, cells);
            }
        return arrays;
    }

    /** @brief The entry of one array in planes.json: the component, the layer, the shape and
     * the places of the samples in mm.
     * @details first_place_mm is the place of the first sample along each axis of the array,
     * spacing_mm the distance of two samples, place_across_mm the place of all samples along
     * the axis across the layer.
     */
    inline nlohmann::ordered_json planeEntry(const PlaneArray& array, std::size_t firstValue) {
        const auto& window    = array.window_m;
        const unsigned across = array.layer_m.axis_m;
        nlohmann::ordered_json entry{
            {"component", window.component_m.name_m},
            {"axis_across", AXIS_NAMES[across]},
            {"lower_face_mm", array.layer_m.lowerFace_m},
            {"layer_index", window.first_m[across]},
            {"place_across_mm", window.place(across, window.first_m[across])},
            {"first_value", firstValue}};
        for (unsigned d = 0; d < 3; ++d)
            if (d != across) {
                entry["axes"].push_back(AXIS_NAMES[d]);
                entry["shape"].push_back(window.count_m[d]);
                entry["first_place_mm"].push_back(window.place(d, window.first_m[d]));
                entry["spacing_mm"].push_back(window.spacing_m[d]);
            }
        return entry;
    }

    /** @brief planes.json: the file, the format, the solve, the time in the normalized units of
     * the solver, and the arrays in file order.
     * @details Each array is row-major: the second of its axes is the fastest index.
     */
    inline nlohmann::ordered_json planesJson(const std::vector<PlaneArray>& arrays, long long step,
                                             double time) {
        nlohmann::ordered_json json{{"file", "planes.bin"},
                                    {"format", "float32, little-endian, row-major"},
                                    {"step", step},
                                    {"time", time},
                                    {"arrays", nlohmann::ordered_json::array()}};
        std::size_t first = 0;
        for (const auto& array : arrays) {
            json["arrays"].push_back(planeEntry(array, first));
            first += array.window_m.size();
        }
        return json;
    }

    /// Write a text file and close it, so that a failed write throws; called on rank zero.
    inline void writeText(const std::filesystem::path& path, const std::string& text) {
        std::ofstream file;
        file.exceptions(std::ios::failbit | std::ios::badbit);
        file.open(path);
        file << text << '\n';
        file.close();
    }

    /// planes.bin: the arrays in file order. Rank zero holds one gathered array at a time.
    inline void writePlanesBinary(Solver& solver, const std::vector<PlaneArray>& arrays,
                                  const std::filesystem::path& path) {
        const MPI_Comm comm = solver.A_n.getLayout().comm;
        std::ofstream binary;
        openBinaryOnRoot(binary, path, comm);
        for (const auto& array : arrays) {
            const auto values = gatherWindow(fieldOf(solver, array.window_m), array.window_m);
            e18e19::outputDetail::onRoot(
                comm,
                [&] {
                    appendFloats(binary, values, "planes.bin");
                },
                "E28");
        }
        closeOnRoot(binary, comm);
    }

    /** @brief Write planes.bin and planes.json after the solve M, at the time
     * \f$t_{M-1/2} = T\f$ of \f$E\f$ and \f$B\f$.
     */
    inline void writePlanes(Solver& solver, const std::vector<PlaneArray>& arrays,
                            const std::string& directory) {
        const double time = commonTime(solver);
        const auto path   = std::filesystem::path(directory);
        writePlanesBinary(solver, arrays, path / "planes.bin");
        e18e19::outputDetail::onRoot(
            solver.A_n.getLayout().comm,
            [&] {
                writeText(path / "planes.json",
                          planesJson(arrays, solver.completedSolves(), time).dump(2));
            },
            "E28");
    }
}  // namespace chdr::experiments::e28
