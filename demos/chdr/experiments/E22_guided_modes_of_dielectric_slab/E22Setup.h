/** @file E22Setup.h
 * @brief Validate E22 inputs and select its prescribed observation steps.
 */
#pragma once

#include <cmath>
#include <stdexcept>
#include <string>

#include "core/input/RunInput.h"
#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Setup.h"

namespace chdr::experiments::e22 {
    using Simulation        = e18e19::Simulation;
    using Solver            = Simulation::Solver;
    constexpr int LongSteps = 1000000;

    /// Read the mode label before allocating fields. Mode checks the six allowed names.
    inline std::string modeName(const input::ChdrYamlRunInput& request) {
        if (request.parameters_m.has_path("mode")) {
            const auto mode = request.parameters_m["mode"];
            if (mode.dtype().is_string())
                return mode.as_string();
        }
        throw std::invalid_argument("E22 requires a string parameter mode");
    }

    /// E22 accepts its full prescribed short run or the million-step run on the coarsest mesh.
    inline int validateInput(const input::ChdrYamlRunInput& request) {
        input::validateParameters(request, {"cells_per_period", "mode"});
        input::validateObservationNames(request, {});
        if (request.caseName_m != "E22" || request.units_m.system_m != "normalized"
            || request.outputDirectory_m.empty() || request.duration_m)
            throw std::invalid_argument("E22 requires its named case, normalized units and output");
        const int cells = e18e19::cellsPerPeriod(request, "E22");
        if (request.steps_m == LongSteps && cells != 24)
            throw std::invalid_argument("E22 long runs require 24 cells per period");
        return cells;
    }

    /** @brief Find the first observation whose reconstructed field time reaches 30.
     * @details Invert the constructed LevelContract through labelTime(). The selected
     * index is a multiple of the short-run stride, as prescribed in E22.typ.
     * The same dense stride is used to average profiles in the long runs.
     */
    inline int selectedSteps(const input::ChdrYamlRunInput& request, const Solver& solver,
                             int cells) {
        if (request.steps_m == LongSteps)
            return LongSteps;
        const int stride       = cells / 8;
        const double firstTime = solver.labelTime(Quantity::Electric, 0);
        const int steps =
            stride * static_cast<int>(std::ceil((30.0 - firstTime) / (stride * solver.getDt())));
        if (request.steps_m && *request.steps_m != steps)
            throw std::invalid_argument("E22 run.steps must equal its prescribed final step");
        return steps;
    }
}  // namespace chdr::experiments::e22
