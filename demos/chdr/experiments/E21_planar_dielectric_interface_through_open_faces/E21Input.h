/** @file E21Input.h
 * @brief Cases, mesh levels and step indices of E21.typ.
 */
#pragma once

#include <cmath>
#include <mpi.h>
#include <stdexcept>
#include <string>

#include "core/base/LevelContract.h"
#include "core/input/RunInput.h"

namespace chdr::experiments::e21 {
    /// Reject a partitioned box before allocating the two single-rank simulations.
    inline void requireSingleRank(MPI_Comm communicator) {
        int ranks = 0;
        MPI_Comm_size(communicator, &ranks);
        if (ranks != 1)
            throw std::invalid_argument("E21 requires exactly one MPI rank");
    }

    /// Read the three prescribed refinement levels without converting strings to numbers.
    inline int cellsPerW(const input::ChdrYamlRunInput& request) {
        if (!request.parameters_m.has_path("cells_per_w"))
            throw std::invalid_argument("E21 requires parameters.cells_per_w");
        const auto node = request.parameters_m["cells_per_w"];
        if (!node.dtype().is_number() || node.number_of_elements() != 1)
            throw std::invalid_argument("E21 cells_per_w must be a numeric scalar");
        const double value = node.to_float64();
        for (int allowed : {8, 12, 18})
            if (value == allowed)
                return allowed;
        throw std::invalid_argument("E21 cells_per_w must be 8, 12 or 18");
    }

    /** @brief Check the options of the plane output for a video.
     * @details E21.typ, "Additional output for a video", fixes the saved steps as step zero,
     * a cadence and the last compared step. The input may therefore only switch the
     * output on and change the cadence.
     */
    inline void validateMoviePlane(const input::ChdrYamlRunInput& request) {
        if (!request.observations_m.contains("movie_plane"))
            return;
        const auto& movie = request.observations_m.at("movie_plane");
        if (movie.first_m || movie.last_m || movie.includeFinal_m
            || (movie.every_m && *movie.every_m <= 0))
            throw std::invalid_argument("E21 movie_plane accepts enabled and a positive every");
    }

    /// Keep every case parameter and observation fixed by the accepted specification.
    inline void validateInput(const input::ChdrYamlRunInput& request) {
        if ((request.caseName_m != "E21" && request.caseName_m != "E21-M"
             && request.caseName_m != "E21-V")
            || request.units_m.system_m != "normalized" || request.outputDirectory_m.empty()
            || request.duration_m)
            throw std::invalid_argument("E21 requires its named case, normalized units and output");
        try {
            input::validateParameters(request, {"cells_per_w"});
            input::validateObservationNames(request, {"movie_plane"});
        } catch (const std::invalid_argument& error) {
            throw std::invalid_argument(std::string("E21 input: ") + error.what());
        }
        validateMoviePlane(request);
        cellsPerW(request);
    }

    /** @brief Store the observation indices derived from the actual solver time step.
     * @details E21.typ prescribes every step through the late observation and every
     * sixteenth step thereafter. The last step of the long run is a multiple of sixteen.
     */
    struct StepSchedule {
        int comparisonSteps_m, observation20Steps_m, lateSteps_m, finalSteps_m;

        /// Select energies by their step index, including the loaded state at step zero.
        bool selectsEnergy(int step) const { return step <= lateSteps_m || step % 16 == 0; }
    };

    /** @brief Select the first R2 sample at or after a physical observation time.
     * @details Invert the constructed LevelContract label. For the R2 convention of
     * E21.typ this gives \f$\lceil T/h_t+1/2\rceil\f$. The solver supplies both the
     * time step and the time origin, so the schedule contains no duplicate time placement.
     */
    template <class Solver>
    int firstFieldStep(const Solver& solver, double target) {
        return static_cast<int>(
            std::ceil((target - solver.labelTime(Quantity::Electric, 0)) / solver.getDt()));
    }

    /// Resolve all prescribed targets after construction and check an explicit final step.
    template <class Solver>
    StepSchedule stepSchedule(const input::ChdrYamlRunInput& request, const Solver& solver) {
        StepSchedule result{firstFieldStep(solver, 6.5), firstFieldStep(solver, 20.0),
                            firstFieldStep(solver, 40.0), 0};
        result.finalSteps_m =
            request.caseName_m == "E21" && cellsPerW(request) == 8 ? 100000 : result.lateSteps_m;
        if (request.steps_m && *request.steps_m != result.finalSteps_m)
            throw std::invalid_argument("E21 run.steps must equal its prescribed final step");
        return result;
    }
}  // namespace chdr::experiments::e21
