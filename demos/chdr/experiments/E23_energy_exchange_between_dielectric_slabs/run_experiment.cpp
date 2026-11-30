/** @file run_experiment.cpp
 * @brief Measure the exchange of field energy between two finite dielectric slabs.
 */
#include <array>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

#include "core/input/Application.h"
#include "core/output/RunRecord.h"
#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Output.h"
#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Setup.h"
#include "experiments/E22_guided_modes_of_dielectric_slab/E22Mode.h"
#include "experiments/E23_energy_exchange_between_dielectric_slabs/E23Measurements.h"
#include "experiments/E23_energy_exchange_between_dielectric_slabs/E23Mode.h"
#include "experiments/E23_energy_exchange_between_dielectric_slabs/E23MoviePlane.h"

namespace chdr::experiments::e23 {
    using Simulation = e18e19::Simulation;
    using Solver     = Simulation::Solver;
    namespace csv    = e18e19::outputDetail;

    struct Configuration {
        bool tm_m;
        int order_m, cells_m;
        double gap_m;
    };

    /// Read the gap in twelfths of the tangential period to identify aligned interfaces exactly.
    inline double gapWidth(const conduit_cpp::Node& parameters, int order) {
        if (parameters.has_path("gap_twelfths")) {
            const auto gap = parameters["gap_twelfths"];
            if (gap.dtype().is_number() && gap.number_of_elements() == 1) {
                for (const int width : {1, 3, 6, 24})
                    if (gap.to_float64() == width && (width == 24) == (order == 2))
                        return width / 12.0;
            }
        }
        throw std::invalid_argument(
            "E23 requires gap_twelfths 1, 3 or 6 for order 0, or 24 for order 2");
    }

    /// Validate the prescribed mode pairs and three E22 resolutions before allocating fields.
    inline Configuration configuration(const input::ChdrYamlRunInput& request) {
        input::validateParameters(request, {"mode", "gap_twelfths", "cells_per_period"});
        input::validateObservationNames(request, {"movie_plane"});
        if (request.caseName_m != "E23" || request.units_m.system_m != "normalized"
            || request.outputDirectory_m.empty() || request.duration_m)
            throw std::invalid_argument("E23 requires its named case, normalized units and output");
        const auto& parameters = request.parameters_m;
        if (!parameters.has_path("mode") || !parameters["mode"].dtype().is_string())
            throw std::invalid_argument("E23 requires a mode name");
        const auto mode = parameters["mode"].as_string();
        if (mode != "TE0" && mode != "TE2" && mode != "TM0" && mode != "TM2")
            throw std::invalid_argument("E23 mode must be TE0, TE2, TM0 or TM2");
        const int cells = e18e19::cellsPerPeriod(request, "E23");
        if (cells == 192)
            throw std::invalid_argument("E23 requires 24, 48 or 96 cells per period");
        const int order = mode.back() - '0';
        return {mode[1] == 'M', order, cells, gapWidth(parameters, order)};
    }

    /// Reflect cell centers about the middle of the gap to use the same interval for each slab.
    struct Slabs {
        material::PlanarSlab positive_m;
        KOKKOS_INLINE_FUNCTION bool contains(double x, double y, double z) const {
            return positive_m.contains(x, y, Kokkos::abs(z - e22::BoxLength / 2));
        }
    };

    /// Return the first scheduled R2 observation at or after two complete continuum periods.
    inline int finalStep(const input::ChdrYamlRunInput& request, Solver& solver, int stride,
                         double period) {
        const double first = solver.labelTime(Quantity::Electric, 0);
        const int steps =
            stride * static_cast<int>(std::ceil((2 * period - first) / (stride * solver.getDt())));
        if (request.steps_m && *request.steps_m != steps)
            throw std::invalid_argument("E23 run.steps differs from the two-period observation");
        return steps;
    }

    constexpr std::array Columns = {"time",
                                    "c_even_re",
                                    "c_even_im",
                                    "c_odd_re",
                                    "c_odd_im",
                                    "U",
                                    "U_reference",
                                    "U_positive",
                                    "U_positive_reference",
                                    "U_receiving_slab",
                                    "U_receiving_slab_reference"};

    /// One name list determines the CSV header and the order of the solver measurements.
    inline void openObservations(std::ofstream& file, const std::string& directory) {
        std::string header = "step";
        for (const char* column : Columns)
            header += std::string(",") + column;
        csv::openCsv(file, directory, "observations.csv", header.c_str());
    }

    /// Save vanishing coefficients so the phase analysis can identify an undefined fit.
    inline void writeObservation(std::ofstream& file, const nlohmann::json& sample) {
        file << sample.at("step").get<long long>();
        for (const char* column : Columns) {
            const double value = sample.at(column).get<double>();
            if (!std::isfinite(value))
                throw std::runtime_error(std::string("Nonfinite E23 measurement: ") + column);
            file << ',' << value;
        }
        file << '\n';
    }

    /// Close the observation table collectively before recording the run as complete.
    inline void propagate(Simulation& simulation, const input::ChdrYamlRunInput& request,
                          const Pair& pair, int steps, int stride, MoviePlane& movie) {
        auto& solver    = simulation.solver();
        const auto comm = solver.A_n.getLayout().comm;
        Measurements measurements(solver, simulation.material(), pair);
        std::ofstream file;
        csv::onRoot(
            comm,
            [&] {
                openObservations(file, request.outputDirectory_m);
            },
            "E23");
        simulation.advance(steps, [&](long long step, Solver& state, const auto&) {
            if (step % stride == 0) {
                const auto sample = measurements.sample(step);
                csv::onRoot(
                    comm,
                    [&] {
                        writeObservation(file, sample);
                    },
                    "E23");
            }
            movie.observe(step, state);
        });
        movie.finish();
        csv::onRoot(
            comm,
            [&] {
                file.close();
            },
            "E23");
    }

    /// Record both solved roots and the signed scales used in the loaded potential histories.
    inline void recordMode(conduit_cpp::Node node, const Mode& mode) {
        node["parity"]        = mode.odd_m ? "odd" : "even";
        node["omega"]         = mode.omega_m;
        node["q"]             = mode.q_m;
        node["kappa"]         = mode.kappa_m;
        node["normalization"] = mode.normalization_m;
    }

    /// Save the continuum period and both roots used in the solver histories.
    inline void recordReference(conduit_cpp::Node node, const Configuration& config,
                                const Pair& pair, double period) {
        node["polarization"]   = config.tm_m ? "TM" : "TE";
        node["mode_order"]     = config.order_m;
        node["gap"]            = config.gap_m;
        node["period"]         = period;
        node["box_length"]     = e22::BoxLength;
        node["slab_thickness"] = e22::SlabThickness;
        recordMode(node["even"], pair.even_m);
        recordMode(node["odd"], pair.odd_m);
    }

    /// Publish the E23 reference and cadence alongside the common build, layout and solver record.
    inline void recordRun(Simulation& simulation, const input::ChdrYamlRunInput& request,
                          const simulation::ChdrCartesianGridSettings& grid,
                          const Configuration& config, const Pair& pair, double period, int steps,
                          const MoviePlane& movie) {
        auto description = output::describeRun("chdr-experiment-e23", grid, simulation.solver(),
                                               steps, "E23 energy exchange between two slabs");
        auto& effective  = description.effective_m;
        recordReference(effective["analytic_reference"], config, pair, period);
        effective["observations/every"]             = config.cells_m / 8;
        effective["observations/last_step"]         = steps;
        effective["material/relative_permittivity"] = e22::Epsilon;
        effective["material/slab_cell_count"]       = simulation.material().statistics().marked_m;
        movie.record(description);
        output::writeRunRecord(request.outputDirectory_m, request, description,
                               simulation.solver().A_n.getLayout().comm);
    }

    /// Load the two continuum modes with the existing history loader and advance the full box.
    void run(const input::ChdrYamlRunInput& request) {
        const auto config = configuration(request);
        const Pair pair(config.tm_m, config.order_m, config.gap_m);
        const double period = pair.exchangePeriod();
        const auto grid     = e18e19::makeGrid(config.cells_m, static_cast<int>(e22::BoxLength));
        const double inner  = config.gap_m / 2;
        const material::TwoMaterialMap<Slabs> medium{
            {{2, inner, inner + e22::SlabThickness}}, e22::Epsilon, 1.0};
        Simulation simulation(grid, medium, {.safetyFactor_m = 0.99});
        const int stride = config.cells_m / 8;
        const int steps  = finalStep(request, simulation.solver(), stride, period);
        simulation.load(pair);
        output::prepareRunDirectory(request.outputDirectory_m,
                                    simulation.solver().A_n.getLayout().comm);
        MoviePlane movie(request, simulation.solver(), pair, steps);
        propagate(simulation, request, pair, steps, stride, movie);
        recordRun(simulation, request, grid, config, pair, period, steps, movie);
    }
}  // namespace chdr::experiments::e23

int main(int argc, char** argv) {
    return chdr::input::runApplication(argc, argv, chdr::experiments::e23::run);
}
