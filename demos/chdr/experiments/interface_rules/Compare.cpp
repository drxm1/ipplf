/** @file Compare.cpp
 * @brief Native staggered electric and magnetic samples of a driven periodic box.
 */
#include <chrono>
#include <iostream>
#include <nlohmann/json.hpp>

#include "core/solver/BoxSetup.h"
#include "experiments/interface_rules/ExactPulse.h"
#include "experiments/interface_rules/InterfaceUpdate.h"

namespace chdr::interface {
    using Json     = nlohmann::json;
    using Solver   = ChdrSolver<StandardSolverPeriodic>;
    using Clock    = std::chrono::steady_clock;
    using Position = std::array<double, 3>;

    Shape counts(const Json& input) {
        auto lengths   = input.at("box").get<Position>();
        const double n = input.at("cells_per_unit");
        Shape shape;
        for (int d = 0; d < 3; ++d) {
            shape[d] = std::lround(n * lengths[d]);
            if (shape[d] < 8 || std::abs(shape[d] - n * lengths[d]) > 1e-10)
                throw std::runtime_error("Invalid box or spacing");
        }
        return shape;
    }
    /// Keep the unmodified O1-VS update as a control on the same center values.
    std::unique_ptr<Solver> makeSolver(ChDRFieldContainer& fields, const Json& input,
                                       std::istream& materialFile, bool stock) {
        auto op = std::make_unique<InterfaceUpdate>(materialFile, fields.getJ(), counts(input));
        if (!stock)
            return std::make_unique<Solver>(fields.getJ(), fields.getE(), fields.getB(),
                                            std::move(op));
        material::MaterialOwner owner(fields.getMesh(), fields.getFL(), op->centers());
        return std::make_unique<Solver>(fields.getJ(), fields.getE(), fields.getB(),
                                        EBReconstructionConvention::R2,
                                        SpatialDiscretization::Staggered, owner,
                                        FormulationParameters{MaterialFormulation::O1VS, 1.});
    }

    /** @brief Prescribed current on the native mesh [meep136YeeLattice, meep2026StepSrc].
     * @details The physical origin is the central scalar sample. Each current component
     * uses its own LevelContract offset. In the optional longitudinal check, accumulate
     * the charge from the backward divergence, so the two source labels satisfy the
     * continuity equation [christlieb2024GaugeConserving, Eqs. (25)-(29)].
     */
    struct Pulse {
        int component_m, first_m, last_m;
        double center_m, width_m, h_m;
        std::vector<double> profile_m;

        Pulse(const Json& input, const Solver& solver) {
            const auto& s   = input.at("source");
            component_m     = s.value("longitudinal", false) ? 0 : 1;
            center_m        = s.at("pulse_center");
            width_m         = s.at("pulse_width");
            h_m             = 1. / input.at("cells_per_unit").get<int>();
            const double x0 = s.at("center_x"), w = s.at("half_width");
            const int nx = counts(input)[0];
            const double offset =
                solver.levelContract().positionOffset(Quantity::Current, component_m)[0];
            first_m = nx;
            last_m  = 0;
            profile_m.resize(nx);
            for (int i = 0; i < nx; ++i) {
                const double r = ((i - nx / 2 + offset) * h_m - x0) / w;
                if (std::abs(r) >= 1)
                    continue;
                profile_m[i] = std::pow(std::cos(Kokkos::numbers::pi * r / 2), 4);
                first_m      = std::min(first_m, i);
                last_m       = i + 1;
            }
            if (first_m < 1 || last_m >= nx || first_m >= last_m)
                throw std::runtime_error("Unresolved or wrapped source");
        }

        void write(Solver& solver) const {
            const double t       = solver.labelTime(Quantity::Current, solver.completedSolves());
            const double u       = (t - center_m) / width_m;
            const double drive   = -u * std::exp(-0.5 * u * u);
            const double courant = solver.getDt() / h_m;
            auto& field          = solver.sourceField();
            const auto j         = field.getView();
            const int g = field.getNghost(), c = component_m;
            const int ny = j.extent(1) - g, nz = j.extent(2) - g;
            const auto* profile = profile_m.data();
            Kokkos::parallel_for(
                "Plane current", material::Policy({first_m + g, g, g}, {last_m + g + 1, ny, nz}),
                KOKKOS_LAMBDA(int i, int y, int z) {
                    j(i, y, z)[c + 1] = drive * profile[i - g];
                    if (c == 0)
                        j(i, y, z)[0] -= courant * drive * (profile[i - g] - profile[i - g - 1]);
                });
        }
    };

    /// A line of consecutive native samples. Both endpoints belong to the line.
    struct Receiver {
        Shape low_m, high_m;
        bool magnetic_m;
        int component_m;
        Receiver(const Json& item, Shape shape)
            : low_m(item.at("low").get<Shape>())
            , high_m(item.at("high").get<Shape>()) {
            std::string channel = item.at("component");
            magnetic_m          = channel.at(0) == 'H';
            component_m         = channel.at(1) - 'x';
            if (component_m < 0 || component_m >= 3 || (!magnetic_m && channel.at(0) != 'E'))
                throw std::runtime_error("Unknown receiver component");
            for (unsigned d = 0; d < 3; ++d)
                if (low_m[d] < 0 || high_m[d] < low_m[d] || high_m[d] >= shape[d])
                    throw std::runtime_error("Receiver outside the box");
        }

        void sample(EMFieldsType& field, std::vector<double>& samples) const {
            const auto view = field.getView();
            const auto g    = field.getNghost();
            for (int i = low_m[0]; i <= high_m[0]; ++i)
                for (int j = low_m[1]; j <= high_m[1]; ++j)
                    for (int k = low_m[2]; k <= high_m[2]; ++k) {
                        const double value = view(i + g, j + g, k + g)[component_m];
                        if (!std::isfinite(value))
                            throw std::runtime_error("Nonfinite receiver sample");
                        samples.push_back(value);
                    }
        }
    };

    /// Save the native electric and unaveraged magnetic channels without interpolation.
    struct Record {
        std::vector<Receiver> receivers_m;
        std::vector<double> samples_m;
        EMFieldsType raw_m;
        bool magnetic_m  = false;
        double seconds_m = 0;
        Record(const Json& input, ChDRFieldContainer& fields) {
            for (auto& r : input.at("receivers")) {
                receivers_m.emplace_back(r, counts(input));
                magnetic_m |= receivers_m.back().magnetic_m;
            }
            if (magnetic_m)
                raw_m.initialize(fields.getMesh(), fields.getFL());
        }

        void run(Solver& solver, const Json& input) {
            Pulse source(input, solver);
            const int steps = input.at("steps");
            if (steps <= 0 || input.at("record").size() != static_cast<unsigned>(steps))
                throw std::runtime_error("Expect every step");
            for (int m = 1; m <= steps; ++m) {
                if (input.at("record").at(m - 1) != m)
                    throw std::runtime_error("Nonconsecutive steps");
                source.write(solver);
                Kokkos::fence();
                const auto start = Clock::now();
                solver.solve();
                Kokkos::fence();
                seconds_m += std::chrono::duration<double>(Clock::now() - start).count();
                if (magnetic_m)
                    solver.computeRawMagneticField(raw_m);
                Kokkos::fence();
                for (const auto& r : receivers_m)
                    r.sample(r.magnetic_m ? raw_m : solver.electricField(), samples_m);
            }
        }

        void save(const std::string& file, const Solver& solver) {
            std::ofstream out(file, std::ios::binary);
            out.write(reinterpret_cast<const char*>(samples_m.data()),
                      samples_m.size() * sizeof(double));
            if (!out)
                throw std::runtime_error("Cannot write receiver file");
            const auto n = solver.completedSolves();
            Json info    = {{"dt", solver.getDt()},
                            {"bound", solver.maxStableTimeStep()},
                            {"electric_time", solver.labelTime(Quantity::Electric, n)},
                            {"magnetic_time", solver.labelTime(Quantity::RawMagnetic, n)},
                            {"steps", n},
                            {"solve_seconds", seconds_m},
                            {"threads", Kokkos::DefaultExecutionSpace().concurrency()}};
            std::ofstream metadata(file + ".json");
            metadata << info.dump(1) << '\n';
            if (!metadata)
                throw std::runtime_error("Cannot write measurement metadata");
        }
    };

    /// Refuse an unsafe common step before writing the first source sample.
    void compare(char** argv) {
        if (ippl::Comm->size() != 1)
            throw std::runtime_error("Use one MPI rank");
        const auto input = Json::parse(std::ifstream(argv[1]));
        std::ifstream materialFile(argv[2], std::ios::binary);
        auto fields = makeBoxFieldContainer(counts(input), input.at("box").get<Position>());
        initializeFieldStorage(fields);
        const std::string method = argv[3];
        if (method != "stock" && method != "prepared")
            throw std::runtime_error("Unknown material rule");
        auto solver = makeSolver(fields, input, materialFile, method == "stock");
        solver->initialize();
        const double dt = input.at("courant").get<double>() / input.at("cells_per_unit").get<int>();
        if (!(dt > 0 && dt < solver->maxStableTimeStep()))
            throw std::runtime_error("Requested step outside the certified interval");
        solver->setSafetyFactor(dt / solver->maxStableTimeStep());
        if (input.at("body").at("kind") == "cosine") {
            exactPulse(*solver, input, argv[4]);
            return;
        }
        Record record(input, fields);
        record.run(*solver, input);
        record.save(argv[4], *solver);
    }
}  // namespace chdr::interface

int main(int argc, char** argv) {
    ippl::initialize(argc, argv);
    int result = 0;
    try {
        if (argc != 5)
            throw std::runtime_error("Expected case.json coefficients stock|prepared output");
        chdr::interface::compare(argv);
    } catch (const IpplException& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        result = 1;
    }
    ippl::finalize();
    return result;
}
