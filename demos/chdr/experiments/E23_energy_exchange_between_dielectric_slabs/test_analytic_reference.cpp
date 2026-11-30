/** @file test_analytic_reference.cpp
 * @brief Check the E23 roots, continuum energy, interface limits and device sampler.
 */
#include "Ippl.h"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "core/base/LevelContract.h"
#include "experiments/E23_energy_exchange_between_dielectric_slabs/E23Mode.h"
#include "experiments/E23_energy_exchange_between_dielectric_slabs/E23MoviePlane.h"

namespace {
    using namespace chdr::experiments::e23;
    static_assert(std::is_trivially_copyable_v<Mode>);
    static_assert(std::is_trivially_copyable_v<Pair>);

    /// Keep numerical assertions active in release builds and name the failed relation.
    void expectClose(double actual, double expected, double tolerance, const std::string& name) {
        if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
            throw std::runtime_error("E23 " + name + ": got " + std::to_string(actual)
                                     + ", expected " + std::to_string(expected));
    }

    /// Include the imaginary part in checks of the phase and component conventions.
    void expectClose(Mode::Complex actual, Mode::Complex expected, double tolerance,
                     const std::string& name) {
        expectClose(actual.real(), expected.real(), tolerance, name + " real");
        expectClose(actual.imag(), expected.imag(), tolerance, name + " imaginary");
    }

    /** @brief Integrate smooth field energy independently of the profile antiderivatives.
     * @details Composite eight-point Gauss-Legendre quadrature samples strictly
     * inside each material interval. Interface means therefore do not enter this
     * continuum area integral. Sixteen panels resolve the prescribed profiles.
     */
    template <class Function>
    double integrate(Function function, double lower, double upper) {
        constexpr std::array Nodes{0.1834346424956498, 0.5255324099163290, 0.7966664774136267,
                                   0.9602898564975363};
        constexpr std::array Weights{0.3626837833783620, 0.3137066458778873, 0.2223810344533745,
                                     0.1012285362903763};
        const double width = (upper - lower) / 16;
        double sum         = 0;
        for (int panel = 0; panel < 16; ++panel) {
            const double center = lower + (panel + 0.5) * width;
            for (unsigned index = 0; index < Nodes.size(); ++index)
                sum += Weights[index]
                       * (function(center - width * Nodes[index] / 2)
                          + function(center + width * Nodes[index] / 2));
        }
        return width * sum / 2;
    }

    /// Integrate separate vacuum and dielectric intervals on the positive half-box.
    template <class Function>
    double integrateHalf(const Pair& pair, Function function) {
        const double inner = pair.even_m.gap_m / 2, outer = inner + SlabThickness;
        return integrate(function, 0, inner) + integrate(function, inner, outer)
               + integrate(function, outer, BoxLength / 2);
    }

    /** @brief Integrate E22's physical energy density over one complete x period.
     * @details The integral of the square of a real harmonic is half its complex
     * amplitude norm. Combined with the energy's one-half factor this gives 1/4.
     * E23.typ reuses these fields [chew2014generalizedgauge, Eqs. (5)-(6)].
     */
    double modeEnergyDensity(const Mode& mode, double z) {
        const double epsilon =
            z > mode.gap_m / 2 && z < mode.gap_m / 2 + SlabThickness ? Epsilon : 1;
        double sum = 0;
        for (unsigned component = 0; component < 3; ++component)
            sum += epsilon * Kokkos::norm(mode.fieldAmplitude(true, z, component))
                   + Kokkos::norm(mode.fieldAmplitude(false, z, component));
        return sum / 4;
    }

    /// Evaluate the same physical energy for the exact pair at a chosen relative phase.
    double pairEnergyDensity(const Pair& pair, double z, double relativePhase) {
        const double epsilon =
            z > pair.even_m.gap_m / 2 && z < pair.even_m.gap_m / 2 + SlabThickness ? Epsilon : 1;
        const Mode::Complex phase(std::cos(relativePhase), std::sin(relativePhase));
        double sum = 0;
        for (bool electric : {true, false})
            for (unsigned component = 0; component < 3; ++component) {
                const auto field = pair.even_m.fieldAmplitude(electric, z, component)
                                   + phase * pair.odd_m.fieldAmplitude(electric, z, component);
                sum += (electric ? epsilon : 1) * Kokkos::norm(field);
            }
        return sum / 4;
    }

    /// Check the independently integrated area and the sign chosen for the initial energy.
    void checkEnergy(const Pair& pair) {
        for (const Mode& mode : {pair.even_m, pair.odd_m})
            expectClose(2
                            * integrateHalf(pair,
                                            [&](double z) {
                                                return modeEnergyDensity(mode, z);
                                            }),
                        0.5, 2e-12, "continuum mode energy per transverse length");
        const double initial   = integrateHalf(pair, [&](double z) {
            return pairEnergyDensity(pair, z, 0);
        });
        const double exchanged = integrateHalf(pair, [&](double z) {
            return pairEnergyDensity(pair, z, Kokkos::numbers::pi_v<double>);
        });
        if (initial <= exchanged)
            throw std::runtime_error(
                "E23 relative sign does not maximize initial positive-half energy");
        expectClose(initial + exchanged, 1, 3e-12, "continuum pair energy per transverse length");
    }

    /// Check all limiting tangential fields and the mean of the normal TM electric field.
    void checkInterface(const Mode& mode, double height) {
        constexpr double Distance = 1e-8;
        const double left = height - Distance, right = height + Distance;
        expectClose(mode.profile(left), mode.profile(right), 1e-7, "continuous profile");
        const double leftFlux =
            mode.profileDerivative(left) * (mode.tm_m ? mode.normalInversePermittivity(left) : 1);
        const double rightFlux =
            mode.profileDerivative(right) * (mode.tm_m ? mode.normalInversePermittivity(right) : 1);
        expectClose(leftFlux, rightFlux, 8e-7, "continuous weighted profile derivative");
        for (bool electric : {true, false})
            for (unsigned component : {0u, 1u})
                expectClose(mode.fieldAmplitude(electric, left, component),
                            mode.fieldAmplitude(electric, right, component), 1e-7,
                            "tangential field");
        const auto mean =
            (mode.fieldAmplitude(true, left, 2) + mode.fieldAmplitude(true, right, 2)) / 2;
        expectClose(mode.fieldAmplitude(true, height, 2), mean, 1e-7,
                    "normal electric interface mean");
    }

    /// Reproduce both native-coordinate arithmetic forms used in history loads and measurements.
    void checkNativeInterface(const Mode& mode, double height, int cells) {
        const chdr::LevelContract contract{chdr::EBReconstructionConvention::R2,
                                           chdr::SpatialDiscretization::Staggered};
        const double spacing = 1.0 / cells;
        const int cell = static_cast<int>(std::llround((BoxLength / 2 + height) / spacing)) - 1;
        const double potentialOffset =
            contract.positionOffset(chdr::Quantity::VectorPotential, 2)[2];
        const double electricOffset = contract.positionOffset(chdr::Quantity::Electric, 2)[2];
        const double loaded   = (cell + 0.5) * spacing + potentialOffset * spacing - BoxLength / 2;
        const double measured = (cell + 0.5 + electricOffset) * spacing - BoxLength / 2;
        expectClose(mode.normalInversePermittivity(loaded), (1 + 1 / Epsilon) / 2, 0,
                    "loaded interface mean");
        expectClose(mode.normalInversePermittivity(measured), (1 + 1 / Epsilon) / 2, 0,
                    "measured interface mean");
    }

    /// Differentiate the real potential independently of the analytic field sampler.
    double derivative(const Mode& mode, double z, unsigned component, unsigned direction) {
        constexpr double Step = 1e-6;
        std::array<double, 4> lower{0.137, 0, z, 0.193}, upper = lower;
        lower[direction] -= Step;
        upper[direction] += Step;
        return (mode(upper[0], upper[1], upper[2], upper[3], component + 1)
                - mode(lower[0], lower[1], lower[2], lower[3], component + 1))
               / (2 * Step);
    }

    /** @brief Check the potential identities [chew2014generalizedgauge, Eqs. (5)-(6)].
     * @details Differentiate \f$\mathbf E=-\partial_t\mathbf A\f$ and
     * \f$\mathbf B=\nabla\times\mathbf A\f$ at points within each medium.
     */
    void checkFields(const Mode& mode, double z) {
        for (unsigned component = 0; component < 3; ++component)
            expectClose(mode.field(true, 0.137, 0, z, 0.193, component).real(),
                        -derivative(mode, z, component, 3), 2e-8, "electric potential identity");
        const std::array curl{-derivative(mode, z, 1, 2),
                              derivative(mode, z, 0, 2) - derivative(mode, z, 2, 0),
                              derivative(mode, z, 1, 0)};
        for (unsigned component = 0; component < 3; ++component)
            expectClose(mode.field(false, 0.137, 0, z, 0.193, component).real(), curl[component],
                        2e-8, "magnetic potential identity");
    }

    /// Check the continuum reference throughout its four material interfaces and periodic seam.
    void checkMode(const Mode& mode, double expectedFrequency) {
        expectClose(mode.omega_m, expectedFrequency, 4e-14, "independent mode frequency");
        expectClose(modeCondition(mode.q_m, mode.tm_m, mode.odd_m, mode.gap_m), 0, 8e-13,
                    "root condition");
        expectClose(mode.profile(-BoxLength / 2), mode.profile(BoxLength / 2), 0,
                    "periodic profile");
        expectClose(mode.profileDerivative(-BoxLength / 2), mode.profileDerivative(BoxLength / 2),
                    0, "periodic derivative");
        const double inner = mode.gap_m / 2, outer = inner + SlabThickness;
        for (double height : {-outer, -inner, inner, outer}) {
            checkInterface(mode, height);
            for (int cells : {24, 48, 96})
                checkNativeInterface(mode, height, cells);
        }
        for (double height : {inner / 2, inner + 0.37, (outer + BoxLength / 2) / 2})
            for (int sign : {-1, 1})
                checkFields(mode, BoxLength / 2 + sign * height);
    }

    /// Exercise the actual device-copy path used by the shared potential-history loader.
    void checkDevicePair(const Pair& pair) {
        Kokkos::View<double*> samples("E23 reference test", 16);
        Kokkos::parallel_for(
            "E23 pair sampler", 16, KOKKOS_LAMBDA(int index) {
                samples(index) = pair(0.137, 0, 0.37 + index, -0.023, index % 4);
            });
        const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, samples);
        for (int index = 0; index < 16; ++index)
            expectClose(host(index), pair(0.137, 0, 0.37 + index, -0.023, index % 4), 2e-14,
                        "device potential sampler");
    }

    /// The frequencies were computed independently during the specification review.
    void checkPairs() {
        constexpr std::array Gaps{1.0 / 12, 0.25, 0.5, 2.0};
        constexpr std::array Frequencies{
            4.453623734757189, 4.6347610118807765, 4.513581134023227,  4.601472045630212,
            4.546074397509525, 4.575943097350377,  6.211210364366968,  6.2344268648846075,
            4.526336781629171, 4.7086791561681345, 4.606411859863247,  4.686551204785198,
            4.640103343843997, 4.667177284024515,  6.2491291997405405, 6.279972808143423};
        for (int polarization = 0; polarization < 2; ++polarization)
            for (unsigned index = 0; index < Gaps.size(); ++index) {
                const Pair pair(polarization, index == 3 ? 2 : 0, Gaps[index]);
                const unsigned frequency = polarization * 8 + 2 * index;
                checkMode(pair.even_m, Frequencies[frequency]);
                checkMode(pair.odd_m, Frequencies[frequency + 1]);
                checkEnergy(pair);
                checkDevicePair(pair);
            }
    }

    /// Check the shared initial frame, both native-time schedules, and a rank starting on odd k.
    void checkMovieSelection() {
        const Pair pair(false, 0, 1.0 / 12);
        const double dt = 0.99 / (96 * std::sqrt(3.0)), first = -dt / 2;
        const int last =
            12 * static_cast<int>(std::ceil((2 * pair.exchangePeriod() - first) / (12 * dt)));
        const auto frames = movieDetail::frameSchedule(pair, last, dt, first);
        int beat = 0, carrier = 0;
        long long previous = -1;
        for (const auto& frame : frames) {
            if (frame.step_m <= previous || (frame.beatIndex_m >= 0 && frame.beatIndex_m != beat++)
                || (frame.carrierIndex_m >= 0 && frame.carrierIndex_m != carrier++))
                throw std::runtime_error("E23 omitted or duplicated a movie sample");
            previous = frame.step_m;
        }
        if (beat != 241 || carrier != 49 || frames.front().step_m != 0 || previous != last
            || frames.front().beatIndex_m != 0 || frames.front().carrierIndex_m != 0
            || movieDetail::selectedLayers(3, 5) != std::array<int, 2>{4, 2})
            throw std::runtime_error("E23 movie endpoints or global normal-layer selection differ");
    }

    /// Retain the missing high odd mode as an explicit continuum cutoff case.
    void checkMissingMode() {
        for (bool tm : {false, true}) {
            bool rejected = false;
            try {
                const Mode unavailable(tm, 2, true, 1.0 / 12);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("E23 accepted a nonexistent third odd guided mode");
        }
    }
}  // namespace

int main(int argc, char** argv) {
    ippl::initialize(argc, argv);
    int status = 0;
    try {
        checkPairs();
        checkMissingMode();
        checkMovieSelection();
        std::cout << "E23 continuum roots, interface fields, energies and device sampling passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    ippl::finalize();
    return status;
}
