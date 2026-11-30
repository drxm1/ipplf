/** @file test_analytic_reference.cpp
 * @brief Check all six E22 mode roots, continuum fields and matching conditions.
 */
#include "Ippl.h"

#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include "core/base/LevelContract.h"
#include "experiments/E22_guided_modes_of_dielectric_slab/E22Mode.h"

namespace {
    using namespace chdr::experiments::e22;

    /// Keep each numerical check active in optimized builds and identify the failed relation.
    void expectClose(double actual, double expected, double tolerance, const std::string& name) {
        if (!std::isfinite(actual) || std::abs(actual - expected) > tolerance)
            throw std::runtime_error("E22 " + name + ": got " + std::to_string(actual)
                                     + ", expected " + std::to_string(expected));
    }

    /// Compare both parts so that a reversed sine convention cannot pass a real-only test.
    void expectClose(Mode::Complex actual, Mode::Complex expected, double tolerance,
                     const std::string& name) {
        expectClose(actual.real(), expected.real(), tolerance, name + " real");
        expectClose(actual.imag(), expected.imag(), tolerance, name + " imaginary");
    }

    /** @brief Compare the roots with the independently checked table in E22.typ.
     * @details The printed table has five decimal digits. The specification review
     * also records eight digits, used here with a half-unit rounding allowance.
     */
    void checkFrequency(const Mode& mode, double expected) {
        expectClose(mode.omega_m / KX, expected, 5.1e-9, mode.modeName() + " frequency");
        expectClose(modeCondition(mode.q_m, mode.tm_m, mode.odd_m), 0, 4e-14,
                    mode.modeName() + " mode condition");
        expectClose(mode.omega_m * mode.omega_m + mode.kappa_m * mode.kappa_m, KX * KX, 1e-14,
                    "vacuum wavenumbers");
    }

    /** @brief Check profile and weighted derivative continuity at both dielectric interfaces.
     * @details These are E22's two matching conditions, deduced from the potential
     * conditions of [chew2014generalizedgauge, Eqs. (23)-(26)].
     */
    void checkMatching(const Mode& mode, double interface) {
        constexpr double Distance = 1e-8;
        const double inside = interface * (1 - Distance), outside = interface * (1 + Distance);
        expectClose(mode.profile(inside), mode.profile(outside), 1e-7, "continuous profile");
        const double insideDerivative = mode.profileDerivative(inside) / (mode.tm_m ? Epsilon : 1);
        expectClose(insideDerivative, mode.profileDerivative(outside), 3e-7,
                    "continuous weighted profile derivative");
        for (bool electric : {true, false})
            for (unsigned component : {0u, 1u})
                expectClose(mode.fieldAmplitude(electric, inside, component),
                            mode.fieldAmplitude(electric, outside, component), 1e-7,
                            "continuous tangential field");
    }

    /// Check both TM normal means against the limiting samples on either side.
    void checkNormalMeans(const Mode& mode, double interface) {
        if (!mode.tm_m)
            return;
        constexpr double X = 0.137, Time = 0.193, Distance = 1e-8;
        const double inside  = BoxLength / 2 + interface * (1 - Distance);
        const double outside = BoxLength / 2 + interface * (1 + Distance);
        const double face    = BoxLength / 2 + interface;
        expectClose(Epsilon * mode.field(true, X, 0, inside, Time, 2),
                    mode.field(true, X, 0, outside, Time, 2), 1e-7,
                    "continuous normal displacement");
        const auto meanElectric =
            (mode.field(true, X, 0, inside, Time, 2) + mode.field(true, X, 0, outside, Time, 2))
            / 2;
        expectClose(mode.field(true, X, 0, face, Time, 2), meanElectric, 1e-7,
                    "normal electric interface mean");
        const double meanPotential =
            (mode(X, 0, inside, Time, 3) + mode(X, 0, outside, Time, 3)) / 2;
        expectClose(mode(X, 0, face, Time, 3), meanPotential, 1e-7,
                    "normal potential interface mean");
    }

    /// Check the value and derivative at the identified ends of the periodic interval.
    void checkSeam(const Mode& mode) {
        expectClose(mode.profile(-BoxLength / 2), mode.profile(BoxLength / 2), 1e-15,
                    "periodic profile");
        expectClose(mode.profileDerivative(-BoxLength / 2), mode.profileDerivative(BoxLength / 2),
                    1e-15, "periodic profile derivative");
        for (unsigned component = 0; component < 3; ++component)
            for (bool electric : {true, false}) {
                expectClose(mode.field(electric, 0.137, 0, 0, 0.193, component),
                            mode.field(electric, 0.137, 0, BoxLength, 0.193, component), 1e-15,
                            "periodic field");
                expectClose(mode.field(electric, 0.137, 0, 0.27, 0.193, component),
                            mode.field(electric, 1.137, 0, 0.27, 0.193, component), 1e-14,
                            "tangential period");
            }
    }

    /// Differentiate one real vector-potential component with respect to x, z or time.
    double derivative(const Mode& mode, double z, unsigned component, unsigned direction) {
        constexpr double Step = 1e-6;
        std::array<double, 4> lower{0.137, 0, z, 0.193}, upper = lower;
        lower[direction] -= Step;
        upper[direction] += Step;
        return (mode(upper[0], upper[1], upper[2], upper[3], component + 1)
                - mode(lower[0], lower[1], lower[2], lower[3], component + 1))
               / (2 * Step);
    }

    /** @brief Check the field identities away from dielectric interfaces.
     * @details \f$\mathbf E=-\partial_t\mathbf A\f$ and
     * \f$\mathbf B=\nabla\times\mathbf A\f$
     * [chew2014generalizedgauge, Eqs. (5)-(6)].
     */
    void checkFieldIdentities(const Mode& mode, double z) {
        for (unsigned component = 0; component < 3; ++component)
            expectClose(mode.field(true, 0.137, 0, z, 0.193, component).real(),
                        -derivative(mode, z, component, 3), 2e-8, "electric potential derivative");
        const std::array<double, 3> curl{-derivative(mode, z, 1, 2),
                                         derivative(mode, z, 0, 2) - derivative(mode, z, 2, 0),
                                         derivative(mode, z, 1, 0)};
        for (unsigned component = 0; component < 3; ++component)
            expectClose(mode.field(false, 0.137, 0, z, 0.193, component).real(), curl[component],
                        2e-8, "magnetic potential curl");
    }

    /// Preserve the coordinate arithmetic of BoxSetup and E22Measurements at one interface.
    void checkInterfaceCoordinates(const Mode& mode, chdr::LevelContract contract, int cells,
                                   int cell) {
        constexpr double Origin = 0;
        const double spacing    = 1.0 / cells;
        const double potentialOffset =
            contract.positionOffset(chdr::Quantity::VectorPotential, 2)[2];
        const double electricOffset = contract.positionOffset(chdr::Quantity::Electric, 2)[2];
        const double cellCenter     = Origin + (cell + 0.5) * spacing;
        const double loadedHeight   = cellCenter + potentialOffset * spacing - BoxLength / 2;
        const double measuredHeight =
            Origin + (cell + 0.5 + electricOffset) * spacing - BoxLength / 2;
        expectClose(mode.normalInversePermittivity(loadedHeight), (1 + 1 / Epsilon) / 2, 0,
                    "loaded normal-potential interface mean");
        expectClose(mode.normalInversePermittivity(measuredHeight), (1 + 1 / Epsilon) / 2, 0,
                    "measured normal-electric interface mean");
    }

    /// Verify both native normal-component coordinates on both interfaces of every mesh.
    void checkNativeInterfaces(const Mode& mode) {
        const chdr::LevelContract contract{chdr::EBReconstructionConvention::R2,
                                           chdr::SpatialDiscretization::Staggered};
        for (int cells : {24, 48, 96, 192})
            for (int numerator : {15, 17})
                checkInterfaceCoordinates(mode, contract, cells, numerator * cells / 2 - 1);
    }

    /// Exercise all roots and both parities with the same matching and sampler checks.
    void checkModes() {
        constexpr std::array Frequencies{0.72596963, 0.83963289, 0.98997856,
                                         0.74079475, 0.87407404, 0.99619662};
        const std::array<std::string, 6> names{"TE0", "TE1", "TE2", "TM0", "TM1", "TM2"};
        for (unsigned index = 0; index < names.size(); ++index) {
            const Mode mode(names[index]);
            checkFrequency(mode, Frequencies[index]);
            checkSeam(mode);
            checkNativeInterfaces(mode);
            for (double interface : {-0.5, 0.5}) {
                checkMatching(mode, interface);
                checkNormalMeans(mode, interface);
            }
            for (double z : {6.7, 7.73, 8.31, 9.2})
                checkFieldIdentities(mode, z);
        }
    }
}  // namespace

int main(int argc, char** argv) {
    ippl::initialize(argc, argv);
    int status = 0;
    try {
        checkModes();
        std::cout << "E22 mode roots, reference fields and matching conditions passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    ippl::finalize();
    return status;
}
