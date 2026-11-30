/** @file test_analytic_reference.cpp
 * @brief Check E20's coefficients and the two conditions that determine them.
 */
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>

#include "experiments/E20_field_free_potential_pulse_on_planar_dielectric_interface/Reference.h"

namespace {
    using Reference = chdr::experiments::e20::Reference;

    /// Preserve the name of the failed check in release builds.
    void expectClose(double actual, double expected, const std::string& name) {
        if (!std::isfinite(actual)
            || std::abs(actual - expected) > 2e-12 * std::max(1.0, std::abs(expected)))
            throw std::runtime_error(name + ": got " + std::to_string(actual) + ", expected "
                                     + std::to_string(expected));
    }

    /// Check the coefficient formulas and scalar fractions of E20-coefficients and E20-fractions.
    void checkCoefficients(const Reference& reference) {
        const double n1Cubed = std::pow(std::sqrt(reference.epsilon1_m), 3);
        const double n2Cubed = std::pow(std::sqrt(reference.epsilon2_m), 3);
        expectClose(reference.reflection_m, (n1Cubed - n2Cubed) / (n1Cubed + n2Cubed),
                    "reflection coefficient");
        expectClose(reference.transmission_m, 2 * n1Cubed / (n1Cubed + n2Cubed),
                    "transmission coefficient");
        expectClose(n2Cubed / n1Cubed * reference.transmission_m * reference.transmission_m,
                    1 - reference.reflection_m * reference.reflection_m, "transmitted fraction");
    }

    /** @brief Check continuity of Lambda and its permittivity-weighted normal derivative.
     * @details These are the two conditions used in E20.typ to enforce
     * [chew2014generalizedgauge, Eqs. (26), (27), (29)]. One-sided samples
     * approach the material face, avoiding the profile's arithmetic-mean sample there.
     */
    void checkInterface(const Reference& reference) {
        const double left =
            std::nextafter(reference.zf_m, -std::numeric_limits<double>::infinity());
        const double right =
            std::nextafter(reference.zf_m, std::numeric_limits<double>::infinity());
        for (double phase : {-0.31, -0.07, 0.17, 0.43}) {
            const double time = (reference.zf_m - reference.z0_m - phase) / reference.v1_m;
            expectClose(reference.lambda(left, time), reference.lambda(right, time),
                        "continuous Lambda");
            expectClose(reference.epsilon1_m * reference.Az(left, time),
                        reference.epsilon2_m * reference.Az(right, time), "continuous epsilon Az");
            expectClose(reference.phi(left, time), reference.phi(right, time), "continuous phi");
            expectClose(reference.Az(reference.zf_m, time),
                        (reference.Az(left, time) + reference.Az(right, time)) / 2, "Az face mean");
        }
    }
}  // namespace

int main() {
    try {
        const Reference reference;
        checkCoefficients(reference);
        checkInterface(reference);
        std::cout << "E20 continuum reference checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
