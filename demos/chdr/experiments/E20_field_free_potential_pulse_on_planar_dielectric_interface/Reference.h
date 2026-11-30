/** @file Reference.h
 * @brief Continuum potential pulse of E20 at one planar dielectric interface.
 */
#pragma once

#include "experiments/E16E17_normal_incidence_on_planar_dielectric_interface/E16E17AnalyticContinuumReference.h"

namespace chdr::experiments::e20 {
    /** @brief Sample the gauge function and its continuum derivatives of E20.typ.
     * @details The potentials are \f$\mathbf A=\nabla\Lambda\f$ and
     * \f$\phi=-\partial_t\Lambda\f$. They give zero fields by
     * [chew2014generalizedgauge, Eqs. (5)--(6)]. E20.typ derives the coefficients
     * from continuity of \f$\Lambda\f$ and \f$\epsilon\partial_z\Lambda\f$,
     * which enforce Chew's conditions (26), (27) and (29).
     * With \f$r=n_2/n_1\f$, the result is
     * \f$\Gamma_\phi=(1-r^3)/(1+r^3)\f$ and
     * \f$\tau_\phi=1+\Gamma_\phi\f$.
     * The phases and the compact profile are prescribed in E16.typ.
     * The reference applies while the pulse stays away from the periodic wrap.
     */
    struct Reference {
        double epsilon1_m;
        double epsilon2_m;
        double z0_m;
        double zf_m;
        double v1_m;
        double indexRatio_m;
        double reflection_m;
        double transmission_m;
        e16e17::CompactCarrierProfile profile_m;

        /** @brief Set the media and geometry of the continuum solution.
         * @pre Permittivities and wavelength are finite and positive.
         * @details Host arithmetic sets the coefficients once.
         * The sampler contains only values and can be copied into Kokkos kernels.
         */
        Reference(double epsilon1 = 1, double epsilon2 = 2.13, double z0 = 2.5, double zf = 4,
                  double carrierWavelength = 0.25)
            : epsilon1_m(epsilon1)
            , epsilon2_m(epsilon2)
            , z0_m(z0)
            , zf_m(zf)
            , v1_m(1 / std::sqrt(epsilon1))
            , indexRatio_m(std::sqrt(epsilon2 / epsilon1))
            , reflection_m((1 - indexRatio_m * indexRatio_m * indexRatio_m)
                           / (1 + indexRatio_m * indexRatio_m * indexRatio_m))
            , transmission_m(1 + reflection_m)
            , profile_m{carrierWavelength} {}

        /// Evaluate the gauge function in E20.typ, Eq. E20-gauge-function.
        KOKKOS_INLINE_FUNCTION double lambda(double z, double time) const {
            if (z < zf_m)
                return profile_m.value(incidentPhase(z, time))
                       + reflection_m * profile_m.value(reflectedPhase(z, time));
            return transmission_m * profile_m.value(transmittedPhase(z, time));
        }

        /// Evaluate the negative time derivative of Lambda, as in E20-analytic-potentials.
        KOKKOS_INLINE_FUNCTION double phi(double z, double time) const {
            if (z < zf_m)
                return v1_m
                       * (profile_m.derivative(incidentPhase(z, time))
                          + reflection_m * profile_m.derivative(reflectedPhase(z, time)));
            return v1_m * transmission_m * profile_m.derivative(transmittedPhase(z, time));
        }

        /** @brief Evaluate the spatial derivative of Lambda on either side of the interface.
         * @details E20-analytic-potentials gives the reflected minus sign and the
         * transmitted factor \f$n_2/n_1\f$. Exactly on the material face,
         * E20's saved-output rule takes the arithmetic mean of the two limits.
         */
        KOKKOS_INLINE_FUNCTION double Az(double z, double time) const {
            if (z < zf_m)
                return leftAz(z, time);
            if (z > zf_m)
                return rightAz(z, time);
            return (leftAz(z, time) + rightAz(z, time)) / 2;
        }

        /// Record the coefficients and scalar-potential fractions defined in E20.typ.
        void record(conduit_cpp::Node node, const std::string& experiment = "E20") const {
            node["name"]                     = experiment + " continuum potential pulse";
            node["epsilon_side1"]            = epsilon1_m;
            node["epsilon_side2"]            = epsilon2_m;
            node["initial_center_z"]         = z0_m;
            node["interface_z"]              = zf_m;
            node["incident_speed"]           = v1_m;
            node["refractive_index_ratio"]   = indexRatio_m;
            node["reflection_coefficient"]   = reflection_m;
            node["transmission_coefficient"] = transmission_m;
            node["reflected_fraction"]       = reflection_m * reflection_m;
            node["transmitted_fraction"]     = 1 - reflection_m * reflection_m;
            profile_m.record(node);
        }

    private:
        /// Incident phase prescribed in E16-phases.
        KOKKOS_INLINE_FUNCTION double incidentPhase(double z, double time) const {
            return z - z0_m - v1_m * time;
        }

        /// Reflected phase prescribed in E16-phases.
        KOKKOS_INLINE_FUNCTION double reflectedPhase(double z, double time) const {
            return 2 * zf_m - z - z0_m - v1_m * time;
        }

        /// Transmitted phase prescribed in E16-phases.
        KOKKOS_INLINE_FUNCTION double transmittedPhase(double z, double time) const {
            return zf_m - z0_m - v1_m * time + indexRatio_m * (z - zf_m);
        }

        /// Left limit from E20-analytic-potentials, including the reflected derivative sign.
        KOKKOS_INLINE_FUNCTION double leftAz(double z, double time) const {
            return profile_m.derivative(incidentPhase(z, time))
                   - reflection_m * profile_m.derivative(reflectedPhase(z, time));
        }

        /// Right limit from E20-analytic-potentials, including the transmitted phase scale.
        KOKKOS_INLINE_FUNCTION double rightAz(double z, double time) const {
            return indexRatio_m * transmission_m * profile_m.derivative(transmittedPhase(z, time));
        }
    };
}  // namespace chdr::experiments::e20
