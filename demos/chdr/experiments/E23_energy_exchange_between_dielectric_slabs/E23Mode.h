/** @file E23Mode.h
 * @brief Continuum modes and potential histories of two periodic dielectric slabs.
 */
#pragma once

#include <cmath>
#include <limits>
#include <stdexcept>

#include "experiments/E22_guided_modes_of_dielectric_slab/E22Mode.h"

namespace chdr::experiments::e23 {
    using e22::BoxLength;
    using e22::Epsilon;
    using e22::KX;
    using e22::SlabThickness;

    /** @brief Evaluate the logarithmic derivative at one end of a vacuum interval.
     * @details E23-roots uses a cosh profile for even parity and a sinh profile
     * for odd parity. At cutoff the odd expression tends to the reciprocal length.
     * This limit keeps the guided-band endpoint usable when bracketing a root.
     */
    inline double vacuumSlope(double kappa, double length, bool odd) {
        if (kappa == 0)
            return odd ? 1 / length : 0;
        const double tangent = std::tanh(kappa * length);
        return odd ? kappa / tangent : kappa * tangent;
    }

    /** @brief Evaluate E23-roots without poles or a division by a zero wavenumber.
     * @details The condition matches \f$f\f$ and \f$\sigma f'\f$ at both
     * interfaces of the positive slab [chew2014generalizedgauge, Eqs. (23)-(26)].
     * Here \f$\sigma=1\f$ for TE and \f$1/\varepsilon_r\f$ for TM.
     */
    inline double modeCondition(double q, bool tm, bool odd, double gap) {
        const double kappa = std::sqrt(std::max(0.0, (KX * KX * (Epsilon - 1) - q * q) / Epsilon));
        const double inner = vacuumSlope(kappa, gap / 2, odd);
        const double outer = vacuumSlope(kappa, (BoxLength - gap) / 2 - SlabThickness, odd);
        const double sigma = tm ? 1 / Epsilon : 1;
        const double phase = q * SlabThickness;
        const double sineOverQ = q == 0 ? SlabThickness : std::sin(phase) / q;
        return (inner + outer) * std::cos(phase) + inner * outer / sigma * sineOverQ
               - sigma * q * std::sin(phase);
    }

    /// Refine one sign-changing interval of the continuum condition to double precision.
    inline double bisectMode(bool tm, bool odd, double gap, double lower, double upper) {
        const bool lowerNegative = modeCondition(lower, tm, odd, gap) < 0;
        for (int iteration = 0; iteration < 80; ++iteration) {
            const double middle = lower + (upper - lower) / 2;
            if (middle == lower || middle == upper)
                break;
            if ((modeCondition(middle, tm, odd, gap) < 0) == lowerNegative)
                lower = middle;
            else
                upper = middle;
        }
        return lower + (upper - lower) / 2;
    }

    /** @brief Select a root by increasing frequency within one parity family.
     * @details The bounded scan covers the complete guided interval of E23-roots.
     * In the prescribed narrow gaps the third odd root is absent. A request for
     * that root fails rather than substituting a propagating vacuum mode.
     */
    inline double solveNormalWavenumber(bool tm, int order, bool odd, double gap) {
        if (order < 0 || order > 2 || !std::isfinite(gap) || gap <= 0
            || gap >= BoxLength - 2 * SlabThickness)
            throw std::invalid_argument("E23 requires a positive vacuum gap and mode order 0 to 2");
        constexpr int Intervals = 4096;
        const double limit      = KX * std::sqrt(Epsilon - 1);
        double lower            = 0;
        int found               = 0;
        for (int interval = 1; interval <= Intervals; ++interval) {
            const double upper = limit * interval / Intervals;
            if ((modeCondition(lower, tm, odd, gap) < 0)
                != (modeCondition(upper, tm, odd, gap) < 0)) {
                if (found++ == order)
                    return bisectMode(tm, odd, gap, lower, upper);
            }
            lower = upper;
        }
        throw std::invalid_argument("Requested E23 parity and order have no guided mode");
    }

    /** @brief Integrate the squared vacuum profile normalized at the outer end.
     * @details Direct integration of the cosh or sinh ratio in E23.typ gives
     * this expression. The selected roots have positive decay constants.
     */
    inline double vacuumProfileIntegral(double kappa, double length, bool odd) {
        const double argument = kappa * length;
        const double divisor  = odd ? std::sinh(argument) : std::cosh(argument);
        const double endpoint = odd ? 1 / std::tanh(argument) : std::tanh(argument);
        return endpoint / (2 * kappa) + (odd ? -1 : 1) * length / (2 * divisor * divisor);
    }

    /** @brief Sample one signed, energy-normalized mode of the two-slab box.
     * @details Heights supplied to profile and fieldAmplitude are relative to the
     * gap center. field and the potential operator use absolute mesh coordinates.
     * Scalar state alone is retained so the existing history loader can copy this
     * object to its Kokkos execution space.
     */
    struct Mode {
        using Complex = Kokkos::complex<double>;
        bool tm_m, odd_m;
        int order_m;
        double gap_m, omega_m, q_m, kappa_m, normalization_m;
        double sineCoefficient_m, outerValue_m;

        /// Solve the selected continuum root and normalize its energy per transverse length.
        Mode(bool tm, int order, bool odd, double gap)
            : tm_m(tm)
            , odd_m(odd)
            , order_m(order)
            , gap_m(gap) {
            q_m                = solveNormalWavenumber(tm, order, odd, gap);
            omega_m            = std::sqrt((KX * KX + q_m * q_m) / Epsilon);
            kappa_m            = std::sqrt((KX * KX * (Epsilon - 1) - q_m * q_m) / Epsilon);
            const double sigma = tm ? 1 / Epsilon : 1;
            sineCoefficient_m  = vacuumSlope(kappa_m, gap / 2, odd) / (sigma * q_m);
            outerValue_m =
                std::cos(q_m * SlabThickness) + sineCoefficient_m * std::sin(q_m * SlabThickness);
            normalization_m = 1 / std::sqrt(profileIntegral());
        }

        /** @brief Integrate the weighted squared unscaled profile over the complete box.
         * @details E22's energy expression and the mode equation give continuum
         * energy \f$L_y\int\varepsilon f^2\,dz/2\f$ for TE and
         * \f$L_y\int f^2\,dz/2\f$ for TM, with \f$L_x=1\f$.
         * Integration by parts uses the matched derivative and periodic endpoints
         * [chew2014generalizedgauge, Eq. (17), Eqs. (23)-(26)].
         */
        double profileIntegral() const {
            const double phase       = q_m * SlabThickness;
            const double sineSquared = sineCoefficient_m * sineCoefficient_m;
            const double slab        = (1 + sineSquared) * SlabThickness / 2
                                + (1 - sineSquared) * std::sin(2 * phase) / (4 * q_m)
                                + sineCoefficient_m * std::pow(std::sin(phase), 2) / q_m;
            const double inner = vacuumProfileIntegral(kappa_m, gap_m / 2, odd_m);
            const double outer =
                vacuumProfileIntegral(kappa_m, (BoxLength - gap_m) / 2 - SlabThickness, odd_m);
            return 2 * (inner + (tm_m ? 1 : Epsilon) * slab + outerValue_m * outerValue_m * outer);
        }

        /// Identify equivalent heights at the periodic seam before sampling a field.
        KOKKOS_INLINE_FUNCTION double centeredHeight(double z) const {
            return z - BoxLength * Kokkos::floor((z + BoxLength / 2) / BoxLength);
        }

        /** @brief Recognize all four interface coordinates formed by native mesh arithmetic.
         * @details E22 uses the same roundoff allowance for the mean normal TM
         * component. The slab-side derivative is used at each interface, while
         * the normal inverse permittivity uses the mean of both limiting values.
         */
        KOKKOS_INLINE_FUNCTION double profileDistance(double z) const {
            const double distance      = Kokkos::abs(centeredHeight(z));
            constexpr double Tolerance = 8 * std::numeric_limits<double>::epsilon() * BoxLength;
            const double inner = gap_m / 2, outer = inner + SlabThickness;
            if (Kokkos::abs(distance - inner) <= Tolerance)
                return inner;
            if (Kokkos::abs(distance - outer) <= Tolerance)
                return outer;
            return distance;
        }

        /// Evaluate the parity-specific hyperbolic profile on a positive vacuum interval.
        KOKKOS_INLINE_FUNCTION double vacuumProfile(double distance, double length) const {
            return odd_m ? Kokkos::sinh(kappa_m * distance) / Kokkos::sinh(kappa_m * length)
                         : Kokkos::cosh(kappa_m * distance) / Kokkos::cosh(kappa_m * length);
        }

        /// Differentiate the hyperbolic ratio before applying reflection or outer-gap signs.
        KOKKOS_INLINE_FUNCTION double vacuumDerivative(double distance, double length) const {
            return odd_m
                       ? kappa_m * Kokkos::cosh(kappa_m * distance) / Kokkos::sinh(kappa_m * length)
                       : kappa_m * Kokkos::sinh(kappa_m * distance)
                             / Kokkos::cosh(kappa_m * length);
        }

        /// Evaluate the E23 profile, with its sign and continuum normalization included.
        KOKKOS_INLINE_FUNCTION double profile(double z) const {
            const double distance = profileDistance(z);
            const double inner = gap_m / 2, outer = inner + SlabThickness;
            double value = 0;
            if (distance < inner)
                value = vacuumProfile(distance, inner);
            else if (distance > outer)
                value =
                    outerValue_m * vacuumProfile(BoxLength / 2 - distance, BoxLength / 2 - outer);
            else {
                const double phase = q_m * (distance - inner);
                value              = Kokkos::cos(phase) + sineCoefficient_m * Kokkos::sin(phase);
            }
            return normalization_m * (odd_m && centeredHeight(z) < 0 ? -value : value);
        }

        /// Differentiate the E23 profile, taking the dielectric limit at each interface.
        KOKKOS_INLINE_FUNCTION double profileDerivative(double z) const {
            const double distance = profileDistance(z);
            const double inner = gap_m / 2, outer = inner + SlabThickness;
            double value = 0;
            if (distance < inner)
                value = vacuumDerivative(distance, inner);
            else if (distance > outer)
                value = -outerValue_m
                        * vacuumDerivative(BoxLength / 2 - distance, BoxLength / 2 - outer);
            else {
                const double phase = q_m * (distance - inner);
                value = q_m * (-Kokkos::sin(phase) + sineCoefficient_m * Kokkos::cos(phase));
            }
            return normalization_m * (!odd_m && centeredHeight(z) < 0 ? -value : value);
        }

        /// Apply E22's mean limiting normal TM component at each of the four interfaces.
        KOKKOS_INLINE_FUNCTION double normalInversePermittivity(double z) const {
            const double distance = profileDistance(z);
            const double inner = gap_m / 2, outer = inner + SlabThickness;
            if (distance == inner || distance == outer)
                return (1 + 1 / Epsilon) / 2;
            return distance > inner && distance < outer ? 1 / Epsilon : 1;
        }

        /// The continuous TM tangential amplitude is the matched quantity \f$f'/\varepsilon\f$.
        KOKKOS_INLINE_FUNCTION double weightedDerivative(double z) const {
            const double distance = profileDistance(z);
            const bool dielectric = distance >= gap_m / 2 && distance <= gap_m / 2 + SlabThickness;
            return profileDerivative(z) / (dielectric ? Epsilon : 1);
        }

        /// Use the same physical field-component formulas as E22 with this two-slab profile.
        KOKKOS_INLINE_FUNCTION Complex fieldAmplitude(bool electric, double z,
                                                      unsigned component) const {
            return e22::guidedFieldAmplitude(*this, electric, z, component);
        }

        /// Sample a complex field at the physical position and time supplied by the caller.
        KOKKOS_INLINE_FUNCTION Complex field(bool electric, double x, double, double z, double time,
                                             unsigned component) const {
            const double phase = KX * x - omega_m * time;
            return fieldAmplitude(electric, z - BoxLength / 2, component)
                   * Complex(Kokkos::cos(phase), Kokkos::sin(phase));
        }

        /// Use \f$\mathcal E=i\omega\mathcal A\f$ [chew2014generalizedgauge, Eq. (6)].
        KOKKOS_INLINE_FUNCTION double operator()(double x, double y, double z, double time,
                                                 unsigned component) const {
            if (component == 0)
                return 0;
            return field(true, x, y, z, time, component - 1).imag() / omega_m;
        }
    };

    /** @brief Integrate the scalar overlap on one smooth interval to choose the relative sign.
     * @details The even mode equation and the parity conditions at 0 and L/2 make
     * the full E,B cross energy proportional to this weighted scalar overlap.
     * Its sign therefore maximizes the initial positive-half energy in E23.typ.
     * The mode equation is [chew2014generalizedgauge, Eq. (17)].
     * Simpson quadrature is used only for the sign, with separate material intervals.
     */
    inline double profileOverlap(const Mode& even, const Mode& odd, double lower, double upper) {
        constexpr int Intervals = 256;
        const double spacing    = (upper - lower) / Intervals;
        double integral =
            even.profile(lower) * odd.profile(lower) + even.profile(upper) * odd.profile(upper);
        for (int index = 1; index < Intervals; ++index) {
            const double z = lower + index * spacing;
            integral += (index % 2 ? 4 : 2) * even.profile(z) * odd.profile(z);
        }
        return spacing * integral / 3;
    }

    /// Sum two exact modes at their own frequencies for the existing potential history loader.
    struct Pair {
        Mode even_m, odd_m;

        Pair(bool tm, int order, double gap)
            : even_m(tm, order, false, gap)
            , odd_m(tm, order, true, gap) {
            const double inner = gap / 2, outer = inner + SlabThickness;
            const double overlap =
                profileOverlap(even_m, odd_m, 0, inner)
                + (tm ? 1 : Epsilon) * profileOverlap(even_m, odd_m, inner, outer)
                + profileOverlap(even_m, odd_m, outer, BoxLength / 2);
            if (overlap < 0)
                odd_m.normalization_m *= -1;
        }

        /// E23's full exchange period follows from the difference of the two frequencies.
        double exchangePeriod() const {
            return 2 * Kokkos::numbers::pi_v<double> / (odd_m.omega_m - even_m.omega_m);
        }

        KOKKOS_INLINE_FUNCTION double operator()(double x, double y, double z, double time,
                                                 unsigned component) const {
            return even_m(x, y, z, time, component) + odd_m(x, y, z, time, component);
        }
    };
}  // namespace chdr::experiments::e23
