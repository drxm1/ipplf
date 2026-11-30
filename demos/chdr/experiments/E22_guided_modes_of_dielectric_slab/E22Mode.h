/** @file E22Mode.h
 * @brief Solve and sample one continuum guided mode of the periodic dielectric slab.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <Kokkos_Complex.hpp>
#include <Kokkos_MathematicalFunctions.hpp>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>

namespace chdr::experiments::e22 {
    constexpr double Epsilon       = 2.13;
    constexpr double KX            = 2 * Kokkos::numbers::pi_v<double>;
    constexpr double SlabThickness = 1.0;
    constexpr double BoxLength     = 16.0;

    /** @brief Form the TE or TM field amplitudes from a guided-mode profile.
     * @details E22-te and E22-tm use \f$\cos\psi\mapsto e^{i\psi}\f$ and
     * \f$\sin\psi\mapsto-i e^{i\psi}\f$. The field identities are
     * [chew2014generalizedgauge, Eqs. (5)-(6)]. E23 uses the same fields with
     * its two-slab profile and its four material interfaces.
     */
    template <class Reference>
    KOKKOS_INLINE_FUNCTION Kokkos::complex<double> guidedFieldAmplitude(const Reference& mode,
                                                                        bool electric, double z,
                                                                        unsigned component) {
        const double value = mode.profile(z);
        if (mode.tm_m) {
            if (!electric)
                return {component == 1 ? value : 0, 0};
            if (component == 0)
                return {0, -mode.weightedDerivative(z) / mode.omega_m};
            return {
                component == 2 ? -KX * value * mode.normalInversePermittivity(z) / mode.omega_m : 0,
                0};
        }
        if (electric)
            return {component == 1 ? value : 0, 0};
        if (component == 0)
            return {0, mode.profileDerivative(z) / mode.omega_m};
        return {component == 2 ? KX * value / mode.omega_m : 0, 0};
    }

    /** @brief Evaluate the mode condition without tangent or cotangent poles.
     * @details E22.typ, E22-mode-condition, follows from the continuity of tangential
     * A and B and normal \f$\varepsilon\mathbf A\f$
     * [chew2014generalizedgauge, Eqs. (23)-(26)].
     * Multiplication by cosine for even modes and sine for odd modes gives this form.
     * The argument \f$q\f$ is the normal wavenumber inside the slab.
     */
    inline double modeCondition(double q, bool tm, bool odd) {
        const double omegaSquared = (KX * KX + q * q) / Epsilon;
        const double kappa        = std::sqrt(std::max(0.0, KX * KX - omegaSquared));
        const double halfPhase    = q * SlabThickness / 2;
        const double gapHalf      = (BoxLength - SlabThickness) / 2;
        const double hyperbolic   = std::tanh(kappa * gapHalf);
        const double weightedQ    = tm ? q / Epsilon : q;
        if (odd) {
            const double vacuum = kappa == 0 ? 1 / gapHalf : kappa / hyperbolic;
            return -weightedQ * std::cos(halfPhase) - vacuum * std::sin(halfPhase);
        }
        return weightedQ * std::sin(halfPhase) - kappa * hyperbolic * std::cos(halfPhase);
    }

    /** @brief Find the root on the parity interval selected by the number of slab nodes.
     * @details The three intervals are \f$qd\in(0,\pi)\f$, \f$(\pi,2\pi)\f$, and
     * \f$(2\pi,k_xd\sqrt{\varepsilon_r-1})\f$, with even, odd, even parity.
     * These brackets follow from E22-mode-condition and E22-wavenumbers.
     * Bisection retains opposite signs and stops when double precision cannot refine
     * the bracket. No measured frequency enters this continuum calculation.
     */
    inline double solveNormalWavenumber(bool tm, int order) {
        double lower = order * Kokkos::numbers::pi_v<double> / SlabThickness;
        double upper = std::min((order + 1) * Kokkos::numbers::pi_v<double> / SlabThickness,
                                KX * std::sqrt(Epsilon - 1));
        const bool lowerNegative = modeCondition(lower, tm, order % 2) < 0;
        if (lowerNegative == (modeCondition(upper, tm, order % 2) < 0))
            throw std::runtime_error("E22 mode root has no sign-changing bracket");
        for (int iteration = 0; iteration < 80; ++iteration) {
            const double middle = lower + (upper - lower) / 2;
            if (middle == lower || middle == upper)
                break;
            if ((modeCondition(middle, tm, order % 2) < 0) == lowerNegative)
                lower = middle;
            else
                upper = middle;
        }
        return lower + (upper - lower) / 2;
    }

    /** @brief Continuum reference of E22 at the coordinates and times of the caller.
     * @details The mesh occupies \f$0\leq z\leq16\f$, and the slab center is \f$z=8\f$.
     * profile and fieldAmplitude use the height above that center.
     * field and the four-potential operator use absolute mesh coordinates.
     * Positions and times are supplied by LevelContract through the existing history
     * loader and measurements. This sampler applies no spatial or temporal offset.
     */
    struct Mode {
        using Complex = Kokkos::complex<double>;

        bool tm_m, odd_m;
        int order_m;
        double omega_m, q_m, kappa_m;

        /// Select one of the six named modes and solve its continuum mode condition.
        explicit Mode(const std::string& name) {
            if (name.size() != 3 || name[0] != 'T' || (name[1] != 'E' && name[1] != 'M')
                || name[2] < '0' || name[2] > '2')
                throw std::invalid_argument("E22 mode must be TE0, TE1, TE2, TM0, TM1 or TM2");
            tm_m    = name[1] == 'M';
            order_m = name[2] - '0';
            odd_m   = order_m % 2;
            q_m     = solveNormalWavenumber(tm_m, order_m);
            omega_m = std::sqrt((KX * KX + q_m * q_m) / Epsilon);
            kappa_m = std::sqrt(KX * KX - omega_m * omega_m);
        }

        /// Names used by the input and saved analytic-reference metadata.
        std::string modeName() const {
            return std::string(tm_m ? "TM" : "TE") + std::to_string(order_m);
        }
        std::string parity() const { return odd_m ? "odd" : "even"; }

        /// E22 defines the incidence angle from the wave vector \f$(k_x,0,q)\f$.
        double angleDegrees() const {
            return std::atan(KX / q_m) * 180 / Kokkos::numbers::pi_v<double>;
        }

        /// Periodically identify heights in the centered box, including either seam sample.
        KOKKOS_INLINE_FUNCTION double centeredHeight(double z) const {
            return z - BoxLength * Kokkos::floor((z + BoxLength / 2) / BoxLength);
        }

        /** @brief Evaluate \f$f\f$ of E22-profile, including the periodic image exactly.
         * @details The inner sine or cosine solves the slab wave equation obtained
         * from [chew2014generalizedgauge, Eq. (17)] with the E22 potentials.
         * Matching \f$f\f$ at each dielectric interface fixes the outer hyperbolic factor.
         */
        KOKKOS_INLINE_FUNCTION double profile(double z) const {
            z                     = centeredHeight(z);
            const double distance = Kokkos::abs(z);
            const double half     = SlabThickness / 2;
            if (distance <= half)
                return odd_m ? Kokkos::sin(q_m * z) : Kokkos::cos(q_m * z);
            const double argument    = kappa_m * (BoxLength / 2 - distance);
            const double gapArgument = kappa_m * (BoxLength - SlabThickness) / 2;
            if (odd_m)
                return (z < 0 ? -1 : 1) * Kokkos::sin(q_m * half) * Kokkos::sinh(argument)
                       / Kokkos::sinh(gapArgument);
            return Kokkos::cos(q_m * half) * Kokkos::cosh(argument) / Kokkos::cosh(gapArgument);
        }

        /// Analytic derivative of E22-profile, taking the slab limit on a dielectric interface.
        KOKKOS_INLINE_FUNCTION double profileDerivative(double z) const {
            z                     = centeredHeight(z);
            const double distance = Kokkos::abs(z);
            const double half     = SlabThickness / 2;
            if (distance <= half)
                return odd_m ? q_m * Kokkos::cos(q_m * z) : -q_m * Kokkos::sin(q_m * z);
            const double argument    = kappa_m * (BoxLength / 2 - distance);
            const double gapArgument = kappa_m * (BoxLength - SlabThickness) / 2;
            if (odd_m)
                return -kappa_m * Kokkos::sin(q_m * half) * Kokkos::cosh(argument)
                       / Kokkos::sinh(gapArgument);
            return -(z < 0 ? -1 : 1) * kappa_m * Kokkos::cos(q_m * half) * Kokkos::sinh(argument)
                   / Kokkos::cosh(gapArgument);
        }

        /** @brief Reciprocal permittivity for the normal TM potential and electric field.
         * @details The text after E22-tm in E22.typ assigns the arithmetic mean
         * of both limits on the interface.
         * Because \f$\varepsilon A_z\f$ and \f$\varepsilon E_z\f$ are continuous
         * [chew2014generalizedgauge, Eqs. (26), (28)], the multiplier there is
         * \f$(1+1/\varepsilon_r)/2\f$. A roundoff-sized tolerance recognizes interface
         * coordinates formed by integer mesh indices and floating-point spacing.
         */
        KOKKOS_INLINE_FUNCTION double normalInversePermittivity(double z) const {
            const double distance      = Kokkos::abs(centeredHeight(z));
            constexpr double Tolerance = 8 * std::numeric_limits<double>::epsilon() * BoxLength;
            if (Kokkos::abs(distance - SlabThickness / 2) <= Tolerance)
                return (1 + 1 / Epsilon) / 2;
            return distance < SlabThickness / 2 ? 1 / Epsilon : 1;
        }

        /// The tangential TM amplitude \f$f'/\varepsilon\f$ is continuous by E22-mode-condition.
        KOKKOS_INLINE_FUNCTION double weightedDerivative(double z) const {
            const double inverse =
                Kokkos::abs(centeredHeight(z)) <= SlabThickness / 2 ? 1 / Epsilon : 1;
            return inverse * profileDerivative(z);
        }

        /** @brief Complex E or B amplitude before multiplication by \f$e^{i\psi}\f$.
         * @details E22-te and E22-tm use \f$\cos\psi\mapsto e^{i\psi}\f$ and
         * \f$\sin\psi\mapsto-i e^{i\psi}\f$. The field identities are
         * [chew2014generalizedgauge, Eqs. (5)-(6)].
         */
        KOKKOS_INLINE_FUNCTION Complex fieldAmplitude(bool electric, double z,
                                                      unsigned component) const {
            return guidedFieldAmplitude(*this, electric, z, component);
        }

        /// Sample a complex field component at the supplied physical position and time.
        KOKKOS_INLINE_FUNCTION Complex field(bool electric, double x, double, double z, double time,
                                             unsigned component) const {
            const double phase = KX * x - omega_m * time;
            return fieldAmplitude(electric, z - BoxLength / 2, component)
                   * Complex(Kokkos::cos(phase), Kokkos::sin(phase));
        }

        /** @brief Sample a real four-potential for the shared history loader.
         * @details With \f$\phi=0\f$, the phasors obey
         * \f$\mathcal E=i\omega\mathcal A\f$
         * [chew2014generalizedgauge, Eq. (6)]. Using the same electric reference
         * enforces the specified mean for A_z on both dielectric interfaces.
         */
        KOKKOS_INLINE_FUNCTION double operator()(double x, double y, double z, double time,
                                                 unsigned component) const {
            if (component == 0)
                return 0;
            return field(true, x, y, z, time, component - 1).imag() / omega_m;
        }
    };
}  // namespace chdr::experiments::e22
