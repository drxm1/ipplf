/** @file InterfaceGeometry.h
 * @brief Area and volume fractions on the positive side of a plane in a rectangular cell.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <Kokkos_MathematicalConstants.hpp>

namespace chdr::material::reconstruction {
    /// Signed changes of a plane's distance function along the three sides of a box.
    using DistanceSteps = Kokkos::Array<double, 3>;

    namespace detail {
        /// Fixed bisection count for the volume inversion.
        inline constexpr int VOLUME_HALVINGS = 60;

        /// Fraction of a segment with positive signed distance. A tie over the whole segment
        /// gives one half by reflection symmetry.
        KOKKOS_INLINE_FUNCTION double lineAbove(double s, double width) {
            if (width == 0)
                return s > 0 ? 1 : (s < 0 ? 0 : 0.5);
            return Kokkos::clamp(0.5 + s / width, 0., 1.);
        }

        /** @brief Average a section fraction over one more coordinate.
         * @details Between consecutive breaks the section fraction is at most quadratic.
         * The two Gauss points \f$\pm 1/\sqrt{3}\f$ with equal weights have the first three
         * moments of the uniform measure on \f$[-1,1]\f$, namely 0, 1/3 and 0. The rule
         * therefore integrates each piece exactly in real arithmetic. For zero or subnormal
         * widths take the limiting section at the center. Halving a subnormal interval
         * at a break can give zero on both sides.
         * @pre The breaks are in increasing order, with repetitions allowed.
         */
        template <std::size_t N, class Section>
        KOKKOS_INLINE_FUNCTION double sectionMean(double s, double width,
                                                  const Kokkos::Array<double, N>& breaks,
                                                  const Section& fraction) {
            const double first = s - 0.5 * width, last = s + 0.5 * width;
            if (last - first < Kokkos::norm_min_v<double>)
                return fraction(s);
            double sum = 0, left = first;
            for (std::size_t i = 0; i <= N; ++i) {
                const double right = i == N ? last : Kokkos::clamp(breaks[i], first, last);
                const double half = 0.5 * (right - left), center = 0.5 * (right + left);
                const double shift = half / Kokkos::numbers::sqrt3;
                if (half > 0)
                    sum += half * (fraction(center - shift) + fraction(center + shift));
                left = right;
            }
            return sum / (last - first);
        }
    }  // namespace detail

    /** @brief Fraction of a rectangle on the positive side of a plane.
     * @param s Signed distance at the center of the rectangle.
     * @param a Signed change in distance over its first side.
     * @param b Signed change in distance over its second side.
     * @details Reflect the axes so both changes are positive. Integrating the clipped line
     * fraction along the shorter projected side gives the area fraction. The line fraction
     * changes slope where the plane meets an end of the longer projected side.
     */
    KOKKOS_INLINE_FUNCTION double areaAbove(double s, double a, double b) {
        const double wide   = Kokkos::max(Kokkos::abs(a), Kokkos::abs(b));
        const double narrow = Kokkos::min(Kokkos::abs(a), Kokkos::abs(b));
        const Kokkos::Array<double, 2> ends{-0.5 * wide, 0.5 * wide};
        return detail::sectionMean(s, narrow, ends, [wide](double value) {
            return detail::lineAbove(value, wide);
        });
    }

    /** @brief Fraction of a box on the positive side of a plane.
     * @details Map the box to a unit cube as in the plane intersection problem of
     * [lehmann2022PiecewiseLinearInterface, section 2, Eq. (1), p. 2]. For cell widths
     * \f$h_d\f$ and a physical unit normal \f$n\f$ the signed distance at the local point
     * \f$u\in[-1/2,1/2]^3\f$ is \f$s+\sum_d n_d h_d u_d\f$. Thus each step is
     * \f$n_d h_d\f$. The area fraction changes polynomial at the four projected vertices.
     * Integrate along the smallest projected width, also when it vanishes.
     */
    KOKKOS_INLINE_FUNCTION double volumeAbove(double s, const DistanceSteps& steps) {
        const double x = Kokkos::abs(steps[0]), y = Kokkos::abs(steps[1]);
        const double z     = Kokkos::abs(steps[2]);
        const double a     = Kokkos::max(Kokkos::max(x, y), z);
        const double b     = Kokkos::clamp(z, Kokkos::min(x, y), Kokkos::max(x, y));
        const double c     = Kokkos::min(Kokkos::min(x, y), z);
        const double outer = 0.5 * (a + b), inner = 0.5 * (a - b);
        const Kokkos::Array<double, 4> vertices{-outer, -inner, inner, outer};
        return detail::sectionMean(s, c, vertices, [a, b](double value) {
            return areaAbove(value, a, b);
        });
    }

    /** @brief Find the signed center distance for a measured volume fraction in (0, 1).
     * @details The two extreme vertices bracket the plane. The fraction increases with
     * distance [lehmann2022PiecewiseLinearInterface, section 2.1, p. 2]. The fixed 60
     * halvings specify the accuracy of this numerical inversion.
     */
    KOKKOS_INLINE_FUNCTION double distanceOfVolume(const DistanceSteps& steps, double fraction) {
        double high = 0.5 * (Kokkos::abs(steps[0]) + Kokkos::abs(steps[1]) + Kokkos::abs(steps[2]));
        double low  = -high;
        for (int step = 0; step < detail::VOLUME_HALVINGS; ++step) {
            const double middle                                  = 0.5 * (low + high);
            (volumeAbove(middle, steps) < fraction ? low : high) = middle;
        }
        return 0.5 * (low + high);
    }
}  // namespace chdr::material::reconstruction
