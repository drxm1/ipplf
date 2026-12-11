/** @file E25Start.h
 * @brief The start of E25.typ: the steady state of the mesh in the vacuum for one bunch in an
 * open plane, written at the places and the times of the two potential slots.
 * @details The state is a Fourier series along z, with the lines \f$k_z = 2\pi m/L_z\f$,
 * \f$1 \le m \le m_\mathrm{max}\f$, and an integral over \f$k_y\f$ (E25.typ, Eq.
 * (E25-start-state)):
 * \f[
 *   \phi_{\mathbf i}^{n+1/2} = 2\,\mathrm{Re}\sum_{m=1}^{m_\mathrm{max}} \hat\rho_m\,
 *     e^{ik_z(z_k - \beta t_{n+1/2})}\,\Psi_m(i, j), \qquad
 *   \Psi_m(i, j) = \frac{1}{2\pi}\int_{-\pi/h_y}^{\pi/h_y} e^{ik_yy_j}\,\hat w^y(k_y)
 *     \sum_{i'}\mathcal G_{i-i'}(k_y)\,w^x_{i'}\,\mathrm dk_y,
 * \f]
 * and the same with \f$\hat J_m\f$, the place of \f$A_z\f$ and the time \f$t_n\f$ for
 * \f$A_z\f$. \f$\mathcal G\f$ is the Green's function of an open row of cells,
 * Eq. (E25-green). The weights \f$w^y_j\f$ and the places \f$y_j\f$ are symmetric about the
 * track, so \f$\hat w^y\f$ is real and even, and the integral is
 * \f$\pi^{-1}\int_0^{\pi/h_y}\cos(k_yy_j)\ldots\f$ (deduction). Every lattice quantity here is
 * written relative to the track: \f$x_i - a\f$ and \f$y_j\f$ along x and y, and
 * \f$z - \beta t\f$ along z.
 *
 * The integral of each line is a composite Gauss-Legendre rule on panels of \f$k_y\f$. A panel
 * is bisected until the rule on the panel and the rules on its two halves agree for every
 * sample to START_ACCURACY times the largest value of the line, in proportion to the length of
 * the panel, plus an allowance for the rounding of the two sums. The remainder of the n-point
 * rule on an interval of the length \f$L\f$ is proportional to \f$L^{2n+1}f^{(2n)}\f$
 * (deduction from the remainder of [abramowitz1964Handbook, Eq. 25.4.29] with the substitution
 * of [abramowitz1964Handbook, Eq. 25.4.30]), so the rules on the two halves are about
 * \f$2^{2n}\f$ times more accurate than the rule on the whole panel, and their difference
 * estimates the error of the whole-panel rule. The program keeps the result of the halves, so
 * the estimate bounds its error from above (deduction).
 *
 * Without the rounding allowance a short panel could not converge: near \f$k_y = 0\f$ the
 * integrand of a line without a branch point has the width \f$\mu = (K_z^2 - \Omega^2)^{1/2}\f$,
 * which is about \f$10^{-4}\pi/h_y\f$ for the first lines. The panel \f$[0, \mu]\f$ then holds a
 * large part of the integral, and its share of the tolerance is far below the rounding of its
 * sum.
 *
 * Where \f$\xi^2 < 0\f$ for small \f$\lvert k_y\rvert\f$ (the bunch radiates on the
 * mesh, E25.typ, section "Radiation of the bunch on the mesh"), the integrand grows as
 * \f$\lvert\xi\rvert^{-1}\f$ at the branch point \f$k_0\f$ with \f$\xi(k_0) = 0\f$. The
 * substitution \f$k_y = k_0 \mp u^2\f$ removes this singularity on both sides.
 *
 * The start of E28.typ uses the same lines with the period \f$P\f$ in place of \f$L_z\f$
 * (StartGeometry::periodZ_m) and adds the line \f$m = 0\f$, the mean along z
 * (LineIntegral::integrateMean()).
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <mpi.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/base/LevelContract.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Setup.h"

namespace chdr::experiments::e25 {
    using Complex = Kokkos::complex<double>;

    /// Each integral of the start is evaluated to this accuracy relative to the largest value
    /// of its line (E25.typ, section "start").
    inline constexpr double START_ACCURACY = 1e-12;
    /// The sums take the lines with \f$e^{-k_z^2\sigma_z^2/2} \ge 10^{-20}\f$.
    inline constexpr double SOURCE_CUTOFF = 1e-20;
    /// Nodes of the Gauss-Legendre rule on one panel.
    inline constexpr int GAUSS_NODES = 16;
    /// The most bisections of an initial panel.
    inline constexpr int MAX_BISECTIONS = 48;
    /// The rounding allowance of a panel comparison, in machine epsilons times the sum of the
    /// magnitudes of the terms (comparePanel()).
    inline constexpr double ROUNDING_ALLOWANCE = 64.0;
    /// The allowance for the rounding of the argument \f$k_yy_j\f$ of a cosine, in machine
    /// epsilons times \f$k_yy_j\f$ (cosines()).
    inline constexpr double PHASE_ALLOWANCE = 4.0;

    /** @brief What the start needs of a run: the mesh widths, the time step, the bunch, the
     * cell counts along x and y, the mesh coordinates of the track, and the period of the
     * lines along z.
     * @details periodZ_m is \f$L_z\f$ in E25.typ and \f$P\f$ in E28.typ, section "start". The
     * lines have the wavenumbers \f$k_z = 2\pi m/\f$ periodZ_m.
     */
    struct StartGeometry {
        std::array<double, 3> spacing_m;
        double timeStep_m;
        BunchParameters bunch_m;
        std::array<int, 2> cells_m;
        std::array<double, 2> track_m;
        double periodZ_m = LENGTH_Z;
    };

    /** @brief \f$K_z^2 - \Omega^2\f$ of the line m on the mesh (E25.typ, Eq. (E25-q)).
     * @details \f$k_z = 2\pi m/P\f$ with the period \f$P\f$ of the geometry,
     * \f$K_z = (2/h_z)\sin(k_zh_z/2)\f$ and
     * \f$\Omega = (2/h_t)\sin(\beta k_zh_t/2)\f$ (E24.typ, Eq. (E24-mesh-symbols)), so that
     * \f$\xi^2(k_y) = K_y^2 + K_z^2 - \Omega^2\f$. The two squares nearly cancel (their
     * difference is about \f$k_z^2/\gamma^2\f$), so the difference is formed in long double.
     */
    inline double lineMassSquared(const StartGeometry& geometry, int m) {
        const long double kz = 2.0L * Kokkos::numbers::pi_v<long double> * m / geometry.periodZ_m;
        const long double hz = geometry.spacing_m[2], ht = geometry.timeStep_m;
        const long double spatial  = 2.0L / hz * std::sin(0.5L * kz * hz);
        const long double temporal = 2.0L / ht * std::sin(0.5L * geometry.bunch_m.beta_m * kz * ht);
        return double(spatial * spatial - temporal * temporal);
    }

    /// \f$m_\mathrm{max}\f$, the largest m with \f$e^{-k_z^2\sigma_z^2/2} \ge 10^{-20}\f$ for
    /// \f$k_z = 2\pi m/\f$ period.
    inline int highestLine(double sigmaZ, double period) {
        const double reach = std::sqrt(-2.0 * std::log(SOURCE_CUTOFF)) / sigmaZ;
        return static_cast<int>(std::floor(reach * period / (2.0 * Kokkos::numbers::pi)));
    }

    /// \f$\sin(u)/u\f$, one at \f$u = 0\f$.
    inline double sinc(double u) {
        return u == 0.0 ? 1.0 : std::sin(u) / u;
    }

    /** @brief \f$\hat\rho_m\f$ and \f$\hat J_m\f$ of the amounts, E25.typ, section "start".
     * @details \f$\hat\rho_m = Q/(h_xh_yP)\,e^{-k_z^2\sigma_z^2/2}\operatorname{sinc}
     * (k_zh_z/2)\f$ and \f$\hat J_m = \beta Q/(h_xh_yP)\,e^{-k_z^2\sigma_z^2/2}
     * \operatorname{sinc}(\beta k_zh_t/2)\f$, with the period \f$P\f$ of the geometry
     * (\f$L_z\f$ in E25.typ). The sinc factors are the means of \f$e^{ik_z\zeta}\f$ over a
     * cell, and over a cell face and one step (E24.typ, Eq. (E24-source-coefficients)). At
     * \f$k_z = 0\f$ they give \f$\hat\rho_0 = Q/(h_xh_yP)\f$ and \f$\hat J_0 = \beta\hat\rho_0\f$
     * (E28.typ, section "start").
     */
    inline std::array<double, 2> sourceCoefficients(const StartGeometry& geometry, double kz) {
        const auto& h     = geometry.spacing_m;
        const auto& b     = geometry.bunch_m;
        const double line = b.charge_m / (h[0] * h[1] * geometry.periodZ_m)
                            * std::exp(-0.5 * kz * kz * b.sigmaZ_m * b.sigmaZ_m);
        return {line * sinc(0.5 * kz * h[2]),
                b.beta_m * line * sinc(0.5 * b.beta_m * kz * geometry.timeStep_m)};
    }

    /** @brief The weights \f$w_i\f$ of E25.typ, Eq. (E25-amounts), at the cell centers
     * \f$(i + 1/2)h\f$ of one axis, for a track at the mesh coordinate `track`.
     * @details \f$w_i = \mathcal N_\sigma(x_i + h/2 - c) - \mathcal N_\sigma(x_i - h/2 - c)\f$
     * with \f$\mathcal N_\sigma(u) = \tfrac12\operatorname{erf}(u/(\sqrt2\sigma))\f$. Far from
     * the track both values round to \f$\pm1/2\f$, and the weight is exactly zero.
     */
    inline std::vector<double> transverseWeights(int count, double h, double track, double sigma) {
        std::vector<double> weights(count);
        const double scale = 1.0 / (std::sqrt(2.0) * sigma);
        for (int i = 0; i < count; ++i) {
            const double x = (i + 0.5) * h;
            weights[i]     = 0.5
                         * (std::erf((x + 0.5 * h - track) * scale)
                            - std::erf((x - 0.5 * h - track) * scale));
        }
        return weights;
    }

    /// First and last index of the nonzero weights.
    inline std::array<int, 2> support(const std::vector<double>& weights) {
        int first = 0, last = static_cast<int>(weights.size()) - 1;
        while (first < last && weights[first] == 0.0)
            ++first;
        while (last > first && weights[last] == 0.0)
            --last;
        return {first, last};
    }

    /** @brief The n-point Gauss-Legendre rule on [-1, 1].
     * @details The nodes are the zeros of the Legendre polynomial \f$P_n\f$, and the weights
     * are \f$2/((1 - x_k^2)P_n'(x_k)^2)\f$ [abramowitz1964Handbook, Eq. 25.4.29]. Newton's
     * iteration finds each zero, with \f$P_n\f$ from the recurrence
     * \f$(j+1)P_{j+1} = (2j+1)xP_j - jP_{j-1}\f$ [abramowitz1964Handbook, Eq. 22.7.10] and its
     * derivative from \f$(1 - x^2)P_n' = n(P_{n-1} - xP_n)\f$ [abramowitz1964Handbook,
     * Eq. 22.8.5]. The start value \f$\cos(\pi(k - 1/4)/(n + 1/2))\f$ only has to lie near
     * the k-th zero. checkGaussRule() of the E25 checks tests the converged rule.
     */
    struct GaussRule {
        std::vector<double> node_m, weight_m;

        explicit GaussRule(int n) {
            for (int k = 1; k <= n; ++k) {
                double x = std::cos(Kokkos::numbers::pi * (k - 0.25) / (n + 0.5));
                for (int iteration = 0; iteration < 100; ++iteration) {
                    const auto [value, derivative] = legendre(n, x);
                    const double change            = value / derivative;
                    x -= change;
                    if (std::abs(change) <= 1e-15)
                        break;
                }
                const double slope = legendre(n, x)[1];
                node_m.push_back(x);
                weight_m.push_back(2.0 / ((1.0 - x * x) * slope * slope));
            }
        }

        /// \f$P_n(x)\f$ and \f$P_n'(x) = n(xP_n - P_{n-1})/(x^2 - 1)\f$.
        static std::array<double, 2> legendre(int n, double x) {
            double previous = 1.0, value = x;
            for (int j = 1; j < n; ++j) {
                const double next = ((2 * j + 1) * x * value - j * previous) / (j + 1);
                previous          = value;
                value             = next;
            }
            return {value, n * (x * value - previous) / (x * x - 1.0)};
        }
    };

    /** @brief How a panel maps its variable u to \f$k_y\f$: \f$k_y = u\f$,
     * \f$k_y = k_0 - u^2\f$ or \f$k_y = k_0 + u^2\f$.
     */
    enum class PanelMap {
        Linear,
        BelowBranch,
        AboveBranch
    };

    /// A panel \f$[u_a, u_b]\f$ of the variable of its map, and its number of bisections.
    struct Panel {
        PanelMap map_m;
        double low_m, high_m;
        int depth_m;
    };

    /// \f$k_y\f$ and \f$\mathrm dk_y/\mathrm du\f$ in absolute value, at u.
    inline std::array<double, 2> wavenumberAt(PanelMap map, double u, double branch) {
        if (map == PanelMap::Linear)
            return {u, 1.0};
        return {map == PanelMap::BelowBranch ? branch - u * u : branch + u * u, 2.0 * u};
    }

    /** @brief The length of a panel in \f$k_y\f$.
     * @details Beside the branch point the length is \f$u_b^2 - u_a^2 = (u_b - u_a)(u_b + u_a)\f$,
     * which keeps its relative accuracy where \f$k_0 \mp u^2\f$ rounds to \f$k_0\f$.
     */
    inline double wavenumberLength(const Panel& panel) {
        const double width = panel.high_m - panel.low_m;
        return panel.map_m == PanelMap::Linear ? width : width * (panel.high_m + panel.low_m);
    }

    /** @brief The panels of a line without a branch point: \f$[0, \pi/h_y]\f$ in \f$k_y\f$.
     * @details The integrand has the width \f$\mu = (K_z^2 - \Omega^2)^{1/2}\f$ at
     * \f$k_y = 0\f$, because it contains \f$(K_y^2 + \mu^2)^{-1/2}\f$. The panels grow
     * geometrically from the width \f$\mu\f$ to `step` and then keep that width.
     */
    inline std::vector<Panel> linearPanels(double highest, double width, double step) {
        std::vector<Panel> panels;
        double low = 0.0, size = std::min(width, step);
        while (low < highest) {
            const double high = std::min(low + size, highest);
            panels.push_back({PanelMap::Linear, low, high, 0});
            low  = high;
            size = std::min(2.0 * size, step);
        }
        return panels;
    }

    /** @brief The panels of one side of the branch point \f$k_0\f$, reaching to the distance
     * `reach` in \f$k_y\f$.
     * @details The breakpoints are those of a uniform grid in \f$k_y\f$ with the width `step`,
     * so \f$u_n = (n\,\mathrm{step})^{1/2}\f$. A last panel that would be empty in u is left
     * out.
     */
    inline std::vector<Panel> branchPanels(PanelMap map, double reach, double step) {
        std::vector<Panel> panels;
        for (int n = 0; n * step < reach; ++n) {
            const double low  = std::sqrt(n * step),
                         high = std::sqrt(std::min((n + 1) * step, reach));
            if (high > low)
                panels.push_back({map, low, high, 0});
        }
        return panels;
    }

    /** @brief \f$\lambda\f$ of the Green's function, E25.typ, Eq. (E25-green), from
     * \f$\xi^2\f$: \f$(4/h_x^2)\sinh^2(\lambda/2) = \xi^2\f$.
     * @details For \f$\xi^2 > 0\f$, \f$\lambda = 2\operatorname{asinh}(h_x\xi/2) > 0\f$. For
     * \f$\xi^2 < 0\f$, \f$\lambda = -i\tau\f$ with \f$\tau = 2\arcsin(h_x\lvert\xi\rvert/2)\f$,
     * so \f$e^{-\lambda\lvert n\rvert} = e^{i\tau\lvert n\rvert}\f$ is the wave that leaves the
     * bunch with the time factor \f$e^{-i\beta k_zt}\f$ of a line \f$m > 0\f$ (E25.typ, start).
     * This is the limit of the decaying branch for \f$\xi^2 - i\epsilon\f$, \f$\epsilon \to 0^+\f$,
     * the causal limit of a frequency \f$\omega + i\epsilon\f$ (deduction).
     * @throws std::domain_error If \f$\xi^2\f$ is zero or not finite, or if \f$\xi^2 < 0\f$ and
     * \f$h_x^2\lvert\xi^2\rvert/4 \ge 1\f$.
     */
    inline Complex decayConstant(double xiSquared, double h) {
        const double s = 0.5 * h * std::sqrt(std::abs(xiSquared));
        if (!std::isfinite(xiSquared) || xiSquared == 0.0 || (xiSquared < 0.0 && !(s < 1.0)))
            throw std::domain_error("The E25 start has no Green's function at this k_y");
        if (xiSquared > 0.0)
            return {2.0 * std::asinh(s), 0.0};
        return {0.0, -2.0 * std::asin(s)};
    }

    /// \f$h_x^2/(2\sinh\lambda)\f$ for a real \f$\lambda\f$ or an imaginary \f$\lambda = -i\tau\f$.
    inline Complex greenFactor(Complex lambda, double h) {
        if (lambda.imag() == 0.0)
            return {h * h / (2.0 * std::sinh(lambda.real())), 0.0};
        // sinh(-i tau) = -i sin(tau), so h^2 / (2 sinh(lambda)) = i h^2 / (2 sin(tau)).
        return {0.0, h * h / (2.0 * std::sin(-lambda.imag()))};
    }

    /** @brief \f$\xi^2(k_y) = K_y^2 + K_z^2 - \Omega^2\f$ at a node of a panel.
     * @details On the two sides of the branch point \f$k_0\f$, with
     * \f$K_y(k_0)^2 = \Omega^2 - K_z^2\f$, the difference
     * \f$K_y^2 - K_y(k_0)^2 = (K_y + K_y(k_0))(4/h_y)\cos((k_y + k_0)h_y/4)
     * \sin((k_y - k_0)h_y/4)\f$ is formed with the exact \f$k_y - k_0 = \mp u^2\f$, so it keeps
     * its relative accuracy near \f$k_0\f$ (deduction from the sum formula of the sine).
     */
    inline double xiSquaredAt(PanelMap map, double u, double ky, double branch, double massSquared,
                              double h) {
        const double spatial = 2.0 / h * std::sin(0.5 * ky * h);
        if (map == PanelMap::Linear)
            return spatial * spatial + massSquared;
        const double offset   = map == PanelMap::BelowBranch ? -u * u : u * u;
        const double atBranch = 2.0 / h * std::sin(0.5 * branch * h);
        return (spatial + atBranch) * 4.0 / h * std::cos(0.25 * (ky + branch) * h)
               * std::sin(0.25 * offset * h);
    }

    /** @brief The values at one node of a panel evaluation.
     * @details lambda_m and factor_m are \f$\lambda\f$ and \f$h_x^2/(2\sinh\lambda)\f$,
     * edgeLow_m and edgeHigh_m the sums \f$A^-\f$ and \f$A^+\f$ of
     * TransverseSource::edgeSums(), weight_m the Gauss weight times
     * \f$\mathrm dk_y/\mathrm du\f$ times \f$\hat w^y(k_y)/\pi\f$, and wavenumber_m is
     * \f$k_y\f$.
     */
    struct NodeValue {
        Complex lambda_m, factor_m, edgeLow_m, edgeHigh_m;
        double weight_m, wavenumber_m;
    };

    /// \f$e^z\f$ on the host, with the functions of the standard library.
    inline Complex hostExp(const Complex& z) {
        return std::exp(z.real()) * Complex(std::cos(z.imag()), std::sin(z.imag()));
    }

    /** @brief The weights of the bunch along x and y and their supports, on the host and the
     * device, and the transform \f$\hat w^y\f$.
     */
    struct TransverseSource {
        std::vector<double> x_m, y_m;
        std::array<int, 2> supportX_m, supportY_m;
        Kokkos::View<double*> deviceX_m;
        double spacingY_m, trackY_m;

        explicit TransverseSource(const StartGeometry& geometry)
            : x_m(transverseWeights(geometry.cells_m[0], geometry.spacing_m[0], geometry.track_m[0],
                                    geometry.bunch_m.sigmaPerp_m))
            , y_m(transverseWeights(geometry.cells_m[1], geometry.spacing_m[1], geometry.track_m[1],
                                    geometry.bunch_m.sigmaPerp_m))
            , supportX_m(support(x_m))
            , supportY_m(support(y_m))
            , deviceX_m("E25 start weights x", x_m.size())
            , spacingY_m(geometry.spacing_m[1])
            , trackY_m(geometry.track_m[1]) {
            auto host = Kokkos::create_mirror_view(deviceX_m);
            for (std::size_t i = 0; i < x_m.size(); ++i)
                host(i) = x_m[i];
            Kokkos::deep_copy(deviceX_m, host);
        }

        /// \f$\hat w^y(k_y) = h_y\sum_j w_j^y\cos(k_yy_j)\f$, real because the weights are even.
        double transformY(double ky) const {
            double sum = 0.0;
            for (int j = supportY_m[0]; j <= supportY_m[1]; ++j)
                sum += y_m[j] * std::cos(ky * ((j + 0.5) * spacingY_m - trackY_m));
            return spacingY_m * sum;
        }

        /// \f$A^- = \sum_{i'} e^{-\lambda(i' - i_a)}w_{i'}\f$ and
        /// \f$A^+ = \sum_{i'} e^{-\lambda(i_b - i')}w_{i'}\f$ over the support \f$[i_a, i_b]\f$.
        std::array<Complex, 2> edgeSums(Complex lambda) const {
            std::array<Complex, 2> sums{};
            for (int i = supportX_m[0]; i <= supportX_m[1]; ++i) {
                sums[0] += hostExp(-lambda * double(i - supportX_m[0])) * x_m[i];
                sums[1] += hostExp(-lambda * double(supportX_m[1] - i)) * x_m[i];
            }
            return sums;
        }
    };

    /** @brief \f$P(i, q) = h_x^2/(2\sinh\lambda_q)\sum_{i'}e^{-\lambda_q\lvert i -
     * i'\rvert}w_{i'}\f$, the sum over \f$i'\f$ in E25.typ, Eq. (E25-start-state), at every node q.
     * @details Inside the support \f$[i_a, i_b]\f$ of the weights the sum is direct. Below and
     * above it, \f$e^{-\lambda(i_a - i)}A^-\f$ and \f$e^{-\lambda(i - i_b)}A^+\f$ give the same
     * sum (deduction).
     */
    inline void rowProfile(Kokkos::View<Complex**> profile, Kokkos::View<const NodeValue*> nodes,
                           Kokkos::View<const double*> weights, std::array<int, 2> support) {
        const int low = support[0], high = support[1];
        Kokkos::parallel_for(
            "E25 start row profile",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {profile.extent(0), profile.extent(1)}),
            KOKKOS_LAMBDA(int i, int q) {
                const NodeValue node = nodes(q);
                Complex sum          = 0.0;
                if (i < low)
                    sum = Kokkos::exp(-node.lambda_m * double(low - i)) * node.edgeLow_m;
                else if (i > high)
                    sum = Kokkos::exp(-node.lambda_m * double(i - high)) * node.edgeHigh_m;
                else
                    for (int k = low; k <= high; ++k)
                        sum +=
                            Kokkos::exp(-node.lambda_m * double(Kokkos::abs(i - k))) * weights(k);
                profile(i, q) = node.factor_m * sum;
            });
    }

    /** @brief \f$C(q, j) = \mathrm{weight}_q\cos(k_qy_j)\f$ with \f$y_j = (j + 1/2)h_y\f$,
     * and the bound \f$\lvert\mathrm{weight}_q\rvert(R + R_\phi k_qy_j)\f$ of the rounding of
     * the terms with C, in units of the machine epsilon.
     * @details R is ROUNDING_ALLOWANCE (comparePanel()). The argument \f$k_qy_j\f$ comes from
     * a few rounded operations, each with a relative rounding of at most \f$u = \epsilon/2\f$
     * [higham2019ProbabilisticRoundingError, Eq. (1.2)], so its rounding is a few
     * \f$\epsilon k_qy_j\f$. The cosine passes it on with a factor of at most one, so the
     * rounding of C does not vanish where the cosine does (deduction). \f$R_\phi\f$ is
     * PHASE_ALLOWANCE.
     */
    inline void cosines(Kokkos::View<double**> across, Kokkos::View<double**> bound,
                        Kokkos::View<const NodeValue*> nodes, double spacing) {
        const double rounding = ROUNDING_ALLOWANCE, phaseRounding = PHASE_ALLOWANCE;
        Kokkos::parallel_for(
            "E25 start cosines",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {across.extent(0), across.extent(1)}),
            KOKKOS_LAMBDA(int q, int j) {
                const double phase = nodes(q).wavenumber_m * (j + 0.5) * spacing;
                across(q, j)       = nodes(q).weight_m * Kokkos::cos(phase);
                bound(q, j)        = Kokkos::abs(nodes(q).weight_m)
                              * (rounding + phaseRounding * Kokkos::abs(phase));
            });
    }

    /** @brief The device arrays of one panel evaluation.
     * @details profile_m is \f$P(i, q)\f$ of rowProfile(), across_m and bound_m are
     * \f$C(q, j)\f$ and its bound of cosines(). panel_m receives the estimate of the two
     * halves and panelError_m the magnitude of the difference of the two estimates.
     */
    struct PanelWork {
        Kokkos::View<Complex**> profile_m, panel_m;
        Kokkos::View<double**> across_m, bound_m, panelError_m;
    };

    /** @brief The comparison of the two estimates of a panel.
     * @details excess_m is the largest difference of the two estimates less its rounding
     * allowance, size_m the largest magnitude of the estimate of the two halves.
     */
    struct PanelComparison {
        double excess_m, size_m;
    };

    /// The bound of the rounding of a term \f$pC\f$ without a square root:
    /// \f$(\lvert\mathrm{Re}\,p\rvert + \lvert\mathrm{Im}\,p\rvert)\f$ times the bound of C.
    KOKKOS_INLINE_FUNCTION double termBound(const Complex& p, double bound) {
        return (Kokkos::abs(p.real()) + Kokkos::abs(p.imag())) * bound;
    }

    /** @brief A value for a largest-value reduction: infinity for a value that is not finite.
     * @details Kokkos::Max, std::max and MPI_MAX drop a NaN, but they keep an infinity, and
     * a comparison with a tolerance rejects it.
     */
    KOKKOS_INLINE_FUNCTION double finiteOrInfinity(double value) {
        return Kokkos::isfinite(value) ? value : Kokkos::Experimental::infinity_v<double>;
    }

    /** @brief The part of a panel integral that does not depend on the sample: \f$\sum_qS_q\f$
     * for the rule on the whole panel and for the rules on its two halves, and the bound of
     * its rounding in units of the machine epsilon.
     * @details Zero for every line except the line \f$m = 0\f$ (LineIntegral::integrateMean()).
     */
    struct PanelSubtraction {
        Complex whole_m = 0.0, halves_m = 0.0;
        double bound_m = 0.0;
    };

    /** @brief The panel integral \f$\sum_qP(i,q)C(q,j) - \sum_qS_q\f$ by the rule on the whole
     * panel and by the rules on its two halves.
     * @details A sum of n terms t has a rounding of at most \f$\gamma_n\sum\lvert t\rvert\f$
     * with \f$\gamma_n = nu/(1 - nu)\f$ and the unit roundoff \f$u = \epsilon/2\f$
     * [higham2019ProbabilisticRoundingError, Eqs. (1.1), (3.5)]. For the 16 and the 32 terms
     * of the two estimates and their difference this is about \f$16\epsilon\f$ times the sum of
     * the magnitudes of the terms (deduction, separately for the real and the imaginary
     * part). The excess is the difference less \f$\epsilon\f$ times the sum of the term
     * bounds of cosines() and of the bound of the subtraction, with ROUNDING_ALLOWANCE = 64
     * in place of 16. The larger factor also covers the rounding of the values of \f$P\f$. A
     * value that is not finite gives an infinite excess. The subtraction follows the sums, so a
     * line without one has the sums and the rounding of a panel without the term.
     */
    inline PanelComparison comparePanel(const PanelWork& work, int n,
                                        const PanelSubtraction& subtraction) {
        const auto profile = work.profile_m, panel = work.panel_m;
        const auto across = work.across_m, bound = work.bound_m, panelError = work.panelError_m;
        const double epsilon          = std::numeric_limits<double>::epsilon();
        const Complex subtractedWhole = subtraction.whole_m;
        const Complex subtractedHalf  = subtraction.halves_m;
        const double subtractedBound  = subtraction.bound_m;
        double excess = 0.0, size = 0.0;
        Kokkos::parallel_reduce(
            "E25 start panel",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {panel.extent(0), panel.extent(1)}),
            KOKKOS_LAMBDA(int i, int j, double& largestExcess, double& largestValue) {
                Complex whole = 0.0, halves = 0.0;
                double terms = 0.0;
                for (int q = 0; q < 3 * n; ++q) {
                    (q < n ? whole : halves) += profile(i, q) * across(q, j);
                    terms += termBound(profile(i, q), bound(q, j));
                }
                whole -= subtractedWhole;
                halves -= subtractedHalf;
                terms += subtractedBound;
                panel(i, j)      = halves;
                panelError(i, j) = Kokkos::abs(whole - halves);
                largestExcess    = Kokkos::max(largestExcess,
                                               finiteOrInfinity(panelError(i, j) - epsilon * terms));
                largestValue     = Kokkos::max(largestValue, finiteOrInfinity(Kokkos::abs(halves)));
            },
            Kokkos::Max<double>(excess), Kokkos::Max<double>(size));
        return {excess, size};
    }

    /// \f$\Psi_m\f$ of one line at the samples of the half plane \f$y > 0\f$, contiguous as a
    /// line of StartState.
    using LineValues = Kokkos::View<Complex**, Kokkos::LayoutRight>;

    /// Add an accepted panel to the line and return the largest \f$\lvert\Psi_m\rvert\f$.
    inline double addPanel(LineValues value, Kokkos::View<double**> error, const PanelWork& work) {
        const Kokkos::View<const Complex**> panel     = work.panel_m;
        const Kokkos::View<const double**> panelError = work.panelError_m;
        double largest                                = 0.0;
        Kokkos::parallel_reduce(
            "E25 start accept panel",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {value.extent(0), value.extent(1)}),
            KOKKOS_LAMBDA(int i, int j, double& partial) {
                value(i, j) += panel(i, j);
                error(i, j) += panelError(i, j);
                partial = Kokkos::max(partial, finiteOrInfinity(Kokkos::abs(value(i, j))));
            },
            Kokkos::Max<double>(largest));
        return largest;
    }

    /// The largest error estimate of a line relative to its largest value, zero for a line
    /// without error and infinity for values that are not finite.
    inline double relativeError(Kokkos::View<const Complex**, Kokkos::LayoutRight> value,
                                Kokkos::View<const double**> error) {
        double largestError = 0.0, largestValue = 0.0;
        Kokkos::parallel_reduce(
            "E25 start line error",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {value.extent(0), value.extent(1)}),
            KOKKOS_LAMBDA(int i, int j, double& e, double& v) {
                e = Kokkos::max(e, finiteOrInfinity(error(i, j)));
                v = Kokkos::max(v, finiteOrInfinity(Kokkos::abs(value(i, j))));
            },
            Kokkos::Max<double>(largestError), Kokkos::Max<double>(largestValue));
        if (largestError == 0.0)
            return 0.0;
        const double ratio = largestError / largestValue;
        return std::isfinite(ratio) ? ratio : std::numeric_limits<double>::infinity();
    }

    /** @brief The integral of one line over \f$k_y\f$ at every sample of the half plane
     * \f$y > 0\f$, with its error estimate.
     * @details value() at (i, j) is \f$\Psi_m\f$ at the cell \f$(i, N_y/2 + j)\f$, the cell
     * with \f$y_j = (j + 1/2)h_y\f$ from the track. The cell \f$(i, N_y/2 - 1 - j)\f$ has the
     * same value. error_m holds the sum of the error estimates of the accepted panels. One
     * object integrates one line after the other in the same arrays.
     */
    class LineIntegral {
    public:
        LineIntegral(const StartGeometry& geometry, const TransverseSource& source,
                     const GaussRule& rule)
            : geometry_m(geometry)
            , source_m(source)
            , rule_m(rule)
            , value_m("E25 start line", geometry.cells_m[0], geometry.cells_m[1] / 2)
            , error_m("E25 start error", value_m.extent(0), value_m.extent(1))
            , work_m(panelWork(value_m, 3 * rule.node_m.size()))
            , nodes_m("E25 start nodes", 3 * rule.node_m.size())
            , hostNodes_m(Kokkos::create_mirror_view(nodes_m)) {}

        /** @brief Integrate one line and return the largest error estimate relative to the
         * largest \f$\lvert\Psi_m\rvert\f$.
         * @throws std::domain_error If the line has no steady state or a panel does not
         * converge within MAX_BISECTIONS.
         */
        double integrate(double massSquared) {
            massSquared_m = massSquared;
            branch_m      = branchPoint(massSquared);
            meanLine_m    = false;
            return integrateLine();
        }

        /** @brief Integrate the line \f$m = 0\f$ of E28.typ, section "start", and return the
         * largest error estimate relative to the largest \f$\lvert\Psi_0\rvert\f$.
         * @details With \f$k_z = 0\f$ and \f$\Omega = 0\f$, \f$\xi = K_y\f$, and the integrand
         * grows as \f$\lvert k_y\rvert^{-1}\f$ at \f$k_y = 0\f$. E28.typ replaces
         * \f$e^{ik_yy_j}\mathcal G_{i-i'}\f$ by \f$e^{ik_yy_j}\mathcal G_{i-i'} - \mathcal G_0\f$.
         * The sum over \f$i'\f$ of the second term is \f$\mathcal G_0\sum_{i'}w^x_{i'}\f$, the
         * same for every sample (meanSubtraction()). On \f$[0, \pi/h_y]\f$ the rule integrates
         * the even part, \f$h_x^2N/(2\sinh\lambda)\f$ with
         * \f$N = \cos(k_yy_j)e^{-\lambda\lvert i-i'\rvert} - 1\f$. N is analytic and zero at
         * \f$k_y = 0\f$, and \f$\sinh\lambda\f$ has a simple zero there, because \f$\lambda\f$
         * is analytic with a simple zero at \f$k_y = 0\f$. So the integrand is finite and
         * analytic on \f$[0, \pi/h_y]\f$ (deduction), and the panels have the uniform width of
         * the lines away from \f$k_y = 0\f$.
         *
         * Near \f$k_y = 0\f$ the two terms nearly cancel, and the sum of the magnitudes of
         * \f$S_q\f$ on a panel \f$[0, L]\f$ does not fall with L. So the rounding allowance of
         * comparePanel() has a floor on the first panel, and the panel is accepted there by
         * this floor. The error estimate of the panel is the difference of the two rules
         * without the allowance, and startState() refuses the line if it exceeds
         * START_ACCURACY.
         */
        double integrateMean() {
            massSquared_m = 0.0;
            branch_m      = 0.0;
            meanLine_m    = true;
            weightSumX_m  = 0.0;
            for (double weight : source_m.x_m)
                weightSumX_m += weight;
            return integrateLine();
        }

        /// \f$\Psi_m\f$ of the last integrated line.
        Kokkos::View<const Complex**, Kokkos::LayoutRight> value() const { return value_m; }

    private:
        /// Integrate the line of massSquared_m and branch_m, or the line m = 0 (meanLine_m).
        double integrateLine() {
            Kokkos::deep_copy(value_m, Complex(0.0));
            Kokkos::deep_copy(error_m, 0.0);
            scale_m = 0.0;
            for (const auto& panel : initialPanels())
                integratePanel(panel);
            return relativeError(value_m, error_m);
        }

        /// The device arrays of a panel evaluation for a line and 3n nodes.
        static PanelWork panelWork(const LineValues& value, std::size_t nodes) {
            const std::size_t rows = value.extent(0), columns = value.extent(1);
            return {Kokkos::View<Complex**>("E25 start row profile", rows, nodes),
                    Kokkos::View<Complex**>("E25 start panel", rows, columns),
                    Kokkos::View<double**>("E25 start cosines", nodes, columns),
                    Kokkos::View<double**>("E25 start cosine bounds", nodes, columns),
                    Kokkos::View<double**>("E25 start panel error", rows, columns)};
        }

        /// \f$\pi/h_y\f$, the end of the integral.
        double highest() const { return Kokkos::numbers::pi / geometry_m.spacing_m[1]; }

        /** @brief \f$k_0\f$ with \f$K_y(k_0)^2 = \Omega^2 - K_z^2\f$, or zero without a branch
         * point (\f$K_z^2 - \Omega^2 > 0\f$).
         */
        double branchPoint(double massSquared) const {
            if (!std::isfinite(massSquared) || massSquared == 0.0)
                throw std::domain_error("A line of the E25 start has no steady state");
            if (massSquared > 0.0)
                return 0.0;
            const double h = geometry_m.spacing_m[1], s = 0.5 * h * std::sqrt(-massSquared);
            if (!(s < 1.0))
                throw std::domain_error("The E25 start has a branch point beyond pi / h_y");
            return 2.0 / h * std::asin(s);
        }

        /** @brief The panels of the line: one period of \f$\cos(k_yy)\f$ at the largest
         * \f$y\f$ of the box per panel, refined toward \f$k_y = 0\f$ or split at \f$k_0\f$. The
         * line \f$m = 0\f$ has panels of this width from \f$k_y = 0\f$ on.
         */
        std::vector<Panel> initialPanels() const {
            const double step =
                2.0 * Kokkos::numbers::pi / ((value_m.extent(1) - 0.5) * geometry_m.spacing_m[1]);
            if (meanLine_m)
                return linearPanels(highest(), step, step);
            if (branch_m == 0.0)
                return linearPanels(highest(), std::sqrt(massSquared_m), step);
            auto panels      = branchPanels(PanelMap::BelowBranch, branch_m, step);
            const auto above = branchPanels(PanelMap::AboveBranch, highest() - branch_m, step);
            panels.insert(panels.end(), above.begin(), above.end());
            return panels;
        }

        /// Bisect a panel until its estimate meets the tolerance, and add the accepted parts.
        void integratePanel(const Panel& initial) {
            std::vector<Panel> pending{initial};
            while (!pending.empty()) {
                const Panel panel = pending.back();
                pending.pop_back();
                if (accept(panel))
                    continue;
                if (panel.depth_m >= MAX_BISECTIONS)
                    throw std::domain_error("A panel of the E25 start does not converge");
                const double middle = 0.5 * (panel.low_m + panel.high_m);
                pending.push_back({panel.map_m, middle, panel.high_m, panel.depth_m + 1});
                pending.push_back({panel.map_m, panel.low_m, middle, panel.depth_m + 1});
            }
        }

        /** @brief Evaluate the three rules of a panel and add the result of the two halves if
         * the largest difference to the whole-panel rule, less its rounding allowance, is at
         * most START_ACCURACY times the largest \f$\lvert\Psi_m\rvert\f$, in proportion to
         * the length of the panel.
         * @details The largest \f$\lvert\Psi_m\rvert\f$ is that of the sum of the accepted
         * panels and the current panel. It can differ from that of the complete line, so the
         * sum of the tolerances does not bound the error of the line. startState() therefore
         * compares the error estimate of every line with START_ACCURACY at the end. A value
         * that is not finite gives an infinite excess, which rejects the panel.
         */
        bool accept(const Panel& panel) {
            loadNodes(panel);
            e25::rowProfile(work_m.profile_m, nodes_m, source_m.deviceX_m, source_m.supportX_m);
            e25::cosines(work_m.across_m, work_m.bound_m, nodes_m, geometry_m.spacing_m[1]);
            const int n            = static_cast<int>(rule_m.node_m.size());
            const auto comparison  = comparePanel(work_m, n, meanSubtraction(n));
            const double share     = wavenumberLength(panel) / highest();
            const double tolerance = START_ACCURACY * std::max(scale_m, comparison.size_m) * share;
            if (!(comparison.excess_m <= tolerance))
                return false;
            scale_m = e25::addPanel(value_m, error_m, work_m);
            return true;
        }

        /** @brief Copy the nodes of the rule on the panel (0 to n-1) and on its two halves (n
         * to 2n-1 and 2n to 3n-1) to the device.
         */
        void loadNodes(const Panel& panel) {
            const std::size_t n = rule_m.node_m.size();
            const double middle = 0.5 * (panel.low_m + panel.high_m);
            const std::array<std::array<double, 2>, 3> intervals{
                {{panel.low_m, panel.high_m}, {panel.low_m, middle}, {middle, panel.high_m}}};
            for (std::size_t r = 0; r < 3; ++r)
                for (std::size_t q = 0; q < n; ++q)
                    hostNodes_m(r * n + q) = nodeValue(panel.map_m, intervals[r], q);
            Kokkos::deep_copy(nodes_m, hostNodes_m);
        }

        /** @brief \f$S_q = \mathrm{weight}_q\,\mathcal G_0(k_q)\sum_{i'}w^x_{i'}\f$ of the line
         * \f$m = 0\f$, summed over the nodes of each rule, zero for every other line.
         * @details \f$\mathcal G_0 = h_x^2/(2\sinh\lambda)\f$ is the factor of the node, and the
         * weight is that of cosines(), so \f$S_q\f$ is the term of \f$\mathcal G_0\f$ in
         * integrateMean(). Its rounding bound is ROUNDING_ALLOWANCE times
         * \f$\lvert\mathrm{Re}\,S_q\rvert + \lvert\mathrm{Im}\,S_q\rvert\f$, as for the other
         * terms in comparePanel().
         */
        PanelSubtraction meanSubtraction(int n) const {
            PanelSubtraction subtraction;
            if (!meanLine_m)
                return subtraction;
            for (int q = 0; q < 3 * n; ++q) {
                const NodeValue& node = hostNodes_m(q);
                const Complex term    = node.factor_m * (node.weight_m * weightSumX_m);
                (q < n ? subtraction.whole_m : subtraction.halves_m) += term;
                subtraction.bound_m +=
                    ROUNDING_ALLOWANCE * (std::abs(term.real()) + std::abs(term.imag()));
            }
            return subtraction;
        }

        /// The values at the Gauss node q of an interval of the variable of a map.
        NodeValue nodeValue(PanelMap map, const std::array<double, 2>& interval,
                            std::size_t q) const {
            const double half      = 0.5 * (interval[1] - interval[0]);
            const double u         = interval[0] + half * (1.0 + rule_m.node_m[q]);
            const auto [ky, slope] = wavenumberAt(map, u, branch_m);
            const auto& h          = geometry_m.spacing_m;
            const Complex lambda =
                decayConstant(xiSquaredAt(map, u, ky, branch_m, massSquared_m, h[1]), h[0]);
            const auto edge = source_m.edgeSums(lambda);
            return {
                lambda,
                greenFactor(lambda, h[0]),
                edge[0],
                edge[1],
                rule_m.weight_m[q] * half * slope * source_m.transformY(ky) / Kokkos::numbers::pi,
                ky};
        }

        const StartGeometry& geometry_m;
        const TransverseSource& source_m;
        const GaussRule& rule_m;
        LineValues value_m;
        Kokkos::View<double**> error_m;
        PanelWork work_m;
        Kokkos::View<NodeValue*> nodes_m;
        Kokkos::View<NodeValue*>::host_mirror_type hostNodes_m;
        double massSquared_m = 0.0, branch_m = 0.0, scale_m = 0.0;
        /// True for the line m = 0, with \f$\sum_{i'}w^x_{i'}\f$ in weightSumX_m.
        bool meanLine_m     = false;
        double weightSumX_m = 0.0;
    };

    /** @brief \f$\Psi_m\f$ of every line at the samples of the half plane \f$y > 0\f$ (index
     * m - firstLine_m first, so that each line is contiguous), and the largest relative error
     * estimate of all lines.
     * @details firstLine_m is 1 for the start of E25.typ and 0 for a start with the line
     * \f$m = 0\f$ (E28.typ).
     */
    struct StartState {
        Kokkos::View<Complex***, Kokkos::LayoutRight> value_m;
        double integralError_m;
        int firstLine_m = 1;
    };

    /// Add a view over the ranks; every rank then holds the sum.
    inline void sumOverRanks(Kokkos::View<Complex***, Kokkos::LayoutRight> value,
                             MPI_Comm communicator) {
        auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, value);
        if (host.span() > std::size_t(std::numeric_limits<int>::max() / 2))
            throw std::length_error("The E25 start state is too large for one MPI_Allreduce");
        MPI_Allreduce(MPI_IN_PLACE, reinterpret_cast<double*>(host.data()), int(2 * host.span()),
                      MPI_DOUBLE, MPI_SUM, communicator);
        Kokkos::deep_copy(value, host);
    }

    /** @brief Integrate the lines with the index \f$\equiv\f$ rank modulo the number of ranks
     * into the state, and return the largest relative error estimate of them.
     * @details The index l holds the line \f$m = l +\f$ firstLine_m. The line \f$m = 0\f$
     * has its own integral (LineIntegral::integrateMean()).
     */
    inline double integrateLines(StartState& state, const StartGeometry& geometry, int rank,
                                 int size) {
        const TransverseSource source(geometry);
        const GaussRule rule(GAUSS_NODES);
        LineIntegral integral(geometry, source, rule);
        double error = 0.0;
        for (int index = rank; index < int(state.value_m.extent(0)); index += size) {
            const int m = index + state.firstLine_m;
            error       = std::max(error, m == 0 ? integral.integrateMean()
                                                 : integral.integrate(lineMassSquared(geometry, m)));
            Kokkos::deep_copy(Kokkos::subview(state.value_m, index, Kokkos::ALL, Kokkos::ALL),
                              integral.value());
        }
        return error;
    }

    /** @brief Throw on every rank if one rank failed: with its message on a failed rank, and
     * with a general message on the other ranks.
     * @details Without this the other ranks would wait in the next collective operation.
     */
    inline void throwIfAnyFailed(const std::string& failure, MPI_Comm communicator) {
        int failed = failure.empty() ? 0 : 1;
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, communicator);
        if (failed != 0)
            throw std::domain_error(failure.empty() ? "Another rank failed in the E25 start"
                                                    : failure);
    }

    /** @brief A state of zeros for the lines \f$1 \le m \le m_\mathrm{max}\f$, or
     * \f$0 \le m \le m_\mathrm{max}\f$ with the line of the mean.
     */
    inline StartState emptyState(const StartGeometry& geometry, bool withMean) {
        const int first = withMean ? 0 : 1;
        const int lines = highestLine(geometry.bunch_m.sigmaZ_m, geometry.periodZ_m) + 1 - first;
        return {{"E25 start state", std::size_t(lines), std::size_t(geometry.cells_m[0]),
                 std::size_t(geometry.cells_m[1] / 2)},
                0.0,
                first};
    }

    /** @brief Integrate every line \f$1 \le m \le m_\mathrm{max}\f$, and with withMean also
     * the line \f$m = 0\f$ (E28.typ, start), distributed over the ranks.
     * @details Each rank integrates its lines into an array of zeros, and the sum over the
     * ranks completes it. The order of the additions of a line does not depend on the number
     * of ranks, so the state is the same on every number of ranks.
     * @throws std::domain_error On every rank, if a line fails on one rank or the largest
     * error estimate is not at most START_ACCURACY (E25.typ, start).
     */
    inline StartState startState(const StartGeometry& geometry, MPI_Comm communicator,
                                 bool withMean = false) {
        StartState state = emptyState(geometry, withMean);
        int rank = 0, size = 1;
        MPI_Comm_rank(communicator, &rank);
        MPI_Comm_size(communicator, &size);
        std::string failure;
        try {
            state.integralError_m = integrateLines(state, geometry, rank, size);
        } catch (const std::exception& error) {
            failure = error.what();
        }
        throwIfAnyFailed(failure, communicator);
        sumOverRanks(state.value_m, communicator);
        MPI_Allreduce(MPI_IN_PLACE, &state.integralError_m, 1, MPI_DOUBLE, MPI_MAX, communicator);
        if (!(state.integralError_m <= START_ACCURACY))
            throw std::domain_error("The E25 start does not reach START_ACCURACY");
        return state;
    }

    /** @brief \f$c_m e^{ik_z(z_k - \beta t)}\f$ for every line and every owned cell layer k, with
     * \f$c_m = 2\hat\rho_m\f$ or \f$2\hat J_m\f$.
     * @details \f$z_k\f$ is the place of the sample, from the lower corner \f$-L_z/2\f$ and the
     * offset along z of the LevelContract. \f$\beta t\f$ is reduced by whole periods as in the
     * source; every \f$k_z\f$ is a multiple of \f$2\pi/L_z\f$, so the phase does not change.
     */
    inline Kokkos::View<Complex**> lineFactors(const StartGeometry& geometry, int lines,
                                               int firstLayer, int layers, double offsetZ,
                                               double time, unsigned coefficient) {
        Kokkos::View<Complex**> factors("E25 start line factors", lines, layers);
        auto host         = Kokkos::create_mirror_view(factors);
        const double beta = geometry.bunch_m.beta_m, hz = geometry.spacing_m[2];
        const double shift = beta * time - std::round(beta * time / LENGTH_Z) * LENGTH_Z;
        for (int m = 1; m <= lines; ++m) {
            const double kz = 2.0 * Kokkos::numbers::pi * m / LENGTH_Z;
            const double c  = 2.0 * sourceCoefficients(geometry, kz)[coefficient];
            for (int k = 0; k < layers; ++k) {
                const double z = (firstLayer + k + 0.5 + offsetZ) * hz - 0.5 * LENGTH_Z;
                host(m - 1, k) = c * hostExp(Complex(0.0, kz * (z - shift)));
            }
        }
        Kokkos::deep_copy(factors, host);
        return factors;
    }

    /** @brief The value of a component in the cell (i, j) with the factors of the layer k.
     * @details The half plane \f$y > 0\f$ holds the cells \f$j \ge N_y/2\f$; the cell
     * \f$N_y/2 - 1 - j'\f$ has the value of \f$N_y/2 + j'\f$.
     */
    KOKKOS_INLINE_FUNCTION double stateValue(
        const Kokkos::View<const Complex***, Kokkos::LayoutRight>& value,
        const Kokkos::View<const Complex**>& factors, int i, int j, int k) {
        const int half = static_cast<int>(value.extent(2));
        const int row  = j >= half ? j - half : half - 1 - j;
        double sum     = 0.0;
        for (int m = 0; m < static_cast<int>(value.extent(0)); ++m)
            sum += (value(m, i, row) * factors(m, k)).real();
        return sum;
    }

    /** @brief The places and the times of one potential slot: the offsets along z of
     * \f$\phi\f$ and \f$A_z\f$ and their two times.
     */
    struct SlotTimes {
        double offsetPhi_m, offsetVector_m, timePhi_m, timeVector_m;
    };

    /** @brief Write \f$\phi = \mathrm{Re}\sum_l\Psi_l\,F^\phi_{lk}\f$ and
     * \f$A_z = \mathrm{Re}\sum_l\Psi_l\,F^A_{lk}\f$ into the owned cells of one slot;
     * \f$A_x\f$ and \f$A_y\f$ are zero.
     * @details The factors \f$F_{lk}\f$ of the line index l and the owned cell layer k hold
     * the coefficient, the phase along z and, in E28.typ, the window.
     */
    inline void writeSlotValues(AJFourFieldsType& slot, const StartState& state,
                                const Kokkos::View<const Complex**>& phi,
                                const Kokkos::View<const Complex**>& vector) {
        const auto local = slot.getLayout().getLocalNDIndex();
        const Kokkos::View<const Complex***, Kokkos::LayoutRight> value = state.value_m;
        const auto view                                                 = slot.getView();
        const int g = slot.getNghost(), firstX = local[0].first(), firstY = local[1].first();
        Kokkos::parallel_for(
            "E25 start slot", slot.getFieldRangePolicy(), KOKKOS_LAMBDA(int i, int j, int k) {
                const int x = i - g + firstX, y = j - g + firstY;
                view(i, j, k)[0] = stateValue(value, phi, x, y, k - g);
                view(i, j, k)[1] = 0.0;
                view(i, j, k)[2] = 0.0;
                view(i, j, k)[3] = stateValue(value, vector, x, y, k - g);
            });
        Kokkos::fence();
    }

    /** @brief Write \f$\phi\f$ and \f$A_z\f$ of the start of E25.typ into the owned cells of
     * one slot; \f$A_x\f$ and \f$A_y\f$ are zero.
     * @throws std::invalid_argument If the state has the line \f$m = 0\f$, which lineFactors()
     * does not have.
     */
    inline void writeSlot(AJFourFieldsType& slot, const StartState& state,
                          const StartGeometry& geometry, const SlotTimes& times) {
        if (state.firstLine_m != 1)
            throw std::invalid_argument("The E25 start has no line m = 0");
        const auto local = slot.getLayout().getLocalNDIndex();
        const int lines = state.value_m.extent(0), layers = local[2].length();
        writeSlotValues(slot, state,
                        lineFactors(geometry, lines, local[2].first(), layers, times.offsetPhi_m,
                                    times.timePhi_m, 0),
                        lineFactors(geometry, lines, local[2].first(), layers, times.offsetVector_m,
                                    times.timeVector_m, 1));
    }

    /** @brief The places and the times of the slot of the completed-solve count, from the
     * LevelContract of the solver.
     */
    inline SlotTimes slotTimes(const Solver& solver, long long count) {
        const auto& contract = solver.levelContract();
        return {contract.positionOffset(Quantity::Phi, 0)[2],
                contract.positionOffset(Quantity::VectorPotential, 2)[2],
                solver.labelTime(Quantity::Phi, count),
                solver.labelTime(Quantity::VectorPotential, count)};
    }

    /** @brief Refuse a contract in which \f$\phi\f$ or \f$A_z\f$ is not at the cell center in
     * x and y, where the start evaluates \f$\Psi_m\f$.
     */
    inline void requireStartContract(const LevelContract& contract) {
        const auto phi    = contract.positionOffset(Quantity::Phi, 0);
        const auto vector = contract.positionOffset(Quantity::VectorPotential, 2);
        if (phi[0] != 0.0 || phi[1] != 0.0 || vector[0] != 0.0 || vector[1] != 0.0)
            throw std::invalid_argument(
                "The E25 start needs phi and A_z at the cell centers in x, y");
    }

    /** @brief Refuse a mesh on which the track is not on the middle plane along y, or whose
     * period along z is not \f$L_z\f$.
     * @details The start mirrors the half plane \f$y > 0\f$ at the middle plane
     * (stateValue()), and its lines have the wavenumbers \f$2\pi m/L_z\f$.
     */
    inline void requireStartMesh(const std::array<double, 3>& h, const ippl::NDIndex<3>& domain,
                                 const BoxSize& box) {
        const double middle = 0.5 * domain[1].length() * h[1];
        if (domain[1].length() % 2 != 0 || std::abs(middle - box.halfY_m) > 1e-12 * box.halfY_m)
            throw std::invalid_argument("The E25 start needs the track on the middle plane in y");
        if (std::abs(domain[2].length() * h[2] - LENGTH_Z) > 1e-12 * LENGTH_Z)
            throw std::invalid_argument("The E25 start needs the period L_z along z");
    }

    /// The geometry of the start of a run on the solver's mesh.
    inline StartGeometry startGeometry(Solver& solver, const RunPlan& plan) {
        const auto spacing = solver.A_n.get_mesh().getMeshSpacing();
        const std::array<double, 3> h{spacing[0], spacing[1], spacing[2]};
        const auto& domain = solver.A_n.getLayout().getDomain();
        const auto& box    = plan.case_m.box_m;
        requireStartMesh(h, domain, box);
        return {h,
                solver.getDt(),
                plan.bunch_m,
                {int(domain[0].length()), int(domain[1].length())},
                {box.dielectric_m, box.halfY_m}};
    }

    /** @brief Load the start of E25.typ into both potential slots and reconstruct the fields.
     * @details The current slot gets the times of the completed-solve count 0, the previous
     * slot those of the count -1, both from the LevelContract: \f$\phi\f$ at \f$t_{1/2}\f$ and
     * \f$t_{-1/2}\f$, \f$A_z\f$ at \f$t_0\f$ and \f$t_{-1}\f$ for R2. prepareHistories() fills the
     * halos and the ghosts of the Mur faces, as solver::loadHistory() does. The response of the
     * dielectric starts from zero: every cell gets the vacuum value (E25.typ, start).
     * @return The largest relative error estimate of the integrals.
     */
    inline double loadStart(Simulation& simulation, const RunPlan& plan) {
        auto& solver = simulation.solver();
        requireStartContract(solver.levelContract());
        const auto geometry = startGeometry(solver, plan);
        const auto state    = startState(geometry, solver.A_n.getLayout().comm);
        solver.markHistoryLoaded();
        for (long long count : {0LL, -1LL})
            writeSlot(count == 0 ? solver.A_n : solver.A_nm1, state, geometry,
                      slotTimes(solver, count));
        solver.prepareHistories();
        solver.evaluateInitialFields();
        return state.integralError_m;
    }
}  // namespace chdr::experiments::e25
