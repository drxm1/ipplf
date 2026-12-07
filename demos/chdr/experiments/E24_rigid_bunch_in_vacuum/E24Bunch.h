/** @file E24Bunch.h
 * @brief The bunch, the box and the two sources of E24.typ: the amounts of the lattice of
 * Gaussian bunches with its background, and the point values of the comparison E24-P.
 * @details Lengths are in millimeters, and \f$c_\mathrm{vac} = 1\f$, so a time is the
 * distance that light travels in it. The core mesh starts at zero on every axis. E24.typ puts
 * the lower corner of the cell (0, 0, 0) at BOX_LOWER, so every function here adds BOX_LOWER
 * to a mesh coordinate before it uses it.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include "core/solver/BoxSetup.h"
#include "core/source/RigidChargeAlongZ.h"

namespace chdr::experiments::e24 {
    /// Lorentz factor \f$\gamma\f$ of the bunch (E24.typ, table of the bunch).
    inline constexpr double GAMMA = 118.417;
    /// Rms widths \f$\sigma_x, \sigma_y, \sigma_z\f$ of the bunch.
    inline constexpr std::array<double, 3> SIGMA{1.0, 1.0, 3.0};
    /// Distance \f$a\f$ of the axis of the bunch from the plane x = 0.
    inline constexpr double AXIS_X = 5.0;
    /// Charge \f$Q\f$ of one bunch.
    inline constexpr double CHARGE = 1.0;
    /// Physical position of the lower corner of the cell (0, 0, 0).
    inline constexpr std::array<double, 3> BOX_LOWER{-24.0, -12.0, -18.75};
    /// Periods \f$L_x, L_y, L_z\f$ of the box.
    inline constexpr std::array<double, 3> BOX_LENGTH{48.0, 24.0, 37.5};

    /// \f$\beta = \sqrt{1 - \gamma^{-2}}\f$.
    inline double beta() {
        return std::sqrt(1.0 - 1.0 / (GAMMA * GAMMA));
    }

    /** @brief \f$\beta t\f$ minus the whole z periods that RigidChargeAlongZ removes.
     * @details The expression is the one of RigidChargeAlongZ, so a source, a start and a
     * reference at the same time use the same shifted coordinate.
     */
    KOKKOS_INLINE_FUNCTION double reducedShift(double beta, double time, double periodZ) {
        return beta * time - Kokkos::round(beta * time / periodZ) * periodZ;
    }

    /** @brief The charge of the lattice of bunches with its background in a box of comoving
     * coordinates (a source::RigidChargeModel).
     * @details The arguments are mesh coordinates, and \f$\zeta\f$ is reduced as in
     * RigidChargeAlongZ. With \f$\Phi_\sigma(u) = \tfrac12\operatorname{erf}(u/(\sqrt2\sigma))\f$
     * one bunch has the charge \f$Q\,w^x w^y w^z\f$, where each factor is a difference of
     * \f$\Phi_\sigma\f$ (E24.typ, Eq. (E24-amounts-gaussian)). The sum along z takes the copies
     * whose centers are \f$\zeta = -L_z, 0, L_z\f$, and along x and y only the bunch on the line
     * \f$(a, 0)\f$. requireExactlyZeroCopies() checks that every other copy adds exactly zero
     * for the arguments that RigidChargeAlongZ uses. The uniform background
     * \f$Q/(L_xL_yL_z)\f$ is subtracted (E24.typ, Eq. (E24-source)).
     * Q is additive in every argument. It is periodic along \f$\zeta\f$ with \f$L_z\f$ only
     * where the omitted copies are zero, which covers the arguments of RigidChargeAlongZ.
     */
    struct GaussianLattice {
        Kokkos::Array<double, 3> lower_m, sigma_m;
        double axisX_m, charge_m, periodZ_m, background_m;

        /// \f$\Phi_\sigma(\mathrm{high}) - \Phi_\sigma(\mathrm{low})\f$.
        KOKKOS_INLINE_FUNCTION static double share(double low, double high, double sigma) {
            const double scale = 1.0 / (Kokkos::sqrt(2.0) * sigma);
            return 0.5 * (Kokkos::erf(high * scale) - Kokkos::erf(low * scale));
        }

        KOKKOS_INLINE_FUNCTION double operator()(double xLow, double xHigh, double yLow,
                                                 double yHigh, double zetaLow,
                                                 double zetaHigh) const {
            const double x0 = lower_m[0] - axisX_m;
            const double wx = share(xLow + x0, xHigh + x0, sigma_m[0]);
            const double wy = share(yLow + lower_m[1], yHigh + lower_m[1], sigma_m[1]);
            double wz       = 0.0;
            for (int copy = -1; copy <= 1; ++copy) {
                const double z0 = lower_m[2] - copy * periodZ_m;
                wz += share(zetaLow + z0, zetaHigh + z0, sigma_m[2]);
            }
            const double volume = (xHigh - xLow) * (yHigh - yLow) * (zetaHigh - zetaLow);
            return charge_m * wx * wy * wz - background_m * volume;
        }
    };
    static_assert(source::RigidChargeModel<GaussianLattice>);

    /// The lattice of E24.typ with the z period of the solver's box.
    inline GaussianLattice gaussianLattice(double periodZ) {
        const double volume = BOX_LENGTH[0] * BOX_LENGTH[1] * BOX_LENGTH[2];
        return {{BOX_LOWER[0], BOX_LOWER[1], BOX_LOWER[2]},
                {SIGMA[0], SIGMA[1], SIGMA[2]},
                AXIS_X,
                CHARGE,
                periodZ,
                CHARGE / volume};
    }

    /** @brief Refuse a box in which an omitted copy of the bunch would not add exactly zero.
     * @details The nearest omitted copies have their centers at \f$a \pm L_x\f$ along x,
     * at \f$\pm L_y\f$ along y and at \f$\zeta = \pm 2L_z\f$ along z. The box reaches from
     * BOX_LOWER to BOX_LOWER + BOX_LENGTH. A cell or a face interval reaches at most
     * \f$L_z + \beta h_t/2\f$ in the reduced \f$\zeta\f$, because \f$\lvert z\rvert\f$ and the
     * reduced shift are at most \f$L_z/2\f$ and a face interval adds half a step. If
     * \f$\operatorname{erf}\f$ of the smallest distance rounds to one, the two values of
     * \f$\Phi_\sigma\f$ of such a copy are equal and their difference is exactly zero
     * (E24.typ, section "The source of E24").
     */
    inline void requireExactlyZeroCopies(double timeStep) {
        const double upperX = BOX_LOWER[0] + BOX_LENGTH[0], upperY = BOX_LOWER[1] + BOX_LENGTH[1];
        const std::array<double, 3> distance{
            std::min(BOX_LOWER[0] - (AXIS_X - BOX_LENGTH[0]), AXIS_X + BOX_LENGTH[0] - upperX),
            std::min(BOX_LOWER[1] + BOX_LENGTH[1], BOX_LENGTH[1] - upperY),
            BOX_LENGTH[2] - 0.5 * beta() * timeStep};
        for (unsigned d = 0; d < 3; ++d)
            if (distance[d] <= 0.0 || std::erf(distance[d] / (std::sqrt(2.0) * SIGMA[d])) != 1.0)
                throw std::invalid_argument("An omitted copy of the E24 bunch is not zero");
    }

    /// The amounts of E24.typ, Eq. (E24-amounts), for the solver after its start is loaded.
    template <class PotentialSolverBase>
    source::RigidChargeAlongZ<GaussianLattice> makeAmounts(
        solver::ChdrSolver<PotentialSolverBase>& solver) {
        const double periodZ = source::rigidChargeGeometry(solver).periodZ_m;
        if (std::abs(periodZ - BOX_LENGTH[2]) > 1e-12 * BOX_LENGTH[2])
            throw std::invalid_argument("The E24 source needs the periodic z length of E24.typ");
        requireExactlyZeroCopies(solver.getDt());
        return source::makeRigidChargeAlongZ(solver, gaussianLattice(periodZ), beta());
    }

    /** @brief The point values of E24-P, E24.typ, Eq. (E24-point-values).
     * @details writeSource() calls the sampler at the place and the time of each component,
     * so it returns \f$\rho\f$ of Eq. (E24-source) for component 0, \f$J_z = \beta\rho\f$ for
     * component 3 and zero otherwise. The copies along z and the reduction of \f$\beta t\f$
     * are those of GaussianLattice.
     */
    struct GaussianLatticePoints {
        GaussianLattice lattice_m;
        double beta_m;

        /// Charge density at a mesh place and a time.
        KOKKOS_INLINE_FUNCTION double density(double x, double y, double z, double time) const {
            const auto& s  = lattice_m.sigma_m;
            const double u = x + lattice_m.lower_m[0] - lattice_m.axisX_m;
            const double v = y + lattice_m.lower_m[1];
            const double zeta =
                z + lattice_m.lower_m[2] - reducedShift(beta_m, time, lattice_m.periodZ_m);
            double along = 0.0;
            for (int copy = -1; copy <= 1; ++copy) {
                const double w = zeta - copy * lattice_m.periodZ_m;
                along += Kokkos::exp(-w * w / (2.0 * s[2] * s[2]));
            }
            const double peak =
                lattice_m.charge_m
                / (Kokkos::pow(2.0 * Kokkos::numbers::pi, 1.5) * s[0] * s[1] * s[2]);
            const double across =
                Kokkos::exp(-u * u / (2.0 * s[0] * s[0]) - v * v / (2.0 * s[1] * s[1]));
            return peak * across * along - lattice_m.background_m;
        }

        KOKKOS_INLINE_FUNCTION double operator()(double x, double y, double z, double time,
                                                 unsigned component) const {
            if (component == 0)
                return density(x, y, z, time);
            return component == 3 ? beta_m * density(x, y, z, time) : 0.0;
        }
    };
    static_assert(solver::FieldComponentSampler<GaussianLatticePoints>);

    /// The point values of E24-P for the solver's box.
    template <class PotentialSolverBase>
    GaussianLatticePoints makePointValues(solver::ChdrSolver<PotentialSolverBase>& solver) {
        const double periodZ = source::rigidChargeGeometry(solver).periodZ_m;
        if (std::abs(periodZ - BOX_LENGTH[2]) > 1e-12 * BOX_LENGTH[2])
            throw std::invalid_argument("The E24 source needs the periodic z length of E24.typ");
        return {gaussianLattice(periodZ), beta()};
    }
}  // namespace chdr::experiments::e24
