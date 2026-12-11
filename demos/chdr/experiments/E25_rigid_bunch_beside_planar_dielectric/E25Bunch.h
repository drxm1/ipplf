/** @file E25Bunch.h
 * @brief The source of E25.typ: the amounts of the train of Gaussian bunches along z, without
 * its mean along z.
 * @details The arguments of the model are mesh coordinates (E25Setup.h). At t = 0 the center
 * of the bunch lies at the mesh coordinates \f$(D, Y, L_z/2)\f$, the physical point
 * \f$(a, 0, 0)\f$.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <cmath>
#include <stdexcept>

#include "core/source/RigidChargeAlongZ.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Setup.h"

namespace chdr::experiments::e25 {
    /** @brief The charge of the train of bunches without its mean along z in a box of comoving
     * coordinates (a source::RigidChargeModel).
     * @details With \f$\mathcal N_\sigma(u) = \tfrac12\operatorname{erf}(u/(\sqrt2\sigma))\f$
     * one bunch has the charge \f$Q\,w^x w^y w^z\f$ in the box, where each factor is a difference
     * of \f$\mathcal N_\sigma\f$ (E25.typ, Eq. (E25-amounts)). The sum along z takes the copies
     * whose centers are \f$\zeta_c - L_z, \zeta_c, \zeta_c + L_z\f$. requireExactlyZeroCopies()
     * checks that every other copy adds exactly zero for the arguments that RigidChargeAlongZ
     * uses. The mean along z of the train is the line charge \f$Q/L_z\f$ with the transverse
     * weights \f$w^x w^y\f$. Its charge in the box, \f$Q\,w^x w^y(\zeta_b - \zeta_a)/L_z\f$, is
     * subtracted (E25.typ, section "Source without its mean along z"). The model is additive
     * along \f$\zeta\f$, and periodic with \f$L_z\f$ where the omitted copies are zero.
     * RigidChargeAlongZ divides the charge of a cell by its volume and the charge that crosses a
     * face by its area and \f$h_t\f$, which gives the two lines of Eq. (E25-amounts).
     */
    struct GaussianTrain {
        Kokkos::Array<double, 3> center_m;
        double sigmaPerp_m, sigmaZ_m, charge_m, periodZ_m;

        /// \f$\mathcal N_\sigma(\mathrm{high}) - \mathcal N_\sigma(\mathrm{low})\f$.
        KOKKOS_INLINE_FUNCTION static double share(double low, double high, double sigma) {
            const double scale = 1.0 / (Kokkos::sqrt(2.0) * sigma);
            return 0.5 * (Kokkos::erf(high * scale) - Kokkos::erf(low * scale));
        }

        /// The share of the three summed copies of the train along z minus the share of its
        /// mean along z.
        KOKKOS_INLINE_FUNCTION double alongZ(double zetaLow, double zetaHigh) const {
            double share = 0.0;
            for (int copy = -1; copy <= 1; ++copy) {
                const double z0 = center_m[2] + copy * periodZ_m;
                share += GaussianTrain::share(zetaLow - z0, zetaHigh - z0, sigmaZ_m);
            }
            return share - (zetaHigh - zetaLow) / periodZ_m;
        }

        KOKKOS_INLINE_FUNCTION double operator()(double xLow, double xHigh, double yLow,
                                                 double yHigh, double zetaLow,
                                                 double zetaHigh) const {
            const double wx = share(xLow - center_m[0], xHigh - center_m[0], sigmaPerp_m);
            const double wy = share(yLow - center_m[1], yHigh - center_m[1], sigmaPerp_m);
            return charge_m * wx * wy * alongZ(zetaLow, zetaHigh);
        }
    };
    static_assert(source::RigidChargeModel<GaussianTrain>);

    /// The train of a run with the z period of the solver's box.
    inline GaussianTrain gaussianTrain(const RunPlan& plan, double periodZ) {
        const auto& box   = plan.case_m.box_m;
        const auto& bunch = plan.bunch_m;
        return {{box.dielectric_m, box.halfY_m, 0.5 * periodZ},
                bunch.sigmaPerp_m,
                bunch.sigmaZ_m,
                bunch.charge_m,
                periodZ};
    }

    /** @brief Refuse a time step at which an omitted copy of the bunch would not add exactly
     * zero.
     * @details A cell or a face interval reaches at most \f$L_z + \beta h_t/2\f$ in the reduced
     * \f$\zeta\f$ from the center \f$\zeta_c = L_z/2\f$ of the central copy, because the mesh
     * coordinate z lies within \f$L_z/2\f$ of \f$\zeta_c\f$, the reduced shift of
     * RigidChargeAlongZ lies within \f$L_z/2\f$ of zero, and a face interval adds half a step.
     * The nearest omitted copies are \f$2L_z\f$ from \f$\zeta_c\f$, so at least
     * \f$L_z - \beta h_t/2\f$ from every argument. If \f$\operatorname{erf}\f$ of this distance
     * rounds to one, the two values of \f$\mathcal N_\sigma\f$ of such a copy are equal and their
     * difference is exactly zero (E25.typ: the three copies of E24).
     */
    inline void requireExactlyZeroCopies(const BunchParameters& bunch, double timeStep) {
        const double distance = LENGTH_Z - 0.5 * bunch.beta_m * timeStep;
        if (distance <= 0.0 || std::erf(distance / (std::sqrt(2.0) * bunch.sigmaZ_m)) != 1.0)
            throw std::invalid_argument("An omitted copy of the E25 bunch is not zero");
    }

    /// The amounts of E25.typ, Eq. (E25-amounts), for the solver after its start is loaded.
    inline source::RigidChargeAlongZ<GaussianTrain> makeAmounts(Solver& solver,
                                                                const RunPlan& plan) {
        const double periodZ = source::rigidChargeGeometry(solver).periodZ_m;
        if (std::abs(periodZ - LENGTH_Z) > 1e-12 * LENGTH_Z)
            throw std::invalid_argument("The E25 source needs the periodic z length of E25.typ");
        requireExactlyZeroCopies(plan.bunch_m, solver.getDt());
        return source::makeRigidChargeAlongZ(solver, gaussianTrain(plan, periodZ),
                                             plan.bunch_m.beta_m);
    }
}  // namespace chdr::experiments::e25
