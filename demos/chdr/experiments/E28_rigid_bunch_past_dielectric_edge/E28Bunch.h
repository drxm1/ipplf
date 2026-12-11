/** @file E28Bunch.h
 * @brief The source of E28.typ: the amounts of one Gaussian bunch.
 * @details The source is that of E25.typ, Eq. (E25-amounts), for one bunch: the copy
 * \f$l = 0\f$, without the two terms that remove the mean along z (E28.typ, section "mesh, time
 * step and runs"). The arguments of the model are mesh coordinates (E28Setup.h). At t = 0 the
 * center of the bunch lies at the mesh coordinates of the physical point \f$(a, 0, 0)\f$.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <stdexcept>

#include "core/source/RigidChargeAlongZ.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Bunch.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Setup.h"

namespace chdr::experiments::e28 {
    /** @brief The charge of one Gaussian bunch in a box of comoving coordinates (a
     * source::RigidChargeModel).
     * @details With \f$\mathcal N_\sigma(u) = \tfrac12\operatorname{erf}(u/(\sqrt2\sigma))\f$ the
     * bunch has the charge \f$Q\,w^x w^y w^z\f$ in the box, where each factor is a difference
     * of \f$\mathcal N_\sigma\f$ (e25::GaussianTrain::share()). The model is additive along
     * \f$\zeta\f$, as every integral of a density is. RigidChargeAlongZ divides the charge of a
     * cell by its volume and the charge that crosses a face by its area and \f$h_t\f$, which
     * gives the first terms of the two lines of E25.typ, Eq. (E25-amounts), with \f$l = 0\f$.
     */
    struct GaussianBunch {
        /// The center at t = 0 in mesh coordinates.
        Kokkos::Array<double, 3> center_m;
        /// \f$\sigma_\perp\f$, \f$\sigma_z\f$ and the normalized charge Q.
        double sigmaPerp_m, sigmaZ_m, charge_m;

        /// The charge in the box \f$[x_\mathrm{low}, x_\mathrm{high}] \times
        /// [y_\mathrm{low}, y_\mathrm{high}] \times [\zeta_\mathrm{low}, \zeta_\mathrm{high}]\f$.
        KOKKOS_INLINE_FUNCTION double operator()(double xLow, double xHigh, double yLow,
                                                 double yHigh, double zetaLow,
                                                 double zetaHigh) const {
            using e25::GaussianTrain;
            const double wx =
                GaussianTrain::share(xLow - center_m[0], xHigh - center_m[0], sigmaPerp_m);
            const double wy =
                GaussianTrain::share(yLow - center_m[1], yHigh - center_m[1], sigmaPerp_m);
            const double wz =
                GaussianTrain::share(zetaLow - center_m[2], zetaHigh - center_m[2], sigmaZ_m);
            return charge_m * wx * wy * wz;
        }
    };
    static_assert(source::RigidChargeModel<GaussianBunch>);

    /// The bunch of a run, with its center at t = 0 in mesh coordinates.
    inline GaussianBunch gaussianBunch(const RunPlan& plan) {
        const auto center = meshPoint(plan.case_m.box_m, plan.gap_m, 0.0, 0.0);
        const auto& bunch = plan.bunch_m;
        return {
            {center[0], center[1], center[2]}, bunch.sigmaPerp_m, bunch.sigmaZ_m, bunch.charge_m};
    }

    /** @brief The amounts of one bunch for the solver after its start is loaded.
     * @details The box of E28.typ is open along z, so RigidChargeAlongZ subtracts \f$\beta t\f$
     * without a reduction by periods.
     */
    inline source::RigidChargeAlongZ<GaussianBunch> makeAmounts(Solver& solver,
                                                                const RunPlan& plan) {
        if (source::rigidChargeGeometry(solver).periodZ_m != 0.0)
            throw std::invalid_argument("The E28 source needs a box with Mur faces along z");
        return source::makeRigidChargeAlongZ(solver, gaussianBunch(plan), plan.bunch_m.beta_m);
    }
}  // namespace chdr::experiments::e28
