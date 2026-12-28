/** @file CoupledResiduals.h
 * @brief The gauge residual and the residual of Gauss's law for a coupled permittivity matrix.
 * @details The two formulas are those of the O1-VS equations,
 * \f[
 *   G_{\mathbf i}^n = \sum_d (D_d^-(MA^n)_d)_{\mathbf i}
 *     + \chi_{\mathbf i}\frac{\phi_{\mathbf i}^{n+1/2} - \phi_{\mathbf i}^{n-1/2}}{h_t},\qquad
 *   \Gamma_{\mathbf i}^{n-1/2} = \sum_d (D_d^-(ME^{n-1/2})_d)_{\mathbf i}
 *     - \rho_{\mathbf i}^{n-1/2},
 * \f]
 * with the product \f$MF\f$ of material::CoupledAction in the place of the pointwise product
 * \f$\varepsilon_dF_d\f$ of a diagonal law. The sum of backward differences over the
 * components on the positive cell faces is the divergence of the staggered placement
 * [ryu2016potentialfdtd, Appendix A, Eq. (23) with the difference of Eq. (20)].
 *
 * Both formulas read a product that the caller has formed, and return its divergence with
 * its scale. The scale is the sum of the magnitudes of the six components of the product,
 * each divided by its mesh spacing, and of the other terms. For a matrix without a factor
 * this is the scale of the pointwise formulas. The ratios of ResidualMetrics then measure the
 * cancellation in the divergence and in the sum with the other terms. They do not bound the
 * rounding error inside \f$MF\f$, where the contributions of the cell faces of a cut cell to
 * one component can cancel. So the ratio of one cell is no rounding ratio where the divergence
 * reads a cell face of a cell with a factor. `cell_m` is the largest ratio over the evaluated
 * cells, and is no rounding ratio when one of them is such a cell.
 */
#pragma once

#include "core/material/CoupledAction.h"
#include "core/solver/formulation/O1VSOperator.h"
#include "opt-in/diagnostics/MonitorExpressions.h"

namespace chdr::diagnostics {
    /** @brief \f$G_{\mathbf i}^n\f$ with its scale, from the product \f$MA^n\f$.
     * @details product_m holds \f$MA^n\f$ on the positive cell faces, with valid ghosts
     * (potentialProduct()). evolved_m is the value of the O1-VS operator for the potential
     * level n. It gives \f$\phi^{n+1/2}\f$ in the component 0, the gauge coefficient
     * \f$\chi\f$ and the mesh spacing. Its face permittivities are not read. before_m is the
     * potential level n-1, whose component 0 holds \f$\phi^{n-1/2}\f$.
     */
    struct CoupledGaugeFormula {
        solver::O1VSOperator evolved_m;
        material::FaceField::view_type::const_type product_m;
        AJFourFieldsType::view_type::const_type before_m;
        double inverseStep_m;
        KOKKOS_INLINE_FUNCTION monitorDetail::Expression operator()(int i, int j, int k) const {
            using monitorDetail::Expression;
            const auto& now  = evolved_m.potential_m;
            const double chi = evolved_m.chi(i, j, k);
            return monitorDetail::divergence(product_m, 0, i, j, k, evolved_m.spacing_m, -1)
                   + (Expression(now(i, j, k)[0]) - Expression(before_m(i, j, k)[0]))
                         * (chi * inverseStep_m);
        }
    };

    /** @brief \f$\Gamma_{\mathbf i}^{n-1/2}\f$ with its scale, from the product
     * \f$ME^{n-1/2}\f$ and the charge of the same time.
     * @details product_m holds \f$ME^{n-1/2}\f$ on the positive cell faces. The ghosts of
     * other ranks and of periodic images are valid after material::CoupledAction::apply().
     * A ghost beyond an open boundary is not: apply() multiplies the owned cell faces only.
     * So the formula is valid in a cell that is not the first one of an open axis.
     * charge_m holds the charge in the component 0.
     */
    struct CoupledGaussFormula {
        material::FaceField::view_type::const_type product_m;
        AJFourFieldsType::view_type::const_type charge_m;
        ippl::Vector<double, 3> spacing_m;
        KOKKOS_INLINE_FUNCTION monitorDetail::Expression operator()(int i, int j, int k) const {
            return monitorDetail::divergence(product_m, 0, i, j, k, spacing_m, -1)
                   - monitorDetail::Expression(charge_m(i, j, k)[0]);
        }
    };
}  // namespace chdr::diagnostics
