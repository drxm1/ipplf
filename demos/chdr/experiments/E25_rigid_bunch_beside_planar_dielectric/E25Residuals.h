/** @file E25Residuals.h
 * @brief E25.meas08 of E25.typ: the continuity residual, the gauge residual and the residual of
 * Gauss's law with the permittivity, in the cells at least two cells from every Mur face.
 * @details After the solve n the program evaluates
 * \f[
 *   C_{\mathbf i}^{n-1} = \frac{\rho_{\mathbf i}^{n-1/2} - \rho_{\mathbf i}^{n-3/2}}{h_t}
 *     + \sum_d (D_d^-J_d^{n-1})_{\mathbf i},\quad
 *   G_{\mathbf i}^n = \sum_d (D_d^-(MA^n)_d)_{\mathbf i}
 *     + \chi_{\mathbf i}\frac{\phi_{\mathbf i}^{n+1/2} - \phi_{\mathbf i}^{n-1/2}}{h_t},\quad
 *   \Gamma_{\mathbf i}^{n-1/2} = \sum_d (D_d^-(ME^{n-1/2})_d)_{\mathbf i}
 *     - \rho_{\mathbf i}^{n-1/2}.
 * \f]
 * These are E24.typ, Eq. (E24-continuity), and E25.typ, Eq. (E25-medium-residuals),
 * with the matrix M on the cell faces and the gauge coefficient \f$\chi\f$ of the solver
 * (ChdrSolver::o1vsOperator(), ChdrSolver::coupledAction()). In E25 M is diagonal and
 * \f$\chi=\varepsilon^2\f$. The sum of the backward differences over the components on
 * the positive cell faces is the divergence of the staggered placement
 * [ryu2016potentialfdtd, Appendix A, Eqs. (20), (23)]. For a law with factors,
 * diagnostics::potentialProduct() of CoupledProduct.h forms \f$MA^n\f$ and
 * material::CoupledAction::apply() forms \f$ME^{n-1/2}\f$. CoupledResiduals.h gives the two
 * formulas that read these products and the scale of each formula. Each component of a
 * product enters the scale as one term. diagnostics::reduceResidual() gives
 * \f$r_\max = \max\lvert R\rvert/\max S\f$ and the norms \f$(\sum R^2)^{1/2}\f$ and
 * \f$(\sum S^2)^{1/2}\f$ over all ranks. e24::residualRow() forms their quotient \f$r_2\f$
 * (E24.typ, Eq. (E24-residual-metrics)), and e24::writeResiduals() writes the rows.
 * The vector components of a cell are stored on its positive faces. At the lower Mur faces
 * along an axis, the cell with the index 2 is therefore the first cell whose scalar update
 * and the vector updates of its six faces are all those of the O1VS interior, so that the
 * recurrence (E25-gauge-recurrence) of E25.typ holds there. At the upper Mur faces one cell
 * would be sufficient. E25.meas08 uses two cells at all Mur faces.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <stdexcept>
#include <utility>
#include <vector>

#include "core/material/MaterialOwner.h"
#include "core/solver/formulation/O1VSOperator.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Measurements.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Setup.h"
#include "opt-in/diagnostics/CoupledProduct.h"
#include "opt-in/diagnostics/CoupledResiduals.h"
#include "opt-in/diagnostics/MonitorExpressions.h"

namespace chdr::experiments::e25 {
    using diagnostics::monitorDetail::Expression;
    using e24::ResidualRow;
    using e24::SourceWriter;
    using solver::O1VSOperator;

    /// The evaluated cells are at least this number of cells from every Mur face (E25.meas08).
    inline constexpr int MUR_MARGIN = 2;

    /** @brief The cells of E25.meas08: along every axis with Mur faces the global indices at
     * least MUR_MARGIN from the first and the last cell, along a periodic axis all cells.
     * @details In E25 the axes x and y have Mur faces and z is periodic. contains() takes the
     * local indices of a field view, with its halo offset. offset_m converts them to global
     * cell indices, which must lie in [low_m, high_m) along every axis.
     */
    struct InteriorCells {
        Kokkos::Array<int, 3> offset_m, low_m, high_m;
        KOKKOS_INLINE_FUNCTION bool contains(int i, int j, int k) const {
            const int index[3] = {i + offset_m[0], j + offset_m[1], k + offset_m[2]};
            for (unsigned d = 0; d < 3; ++d)
                if (index[d] < low_m[d] || index[d] >= high_m[d])
                    return false;
            return true;
        }
    };

    /// The interior cells of a field of the solver's layout.
    template <class Field>
    InteriorCells interiorCells(const Field& field) {
        const auto& layout = field.getLayout();
        const auto local   = layout.getLocalNDIndex();
        const int cells[3] = {int(layout.getDomain()[0].length()),
                              int(layout.getDomain()[1].length()),
                              int(layout.getDomain()[2].length())};
        InteriorCells interior;
        for (unsigned d = 0; d < 3; ++d) {
            const int margin     = layout.isPeriodic(d) ? 0 : MUR_MARGIN;
            interior.offset_m[d] = local[d].first() - field.getNghost();
            interior.low_m[d]    = margin;
            interior.high_m[d]   = cells[d] - margin;
        }
        return interior;
    }

    /// Refuse a mesh without interior cells of E25.meas08 along an axis with Mur faces.
    template <class Field>
    void requireInteriorCells(const Field& field) {
        const auto& layout = field.getLayout();
        for (unsigned d = 0; d < 3; ++d)
            if (!layout.isPeriodic(d) && int(layout.getDomain()[d].length()) <= 2 * MUR_MARGIN)
                throw std::invalid_argument(
                    "E25.meas08 needs more than four cells along an axis with Mur faces");
    }

    /** @brief The product \f$w F_d\f$ of a face weight and a field component, with its
     * magnitude; an accessor of diagnostics::monitorDetail::derivative().
     */
    template <class View>
    struct WeightedComponent {
        View view_m;
        unsigned component_m;
        material::ScalarFieldConstView weight_m;
        KOKKOS_INLINE_FUNCTION Expression operator()(int i, int j, int k) const {
            return Expression(weight_m(i, j, k) * view_m(i, j, k)[component_m]);
        }
    };

    /** @brief \f$\sum_d(D_d^-(\varepsilon_dF_d))_{\mathbf i}\f$ for the vector components
     * \f$F_d\f$ that start at `first` in a field view.
     */
    template <class View>
    KOKKOS_INLINE_FUNCTION Expression
    weightedDivergence(const View& view, unsigned first,
                       const Kokkos::Array<material::ScalarFieldConstView, 3>& face,
                       const ippl::Vector<double, 3>& spacing, int i, int j, int k) {
        Expression result;
        for (unsigned d = 0; d < 3; ++d)
            result =
                result
                + diagnostics::monitorDetail::derivative(
                    WeightedComponent<View>{view, first + d, face[d]}, i, j, k, d, spacing[d], -1);
        return result;
    }

    /** @brief Reduce a residual over the interior cells of the owned cells of every rank.
     * @details Another cell contributes a zero residual with a zero scale, which changes none
     * of the maxima and sums of diagnostics::reduceResidual().
     */
    template <class Field, class Formula>
    diagnostics::ResidualMetrics interiorResidual(const Field& field, Formula formula) {
        const auto cells = interiorCells(field);
        return diagnostics::reduceResidual(
            field, KOKKOS_LAMBDA(int i, int j, int k) {
                return cells.contains(i, j, k) ? formula(i, j, k) : Expression{};
            });
    }

    /** @brief \f$C^{n-1}\f$ from the source of the index n-1 (`now`) and of the index n-2
     * (`previous`), without a permittivity.
     */
    inline diagnostics::ResidualMetrics continuityMetrics(AJFourFieldsType& now,
                                                          AJFourFieldsType& previous,
                                                          double timeStep) {
        now.fillHalo();
        const auto a = now.getView(), b = previous.getView();
        const auto spacing   = now.get_mesh().getMeshSpacing();
        const double inverse = 1.0 / timeStep;
        return interiorResidual(
            now, KOKKOS_LAMBDA(int i, int j, int k) {
                return (Expression(a(i, j, k)[0]) - Expression(b(i, j, k)[0])) * inverse
                       + diagnostics::monitorDetail::divergence(a, 1, i, j, k, spacing, -1);
            });
    }

    /** @brief \f$G_{\mathbf i}^n\f$ with its scale, from the potential slots A_n and A_nm1
     * after the solve n. Component 0 of the two slots holds \f$\phi^{n+1/2}\f$ and
     * \f$\phi^{n-1/2}\f$.
     * @details evolved_m is the value of ChdrSolver::o1vsOperator() for A_n. The residual reads
     * A_n, the face permittivities \f$\varepsilon_d\f$, the gauge coefficient \f$\chi\f$ and the
     * mesh spacing from this one value, so it cannot measure another law than the evolved one.
     */
    struct GaugeFormula {
        O1VSOperator evolved_m;
        AJFourFieldsType::view_type::const_type before_m;
        double inverseStep_m;
        KOKKOS_INLINE_FUNCTION Expression operator()(int i, int j, int k) const {
            const auto& now  = evolved_m.potential_m;
            const double chi = evolved_m.chi(i, j, k);
            return weightedDivergence(now, 1, evolved_m.face_m, evolved_m.spacing_m, i, j, k)
                   + (Expression(now(i, j, k)[0]) - Expression(before_m(i, j, k)[0]))
                         * (chi * inverseStep_m);
        }
    };

    /// Gauge residual for a diagonal law. For a coupled law use Residuals::evaluate().
    inline GaugeFormula gaugeFormula(Solver& solver) {
        const auto op = pointwiseOperator(solver);
        solver.A_n.fillHalo();
        return {op, solver.A_nm1.getView(), 1.0 / solver.getDt()};
    }

    /** @brief \f$\Gamma_{\mathbf i}^{n-1/2}\f$ with its scale, from the electric field and the
     * charge of the same time.
     */
    struct GaussFormula {
        EMFieldsType::view_type electric_m;
        AJFourFieldsType::view_type charge_m;
        Kokkos::Array<material::ScalarFieldConstView, 3> face_m;
        ippl::Vector<double, 3> spacing_m;
        KOKKOS_INLINE_FUNCTION Expression operator()(int i, int j, int k) const {
            return weightedDivergence(electric_m, 0, face_m, spacing_m, i, j, k)
                   - Expression(charge_m(i, j, k)[0]);
        }
    };

    /// Gauss residual for a diagonal law. For a coupled law use Residuals::evaluate().
    inline GaussFormula gaussFormula(Solver& solver, AJFourFieldsType& charge) {
        const auto op  = pointwiseOperator(solver);
        auto& electric = solver.electricField();
        electric.fillHalo();
        return {electric.getView(), charge.getView(), op.face_m,
                electric.get_mesh().getMeshSpacing()};
    }

    /** @brief E25.meas08: \f$C^{n-1}\f$, \f$G^n\f$ and \f$\Gamma^{n-1/2}\f$ after the solve n.
     * @details After the solve n the source field holds the source index n-1
     * (LevelContract::sourceIndexAtObservation), with \f$\rho^{n-1/2}\f$ and \f$J^{n-1}\f$.
     * The charge \f$\rho^{n-3/2}\f$ of the index n-2 belongs to a solve that is not observed,
     * so evaluate() writes it again into a separate field. At step 0 that field holds the source
     * index -1, whose charge \f$\rho^{-1/2}\f$ belongs to \f$\Gamma^{-1/2}\f$, and \f$C\f$
     * does not exist (as E24.meas01, e24::Residuals).
     * The two formulas take the coefficients from the solver at every call of evaluate(), and
     * this class keeps none of them. For a law with factors the two measurements share
     * one field on the cell faces. Call evaluate() with the solver of construction.
     */
    class Residuals {
    public:
        Residuals(Solver& solver, SourceWriter writer)
            : writer_m(std::move(writer)) {
            requireScheme(solver);
            requireInteriorCells(solver.A_n);
            previous_m.initialize(solver.sourceField().get_mesh(),
                                  solver.sourceField().getLayout());
            if (solver.coupledAction())
                product_m.initialize(solver.A_n.get_mesh(), solver.A_n.getLayout());
        }

        std::vector<ResidualRow> evaluate(Solver& solver) {
            const long long n    = solver.completedSolves();
            const long long live = LevelContract::sourceIndexAtObservation(n);
            writer_m(solver, previous_m, n == 0 ? live : live - 1);
            std::vector<ResidualRow> rows;
            if (n >= 1)
                rows.push_back(e24::residualRow(
                    "continuity", solver.labelTime(Quantity::Current, live),
                    continuityMetrics(solver.sourceField(), previous_m, solver.getDt())));
            rows.push_back(e24::residualRow("gauge", solver.labelTime(Quantity::VectorPotential, n),
                                            gaugeMetrics(solver)));
            rows.push_back(gauss(solver, n, live, n == 0 ? previous_m : solver.sourceField()));
            return rows;
        }

    private:
        /// The gauge residual uses the vector potential of the current slot.
        diagnostics::ResidualMetrics gaugeMetrics(Solver& solver) {
            const auto* action = solver.coupledAction();
            if (!action)
                return interiorResidual(solver.A_n, gaugeFormula(solver));
            solver.A_n.fillHalo();
            const auto op = solver.o1vsOperator(solver.A_n);
            diagnostics::potentialProduct(*action, op.potential_m, product_m);
            return interiorResidual(solver.A_n, diagnostics::CoupledGaugeFormula{
                                                    op, product_m.getView(), solver.A_nm1.getView(),
                                                    1.0 / solver.getDt()});
        }

        /// The divergence of ME reads no ghost beyond a Mur face on the mask of E25.meas08.
        diagnostics::ResidualMetrics gaussMetrics(Solver& solver, AJFourFieldsType& charge) {
            auto& electric     = solver.electricField();
            const auto* action = solver.coupledAction();
            if (!action)
                return interiorResidual(electric, gaussFormula(solver, charge));
            Kokkos::deep_copy(product_m.getView(), electric.getView());
            action->apply(material::MaterialProduct::Permittivity, product_m);
            return interiorResidual(
                electric, diagnostics::CoupledGaussFormula{product_m.getView(), charge.getView(),
                                                           electric.get_mesh().getMeshSpacing()});
        }

        /// \f$\Gamma^{n-1/2}\f$ with the charge of the source index live. Refuse other times.
        ResidualRow gauss(Solver& solver, long long n, long long live, AJFourFieldsType& charge) {
            const double time = solver.labelTime(Quantity::Electric, n);
            if (solver.labelTime(Quantity::Charge, live) != time)
                throw std::logic_error("E25 Gauss residual needs the charge at the field time");
            return e24::residualRow("gauss", time, gaussMetrics(solver, charge));
        }

        SourceWriter writer_m;
        AJFourFieldsType previous_m;
        material::FaceField product_m;
    };
}  // namespace chdr::experiments::e25
