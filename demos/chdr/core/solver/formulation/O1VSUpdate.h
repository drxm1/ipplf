/** @file O1VSUpdate.h
 * @brief Effective-source O1-VS update through the unchanged Standard kernel.
 */
#pragma once
#include <memory>

#include "core/solver/formulation/CoupledEffectiveSource.h"
#include "core/solver/formulation/CoupledStiffnessBound.h"
#include "core/solver/formulation/CoupledTransverseBound.h"
#include "core/solver/formulation/MaterialStepContext.h"
#include "core/solver/formulation/O1VSOperator.h"
#include "core/solver/formulation/ScalarStiffnessBound.h"
#include "core/solver/formulation/StabilityBounds.h"
#include "core/solver/operators/Operators.h"

namespace chdr::solver {
    /** @brief \f$d_{\mathbf i}/\chi_{\mathbf i}\f$ for a majorant d of the scalar stiffness, with
     * \f$\chi\f$ as O1VSUpdate evolves it.
     * @details \f$\chi\f$ is positive and finite for every owner that validateMaterialUpdate()
     * admits. So the ratio is positive and finite exactly if d is.
     */
    template <CellValue Majorant>
    struct RatioToChi {
        Majorant majorant_m;
        O1VSOperator op_m;
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            return majorant_m(i, j, k) / op_m.chi(i, j, k);
        }
    };
    static_assert(CellValue<RatioToChi<ScalarStiffnessBound>>
                  && CellValue<RatioToChi<CoupledStiffnessBound>>);

    /// The local gauge parameter \f$\chi_{\mathbf i}/\varepsilon_{\mathbf i}^2\f$ of one cell,
    /// with \f$\chi\f$ as O1VSUpdate evolves it (GaugeCoefficient).
    struct LocalGaugeParameter {
        O1VSOperator op_m;
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            return op_m.chi(i, j, k) / (op_m.epsilon_m(i, j, k) * op_m.epsilon_m(i, j, k));
        }
    };
    static_assert(CellValue<LocalGaugeParameter>);

    /** @brief Cell rule for material::MaterialOwner::evaluate(): \f$\chi^{-1}\f$ of
     * GaugeCoefficient::RaisedForStability.
     * @details In a cell with \f$d_{\mathbf i}>\alpha\varepsilon_{\mathbf i}^2\f$ the rule
     * returns \f$1/d_{\mathbf i}\f$, with the majorant d of the scalar stiffness. In every
     * other cell it returns the reciprocal that the operator of the uniform coefficient reads.
     * Such a cell therefore keeps the bits of GaugeCoefficient::Uniform, and no expression of
     * the uniform coefficient is written a second time. The rule has no face axis: the owner
     * evaluates it in the owned cells and synchronizes the ghosts.
     */
    template <CellValue Majorant>
    struct RaisedInverseChi {
        static constexpr int ForwardAxis = -1;
        Majorant majorant_m;
        O1VSOperator uniform_m;
        KOKKOS_INLINE_FUNCTION double operator()(material::ScalarFieldConstView, int i, int j,
                                                 int k) const {
            const double d = majorant_m(i, j, k);
            return d > uniform_m.chi(i, j, k)
                       ? 1 / d
                       : uniform_m.inverseTimeDerivativeCoefficient(0, i, j, k);
        }
    };
    static_assert(material::CoefficientRule<RaisedInverseChi<ScalarStiffnessBound>>
                  && material::CoefficientRule<RaisedInverseChi<CoupledStiffnessBound>>);

    /// Reciprocal of a cell field, for example of one face permittivity.
    struct Reciprocal {
        material::ScalarFieldConstView field_m;
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            return 1 / field_m(i, j, k);
        }
    };
    static_assert(CellValue<Reciprocal>);

    /** @brief Add variable-material terms before the physical-time Standard step.
     * @details For each component, let m be the reciprocal of the coefficient of its
     * second time derivative (O1VSOperator::inverseTimeDerivativeCoefficient). The effective
     * source is \f$s=mJ+(m-1)L_c A-m C_hA\f$; for the scalar component the last term is
     * \f$+mD_\Phi\Phi\f$. Substitution into the Standard recurrence gives Chew's
     * equations (16)--(18) [chew2014generalizedgauge], discretized by forward/backward
     * differences [ryu2016potentialfdtd, App. A]. The caller retains physical sources.
     * This first pass uses the diagonal B. When the law has factors, CoupledEffectiveSource
     * adds the remaining terms to the same four-component field. Both cases use the same
     * recurrence in MaterialStepContext::baseStep().
     */
    class O1VSUpdate final : public MaterialUpdate {
    public:
        /** @brief Derive immutable coefficients collectively; prototype supplies allocation
         * geometry.
         * @param gauge With GaugeCoefficient::RaisedForStability and a scalar bound of the
         * uniform coefficient above one, the constructor stores \f$\chi^{-1}\f$ of the raised
         * coefficient in one cell field (selectGauge()). In every other case it
         * stores no field, and the update is that of GaugeCoefficient::Uniform in every bit.
         * @details Construct the scalar majorant once. Its temporary fields are released
         * before the transverse bound is evaluated. Only a law with at least one factor
         * over all ranks allocates a CoupledEffectiveSource.
         */
        O1VSUpdate(const material::MaterialOwner& owner, double alpha, GaugeCoefficient gauge,
                   AJFourFieldsType& prototype)
            : operator_m(prototype, owner, alpha)
            , largestLocalAlpha_m(alpha) {
            if (const auto* action = owner.coupledAction()) {
                selectGauge(owner, gauge, prototype, CoupledStiffnessBound(owner, *action));
                transverseBound_m = coupledTransverseBound(owner, *action);
                coupling_m        = std::make_unique<CoupledEffectiveSource>(owner, *action);
            } else if (owner.effectiveTreatment() != material::SmoothingTreatment::Disabled) {
                selectGauge(owner, gauge, prototype,
                            ScalarStiffnessBound(owner, operator_m.face_m));
                for (const auto& face : operator_m.face_m)
                    transverseBound_m =
                        std::max(transverseBound_m, largestPositive(prototype, Reciprocal{face}));
            }
            effective_m.initialize(prototype.get_mesh(), prototype.getLayout());
        }

        /** @brief Write effective sources on the inherited kernel's interior mask.
         * @details Mur owns the selected outermost layers; this pass uses the same
         * interior mask as the inherited Standard step. Capturing views by value
         * keeps coefficients alive on the field execution space. Copying J
         * directly when \f$m=1\f$ and its correction is zero preserves signed-zero bits;
         * no arithmetic is added to the inherited vacuum expression.
         */
        void advance(MaterialStepContext& context) override {
            const auto op     = operatorAt(context.current());
            const auto source = context.source().getView(), output = effective_m.getView();
            const auto& layout = context.current().getLayout();
            const auto first   = layout.getLocalNDIndex().first();
            const ippl::InteriorBounds bounds(layout.getDomain(),
                                              ippl::FDTDBoundary::fromLayout(layout));
            Kokkos::parallel_for(
                "O1-VS effective source", context.current().getFieldRangePolicy(),
                KOKKOS_LAMBDA(int i, int j, int k) {
                    if (!bounds.contains(i + first[0], j + first[1], k + first[2]))
                        return;
                    for (unsigned c = 0; c < 4; ++c) {
                        const double m = op.inverseTimeDerivativeCoefficient(c, i, j, k);
                        const double correction =
                            (m - 1) * op.laplacian(c, i, j, k)
                            + m
                                  * (c == 0 ? op.scalarCorrection(i, j, k)
                                            : -op.curlCorrection(c - 1, i, j, k));
                        output(i, j, k)[c] = m == 1 && correction == 0
                                                 ? source(i, j, k)[c]
                                                 : m * source(i, j, k)[c] + correction;
                    }
                });
            if (coupling_m)
                coupling_m->add(op, context.source(), effective_m, bounds);
            context.baseStep(context.dt(), effective_m);
        }

        /** @brief Return the vacuum Standard bound divided by
         * \f$\sqrt{\max(\beta,\beta_T)}\f$, with \f$\beta\f$ of scalarBound() and \f$\beta_T\f$
         * of transverseBound().
         * @param spacing Spacing of the mesh on which this update was constructed. Both bounds
         * belong to that mesh, so the result is valid for no other spacing.
         * @details The recurrence \f$v^{n+1}-2v^n+v^{n-1}=k^2Av^n\f$ with a matrix A that has
         * real negative eigenvalues \f$\lambda_j\f$ and a complete system of eigenvectors is
         * stable if \f$\max_j\lvert\lambda_j\rvert k^2<4\f$ [kreiss2002SecondOrderWave,
         * section 2, text after Eq. (2.9), p. 1945]. Here M is the symmetric positive definite
         * permittivity matrix on the cell faces. It is diagonal or the product of the positive
         * factors of material::CoupledAction in symmetric order. The diagonal matrix
         * \f$\chi\f$ of the gauge coefficient is positive for either GaugeCoefficient.
         *
         * Deduction for the scalar equation: \f$A=-\chi^{-1}G^TMG\f$ is similar to the symmetric
         * matrix \f$-\chi^{-1/2}G^TMG\chi^{-1/2}\f$. This has real eigenvalues, none of them
         * positive, because \f$G^TMG\f$ is positive semidefinite. With the majorant \f$d\f$ and
         * \f$\kappa\f$ of ScalarStiffnessBound or CoupledStiffnessBound,
         * \f$\phi^TG^TMG\phi\le\kappa^2\sum_{\mathbf i}d_{\mathbf i}\phi_{\mathbf i}^2\le
         * \kappa^2\beta\,\phi^T\chi\phi\f$. Hence \f$\lvert\lambda_j\rvert\le\kappa^2\beta\f$ and
         * \f$k<2/(\kappa\sqrt\beta)\f$, where \f$2/\kappa\f$ is the vacuum bound of
         * [fallahi2020mithra20fullwavesimulation, Eq. (3.20), p. 14].
         *
         * Deduction for the vector equation without source: the vector equation
         * [chew2014generalizedgauge, Eq. (17)] with the gauge coefficient of Eqs. (15) and (18),
         * \f$\mu=1\f$ and the staggered differences of [ryu2016potentialfdtd, App. A,
         * Eqs. (19)-(24)] is \f$M\ddot A=-(K+MG\chi^{-1}G^TM)A\f$. Here \f$G\f$ is the forward
         * gradient, \f$G^T=-D^-\f$, and \f$K=-L-GG^T\f$ is the curl of the curl, with the
         * Laplacian L of each component. The update forms K from the Laplacian of IPPL's kernel
         * and the term \f$D^+\gamma\f$ of O1VSOperator::curlCorrection(). Ryu's Eq. (27) is the
         * case \f$\alpha=1\f$.
         * - K is symmetric and positive semidefinite. In a periodic box its symbol is
         *   \f$\lvert g\rvert^2I-gg^H\f$ with the symbol g of G.
         * - \f$A=-M^{-1}(K+MG\chi^{-1}G^TM)\f$ is similar to the symmetric matrix
         *   \f$-M^{-1/2}(K+MG\chi^{-1}G^TM)M^{-1/2}\f$, which has no positive eigenvalue.
         * - \f$KG=0\f$ and \f$G^TK=0\f$. So A maps the gradients \f$G\psi\f$ to gradients and
         *   the vectors with \f$G^TMv=0\f$ to such vectors. The two spaces are orthogonal in
         *   the inner product of M and together they contain every vector.
         * - On the gradients the nonzero eigenvalues are those of the scalar equation.
         * - On the other vectors \f$v^TKv\le-v^TLv\le\kappa^2\beta_T\,v^TMv\f$ by
         *   coupledTransverseBound() for a law with factors. For a diagonal law use
         *   \f$-v^TLv\le\kappa^2v^Tv\f$ and the largest reciprocal entry of M.
         *
         * So \f$\lvert\lambda_j\rvert\le\kappa^2\max(\beta,\beta_T)\f$ for the vector equation.
         *
         * Both deductions bound the nonzero eigenvalues. The eigenvalue zero remains, for
         * example for a scalar potential that is constant in space. Such a part of a start
         * grows linearly in time if its time difference is not zero at the start, at every
         * time step.
         *
         * Both deductions hold for a periodic box only. ChdrSolver excludes the stability
         * endpoint.
         */
        double maxStableTimeStep(const ippl::Vector<double, 3>& spacing) const override {
            const double vacuum = chdr::solver::maxStableTimeStep(spacing, Stencil::Standard);
            const double bound  = std::max(scalarBound_m, transverseBound_m);
            return bound > 1 ? vacuum / std::sqrt(bound) : vacuum;
        }
        /** @brief \f$\beta=\max(1,\max_{\mathbf i}d_{\mathbf i}/\chi_{\mathbf i})\f$ over the
         * owned cells of all ranks, with the majorant \f$d\f$ of ScalarStiffnessBound or
         * CoupledStiffnessBound.
         * @details Exactly one if no smoothing treatment is in effect
         * (material::MaterialOwner::effectiveTreatment()). Then
         * \f$d_{\mathbf i}=\varepsilon_{\mathbf i}\le\alpha\varepsilon_{\mathbf i}^2\f$ for
         * \f$\alpha\f$ and \f$\varepsilon\f$ at least one, and nothing is evaluated. With a
         * stored raised coefficient it is one except for rounding (selectGauge()).
         */
        double scalarBound() const { return scalarBound_m; }
        /** @brief Largest local gauge parameter
         * \f$\chi_{\mathbf i}/\varepsilon_{\mathbf i}^2\f$ over the owned cells of all ranks
         * (GaugeCoefficient).
         * @details For the uniform coefficient this is the parameter \f$\alpha\f$ itself, and
         * nothing is evaluated. For a stored raised coefficient it is evaluated once at
         * construction. \f$\alpha\f$ is a lower bound of the local parameter and need not be
         * its smallest value: a map can raise every cell.
         */
        double largestLocalAlpha() const { return largestLocalAlpha_m; }
        /** @brief Transverse bound \f$\beta_T\f$ of maxStableTimeStep().
         * @details Exactly one when no smoothing is in effect. For a law with factors it is
         * the bound of coupledTransverseBound(). For any other smoothed law it is the larger
         * of one and the maximum of \f$1/B_f\f$ over the cell faces. Both
         * material::projectedPermittivity() and material::coupledBase() give values between
         * the smallest and largest input, so \f$B_f\ge 1\f$ up to rounding. A nonpositive or
         * nonfinite reciprocal stops setup. Raising the gauge coefficient changes only the
         * scalar bound.
         */
        double transverseBound() const { return transverseBound_m; }

        /// Immutable coupled law of this update. Null if B alone describes the law.
        const material::CoupledAction* coupledAction() const {
            return coupling_m ? &coupling_m->action() : nullptr;
        }
        /** @brief Read the coefficients of this update at one potential level.
         * @param level A potential field on the mesh and layout of this update. Its halos must
         * be valid wherever the caller evaluates an expression that reads neighbours.
         * @details advance() evaluates its effective source with this value, and
         * ChdrSolver::o1vsOperator() gives the same value to a measurement. It includes
         * the diagonal B, \f$\chi\f$ and its reciprocal. For the full product with M a
         * measurement also needs coupledAction() when present. The value copies view
         * handles and no field data.
         */
        O1VSOperator operatorAt(const AJFourFieldsType& level) const {
            auto op        = operator_m;
            op.potential_m = level.getView();
            return op;
        }

    private:
        /// Compute the scalar bound with the current reciprocal of the gauge coefficient.
        template <CellValue Majorant>
        double scalarRatio(const AJFourFieldsType& prototype, const Majorant& d) const {
            return std::max(1.0, largestPositive(prototype, RatioToChi<Majorant>{d, operator_m}));
        }

        /** @brief Evaluate the scalar bound and apply the requested gauge policy.
         * @details Collective. The initial reduction uses the uniform coefficient. Only a
         * raise needs a cell field and its halo exchange. The view of the operator keeps its
         * allocation. No additional exchange of this coefficient enters a time step.
         *
         * Reuse the same d to evaluate the bound with the actual stored coefficient,
         * \f$d_{\mathbf i}/(1/\chi^{-1}_{\mathbf i})\f$. In real arithmetic the result
         * after a raise is one. The two rounded divisions can raise it above one by a few
         * units in the last place. The step also has to satisfy the transverse bound.
         *
         * The reductions refuse a nonpositive or nonfinite value on every rank. For example,
         * the stored reciprocal can round to a subnormal value for which chi() is infinite.
         */
        template <CellValue Majorant>
        void selectGauge(const material::MaterialOwner& owner, GaugeCoefficient gauge,
                         const AJFourFieldsType& prototype, Majorant d) {
            scalarBound_m = scalarRatio(prototype, d);
            if (gauge != GaugeCoefficient::RaisedForStability || scalarBound_m <= 1)
                return;
            const auto inverseChi = owner.evaluate(RaisedInverseChi<Majorant>{d, operator_m});
            operator_m.readInverseChiFrom(inverseChi->getView());
            scalarBound_m       = scalarRatio(prototype, d);
            largestLocalAlpha_m = largestPositive(prototype, LocalGaugeParameter{operator_m});
        }

        O1VSOperator operator_m;
        double scalarBound_m = 1, transverseBound_m = 1, largestLocalAlpha_m;
        std::unique_ptr<CoupledEffectiveSource> coupling_m;
        AJFourFieldsType effective_m;
    };
}  // namespace chdr::solver
