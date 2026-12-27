/** @file O1VSUpdate.h
 * @brief Effective-source O1-VS update through the unchanged Standard kernel.
 */
#pragma once
#include "core/solver/formulation/MaterialStepContext.h"
#include "core/solver/formulation/O1VSOperator.h"
#include "core/solver/formulation/ScalarStiffnessBound.h"
#include "core/solver/operators/Operators.h"

namespace chdr::solver {
    /// A device functor that gives one value for the owned cell with local indices (i, j, k).
    template <class T>
    concept CellValue = requires(const T& value, int i) {
        { value(i, i, i) } -> std::convertible_to<double>;
    };

    namespace detail {
        /** @brief Reduce the largest value of a cell quantity that must be positive and finite.
         * @details A value that is not positive and finite enters the maximum as infinity. A
         * maximum would lose a NaN otherwise. The kernel holds its own constant: device code
         * cannot refer to the variable Kokkos::Experimental::infinity_v itself.
         */
        template <CellValue Value>
        struct LargestPositive {
            Value value_m;
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, double& largest) const {
                constexpr double infinity = Kokkos::Experimental::infinity_v<double>;
                const double value        = value_m(i, j, k);
                const bool valid          = value > 0 && Kokkos::isfinite(value);
                largest                   = Kokkos::max(largest, valid ? value : infinity);
            }
        };
    }  // namespace detail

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

    /// Reciprocal of a cell field, for example of one face permittivity.
    struct Reciprocal {
        material::ScalarFieldConstView field_m;
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            return 1 / field_m(i, j, k);
        }
    };
    static_assert(CellValue<Reciprocal>);

    /** @brief Largest value of a cell quantity over the owned cells of all ranks.
     * @param level A field on the mesh and layout of the quantity. It supplies the cell range
     * and the communicator. No value of it is read.
     * @details Collective. One device reduction and one MPI reduction.
     * @throws IpplException On every rank, if the quantity is not positive and finite in a cell
     * of any rank, or if no rank has an owned cell. A stability bound from such a value would
     * be no bound.
     */
    template <CellValue Value>
    double largestPositive(const AJFourFieldsType& level, const Value& value) {
        double largest = 0;
        Kokkos::parallel_reduce("Largest positive cell value", level.getFieldRangePolicy(),
                                detail::LargestPositive<Value>{value},
                                Kokkos::Max<double>(largest));
        MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPI_DOUBLE, MPI_MAX, level.getLayout().comm);
        if (!(largest > 0 && std::isfinite(largest)))
            throw IpplException("O1VSUpdate",
                                "A stability bound of the material law is not positive and finite");
        return largest;
    }

    /** @brief Add variable-material terms before the physical-time Standard step.
     * @details For each component, let m be the reciprocal of the coefficient of its
     * second time derivative (O1VSOperator::inverseTimeDerivativeCoefficient). The effective
     * source is \f$s=mJ+(m-1)L_c A-m C_hA\f$; for the scalar component the last term is
     * \f$+mD_\Phi\Phi\f$. Substitution into the Standard recurrence gives Chew's
     * equations (16)--(18) [chew2014generalizedgauge], discretized by forward/backward
     * differences [ryu2016potentialfdtd, App. A]. The caller retains physical sources.
     * One four-component workspace and one device pass precede baseStep's exchange.
     */
    class O1VSUpdate final : public MaterialUpdate {
    public:
        /// Derive immutable coefficients collectively; prototype supplies allocation geometry.
        O1VSUpdate(const material::MaterialOwner& owner, double alpha, AJFourFieldsType& prototype)
            : operator_m(prototype, owner, alpha)
            , scalarBound_m(evaluateScalarBound(owner, prototype))
            , transverseBound_m(evaluateTransverseBound(owner, prototype)) {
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
                            (m - 1) * laplacian(op, c, i, j, k)
                            + m
                                  * (c == 0 ? op.scalarCorrection(i, j, k)
                                            : -op.curlCorrection(c - 1, i, j, k));
                        output(i, j, k)[c] = m == 1 && correction == 0
                                                 ? source(i, j, k)[c]
                                                 : m * source(i, j, k)[c] + correction;
                    }
                });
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
         * section 2, text after Eq. (2.9), p. 1945]. Below, M is the diagonal matrix of the face
         * permittivities and \f$\chi\f$ that of the gauge coefficient. Both are positive:
         * transverseBound() refuses a face permittivity that is not.
         *
         * Deduction for the scalar equation: \f$A=-\chi^{-1}G^TMG\f$ is similar to the symmetric
         * matrix \f$-\chi^{-1/2}G^TMG\chi^{-1/2}\f$. This has real eigenvalues, none of them
         * positive, because \f$G^TMG\f$ is positive semidefinite. With the majorant \f$d\f$ and
         * \f$\kappa\f$ of ScalarStiffnessBound,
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
         * - On the other vectors \f$v^TKv\le-v^TLv\le\kappa^2v^Tv\le\kappa^2\beta_T\,v^TMv\f$.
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
         * owned cells of all ranks, with the majorant \f$d\f$ of ScalarStiffnessBound.
         * @details Exactly one if no smoothing treatment is in effect
         * (material::MaterialOwner::effectiveTreatment()). Then
         * \f$d_{\mathbf i}=\varepsilon_{\mathbf i}\le\alpha\varepsilon_{\mathbf i}^2\f$ for
         * \f$\alpha\f$ and \f$\varepsilon\f$ at least one, and nothing is evaluated.
         */
        double scalarBound() const { return scalarBound_m; }
        /** @brief \f$\beta_T=\max(1,\max_f\varepsilon_f^{-1})\f$ over the cell faces of the
         * owned cells of all ranks.
         * @details Exactly one if no smoothing treatment is in effect, and nothing is
         * evaluated then. The projected permittivity of a cell face lies between the values
         * that entered it (material::projectedPermittivity()), which are at least one for the
         * admitted input. So this bound is one for Diagonal too, except for rounding. It is
         * evaluated because a face permittivity that is not positive and finite must stop the
         * setup.
         */
        double transverseBound() const { return transverseBound_m; }
        /** @brief Read the coefficients of this update at one potential level.
         * @param level A potential field on the mesh and layout of this update. Its halos must
         * be valid wherever the caller evaluates an expression that reads neighbours.
         * @details advance() evaluates its effective source with this value, and
         * ChdrSolver::o1vsOperator() gives the same value to a measurement. The face
         * permittivities, \f$\chi\f$ and its reciprocal of a residual or an energy are
         * therefore those of the update. The value copies view handles and no field data.
         */
        O1VSOperator operatorAt(const AJFourFieldsType& level) const {
            auto op        = operator_m;
            op.potential_m = level.getView();
            return op;
        }
        /// Centred component Laplacian [fallahi2020mithra20fullwavesimulation, section 3.1.2].
        KOKKOS_INLINE_FUNCTION static double laplacian(const O1VSOperator& op, unsigned c, int i,
                                                       int j, int k) {
            double result = 0;
            for (unsigned d = 0; d < 3; ++d) {
                material::CellIndex p(i, j, k), m(i, j, k);
                ++p[d];
                --m[d];
                result += (op.potential_m(p[0], p[1], p[2])[c] - 2 * op.potential_m(i, j, k)[c]
                           + op.potential_m(m[0], m[1], m[2])[c])
                          / (op.spacing_m[d] * op.spacing_m[d]);
            }
            return result;
        }

    private:
        /// Evaluate scalarBound() once at construction. Collective if a treatment is effective.
        double evaluateScalarBound(const material::MaterialOwner& owner,
                                   const AJFourFieldsType& prototype) const {
            if (owner.effectiveTreatment() == material::SmoothingTreatment::Disabled)
                return 1;
            const RatioToChi<ScalarStiffnessBound> ratio{
                ScalarStiffnessBound(owner, operator_m.face_m), operator_m};
            return std::max(1.0, largestPositive(prototype, ratio));
        }
        /// Evaluate transverseBound() once at construction, one reduction per face field.
        double evaluateTransverseBound(const material::MaterialOwner& owner,
                                       const AJFourFieldsType& prototype) const {
            double largest = 1;
            if (owner.effectiveTreatment() != material::SmoothingTreatment::Disabled)
                for (const auto& face : operator_m.face_m)
                    largest = std::max(largest, largestPositive(prototype, Reciprocal{face}));
            return largest;
        }

        O1VSOperator operator_m;
        double scalarBound_m, transverseBound_m;
        AJFourFieldsType effective_m;
    };
}  // namespace chdr::solver
