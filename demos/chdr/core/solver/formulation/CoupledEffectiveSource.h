/** @file CoupledEffectiveSource.h
 * @brief Contributions of the coupled cell faces to the four O1-VS sources.
 */
#pragma once
#include <cstdint>

#include "MaxwellSolvers/FDTDBoundary.h"
#include "core/material/CoupledAction.h"
#include "core/solver/formulation/O1VSOperator.h"
#include "core/solver/operators/StaggeredOperators.h"

namespace chdr::solver {
    namespace coupledSourceDetail {
        /// The three operands of the material products in CoupledEffectiveSource::add().
        enum class Operand {
            ScalarGradient,
            CurrentMinusCurlCurl,
            VectorPotential
        };

        /** @brief Value at one owned cell face before multiplication by the material matrix.
         * @details For the inverse, form \f$J+LA-GD^-A\f$ as a whole. The gradient of
         * O1VSOperator::gamma() reads at most one neighbor in each direction. Only the
         * current at the owned cell face enters.
         */
        template <Operand Input>
        struct SourceOperand {
            O1VSOperator op_m;
            AJFourFieldsType::view_type::const_type source_m;

            KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k, unsigned d) const {
                if constexpr (Input == Operand::ScalarGradient)
                    return staggeredDifference(component(op_m.potential_m, 0), i, j, k, d,
                                               op_m.spacing_m[d], true);
                else if constexpr (Input == Operand::VectorPotential)
                    return op_m.potential_m(i, j, k)[d + 1];
                else {
                    material::CellIndex p(i, j, k);
                    ++p[d];
                    const double gradient =
                        (op_m.gamma(p[0], p[1], p[2]) - op_m.gamma(i, j, k)) / op_m.spacing_m[d];
                    return op_m.laplacian(d + 1, i, j, k) - gradient + source_m(i, j, k)[d + 1];
                }
            }
        };

        /// \f$\chi^{-1}D^-P\f$ for a product P on the positive cell faces.
        struct ScaledDivergence {
            O1VSOperator op_m;
            material::FaceField::view_type::const_type product_m;
            KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
                return op_m.inverseTimeDerivativeCoefficient(0, i, j, k)
                       * staggeredDivergence(product_m, i, j, k, op_m.spacing_m);
            }
        };

        /// Add one product or its differences to the effective source on the interior.
        template <Operand Input>
        struct AddSourceTerm {
            ScaledDivergence divergence_m;
            AJFourFieldsType::view_type effective_m;
            ippl::InteriorBounds bounds_m;
            material::CellIndex first_m;

            /// Leave a signed zero unchanged if the term vanishes.
            KOKKOS_INLINE_FUNCTION static void increment(double& value, double term) {
                if (term != 0)
                    value += term;
            }
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
                if (!bounds_m.contains(i + first_m[0], j + first_m[1], k + first_m[2]))
                    return;
                auto& value = effective_m(i, j, k);
                if constexpr (Input == Operand::ScalarGradient)
                    increment(value[0], divergence_m(i, j, k));
                else
                    for (unsigned d = 0; d < 3; ++d) {
                        if constexpr (Input == Operand::VectorPotential)
                            increment(value[d + 1],
                                      staggeredDifference(divergence_m, i, j, k, d,
                                                          divergence_m.op_m.spacing_m[d], true));
                        else
                            increment(value[d + 1], divergence_m.product_m(i, j, k)[d]);
                    }
            }
        };

        /** @brief Form \f$(M-B)F\f$ or \f$(M^{-1}-B^{-1})F\f$ on the active cell faces.
         * @details Save exactly the scaled value that enters the factors. This avoids a
         * second evaluation of the operand and a subtraction of differently rounded values.
         * No factor writes an inactive owned cell face. Such a component stays zero.
         */
        template <Operand Input>
        void sourceProduct(const material::CoupledAction& action, material::FaceField& product,
                           Kokkos::View<double*> diagonal, SourceOperand<Input> operand) {
            using Product = material::MaterialProduct;
            constexpr auto kind =
                Input == Operand::CurrentMinusCurlCurl ? Product::Inverse : Product::Permittivity;
            const auto field = product.getView();
            const auto faces = action.activeFaces();
            const auto base  = action.base();
            const Kokkos::RangePolicy<Kokkos::IndexType<std::int64_t>> range(0, faces.extent(0));
            Kokkos::parallel_for(
                "Scale the active cell faces", range, KOKKOS_LAMBDA(std::int64_t n) {
                    const auto [i, j, k, d] = faces(n);
                    const double value =
                        material::scaledByBase(kind, operand(i, j, k, d), base[d](i, j, k));
                    diagonal(n)                              = value;
                    material::faceComponent(field, faces(n)) = value;
                });
            action.applyFactors(kind, product);
            Kokkos::parallel_for(
                "Subtract the diagonal product", range, KOKKOS_LAMBDA(std::int64_t n) {
                    material::faceComponent(field, faces(n)) -= diagonal(n);
                });
            if constexpr (kind == Product::Permittivity)
                product.fillHalo();
        }
    }  // namespace coupledSourceDetail

    /** @brief Add the part of the O1-VS source that the diagonal B does not give.
     * @details Write \f$N=M-B\f$ and \f$N'=M^{-1}-B^{-1}\f$. In the two equations of
     * O1VSUpdate, substitute the material matrix M for B, also in the gauge term
     * [chew2014generalizedgauge, Eqs. (15)-(18)]. Let G be the forward gradient and D the
     * backward divergence [ryu2016potentialfdtd, App. A, Eq. (21) and Eq. (23) with the
     * difference of Eq. (20)]. L is the component Laplacian of O1VSOperator::laplacian().
     * Subtracting the equations for B gives the additional sources
     * \f[
     *   \chi^{-1}DNG\phi,\qquad N'(LA-GDA+J)+G(\chi^{-1}DNA).
     * \f]
     * The products vanish outside the cell faces of the factors. Their differences need
     * not vanish there. In particular the gradient in the last term reaches all the cell
     * faces of a cell with a nonzero divergence. The uncut margin makes the terms zero on
     * a Mur row. The interior mask also excludes that row from the evaluation, since the
     * diagonal pass supplies no effective source there.
     * A component to which all three terms contribute zero keeps the bits of the effective
     * source for B. This includes signed zeros.
     *
     * One step uses eleven exchanges of one field with three components (add()).
     */
    class CoupledEffectiveSource {
    public:
        /** @brief Allocate one field and one double per active cell face.
         * @pre The action has a factor on at least one rank and belongs to the mesh and
         * layout of the owner. The three outer layers of an open axis have no factors
         * (material::leaveOpenMarginUncut()). The mesh and layout must outlive this object.
         */
        CoupledEffectiveSource(const material::MaterialOwner& owner,
                               const material::CoupledAction& action)
            : action_m(action)
            , product_m(owner.mesh(), owner.layout())
            , diagonal_m("Diagonal product on active cell faces", action.activeFaces().extent(0)) {
            product_m = 0.;
        }

        /// Read the same immutable material matrix as the update.
        const material::CoupledAction& action() const { return action_m; }

        /** @brief Add the three terms to the diagonal source before the Standard step.
         * @param op The current potential level with valid ghosts and the gauge coefficient.
         * @param source Physical sources. At solve count n, A and J are at n, the scalar
         * potential and the charge at n+1/2 (LevelContract, staggered R2).
         * @param effective The sources for B, on the same mesh and layout as op and source.
         * @param bounds The interior of O1VSUpdate::advance().
         * @details Collective, also on a rank without active cell faces. Each product needs
         * three exchanges in material::CoupledAction::applyFactors(). The two divergences
         * each require another exchange after subtracting the diagonal product. The ghosts
         * beyond an open boundary stay zero because no factor touches them. The caller
         * keeps the fields and this object alive until the last kernel finishes.
         */
        void add(const O1VSOperator& op, const AJFourFieldsType& source,
                 AJFourFieldsType& effective, ippl::InteriorBounds bounds) {
            using Input = coupledSourceDetail::Operand;
            addTerm<Input::ScalarGradient>(op, source, effective, bounds);
            addTerm<Input::CurrentMinusCurlCurl>(op, source, effective, bounds);
            addTerm<Input::VectorPotential>(op, source, effective, bounds);
        }

    private:
        /// Reuse the same field for each product. Its differences read only one ghost layer.
        template <coupledSourceDetail::Operand Input>
        void addTerm(const O1VSOperator& op, const AJFourFieldsType& source,
                     AJFourFieldsType& effective, ippl::InteriorBounds bounds) {
            coupledSourceDetail::sourceProduct(
                action_m, product_m, diagonal_m,
                coupledSourceDetail::SourceOperand<Input>{op, source.getView()});
            const coupledSourceDetail::AddSourceTerm<Input> term{
                {op, product_m.getView()},
                effective.getView(),
                bounds,
                effective.getLayout().getLocalNDIndex().first()};
            Kokkos::parallel_for("Add a coupled O1-VS source", effective.getFieldRangePolicy(),
                                 term);
        }

        material::CoupledAction action_m;
        material::FaceField product_m;
        Kokkos::View<double*> diagonal_m;
    };
}  // namespace chdr::solver
