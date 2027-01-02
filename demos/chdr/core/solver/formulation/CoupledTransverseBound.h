/** @file CoupledTransverseBound.h
 * @brief Upper bound on the transverse squared frequencies for a coupled permittivity matrix.
 */
#pragma once
#include <algorithm>
#include <limits>

#include "core/material/CoupledAction.h"
#include "core/solver/formulation/StabilityBounds.h"
#include "core/solver/operators/Operators.h"

namespace chdr::solver {
    namespace detail {
        /** @brief Prepare the next positive vector from the last comparison product.
         * @details Only owned cell faces get the floor. An exchange then supplies the ghosts of
         * other ranks and of periodic images. The ghosts beyond an open boundary stay zero.
         */
        inline void positiveVector(material::FaceField& vector,
                                   const material::FaceField& product) {
            const auto v = vector.getView(), w = product.getView();
            Kokkos::parallel_for(
                "Positive comparison vector", vector.getFieldRangePolicy(),
                KOKKOS_LAMBDA(int i, int j, int k) {
                    constexpr double FLOOR = 1e-20;
                    for (unsigned d = 0; d < 3; ++d)
                        v(i, j, k)[d] = Kokkos::max(w(i, j, k)[d], FLOOR);
                });
            vector.fillHalo();
        }

        /** @brief Form \f$P\lvert L\rvert v/\kappa^2\f$ as in coupledTransverseBound().
         * @details The vector is positive, so the absolute stencil of laplacian() gives the
         * product with the magnitudes of its coefficients. Apply the diagonal of the inverse
         * in this pass and the factors on the same field. Only owned results are needed.
         */
        inline void comparisonProduct(const material::CoupledAction& action,
                                      const material::FaceField& vector,
                                      material::FaceField& product, double kappa2) {
            constexpr auto kind = material::MaterialProduct::AbsoluteInverse;
            const auto v = vector.getView(), w = product.getView();
            const auto h    = vector.get_mesh().getMeshSpacing();
            const auto base = action.base();
            Kokkos::parallel_for(
                "Absolute Standard Laplacian and inverse diagonal", product.getFieldRangePolicy(),
                KOKKOS_LAMBDA(int i, int j, int k) {
                    for (unsigned d = 0; d < 3; ++d) {
                        const double value =
                            laplacian<Stencil::Standard, true>(component(v, d), i, j, k, h);
                        w(i, j, k)[d] =
                            material::scaledByBase(kind, value / kappa2, base[d](i, j, k));
                    }
                });
            if (!action.empty())
                action.applyFactors(kind, product);
        }

        /// Largest of the three ratios in a cell. Pass any invalid ratio to largestPositive()
        /// before the other two can hide it.
        struct ComparisonRatio {
            material::FaceField::view_type::const_type vector_m, product_m;
            KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
                double largest = 0;
                for (unsigned d = 0; d < 3; ++d) {
                    const double ratio = product_m(i, j, k)[d] / vector_m(i, j, k)[d];
                    if (!(ratio > 0 && Kokkos::isfinite(ratio)))
                        return ratio;
                    largest = Kokkos::max(largest, ratio);
                }
                return largest;
            }
        };
        static_assert(CellValue<ComparisonRatio>);
    }  // namespace detail

    /** @brief Return an upper bound \f$\beta_T\ge 1\f$ of the largest eigenvalue of
     * \f$M^{-1}K/\kappa^2\f$ in a periodic box.
     * @param owner Supplies the mesh and layout, with owned cells on every rank.
     * @param action The positive definite coupled permittivity matrix M on this mesh and layout.
     * @pre The action has positive finite diagonal entries and factors as in
     * material::coupledLaw(). No factor reads a ghost beyond an open boundary
     * (material::leaveOpenMarginUncut()).
     * @details Let K be the curl of the curl and L the Standard Laplacian on each component.
     * With the forward gradient G, \f$K=-L-GG^T\f$ (O1VSUpdate::maxStableTimeStep()).
     * Thus \f$x^TKx\le -x^TLx\f$. Divide by \f$x^TMx\f$ and maximize over nonzero x
     * [saad2003IterativeSparseSystems, Theorem 1.22, p. 27, applied after scaling with
     * \f$M^{-1/2}\f$]. It suffices to bound the eigenvalues of \f$M^{-1}(-L)\f$.
     *
     * Let P be the product of the entrywise magnitudes of the factors of the inverse,
     * including the diagonal (material::MaterialProduct::AbsoluteInverse). By the triangle
     * inequality \f$\lvert M^{-1}L\rvert\le P\lvert L\rvert\f$ entry by entry.
     * For every vector v of strictly positive cell-face values this gives the bound
     * \f[
     *   \beta(v)=\max_f \frac{(P\lvert L\rvert v)_f}{\kappa^2 v_f},
     *   \qquad \kappa^2=4\sum_d h_d^{-2}.
     * \f]
     * Indeed, scaling the matrix on the right by \f$\operatorname{diag}(v)\f$ and on the
     * left by its inverse preserves its eigenvalues. Their magnitudes are at most the largest
     * absolute row sum [saad2003IterativeSparseSystems, Eq. (1.14), p. 9].
     *
     * Start with ones. Each product supplies a new v after flooring its components at
     * \f$10^{-20}\f$. Keep the smallest bound from at most 32 products, stopping at one.
     * The floor and the count are numerical choices. Each positive v gives a bound even
     * without convergence. This is a real-arithmetic estimate. The time step must stay below
     * the limit given by both this and the scalar bound.
     *
     * On an open axis the comparison uses zero exterior values. It describes the interior
     * stencil only and gives no stability guarantee for the Mur rows.
     * Collective. Each product with factors needs four halo exchanges and one global maximum.
     * @throws IpplException On every rank if any component ratio is not positive and finite.
     * This includes overflow in a sequence of products at an extreme contrast.
     */
    inline double coupledTransverseBound(const material::MaterialOwner& owner,
                                         const material::CoupledAction& action) {
        const double kappa2 = standardStiffnessScale(owner.mesh().getMeshSpacing());
        material::FaceField vector(owner.mesh(), owner.layout()),
            product(owner.mesh(), owner.layout());
        vector  = 0.0;
        product = 1.0;
        const detail::ComparisonRatio ratio{vector.getView(), product.getView()};
        double best              = std::numeric_limits<double>::infinity();
        constexpr int MAX_PASSES = 32;
        for (int pass = 0; pass < MAX_PASSES; ++pass) {
            detail::positiveVector(vector, product);
            detail::comparisonProduct(action, vector, product, kappa2);
            best = std::min(best, largestPositive(product, ratio));
            if (best <= 1)
                return 1;
        }
        return best;
    }
}  // namespace chdr::solver
