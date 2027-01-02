/** @file CoupledProduct.h
 * @brief The products of the coupled permittivity matrix with the vector components of a
 * potential and with the electric field, for a measurement.
 */
#pragma once
#include "core/base/FieldContainer.h"
#include "core/material/CoupledAction.h"

namespace chdr::diagnostics {
    namespace coupledProductDetail {
        using PotentialView = AJFourFieldsType::view_type::const_type;

        /// \f$B_da_d\f$ for the vector components of a potential, in one allocated cell.
        struct BaseTimesPotential {
            PotentialView potential_m;
            material::CoupledAction::Faces base_m;
            material::FaceField::view_type product_m;
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
                for (unsigned d = 0; d < 3; ++d)
                    product_m(i, j, k)[d] =
                        material::scaledByBase(material::MaterialProduct::Permittivity,
                                               potential_m(i, j, k)[d + 1], base_m[d](i, j, k));
            }
        };

        /// \f$B_dv_d\f$ with \f$v=(a-b)/\Delta t\f$ of two potential levels, in one allocated
        /// cell.
        struct BaseTimesVelocity {
            PotentialView now_m, before_m;
            double dt_m;
            material::CoupledAction::Faces base_m;
            material::FaceField::view_type product_m;
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
                for (unsigned d = 0; d < 3; ++d) {
                    const double velocity =
                        (now_m(i, j, k)[d + 1] - before_m(i, j, k)[d + 1]) / dt_m;
                    product_m(i, j, k)[d] = material::scaledByBase(
                        material::MaterialProduct::Permittivity, velocity, base_m[d](i, j, k));
                }
            }
        };

        /// Turn \f$BF\f$ in every allocated cell into \f$MF\f$ with the ghosts of other ranks
        /// and of periodic images.
        inline void applyFactorsAndExchange(const material::CoupledAction& action,
                                            material::FaceField& product) {
            if (!action.empty())
                action.applyFactors(material::MaterialProduct::Permittivity, product);
            product.fillHalo();
        }
    }  // namespace coupledProductDetail

    /** @brief Write \f$Ma\f$ for the vector components 1 to 3 of a potential level.
     * @param action The coupled permittivity matrix \f$M=B^{1/2}SHSB^{1/2}\f$.
     * @param potential A potential level with valid ghosts, also beyond an open boundary, on
     * the mesh and layout of the action.
     * @param product Receives \f$Ma\f$ on the positive cell faces of every allocated cell.
     * @details The diagonal product \f$B_da_d\f$ is formed in every allocated cell and not in
     * the owned cells alone, as CoupledAction::apply() does. The factors then act on the cell
     * faces of the cut cells, and one exchange fills the ghosts of other ranks and of periodic
     * images. A ghost beyond an open boundary keeps \f$B_da_d\f$. This is \f$Ma\f$ there,
     * because no cell of the three outer layers of an open axis has a factor
     * (material::leaveOpenMarginUncut()). A backward divergence of the product in the first
     * cell of an open axis reads this value, as the pointwise product of
     * energyDetail::Reduction does. B has valid values in these ghosts: it starts from the
     * harmonic face permittivity of the MaterialOwner, which extends a physical boundary, and
     * only the cell faces of cut cells differ from it.
     *
     * The function is collective, also on a rank without a factor. The exchange can return
     * while a kernel still runs. So the caller keeps the action, the potential and the product
     * alive until the next fence or reduction.
     */
    inline void potentialProduct(const material::CoupledAction& action,
                                 const coupledProductDetail::PotentialView& potential,
                                 material::FaceField& product) {
        Kokkos::parallel_for(
            "Diagonal B times a potential", ippl::getRangePolicy(product.getView()),
            coupledProductDetail::BaseTimesPotential{potential, action.base(), product.getView()});
        coupledProductDetail::applyFactorsAndExchange(action, product);
    }

    /** @brief Write \f$Mv\f$ for \f$v=(a-b)/\Delta t\f$ of two potential levels.
     * @param action The coupled permittivity matrix.
     * @param now The level a, with valid ghosts as for potentialProduct().
     * @param before The level b, with valid ghosts.
     * @param dt The time step \f$\Delta t\f$.
     * @param product Receives \f$Mv\f$ on the positive cell faces of every allocated cell.
     * @details The difference is formed before the product, with the expression of
     * energyDetail::Reduction. Without underflow and overflow a rounded value has a relative
     * error of at most the unit roundoff [jeannerod2013ImprovedErrorBounds, Eq. (1.1)]. The
     * errors of two stored products \f$Ma\f$ and \f$Mb\f$ therefore enter
     * \f$(Ma-Mb)/\Delta t\f$ divided by \f$\Delta t\f$, and they can dominate this difference
     * for two close levels (deduction). Forming v first avoids the subtraction of two rounded
     * products.
     * Ghosts, lifetime and collective call are those of potentialProduct().
     */
    inline void velocityProduct(const material::CoupledAction& action,
                                const coupledProductDetail::PotentialView& now,
                                const coupledProductDetail::PotentialView& before, double dt,
                                material::FaceField& product) {
        Kokkos::parallel_for("Diagonal B times a velocity", ippl::getRangePolicy(product.getView()),
                             coupledProductDetail::BaseTimesVelocity{now, before, dt, action.base(),
                                                                     product.getView()});
        coupledProductDetail::applyFactorsAndExchange(action, product);
    }

    /** @brief Write \f$ME\f$ for the electric field on the positive cell faces.
     * @param action The coupled permittivity matrix.
     * @param electric The field E on the mesh and layout of the action. Only its owned values
     * enter the product, so its ghosts need not be valid.
     * @param product Receives \f$ME\f$ in the owned cells and in the ghosts of other ranks and
     * of periodic images. It is another field than that of electric.
     * @details electricProduct() copies E and calls material::CoupledAction::apply(), which
     * forms the diagonal product \f$B_dE_d\f$ in the owned cells alone. potentialProduct()
     * forms it in every allocated cell, which needs valid ghosts of its input. A ghost beyond
     * an open boundary therefore holds no product. A backward divergence of the product is
     * valid in a cell that is not the first one of an open axis.
     *
     * The copy has finished when electricProduct() returns, so the caller can change E
     * afterwards. The last kernel of apply() can still run. So the caller keeps the action
     * and the product alive until the next fence or reduction. Collective, also on a rank
     * without a factor.
     */
    inline void electricProduct(const material::CoupledAction& action,
                                const material::FaceField::view_type::const_type& electric,
                                material::FaceField& product) {
        Kokkos::deep_copy(product.getView(), electric);
        action.apply(material::MaterialProduct::Permittivity, product);
    }
}  // namespace chdr::diagnostics
