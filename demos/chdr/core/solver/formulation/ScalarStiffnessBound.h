/** @file ScalarStiffnessBound.h
 * @brief Cellwise upper bound of the scalar O1-VS stiffness for a law with one permittivity per
 * cell face.
 */
#pragma once
#include "core/material/O1VSCoefficients.h"
#include "core/solver/formulation/StabilityBounds.h"

namespace chdr::solver {
    /** @brief Evaluate a diagonal majorant of the scalar stiffness in one cell.
     * @details Let G be the forward gradient [ryu2016potentialfdtd, Appendix A, Eqs. (19)-(20)]
     * and M the diagonal matrix of the face permittivities \f$\varepsilon_f\f$. The functor returns
     * \f[
     *   d_{\mathbf i} = \varepsilon_{\mathbf i} + \sum_{f\in\partial\mathbf i}
     *     \frac{2\,\lvert\varepsilon_f-H_f\rvert}{\kappa^2h_f^2},
     *   \qquad \kappa^2=\sum_j\frac{4}{h_j^2},
     * \f]
     * where \f$H_f\f$ is the harmonic mean of the two cell values beside the cell face f
     * [eymard2000FiniteVolume, section 7.1, Example 7.1, p. 22] and \f$h_f\f$ the spacing normal
     * to it. Then
     * \f$\phi^TG^TMG\phi\le\kappa^2\sum_{\mathbf i}d_{\mathbf i}\phi_{\mathbf i}^2\f$ in a
     * periodic box, for every \f$\phi\f$ and every positive \f$\varepsilon\f$.
     *
     * Deduction. For the two cells a and b beside a cell face,
     * \f$(\phi_a-\phi_b)^2\le(1+t)\phi_a^2+(1+1/t)\phi_b^2\f$ for every \f$t>0\f$. With
     * \f$t=\varepsilon_a/\varepsilon_b\f$ and \f$H=2\varepsilon_a\varepsilon_b/
     * (\varepsilon_a+\varepsilon_b)\f$ this gives
     * \f$H(\phi_a-\phi_b)^2\le2\varepsilon_a\phi_a^2+2\varepsilon_b\phi_b^2\f$. The sum over the
     * six cell faces of a cell, with the factors \f$1/h_f^2\f$, is
     * \f$\kappa^2\varepsilon_{\mathbf i}\f$. The remainder \f$\varepsilon_f-H_f\f$ is at most
     * its magnitude, and \f$t=1\f$ gives two equal shares. A negative remainder only lowers the
     * stiffness, so the positive part of the remainder would also suffice and give a smaller
     * bound.
     *
     * At a cell face without a cut cell the coefficient has the bits of HarmonicFace. The
     * remainder is then exactly zero, and \f$d_{\mathbf i}=\varepsilon_{\mathbf i}\f$ in every
     * cell without a changed cell face.
     */
    class ScalarStiffnessBound {
    public:
        ScalarStiffnessBound(const material::MaterialOwner& owner,
                             const Kokkos::Array<material::ScalarFieldConstView, 3>& face)
            : epsilon_m(owner.epsilon())
            , face_m(face) {
            const auto h        = owner.mesh().getMeshSpacing();
            const double kappa2 = standardStiffnessScale(h);
            for (unsigned d = 0; d < 3; ++d)
                weight_m[d] = 2 / (kappa2 * h[d] * h[d]);
        }

        /// \f$d_{\mathbf i}\f$ of one owned cell; reads the lower ghosts of the face fields.
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            return epsilon_m(i, j, k) + change<0>(i, j, k) + change<0>(i - 1, j, k)
                   + change<1>(i, j, k) + change<1>(i, j - 1, k) + change<2>(i, j, k)
                   + change<2>(i, j, k - 1);
        }

    private:
        /// Weighted distance from the harmonic mean at the positive cell face normal to axis d.
        template <unsigned d>
        KOKKOS_INLINE_FUNCTION double change(int i, int j, int k) const {
            const double harmonic = material::HarmonicFace<d>{}(epsilon_m, i, j, k);
            return weight_m[d] * Kokkos::abs(face_m[d](i, j, k) - harmonic);
        }

        material::ScalarFieldConstView epsilon_m;
        Kokkos::Array<material::ScalarFieldConstView, 3> face_m;
        Kokkos::Array<double, 3> weight_m;
    };
    static_assert(CellValue<ScalarStiffnessBound>);
}  // namespace chdr::solver
