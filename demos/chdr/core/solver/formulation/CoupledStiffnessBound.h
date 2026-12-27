/** @file CoupledStiffnessBound.h
 * @brief Cellwise upper bound of the scalar O1-VS stiffness for the coupled permittivity matrix.
 */
#pragma once
#include <cmath>

#include "core/material/CoupledAction.h"
#include "core/material/O1VSCoefficients.h"
#include "core/solver/formulation/StabilityBounds.h"

namespace chdr::solver {
    namespace detail {
        using material::CoupledAction;
        using material::FaceIndex;

        /// Raise the bound u of the white factors, which is one at first, on the cell faces of the
        /// white cells with an eigenvalue above one.
        struct WhiteMajorant {
            material::FaceField::view_type bound_m;
            CoupledAction::Blocks blocks_m;
            KOKKOS_INLINE_FUNCTION void operator()(int n) const {
                const auto& block = blocks_m(n);
                if (block.forward_m <= 0)
                    return;
                double sum = 0;
                for (unsigned f = 0; f < 6; ++f)
                    sum += Kokkos::sqrt(block.p_m[f] * block.q_m[f]);
                for (unsigned f = 0; f < 6; ++f)
                    faceComponent(bound_m, block.face(f)) +=
                        block.forward_m * Kokkos::sqrt(block.p_m[f] * block.q_m[f]) * sum;
            }
        };

        /// The values that both kinds of a row sum read, and the row sums.
        struct RowSumFields {
            material::ScalarFieldConstView epsilon_m;
            CoupledAction::Faces base_m;
            material::FaceField::view_type bound_m, sums_m;
            Kokkos::Array<double, 3> weight_m;  ///< \f$\sqrt2/(\kappa h_d)\f$ of the axis d.

            KOKKOS_INLINE_FUNCTION double harmonic(const FaceIndex& f) const {
                return f.axis_m == 0 ? material::HarmonicFace<0>{}(epsilon_m, f.i_m, f.j_m, f.k_m)
                       : f.axis_m == 1
                           ? material::HarmonicFace<1>{}(epsilon_m, f.i_m, f.j_m, f.k_m)
                           : material::HarmonicFace<2>{}(epsilon_m, f.i_m, f.j_m, f.k_m);
            }
            KOKKOS_INLINE_FUNCTION double base(const FaceIndex& f) const {
                return base_m[f.axis_m](f.i_m, f.j_m, f.k_m);
            }
            /// Whether the cell face belongs to an owned cell. Beyond the upper ghost cells the
            /// harmonic value has no second cell to read.
            KOKKOS_INLINE_FUNCTION bool owned(const FaceIndex& f) const {
                return f.i_m > 0 && f.j_m > 0 && f.k_m > 0 && f.i_m < int(sums_m.extent(0)) - 1
                       && f.j_m < int(sums_m.extent(1)) - 1 && f.k_m < int(sums_m.extent(2)) - 1;
            }
        };

        /// Row sum of every owned cell face as if its black cell had no factor.
        struct DiagonalRowSum {
            RowSumFields fields_m;
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
                for (int d = 0; d < 3; ++d) {
                    const FaceIndex f{i, j, k, d};
                    faceComponent(fields_m.sums_m, f) =
                        fields_m.weight_m[d] * fields_m.weight_m[d]
                        * Kokkos::abs(fields_m.base(f) * faceComponent(fields_m.bound_m, f)
                                      - fields_m.harmonic(f));
                }
            }
        };

        /// Row sums of the owned cell faces of a black cell with a factor. The cell can be a ghost
        /// cell; all six cell faces enter every sum.
        struct BlackRowSum {
            RowSumFields fields_m;
            CoupledAction::Blocks blocks_m;
            KOKKOS_INLINE_FUNCTION void operator()(int n) const {
                const auto& block = blocks_m(n);
                Kokkos::Array<double, 6> u;
                double mean = 0;
                for (unsigned f = 0; f < 6; ++f) {
                    u[f] = faceComponent(fields_m.bound_m, block.face(f));
                    mean += block.p_m[f] * block.q_m[f] * u[f];
                }
                for (unsigned f = 0; f < 6; ++f)
                    if (fields_m.owned(block.face(f)))
                        faceComponent(fields_m.sums_m, block.face(f)) =
                            fields_m.weight_m[f % 3] * weightedRow(block, f, u, mean);
            }
            /// \f$\sum_g w_g\lvert N_{fg}-\delta_{fg}H^0_f\rvert\f$ of the row f.
            KOKKOS_INLINE_FUNCTION double weightedRow(const material::CoupledBlock& block,
                                                      unsigned f, const Kokkos::Array<double, 6>& u,
                                                      double mean) const {
                const auto face       = block.face(f);
                const double diagonal = fields_m.base(face) * u[f] - fields_m.harmonic(face);
                const double c        = block.forward_m;
                double sum            = 0;
                for (unsigned g = 0; g < 6; ++g)
                    sum +=
                        fields_m.weight_m[g % 3]
                        * Kokkos::abs((f == g ? diagonal : 0)
                                      + c * block.p_m[f] * block.p_m[g] * (u[f] + u[g] + c * mean));
                return sum;
            }
        };
    }  // namespace detail

    /** @brief Cellwise majorant of \f$G^TMG\f$ for the coupled permittivity matrix M.
     * @details G is the forward gradient and \f$h_f\f$ the spacing normal to the cell face f, as
     * in ScalarStiffnessBound. The functor returns
     * \f[
     *   d_{\mathbf i} = \varepsilon_{\mathbf i} + \sum_{f\in\partial\mathbf i} r_f ,
     * \f]
     * and \f$\phi^TG^TMG\phi\le\kappa^2\sum_{\mathbf i}d_{\mathbf i}\phi_{\mathbf i}^2\f$ in a
     * periodic box, for every \f$\phi\f$, with \f$\kappa^2=4\sum_dh_d^{-2}\f$. Deduction in three
     * steps, with the factors S of the black and H of the white cells (CoupledAction):
     * 1. For a unit vector v, \f$vv^T\le\operatorname{diag}(\lvert v_f\rvert\sum_g\lvert
     *    v_g\rvert)\f$ by the Cauchy inequality. So \f$H\le\operatorname{diag}(u)\f$ with
     *    \f$u_f=1+\max(0,\lambda-1)\lvert v_f\rvert\sum_g\lvert v_g\rvert\f$ of the white cell
     *    beside f.
     * 2. Then \f$M\le N=B^{1/2}S\operatorname{diag}(u)SB^{1/2}\f$, which has one block of six rows
     *    per black cell,
     *    \f[
     *      N_{fg}=\delta_{fg}B_fu_f+c\,p_fp_g\Bigl(u_f+u_g+c\sum_ep_eq_eu_e\Bigr),
     *      \qquad c=\lambda-1 .
     *    \f]
     * 3. The harmonic face values \f$H^0\f$ alone give \f$\kappa^2\varepsilon_{\mathbf i}\f$
     *    (ScalarStiffnessBound). The remainder acts on the differences
     *    \f$\delta_f=\phi_b-\phi_a=h_f(G\phi)_f\f$ of the two cells beside f as the matrix with the
     *    entries \f$(N_{fg}-\delta_{fg}H^0_f)/(h_fh_g)\f$. From \f$2\lvert\delta_f\delta_g\rvert
     *    \le\delta_f^2+\delta_g^2\f$, a symmetric matrix is at most the diagonal matrix of the row
     *    sums of its magnitudes. With \f$\delta_f^2\le2\phi_a^2+2\phi_b^2\f$ each of the two cells
     *    receives
     *    \f[
     *      r_f=\sum_g\frac{2\,\lvert N_{fg}-\delta_{fg}H^0_f\rvert}{\kappa^2h_fh_g} .
     *    \f]
     *
     * At a cell face without a factor beside it \f$r_f\f$ equals the contribution of this cell face
     * to ScalarStiffnessBound with the permittivity \f$B_f\f$, up to rounding. If \f$B_f\f$ also
     * has the bits of HarmonicFace, \f$r_f\f$ is exactly zero. The reconstruction treats no cell of
     * the three outer layers of an open axis as cut. So \f$d_{\mathbf i}\f$ has the bits of
     * \f$\varepsilon_{\mathbf i}\f$ in the two outermost layers, whose six cell faces all have the
     * harmonic value.
     *
     * This bounds the scalar equation only. The transverse part of the vector equation also needs
     * an upper bound of the largest eigenvalue of \f$M^{-1}K\f$ with the curl-curl operator K. The
     * product AbsoluteInverse of CoupledAction supplies its material part.
     *
     * The constructor is collective. The row sums belong to this object and its copies alone. So a
     * caller keeps one of them alive until the kernels that evaluate the bound have finished, for
     * example until a reduction or a fence.
     */
    class CoupledStiffnessBound {
    public:
        CoupledStiffnessBound(const material::MaterialOwner& owner,
                              const material::CoupledAction& action)
            : epsilon_m(owner.epsilon()) {
            material::FaceField bound(owner.mesh(), owner.layout()),
                sums(owner.mesh(), owner.layout());
            bound = 1.0;
            Kokkos::parallel_for("Majorant of the white factors", int(action.white().extent(0)),
                                 detail::WhiteMajorant{bound.getView(), action.white()});
            bound.fillHalo();
            const detail::RowSumFields fields{epsilon_m, action.base(), bound.getView(),
                                              sums.getView(), weights(owner)};
            Kokkos::parallel_for("Row sums without a black factor", sums.getFieldRangePolicy(),
                                 detail::DiagonalRowSum{fields});
            Kokkos::parallel_for("Row sums of the black factors", int(action.black().extent(0)),
                                 detail::BlackRowSum{fields, action.black()});
            // Ghosts beyond an open boundary keep the initial value zero of a field. It is the row
            // sum of a harmonic cell face.
            sums.fillHalo();
            sums_m = sums.getView();
            // The kernels and the exchange use the two fields, which are released on return.
            Kokkos::fence();
        }

        /// \f$d_{\mathbf i}\f$ of one owned cell; reads the lower ghosts of the row sums.
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            return epsilon_m(i, j, k) + sums_m(i, j, k)[0] + sums_m(i - 1, j, k)[0]
                   + sums_m(i, j, k)[1] + sums_m(i, j - 1, k)[1] + sums_m(i, j, k)[2]
                   + sums_m(i, j, k - 1)[2];
        }

    private:
        static Kokkos::Array<double, 3> weights(const material::MaterialOwner& owner) {
            const auto h        = owner.mesh().getMeshSpacing();
            const double kappa2 = standardStiffnessScale(h);
            Kokkos::Array<double, 3> weight;
            for (unsigned d = 0; d < 3; ++d)
                weight[d] = std::sqrt(2 / kappa2) / h[d];
            return weight;
        }

        material::ScalarFieldConstView epsilon_m;
        material::FaceField::view_type sums_m;
    };
    static_assert(CellValue<CoupledStiffnessBound>);
}  // namespace chdr::solver
