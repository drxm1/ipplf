/** @file PlaneFactors.h
 * @brief Means of the reconstructed plane of a cut cell, and the rank-one factors that they give.
 * @details The coupled permittivity matrix is \f$M=B^{1/2}SHSB^{1/2}\f$. B is diagonal. S has one
 * rank-one factor per black cell and H one per white cell, each on the six cell faces of its cell.
 * The matrix is a deduction for this discretization and has no published source.
 *
 * **Condition.** At an interface between two dielectrics the tangential electric field and the
 * normal displacement are continuous [fitzpatrick2014ClassicalElectromagnetism, Eqs. (4.14),
 * (4.16), p. 75]. Let one plane with the unit normal \f$\mathbf n\f$ separate two constant
 * permittivities in all cells. In exact arithmetic and without the cutoff NEGLIGIBLE, M then maps,
 * at the cell face f normal to axis j,
 * - a constant tangential field \f$E_f=T_j\f$, \f$\mathbf T\cdot\mathbf n=0\f$, to
 * \f$D_f=B_fT_j\f$, where \f$B_f\f$ is the mean permittivity on the cell face,
 * - the electric field \f$E_f=n_j(1-r_f-r'_f)/B_f\f$ to the constant displacement \f$D_f=n_j\f$.
 *
 * **The electric field of a normal displacement.** With the signed distance z from the plane, the
 * exact potential difference between two cell centers is that of \f$z/\varepsilon(z)\f$. The
 * matrix uses \f$z/V\f$ with the mean permittivity V of the cell. The two differ only in cut
 * cells, and the discrete curl of the difference is zero, because it is a discrete gradient. Let
 * \f$\sigma_f\f$ be the outward sign of the cell face in a cell, \f$b_f\f$ the mean permittivity
 * on the cell face for the plane of this cell, and
 * \f$r_f=\sigma_fz(b_f/V-1)/(h_jn_j)\f$. Then \f$z/V=(z+\sigma_fr_fh_jn_j)/b_f\f$. For one plane
 * the two cells beside f have the same \f$b_f=B_f\f$, and the difference quotient of \f$z/V\f$
 * over the cell face is \f$n_j(1-r_f-r'_f)/B_f\f$, with \f$r'_f\f$ of the cell on the other side.
 *
 * **The factors.** Let \f$y_f=n_j/\sqrt{B_f}\f$ and \f$a_f=r_fy_f\f$ in one cell. A factor
 * \f$I+c\,aa^T\f$ leaves \f$\sqrt{B_f}T_j\f$ unchanged:
 * \f$\sum_fa_f\sqrt{B_f}T_j=z\sum_f\sigma_f(B_f/V-1)T_j/h_j=0\f$, because the flux of
 * \f$\varepsilon\mathbf T\f$ through the surface of the cell is zero (\f$\varepsilon\f$ changes
 * only along \f$\mathbf n\f$) and opposite cell faces cancel in the second term. This gives the
 * first map. For the second map the normal sample passes the factors in the order black, white,
 * black, with r in the black and r' in the white cell of a cell face:
 * \f[
 *   (1-r-r')\,y\ \xrightarrow{S}\ (1-kr-r')\,y\ \xrightarrow{H}\ (1-kr)\,y\ \xrightarrow{S}\ y .
 * \f]
 * One number k per black cell satisfies both steps of the symmetric factor S. The last step gives
 * \f$S^{-1}=I-k\,aa^T/a^Ty\f$. The first step then requires \f$\mu k^2-tk+1=0\f$ with
 * \f$\mu=a^Ta/a^Ty\f$, \f$t=2-\rho\f$ and \f$\rho=\sum_fa_fy_fr'_f/a^Ty\f$. The root between zero
 * and one is \f$k=2/\bigl(t+\sqrt{t^2-4\mu}\bigr)\f$. The middle step gives
 * \f$H=I+a'a'^T/a'^T(Z-a')\f$ with \f$a'=r'y\f$ of the white cell and \f$Z=(1-kr)y\f$.
 *
 * **Positive eigenvalues.** All r of one cell have one sign, and all are below 1/2 (planeMeans()).
 * So \f$\mu\f$ and \f$\rho\f$ are means of r and of r' with the weights \f$\lvert r\rvert y^2\f$,
 * and both are below 1/2. Then \f$t>3/2\f$, \f$t^2>4\mu\f$ and \f$\mu-t+1<0\f$, so k exists and
 * the eigenvalue \f$1/(1-k\mu)\f$ of S is positive. The eigenvalue of H is the quotient of the
 * means of \f$1-kr\f$ and of \f$1-kr-r'\f$ with the weights \f$\lvert r'\rvert y^2\f$, and both
 * means are positive. All factors are symmetric, so M is symmetric and positive definite.
 *
 * Beside a curved interface the planes of neighboring cells differ, and the two maps hold
 * approximately. For a plane that the reconstruction measured they hold up to the offset of its
 * samples (reconstruction::readCell()). A cell without a cut has \f$r_f=0\f$ and no factor.
 */
#pragma once
#include "core/material/InterfaceGeometry.h"
#include "core/material/ProjectedFaces.h"

namespace chdr::material {
    /// Numerical cutoff for the magnitude of a normal component and for the norm of a vector a.
    /// Below it the ratio r of the cell face is zero, or the cell has no factor.
    inline constexpr double NEGLIGIBLE = 1e-14;

    /** @brief Means of the permittivity of one cell with its plane.
     * @details volume_m is the mean V over the cell and face_m the mean b over each of its six
     * cell faces, numbered +x, +y, +z, -x, -y, -z. ratio_m is
     * \f$r_f=\sigma_fz(b_f/V-1)/(h_jn_j)\f$ with the outward sign \f$\sigma_f\f$, the signed
     * distance z of the cell center from the plane, and the axis j normal to the cell face. An
     * uncut cell has \f$V=b_f=\varepsilon\f$ of its center and \f$r_f=0\f$.
     */
    struct PlaneMeans {
        double volume_m;
        Kokkos::Array<double, 6> face_m, ratio_m;
    };

    /** @brief Integrate the two phases beside the plane of a cell over the cell and its cell faces.
     * @details For a plane, \f$r_f\f$ lies between 0 and \f$(1-\varepsilon_-/V)/2\f$ if the center
     * is in the upper phase, and between \f$-(\varepsilon_+/V-1)/2\f$ and 0 in the lower phase.
     * Deduction for the upper phase, \f$z>0\f$: let F(t) be the area fraction of this phase on a
     * section of the cell normal to axis j, with the signed distance t of the center of the section
     * from the plane. The volume fraction A is the mean of F over \f$\lvert t-z\rvert\le l\f$ with
     * \f$l=\lvert n_j\rvert h_j/2\f$. F does not decrease with t, which gives the limit 0. For a
     * uniformly distributed point of the section, the distance from the plane is t plus a sum of
     * two centered uniform variables. F is the distribution function of this sum, whose density
     * does not increase for \f$t>0\f$. So F is concave there, and \f$F(t)/t\f$ does not increase.
     * Hence \f$zF(z+l)\le(z+l)A\f$ and \f$(z-l)A\le zF(z-l)\f$, which is the other limit at the two
     * cell faces. The lower phase follows from exchanging the phases. The clamp to the interval
     * removes rounding only.
     *
     * If the component \f$n_j\f$ of the normal is below NEGLIGIBLE, the quotient would only
     * measure rounding, and \f$r_f\f$ is set to zero. This is a convention and not its limit,
     * which can differ from zero. With one plane in both cells \f$r_f\f$ enters the factors only
     * in products with \f$n_j\f$, and these vanish with \f$n_j\f$. In a cell that is much wider
     * along another axis, rounding can dominate the quotient above the cutoff too. The clamp still
     * keeps \f$r_f\f$ in the interval.
     */
    KOKKOS_INLINE_FUNCTION PlaneMeans planeMeans(const CellMaterial& cell, const Position& h) {
        const auto* plane = cell.interface_m;
        const double e    = cell.center_m;
        if (!plane)
            return {e, {e, e, e, e, e, e}, {0, 0, 0, 0, 0, 0}};
        const auto& n = plane->normal_m;
        const Kokkos::Array<double, 3> step{n[0] * h[0], n[1] * h[1], n[2] * h[2]};
        const double z = plane->distance_m, v = plane->mean(reconstruction::volumeAbove(z, step));
        const double least = z < 0 ? -0.5 * (plane->high_m / v - 1) : 0;
        const double most  = z > 0 ? 0.5 * (1 - plane->low_m / v) : 0;
        PlaneMeans result{v, {}, {}};
        for (unsigned f = 0; f < 6; ++f) {
            const double across = f < 3 ? step[f] : -step[f - 3];
            const double mean   = plane->mean(
                reconstruction::areaAbove(z + 0.5 * across, step[(f + 1) % 3], step[(f + 2) % 3]));
            result.face_m[f] = mean;
            if (Kokkos::abs(across) > NEGLIGIBLE * h[f % 3])
                result.ratio_m[f] = Kokkos::clamp(z * (mean / v - 1) / across, least, most);
        }
        return result;
    }

    /** @brief Diagonal B of the coupled law at the cell face between two cells.
     * @details \f$B=(b_u/V_u+b_v/V_v)/(1/V_u+1/V_v)\f$ with the means of the two cells u and v.
     * For two uncut cells this is the harmonic mean. The quotients do not overflow for large
     * permittivities, as the sum \f$b_uV_v+b_vV_u\f$ of the equivalent form would.
     */
    KOKKOS_INLINE_FUNCTION double coupledBase(unsigned axis, const PlaneMeans& lower,
                                              const PlaneMeans& upper) {
        return (lower.face_m[axis] / lower.volume_m + upper.face_m[axis + 3] / upper.volume_m)
               / (1 / lower.volume_m + 1 / upper.volume_m);
    }

    /** @brief The vectors y and a of one cut cell on its six cell faces.
     * @details \f$y_f=n_f/\sqrt{B_f}\f$ and \f$a_f=r_fy_f\f$. A cell whose vector a vanishes has no
     * factor. This happens for a plane through the cell center. Its diagonal B still differs from
     * the harmonic value.
     */
    struct FactorVectors {
        Kokkos::Array<double, 6> flux_m, own_m;
        double product_m = 0, square_m = 0;
        bool finite_m = true;

        KOKKOS_INLINE_FUNCTION FactorVectors(const Kokkos::Array<double, 3>& normal,
                                             const PlaneMeans& means,
                                             const Kokkos::Array<double, 6>& base) {
            for (unsigned f = 0; f < 6; ++f) {
                flux_m[f] = normal[f % 3] / Kokkos::sqrt(base[f]);
                own_m[f]  = means.ratio_m[f] * flux_m[f];
                product_m += own_m[f] * flux_m[f];
                square_m += own_m[f] * own_m[f];
                finite_m = finite_m && Kokkos::isfinite(base[f]);
            }
            finite_m = finite_m && Kokkos::isfinite(square_m) && Kokkos::isfinite(product_m);
        }
        KOKKOS_INLINE_FUNCTION bool active() const { return square_m > NEGLIGIBLE * NEGLIGIBLE; }
        /// False after an invalid B, normal or ratio. active() alone could take it for no factor.
        KOKKOS_INLINE_FUNCTION bool finite() const { return finite_m; }
    };

    /** @brief The coefficient k of an active black cell.
     * @param cell Vectors of the black cell.
     * @param neighbor Ratio \f$r'\f$ of the white cell on the other side of each cell face.
     * @details The root between zero and one of \f$\mu k^2-tk+1=0\f$ (file comment), in the form
     * that does not subtract nearly equal numbers.
     */
    KOKKOS_INLINE_FUNCTION double blackCoefficient(const FactorVectors& cell,
                                                   const Kokkos::Array<double, 6>& neighbor) {
        double product = 0;
        for (unsigned f = 0; f < 6; ++f)
            product += cell.own_m[f] * cell.flux_m[f] * neighbor[f];
        const double mu = cell.square_m / cell.product_m, t = 2 - product / cell.product_m;
        return 2 / (t + Kokkos::sqrt(t * t - 4 * mu));
    }

    /// Eigenvalue \f$1/(1-k\mu)\f$ of the factor S of an active black cell.
    KOKKOS_INLINE_FUNCTION double blackEigenvalue(const FactorVectors& cell, double k) {
        return 1 / (1 - k * cell.square_m / cell.product_m);
    }

    /** @brief Eigenvalue of the factor \f$H=I+a'a'^T/a'^T(Z-a')\f$ of an active white cell.
     * @param cell Vectors of the white cell. Its vector a is \f$a'\f$ of the file comment.
     * @param reduction \f$1-k_fr_f\f$ of the black cell on the other side of each cell face.
     * @details \f$Z_f=(1-k_fr_f)y_f\f$.
     */
    KOKKOS_INLINE_FUNCTION double whiteEigenvalue(const FactorVectors& cell,
                                                  const Kokkos::Array<double, 6>& reduction) {
        double product = 0;
        for (unsigned f = 0; f < 6; ++f)
            product += cell.own_m[f] * cell.flux_m[f] * reduction[f];
        return product / (product - cell.square_m);
    }
}  // namespace chdr::material
