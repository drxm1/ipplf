/** @file O1VSOperator.h
 * @brief Device expressions for the variable-scalar generalized gauge.
 */
#pragma once
#include "core/base/FieldContainer.h"
#include "core/material/CoupledAction.h"
#include "core/material/O1VSCoefficients.h"

namespace chdr::solver {
    /** @brief Select the gauge coefficient \f$\chi\f$ of the O1-VS equations.
     * @details Chew chooses \f$\chi=\alpha\varepsilon^2\mu\f$, where \f$\alpha\f$ can be a
     * function of position [chew2014generalizedgauge, the sentence that contains Eq. (18),
     * p. 3]. Here \f$\mu=1\f$, and \f$\alpha\f$ is FormulationParameters::alpha_m.
     * - Uniform: \f$\chi_{\mathbf i}=\alpha\varepsilon_{\mathbf i}^2\f$ in every cell.
     * - RaisedForStability: \f$\chi_{\mathbf i}=\max(\alpha\varepsilon_{\mathbf i}^2,
     *   d_{\mathbf i})\f$ with the majorant d of ScalarStiffnessBound or
     *   CoupledStiffnessBound. This is Chew's
     *   coefficient with the local parameter \f$\alpha_{\mathbf i}=\max(\alpha,
     *   d_{\mathbf i}/\varepsilon_{\mathbf i}^2)\f$, so \f$\alpha\f$ is a lower bound of the
     *   local parameter. The scalar bound of O1VSUpdate is then one up to rounding, and with
     *   the treatment Diagonal its time-step bound is that of the vacuum up to the same
     *   rounding (O1VSUpdate::selectGauge()). With factors the transverse bound
     *   \f$\beta_T\f$ can still exceed one, so the step can remain below the vacuum
     *   limit. A cell whose six cell faces have the harmonic mean and belong to no factor has
     *   \f$d_{\mathbf i}=\varepsilon_{\mathbf i}\le\alpha\varepsilon_{\mathbf i}^2\f$, and
     *   the update reads for it the reciprocal of the uniform coefficient in its bits.
     *   Without a smoothing treatment in effect this is every cell, and the two policies are
     *   the same.
     *
     * Chew's equations (16) and (17) follow from the gauge condition (15) for any
     * \f$\chi\f$, and with the gauge condition the vector equation is Ampere's law
     * [chew2014generalizedgauge, Eqs. (19)--(22)]. The policy therefore changes the scalar
     * potential and the longitudinal part of the vector potential. The electric and the
     * magnetic field obey the same equations under both policies if the start satisfies the
     * gauge condition with the selected coefficient and Gauss's law, and if the source
     * satisfies the continuity equation. For the discrete update this is a statement about
     * the equations away from a Mur face.
     *
     * For a homogeneous medium Chew gives the longitudinal speed
     * \f$1/\sqrt{\alpha\mu\varepsilon}\f$ and the transverse speed
     * \f$1/\sqrt{\mu\varepsilon}\f$ [chew2014generalizedgauge, section 2, text after
     * Eq. (22)]. A raised cell lies beside a cut cell, so this comparison is no statement
     * about the waves in that cell.
     */
    enum class GaugeCoefficient {
        Uniform,
        RaisedForStability
    };

    /// Stable host label of a gauge coefficient policy in run records.
    inline const char* gaugeCoefficientName(GaugeCoefficient gauge) {
        switch (gauge) {
            case GaugeCoefficient::Uniform:
                return "uniform";
            case GaugeCoefficient::RaisedForStability:
                return "raised_for_stability";
        }
        return "unknown";
    }

    /** @brief Read one potential level, diagonal cell-face weights and cell coefficients.
     * @details Components 1 to 3 lie on positive cell faces and component zero at cell centers.
     * With backward divergence D and diagonal B in face_m, this evaluates
     * \f$g=D(BA)\f$, \f$\gamma=D(A)\f$ and the gauge coefficient \f$\chi\f$ of the
     * selected GaugeCoefficient [chew2014generalizedgauge, Eqs. (15)-(18)].
     * For a law with factors the vector reciprocals, g(), scalarCorrection() and
     * curlCorrection() describe the diagonal part alone. CoupledEffectiveSource adds the
     * remaining terms to the update. A measurement of a product with M then needs
     * ChdrSolver::coupledAction() too.
     * Views own allocation references; mesh/layout and synchronized one-cell halos
     * must remain valid. Mixed-sign edge reads need no extra scratch or exchange.
     * A measurement obtains this value from ChdrSolver::o1vsOperator(). It then reads the
     * coefficients of the update and does not derive them a second time.
     */
    struct O1VSOperator {
        AJFourFieldsType::view_type::const_type potential_m;
        /// B on the positive cell faces. A full product also needs coupledAction() of the
        /// solver if the law has factors.
        Kokkos::Array<material::ScalarFieldConstView, 3> face_m;
        /// \f$\chi^{-1}\f$ is the product of this cell field and inverseChiFactor_m.
        material::ScalarFieldConstView inverseChiField_m;
        material::ScalarFieldConstView epsilon_m;
        ippl::Vector<double, 3> spacing_m;
        double inverseChiFactor_m, alpha_m;
        /// True if inverseChiField_m holds \f$\chi^{-1}\f$ itself; see readInverseChiFrom().
        bool storedChi_m = false;

        /// The operator of GaugeCoefficient::Uniform: \f$\chi^{-1}\f$ is the cached
        /// material::InverseSquare times \f$1/\alpha\f$.
        O1VSOperator(const AJFourFieldsType& potential, const material::MaterialOwner& owner,
                     double alpha)
            : potential_m(potential.getView())
            , face_m(owner.coupledAction() ? owner.coupledAction()->base()
                                           : material::facePermittivity(owner))
            , inverseChiField_m(owner.derive(material::InverseSquare{}))
            , epsilon_m(owner.epsilon())
            , spacing_m(owner.mesh().getMeshSpacing())
            , inverseChiFactor_m(1 / alpha)
            , alpha_m(alpha) {}

        /** @brief Read \f$\chi^{-1}\f$ from one cell field from now on.
         * @param inverseChi \f$\chi^{-1}\f$ in every cell, with synchronized ghosts. The view
         * keeps its allocation alive, as the other coefficient views do.
         * @details inverseChiFactor_m becomes one. The expression of
         * inverseTimeDerivativeCoefficient() is unchanged, so the update has no branch on the
         * policy. chi() returns the reciprocal of the stored value from now on.
         */
        void readInverseChiFrom(material::ScalarFieldConstView inverseChi) {
            inverseChiField_m  = inverseChi;
            inverseChiFactor_m = 1;
            storedChi_m        = true;
        }

        /// Backward divergence, weighted by face permittivity when requested.
        KOKKOS_INLINE_FUNCTION double divergence(int i, int j, int k, bool weighted) const {
            double result = 0;
            for (unsigned d = 0; d < 3; ++d) {
                material::CellIndex p(i, j, k);
                --p[d];
                const double here = weighted ? face_m[d](i, j, k) : 1;
                const double back = weighted ? face_m[d](p[0], p[1], p[2]) : 1;
                result += (here * potential_m(i, j, k)[d + 1]
                           - back * potential_m(p[0], p[1], p[2])[d + 1])
                          / spacing_m[d];
            }
            return result;
        }
        KOKKOS_INLINE_FUNCTION double g(int i, int j, int k) const {
            return divergence(i, j, k, true);
        }
        KOKKOS_INLINE_FUNCTION double gamma(int i, int j, int k) const {
            return divergence(i, j, k, false);
        }
        /// Centered component Laplacian [fallahi2020mithra20fullwavesimulation, section 3.1.2].
        KOKKOS_INLINE_FUNCTION double laplacian(unsigned c, int i, int j, int k) const {
            double result = 0;
            for (unsigned d = 0; d < 3; ++d) {
                material::CellIndex p(i, j, k), m(i, j, k);
                ++p[d];
                --m[d];
                result += (potential_m(p[0], p[1], p[2])[c] - 2 * potential_m(i, j, k)[c]
                           + potential_m(m[0], m[1], m[2])[c])
                          / (spacing_m[d] * spacing_m[d]);
            }
            return result;
        }
        /** @brief Return the reciprocal of the coefficient of the second time derivative.
         * @details In Chew's equations this coefficient is \f$\chi\f$ for the scalar
         * potential and \f$\varepsilon\f$ for the vector potential
         * [chew2014generalizedgauge, Eqs. (16)--(17)]. Component zero therefore returns
         * \f$\chi^{-1}\f$ at the cell centre, and vector component \f$d+1\f$ returns
         * \f$\varepsilon_d^{-1}\f$ at the positive \f$d\f$-face.
         */
        KOKKOS_INLINE_FUNCTION double inverseTimeDerivativeCoefficient(unsigned c, int i, int j,
                                                                       int k) const {
            return c == 0 ? inverseChiFactor_m * inverseChiField_m(i, j, k)
                          : 1 / face_m[c - 1](i, j, k);
        }
        /** @brief Return the gauge coefficient \f$\chi\f$ at the cell center.
         * @details \f$\chi\f$ is the factor of \f$\partial_t\phi\f$ in the gauge condition
         * [chew2014generalizedgauge, Eq. (15)] and the coefficient of the second time
         * derivative of the scalar potential [chew2014generalizedgauge, Eq. (16)]. For
         * GaugeCoefficient::Uniform its value is Chew's \f$\chi=\alpha\varepsilon^2\mu\f$ with
         * \f$\mu=1\f$ [chew2014generalizedgauge, Eq. (18)], formed from the stored cell
         * permittivity as \f$(\alpha\varepsilon)\varepsilon\f$. After readInverseChiFrom() it
         * is the reciprocal of the stored \f$\chi^{-1}\f$. This can differ in the last bits
         * from \f$\max(\alpha\varepsilon^2,d)\f$, the value that defined the stored field.
         * inverseTimeDerivativeCoefficient(0, ...) returns the reciprocal by which the update
         * multiplies. In floating-point arithmetic the two values are not always exact
         * reciprocals of each other. A measurement therefore calls the one that stands in its
         * formula.
         */
        KOKKOS_INLINE_FUNCTION double chi(int i, int j, int k) const {
            return storedChi_m ? 1 / inverseChiField_m(i, j, k)
                               : alpha_m * epsilon_m(i, j, k) * epsilon_m(i, j, k);
        }
        /** @brief Evaluate \f$(C_h A)_d=D_d^+\gamma-\varepsilon_dD_d^+(g/\chi)\f$.
         * Deduction from Chew's generalized-gauge vector equation (17), with
         * forward gradients and backward divergence as in [ryu2016potentialfdtd, App. A].
         */
        KOKKOS_INLINE_FUNCTION double curlCorrection(unsigned d, int i, int j, int k) const {
            material::CellIndex p(i, j, k);
            ++p[d];
            return (gamma(p[0], p[1], p[2]) - gamma(i, j, k)
                    - face_m[d](i, j, k)
                          * (g(p[0], p[1], p[2])
                                 * inverseTimeDerivativeCoefficient(0, p[0], p[1], p[2])
                             - g(i, j, k) * inverseTimeDerivativeCoefficient(0, i, j, k)))
                   / spacing_m[d];
        }
        /** @brief Flux correction \f$D_\Phi\phi=\sum_dD_d^-[(\varepsilon_d-1)D_d^+\phi]\f$.
         * This factors the variable-coefficient scalar equation (16) of Chew
         * into the Standard Laplacian and a correction that vanishes exactly in vacuum.
         */
        KOKKOS_INLINE_FUNCTION double scalarCorrection(int i, int j, int k) const {
            double result = 0;
            for (unsigned d = 0; d < 3; ++d) {
                material::CellIndex p(i, j, k), m(i, j, k);
                ++p[d];
                --m[d];
                result += ((face_m[d](i, j, k) - 1)
                               * (potential_m(p[0], p[1], p[2])[0] - potential_m(i, j, k)[0])
                           - (face_m[d](m[0], m[1], m[2]) - 1)
                                 * (potential_m(i, j, k)[0] - potential_m(m[0], m[1], m[2])[0]))
                          / (spacing_m[d] * spacing_m[d]);
            }
            return result;
        }
    };
}  // namespace chdr::solver
