/** @file FieldEnergy.h
 * @brief Compensated O1-VS energy sums: periodic invariants or open-box diagnostics.
 */
#pragma once
#include <stdexcept>
#include <vector>

#include "core/base/SpatialDimension.h"
#include "core/material/CoupledAction.h"
#include "core/solver/ChdrSolver.h"
#include "core/solver/formulation/O1VSOperator.h"
#include "core/solver/operators/StaggeredOperators.h"
#include "opt-in/diagnostics/CompensatedSums.h"
#include "opt-in/diagnostics/CoupledProduct.h"

static_assert(chdr::SpatialDim == 3,
              "FieldEnergy.h requires three spatial dimensions for its Cartesian implementation");

namespace chdr::diagnostics {
    using solver::ChdrSolver;
    using solver::MaterialFormulation;
    using solver::O1VSOperator;
    using solver::staggeredCurl;
    using solver::staggeredDifference;
    using solver::staggeredDivergence;

    /** @brief Whole-domain sums for one discrete potential invariant, not per-cell values.
     * @details vacuum_m and dielectric_m partition the owned cell-centre, face and edge
     * contributions by material region; total() adds both regions. absolute_m is
     * the sum of absolute elementary terms before cancellation, a numerical
     * cancellation scale rather than an additional physical energy.
     */
    struct EnergyParts {
        double vacuum_m, dielectric_m, absolute_m;
        double total() const { return vacuum_m + dielectric_m; }
    };
    /** @brief Whole-domain vector and scalar leapfrog invariants and their time labels.
     * @details potentialEnergy() combines owned contributions across the communicator
     * and returns the same global record on every participating MPI rank. No per-cell
     * energy array is stored here. After solve k, the vector invariant is labelled
     * \f$(k-1/2)\Delta t\f$ and the scalar invariant \f$k\Delta t\f$.
     * These are the discrete cross-level invariants defined in energyDetail::Reduction,
     * not generally the instantaneous electromagnetic field energy.
     * The accumulation proceeds as follows:
     * 1. Compute contributions from each owned cell: its centre and the associated staggered
     * faces and edges.
     * 2. Sum locally on each rank, excluding halo cells from the ownership count.
     * 3. Combine all ranks and apply the factor \f$\Delta V/2\f$.
     */
    struct EnergyRecord {
        EnergyParts vector_m, scalar_m;
        double vectorTime_m, scalarTime_m;
    };
    namespace energyDetail {
        /// Slots 0 and 1 hold the vacuum and dielectric parts of \f$W_A\f$, slots 2 and 3 those
        /// of \f$W_\Phi\f$, and slots 4 and 5 the magnitude sums of \f$W_A\f$ and \f$W_\Phi\f$.
        using Sums = CompensatedSums<6>;

        /** @brief Whether the term of one edge counts as dielectric.
         * @param face The face permittivity of a law with one permittivity per cell face, or
         * the diagonal B of a coupled permittivity matrix. On the positive cell faces, with
         * valid upper ghosts.
         * @param d The axis of the edge. The edge lies at the positive ends of the axes
         * \f$e=(d+1)\bmod3\f$ and \f$f=(d+2)\bmod3\f$ of the cell (i, j, k), where the
         * component d of the forward curl is.
         * @param i Local x index of the cell, including the halo offset.
         * @param j Local y index.
         * @param k Local z index.
         * @return True if the value differs from one on one of the four cell faces that
         * contain the edge. These are the cell faces normal to e of this cell and of its upper
         * neighbor along f, and the cell faces normal to f of this cell and of its upper
         * neighbor along e.
         * @details Reduction and CoupledReduction both call it, so an edge term has the same
         * region in both. For the harmonic face permittivity of cell values of at least one
         * (material::HarmonicFace), the result is true exactly if one of the four cells at the
         * edge is no vacuum cell: apart from rounding, such a mean is one only if both cell
         * values are one. A smoothed diagonal has no such relation to the cell centers: the
         * value beside a cut cell can differ from one on a single cell face.
         */
        KOKKOS_INLINE_FUNCTION bool edgeCountsAsDielectric(
            const material::CoupledAction::Faces& face, unsigned d, int i, int j, int k) {
            const unsigned e = (d + 1) % 3, f = (d + 2) % 3;
            material::CellIndex alongF(i, j, k), alongE(i, j, k);
            ++alongF[f];
            ++alongE[e];
            return face[e](i, j, k) != 1 || face[f](i, j, k) != 1
                   || face[e](alongF[0], alongF[1], alongF[2]) != 1
                   || face[f](alongE[0], alongE[1], alongE[2]) != 1;
        }

        /** @brief Accumulate the two cross-level quadratic invariants in one device pass.
         * @details With a and b the current and previous vector histories,
         *      \f$2W_A/V=\sum[\varepsilon_d((a_d-b_d)/dt)^2+(Ca)_d(Cb)_d]+g(a)g(b)/\chi\f$.
         * The scalar counterpart is
         *      \f$2W_\Phi/V=\chi((\phi-\phi')/dt)^2 + \sum\varepsilon_d(D_d^+\phi)(D_d^+\phi')\f$.
         * These are the cross-level wave invariants [kreiss2002SecondOrderWave,
         * section 2, before Eq. (2.10)], specialized to Chew's masses and stiffness
         * [chew2014generalizedgauge, Eqs. (16)--(18)]. Both are conserved without
         * sources on a periodic grid; no initial gauge constraint is assumed.
         * With open faces these same sums are diagnostics, not conserved quantities;
         * they include boundary samples but no boundary-flux term.
         */
        struct Reduction {
            using value_type = Sums;
            O1VSOperator current_m, previous_m;
            double dt_m;
            KOKKOS_INLINE_FUNCTION void init(Sums& sums) const { sums = Sums{}; }
            KOKKOS_INLINE_FUNCTION void join(Sums& a, const Sums& b) const { a.merge(b); }
            /** @brief Split terms by their staggered locations, counting each once.
             * A face belongs to the dielectric when its permittivity differs from one.
             * An edge follows edgeCountsAsDielectric(), and a cell center the cell value.
             * Thus both slab interfaces count as dielectric.
             */
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, Sums& sums) const {
                const unsigned region = current_m.epsilon_m(i, j, k) == 1 ? 0 : 1;
                const auto a = current_m.potential_m, b = previous_m.potential_m;
                const auto h  = current_m.spacing_m;
                const auto ca = staggeredCurl(a, i, j, k, h, 1),
                           cb = staggeredCurl(b, i, j, k, h, 1);
                term(sums, region,
                     current_m.g(i, j, k) * previous_m.g(i, j, k)
                         * current_m.inverseTimeDerivativeCoefficient(0, i, j, k));
                const double scalarVelocity = (a(i, j, k)[0] - b(i, j, k)[0]) / dt_m;
                term(sums, 2 + region,
                     scalarVelocity * scalarVelocity
                         / current_m.inverseTimeDerivativeCoefficient(0, i, j, k));
                for (unsigned d = 0; d < 3; ++d) {
                    material::CellIndex p(i, j, k);
                    ++p[d];
                    const double eps          = current_m.face_m[d](i, j, k);
                    const double velocity     = (a(i, j, k)[d + 1] - b(i, j, k)[d + 1]) / dt_m;
                    const unsigned faceRegion = eps != 1;
                    const unsigned edgeRegion =
                        edgeCountsAsDielectric(current_m.face_m, d, i, j, k);
                    term(sums, faceRegion, eps * velocity * velocity);
                    term(sums, edgeRegion, ca[d] * cb[d]);
                    term(sums, 2 + faceRegion,
                         eps * ((a(p[0], p[1], p[2])[0] - a(i, j, k)[0]) / h[d])
                             * ((b(p[0], p[1], p[2])[0] - b(i, j, k)[0]) / h[d]));
                }
            }
            /// Preserve absolute elementary terms before cancellation in the invariant.
            KOKKOS_INLINE_FUNCTION static void term(Sums& sums, unsigned region, double value) {
                sums.add(region, value);
                sums.add(region < 2 ? 4 : 5, Kokkos::abs(value));
            }
        };
        /** @brief Combine rank-local pairs in increasing communicator-rank order everywhere.
         * MPI reductions may choose their operation order [mpi2023Standard41,
         * section 6.9.1]; gathering twelve doubles per rank fixes this final order.
         */
        inline Sums combine(const Sums& local, MPI_Comm comm) {
            int ranks;
            MPI_Comm_size(comm, &ranks);
            std::vector<Sums> gathered(ranks);
            static_assert(sizeof(Sums) == 12 * sizeof(double), "Sums must be twelve doubles");
            MPI_Allgather(local.values_m, 12, MPI_DOUBLE, gathered.data(), 12, MPI_DOUBLE, comm);
            Sums total;
            for (const auto& rank : gathered)
                total.merge(rank);
            return total;
        }

        /// The sums of the two invariants for a diagonal material law, over all ranks.
        inline Sums diagonalSums(const O1VSOperator& current, const O1VSOperator& previous,
                                 const AJFourFieldsType& level, double dt) {
            Sums local;
            Kokkos::parallel_reduce("O1-VS potential energy", level.getFieldRangePolicy(),
                                    Reduction{current, previous, dt}, local);
            return combine(local, level.getLayout().comm);
        }

        /// The forward gradient of the scalar component of a potential level on the positive
        /// cell faces of one owned cell.
        struct ScalarGradient {
            AJFourFieldsType::view_type::const_type potential_m;
            material::FaceField::view_type gradient_m;
            ippl::Vector<double, 3> spacing_m;
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
                for (unsigned d = 0; d < 3; ++d)
                    gradient_m(i, j, k)[d] = staggeredDifference(solver::component(potential_m, 0),
                                                                 i, j, k, d, spacing_m[d], true);
            }
        };

        /** @brief The two invariants of Reduction for a coupled permittivity matrix M.
         * @details Let a and b be the vector parts and \f$\phi\f$, \f$\phi'\f$ the scalar
         * parts of the current and the previous potential level, \f$v=(a-b)/dt\f$, and
         * \f$g(a)=\sum_dD_d^-(Ma)_d\f$ at a cell center. With the outer sums over the owned
         * cells \f$\mathbf i\f$ of all ranks and the inner sums over the three components,
         * \f[
         *   \frac{2W_A}{V}=\sum_{\mathbf i}\Bigl[\sum_d\bigl(v_d(Mv)_d+(Ca)_d(Cb)_d\bigr)
         *     +\frac{g(a)\,g(b)}{\chi}\Bigr]_{\mathbf i},\qquad
         *   \frac{2W_\Phi}{V}=\sum_{\mathbf i}\Bigl[\chi\Bigl(\frac{\phi-\phi'}{dt}\Bigr)^2
         *     +\sum_d(D_d^+\phi)(MD^+\phi')_d\Bigr]_{\mathbf i}.
         * \f]
         * These are the sums of Reduction with \f$MF\f$ in the place of
         * \f$\varepsilon_dF_d\f$. The leapfrog update of the O1-VS equations with M conserves
         * both without sources on a periodic grid, for any two potential levels. In a box with
         * an open axis they are diagnostics and no conserved quantities.
         *
         * Deduction. The scheme \f$w^{n+1}-2w^n+w^{n-1}=k^2Qw^n\f$ with a real symmetric
         * matrix Q conserves \f$\lvert w^{n+1}-w^n\rvert^2-k^2\langle w^{n+1},Qw^n\rangle\f$
         * [kreiss2002SecondOrderWave, section 2, before Eq. (2.10), where the matrix is named
         * A]. The vector equation is \f$M\ddot a=-Ka\f$ with the symmetric
         * \f$K=C^TC+(D^-M)^T\chi^{-1}(D^-M)\f$. So \f$w=M^{1/2}a\f$ obeys the scheme with
         * \f$Q=-M^{-1/2}KM^{-1/2}\f$, and the conserved quantity is \f$k^2\f$ times
         * \f$v^TMv+a^TKb\f$, which is the first sum. The scalar equation has the mass
         * \f$\chi\f$ and the stiffness \f$(D^+)^TMD^+\f$, which gives the second sum in the
         * same way. This needs a symmetric positive definite M, which material::CoupledAction
         * is. The kernel reads three products that coupledSums() forms: \f$Ma\f$, \f$Mv\f$
         * and \f$MD^+\phi'\f$. It evaluates \f$g(b)=g(a)-dt\sum_dD_d^-(Mv)_d\f$.
         *
         * One elementary term per cell face is the component of a field times the component of
         * its product. The sum \f$\sum v_d(Mv)_d\f$ over the whole mesh is not negative. No
         * single term, no part of the split and no product of two time levels has a sign by
         * this argument.
         *
         * The split by region is a convention, and the totals do not depend on it. A cell term
         * follows the permittivity at the cell center, as in Reduction. So a cut cell with its
         * center in the vacuum counts as vacuum. A face term follows the diagonal B of the
         * matrix, \f$B_d\ne1\f$. A cut cell can have a cell face with \f$B_d=1\f$, whose row
         * of M couples to the other cell faces of the cell, and this cell face counts as
         * vacuum. An edge term follows edgeCountsAsDielectric() with B.
         */
        struct CoupledReduction {
            using value_type = Sums;
            using FaceView   = material::FaceField::view_type::const_type;
            O1VSOperator current_m, previous_m;
            material::CoupledAction::Faces base_m;
            FaceView potentialProduct_m, velocityProduct_m, gradientProduct_m;
            double dt_m;
            KOKKOS_INLINE_FUNCTION void init(Sums& sums) const { sums = Sums{}; }
            KOKKOS_INLINE_FUNCTION void join(Sums& a, const Sums& b) const { a.merge(b); }
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, Sums& sums) const {
                const unsigned region = current_m.epsilon_m(i, j, k) == 1 ? 0 : 1;
                const auto a = current_m.potential_m, b = previous_m.potential_m;
                const auto h            = current_m.spacing_m;
                const auto ca           = staggeredCurl(a, i, j, k, h, 1),
                           cb           = staggeredCurl(b, i, j, k, h, 1);
                const double inverseChi = current_m.inverseTimeDerivativeCoefficient(0, i, j, k);
                const double ga         = staggeredDivergence(potentialProduct_m, i, j, k, h);
                const double gb = ga - dt_m * staggeredDivergence(velocityProduct_m, i, j, k, h);
                Reduction::term(sums, region, ga * gb * inverseChi);
                const double scalarVelocity = (a(i, j, k)[0] - b(i, j, k)[0]) / dt_m;
                Reduction::term(sums, 2 + region, scalarVelocity * scalarVelocity / inverseChi);
                for (unsigned d = 0; d < 3; ++d) {
                    const double velocity     = (a(i, j, k)[d + 1] - b(i, j, k)[d + 1]) / dt_m;
                    const unsigned faceRegion = base_m[d](i, j, k) != 1;
                    const unsigned edgeRegion = edgeCountsAsDielectric(base_m, d, i, j, k);
                    Reduction::term(sums, faceRegion, velocity * velocityProduct_m(i, j, k)[d]);
                    Reduction::term(sums, edgeRegion, ca[d] * cb[d]);
                    Reduction::term(
                        sums, 2 + faceRegion,
                        staggeredDifference(solver::component(a, 0), i, j, k, d, h[d], true)
                            * gradientProduct_m(i, j, k)[d]);
                }
            }
        };

        /// Write \f$MD^+\phi\f$ for the scalar potential of a level into the owned cells of a
        /// face field. The gradient reads the upper ghosts of the level.
        inline void gradientProduct(const material::CoupledAction& action,
                                    const O1VSOperator& level, material::FaceField& product) {
            Kokkos::parallel_for(
                "Gradient of a scalar potential", product.getFieldRangePolicy(),
                ScalarGradient{level.potential_m, product.getView(), level.spacing_m});
            action.apply(material::MaterialProduct::Permittivity, product);
        }

        /** @brief The six sums of both invariants for a coupled permittivity matrix, over all
         * ranks.
         * @param current The value of the O1-VS operator for the current potential level. The
         * function reads this level, the gauge coefficient, the permittivity at the cell
         * centers and the mesh spacing. It does not read the face permittivities.
         * @param previous The same for the previous level, of which the function reads the
         * potential.
         * @param action The matrix M. Its diagonal B decides the region of a cell face.
         * @param level Supplies the mesh and the layout of the action. No value of it is read.
         * The kernels take their index range from the face fields that they write, which have
         * the one ghost layer of the action and of an O1VSOperator.
         * @param dt The time step.
         * @return The sums in the slots of Sums, without the factor \f$\Delta V/2\f$.
         * @pre Both potential levels have valid ghosts, also beyond an open boundary, as
         * potentialEnergy() demands.
         * @details Three face fields are allocated for the three products and released on
         * return. The reduction returns after every kernel and exchange that uses them, so
         * no fence is needed. Collective, also on a rank without a factor. Each product
         * exchanges the halo of its face field, four times for a matrix with factors and once
         * without. combine() gathers twelve numbers per rank.
         */
        inline Sums coupledSums(const O1VSOperator& current, const O1VSOperator& previous,
                                const material::CoupledAction& action,
                                const AJFourFieldsType& level, double dt) {
            auto& mesh   = level.get_mesh();
            auto& layout = level.getLayout();
            material::FaceField ofPotential(mesh, layout), ofVelocity(mesh, layout),
                ofGradient(mesh, layout);
            potentialProduct(action, current.potential_m, ofPotential);
            velocityProduct(action, current.potential_m, previous.potential_m, dt, ofVelocity);
            gradientProduct(action, previous, ofGradient);
            const CoupledReduction reducer{current,
                                           previous,
                                           action.base(),
                                           ofPotential.getView(),
                                           ofVelocity.getView(),
                                           ofGradient.getView(),
                                           dt};
            Sums local;
            Kokkos::parallel_reduce("O1-VS potential energy with a coupled permittivity",
                                    ofGradient.getFieldRangePolicy(), reducer, local);
            return combine(local, layout.comm);
        }
    }  // namespace energyDetail

    /** @brief Read both leapfrog invariants, their material split, and cancellation scales.
     * @param solver A ChdrSolver with the O1-VS formulation, both potential slots loaded and
     * their halos valid. Every rank of its layout calls this function.
     * @return The two invariants with their vacuum/dielectric split, their cancellation scales
     * and their time labels, identical on every rank.
     * @details The matrix M, the reciprocal of \f$\chi\f$, the cell permittivity and the
     * mesh spacing come from ChdrSolver::o1vsOperator() and ChdrSolver::coupledAction().
     * For a law with factors coupledSums() exchanges the three products. Both paths
     * combine twelve compensated reduction scalars per rank. Region membership follows
     * the cell, cell-face and edge rule in
     * Reduction. A positive initial total is required before forming relative drift; an
     * identically zero scalar invariant is reported without normalization.
     */
    template <class Base>
    EnergyRecord potentialEnergy(const ChdrSolver<Base>& solver) {
        if (!solver.hasMaterial()
            || solver.formulationParameters().formulation_m != MaterialFormulation::O1VS)
            throw std::invalid_argument("Potential energy requires the O1-VS formulation");
        const double dt     = solver.getDt();
        const auto current  = solver.o1vsOperator(solver.A_n),
                   previous = solver.o1vsOperator(solver.A_nm1);
        const auto* action  = solver.coupledAction();
        const auto sum      = action
                                  ? energyDetail::coupledSums(current, previous, *action, solver.A_n, dt)
                                  : energyDetail::diagonalSums(current, previous, solver.A_n, dt);
        const auto h        = current.spacing_m;
        const double factor = 0.5 * h[0] * h[1] * h[2], time = solver.completedSolves() * dt;
        return {{factor * sum.value(0), factor * sum.value(1), factor * sum.value(4)},
                {factor * sum.value(2), factor * sum.value(3), factor * sum.value(5)},
                time - dt / 2,
                time};
    }
}  // namespace chdr::diagnostics
