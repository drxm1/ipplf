/** @file test_smoothing_residuals.cpp
 * @brief Check that O1-VS with the Diagonal and with the TwoColor treatment keeps the gauge
 * and Gauss residuals at rounding and both potential invariants at their start values, and
 * that the run needs the time-step bound of the solver.
 * @details The start has a random vector potential \f$A\f$ that is the same at both start
 * levels, \f$\phi^{-1/2}=0\f$ and \f$\phi^{1/2}=-\Delta t\,\chi^{-1}D^-MA\f$, with the
 * permittivity matrix \f$M\f$ on the cell faces and the gauge coefficient \f$\chi\f$ that the
 * solver evolves (ChdrSolver::o1vsOperator(), ChdrSolver::coupledAction()). \f$M\f$ is the
 * diagonal B, or the product of B with the factors of material::CoupledAction.
 * Deduction from the two update equations [chew2014generalizedgauge, Eqs. (16), (17), p. 3]:
 * the gauge residual \f$r^n=D^-MA^n+\chi(\phi^{n+1/2}-\phi^{n-1/2})/\Delta t\f$ of Eq. (15)
 * obeys
 * \f[ r^{n+1}-2r^n+r^{n-1}=\Delta t^2\,D^-MG\,(r^n/\chi). \f]
 * The two stored start levels are \f$(\phi^{-1/2},A^{-1})\f$ and \f$(\phi^{1/2},A^0)\f$. The
 * scalar update, stepped backward from \f$\phi^{-1/2}=0\f$, gives
 * \f$\phi^{-3/2}=-\phi^{1/2}\f$, so the start values of the recurrence are
 * \f$r^{-1}=r^0=D^-MA+\chi\phi^{1/2}/\Delta t\f$, and this start makes both zero. So
 * \f$r\f$ and, without charge, \f$D^-ME\f$ vanish at every later level in exact arithmetic,
 * for any matrix \f$M\f$ whose inverse the update applies and any positive \f$\chi\f$. No
 * solve and no projection is needed for this start.
 *
 * Every residual is evaluated with the products \f$MA^n\f$ and \f$ME\f$ of the law of the
 * solver (Products), also for a law without a factor, where the product is \f$BA^n\f$.
 *
 * The unit box has cells of three different widths. The body has the permittivity 4. The
 * gauge coefficient is GaugeCoefficient::Uniform unless a test names the other policy.
 * - ShiftedSlab, Ball: Diagonal in the periodic box of 24 x 16 x 32 cells, 200 solves at 0.98
 *   of ChdrSolver::maxStableTimeStep(). Both residuals stay at rounding, both invariants of
 *   diagnostics::potentialEnergy() keep their start values, and the largest potential stays
 *   below GROWTH times its start value.
 * - VacuumStepGrows: the run of ShiftedSlab at 0.98 of the bound of the vacuum. The largest
 *   potential exceeds GROWTH times its start value. The bound of the solver is proved; this
 *   run shows that a test of it can fail.
 * - OpenBoxInterior: a ball inside a box of 32 x 32 x 32 cells with Mur faces, 8 solves. Mur
 *   rows change the outermost layer. The residual of a cell reads its own layer and the one
 *   below, and each solve carries a change one layer further. So both residuals stay at
 *   rounding in the cells that lie at least 10 layers inside every face of the box.
 * - RaisedGauge: the runs of ShiftedSlab and Ball with RaisedForStability. The bound of the
 *   solver is that of the vacuum, so these are the runs of VacuumStepGrows with a coefficient
 *   that makes them stable. The start is compatible with the raised coefficient. The slab
 *   runs a second time with the gauge parameter 5/4, for which the reciprocal that the update
 *   reads and the multiplier \f$1/\alpha\f$ of the uniform coefficient differ.
 * - RaisedGaugeOpenBoxInterior: the run of OpenBoxInterior with RaisedForStability.
 * - TwoColor: the runs of ShiftedSlab and Ball with the TwoColor treatment, each with both
 *   gauge coefficients. Every run has a coupled action, and on two ranks both ranks own cells
 *   with a factor. The cut layer 12 of the slab and cut cells of the ball lie at the rank
 *   boundary, where a factor acts on cell faces of both ranks. The ball with the uniform
 *   coefficient has the gauge parameter 5/4, so \f$1/\alpha\f$ in the coefficient is not one
 *   in a run with a coupled law. With RaisedForStability the scalar bound is one, and the
 *   time-step bound is that of the vacuum divided by the square root of the transverse
 *   bound.
 * - TwoColorOpenBoxInterior: the run of OpenBoxInterior with TwoColor and both gauge
 *   coefficients. The cell faces of the cut cells of this ball lie in the layers 9 to 21 of
 *   an axis. The measurement reads them after the last solve, and the coupled stage of a
 *   solve reads one layer more on each side in the state before that solve. Before solve 8
 *   the Mur rows have changed the layers 0 to 6 and 25 to 31, and after it the layers 0 to 7
 *   and 24 to 31. So no value that enters a product with a factor is changed, and the
 *   argument of OpenBoxInterior holds.
 * - StartOfTheOtherPolicy: the start that is compatible with \f$\chi=\varepsilon^2\f$, loaded
 *   into a solver with the raised coefficient \f$\chi\f$. Its gauge residual is
 *   \f$r^{-1}=r^0=(1-\chi/\varepsilon^2)D^-MA\f$. The measured residual has this value in
 *   every cell, and its largest magnitude is far above the acceptance scale. So the
 *   measurement of this file reacts to a start that is made for another coefficient, and
 *   the zero of the other tests is no property of the measurement. By the recurrence such a
 *   residual then travels as \f$\chi\f$ times a solution of the scalar equation without
 *   charge [chew2014generalizedgauge, Eq. (16)]. No test of this file follows it.
 *
 * "At rounding" means below an acceptance scale: the machine epsilon times the eight terms of
 * the gauge residual times the number of solves plus one, relative to the sum of the magnitudes
 * of the terms. This scale is no bound of the rounding, because the recurrence also carries
 * the rounding of earlier solves. A defect of the material law would exceed it by many orders.
 * An invariant keeps its start value if it changes by less than this scale times the sum of
 * the magnitudes of its terms at the start (diagnostics::EnergyParts::absolute_m). The two
 * invariants are constant for a symmetric \f$M\f$ in a periodic box without sources. This is
 * the deduction in diagnostics::energyDetail::CoupledReduction from the conserved quantity
 * of [kreiss2002SecondOrderWave, section 2, before Eq. (2.10)]. A change above rounding
 * therefore shows a defect of the law, of the update or of the measurement. A matrix that is
 * not symmetric is one such defect, and the residuals do not show it.
 *
 * The largest potential of a stable run may grow slowly: a part of the start that is constant
 * in space has the eigenvalue zero and grows linearly in time. GROWTH allows this.
 *
 * CTest entries: chdr.solver.formulation.o1vs.serial and chdr.solver.formulation.o1vs.mpi2.
 */
#include <array>
#include <cmath>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>

#include "core/material/CoupledAction.h"
#include "core/material/PlanarSlab.h"
#include "core/material/Smoothing.h"
#include "core/solver/BoxSetup.h"
#include "core/solver/ChdrSolver.h"
#include "core/solver/operators/StaggeredOperators.h"
#include "opt-in/diagnostics/CoupledProduct.h"
#include "opt-in/diagnostics/FieldEnergy.h"
#include "tests/core/solver/support/CoreTestSupport.h"
#include "tests/core/solver/support/RandomFields.h"

namespace {
    using namespace chdr;
    using namespace chdr::solver;
    using material::SmoothingTreatment;
    using Solver        = ChdrSolver<StandardSolverPeriodic>;
    using PotentialView = AJFourFieldsType::view_type;
    using FaceView      = material::FaceField::view_type::const_type;

    constexpr auto DIAGONAL  = SmoothingTreatment::Diagonal;
    constexpr auto TWO_COLOR = SmoothingTreatment::TwoColor;

    /// Number of terms of the gauge residual: six of the divergence and two scalar potentials.
    constexpr int TERMS = 8;
    /// Ratio that separates the largest potential of a bounded run from that of a growing one.
    constexpr double GROWTH = 1e6;

    /// A ball in the unit box. No sampled point of the meshes of this file lies on its surface.
    struct Ball {
        double radius_m;
        KOKKOS_INLINE_FUNCTION bool contains(double x, double y, double z) const {
            const double dx = x - 0.51, dy = y - 0.47, dz = z - 0.52;
            return dx * dx + dy * dy + dz * dz < radius_m * radius_m;
        }
    };

    /// Box, number of solves and number of outer layers that the measurement leaves out.
    struct Run {
        std::array<int, 3> cells_m;
        std::array<bool, 3> periodic_m;
        int solves_m, skip_m;
    };
    constexpr Run PERIODIC{{24, 16, 32}, {true, true, true}, 200, 0};
    constexpr Run OPEN{{32, 32, 32}, {false, false, false}, 8, 10};

    /** @brief The permittivity matrix that a solver evolves.
     * @return The coupled law of the update, or a law without a factor on the diagonal B of
     * the update. For the second one a product is the pointwise product with B.
     */
    material::CoupledAction lawOf(const Solver& solver) {
        const auto* action = solver.coupledAction();
        return action ? *action
                      : material::CoupledAction{
                            solver.o1vsOperator(solver.A_n).face_m, {}, {}, {}, true};
    }

    /// Write the scalar potential of the two start levels for a vector potential at rest.
    struct CompatibleScalar {
        O1VSOperator op_m;
        /// \f$MA\f$ of the vector potential at rest, with valid ghosts.
        FaceView product_m;
        PotentialView now_m, before_m;
        double step_m;
        /// Divide by \f$\varepsilon^2\f$, the uniform coefficient of \f$\alpha=1\f$
        /// [chew2014generalizedgauge, Eq. (18)], and not by the coefficient of op_m.
        bool uniform_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            const double epsilon    = op_m.epsilon_m(i, j, k);
            const double chi        = uniform_m ? epsilon * epsilon : op_m.chi(i, j, k);
            const double divergence = staggeredDivergence(product_m, i, j, k, op_m.spacing_m);
            before_m(i, j, k)[0]    = 0;
            now_m(i, j, k)[0]       = -step_m * divergence / chi;
        }
    };

    /** @brief Load one random vector potential into both start levels, then the scalar
     * potential that is compatible with it.
     * @param uniform Make the start compatible with \f$\chi=\varepsilon^2\f$ in the place of
     * the coefficient of the solver.
     * @details prepareHistories() exchanges the halos and closes the ghosts beyond an open
     * boundary. The product \f$MA\f$ and its divergence in the outermost cells read them, and
     * so does ChdrSolver::evaluateInitialFields(). The copy gives both levels the same bits.
     * The fence waits for the kernel that reads the product, which is local to this function.
     */
    void loadStartAtRest(Solver& solver, bool uniform = false) {
        solver.markHistoryLoaded();
        test::randomize(solver.A_n, 17);
        Kokkos::deep_copy(solver.A_nm1.getView(), solver.A_n.getView());
        solver.prepareHistories();
        const auto op  = solver.o1vsOperator(solver.A_n);
        const auto law = lawOf(solver);
        material::FaceField product(solver.A_n.get_mesh(), solver.A_n.getLayout());
        diagnostics::potentialProduct(law, op.potential_m, product);
        Kokkos::parallel_for("Compatible scalar potential", solver.A_n.getFieldRangePolicy(),
                             CompatibleScalar{op, product.getView(), solver.A_n.getView(),
                                              solver.A_nm1.getView(), solver.getDt(), uniform});
        Kokkos::fence();
        solver.prepareHistories();
    }

    /// Magnitude of the gauge residual in one cell, or the sum of the magnitudes of its two parts.
    struct GaugeResidual {
        O1VSOperator op_m;
        /// \f$MA^n\f$ on the positive cell faces, with valid ghosts.
        FaceView product_m;
        PotentialView::const_type before_m;
        double rate_m;
        bool terms_m;
        /// \f$\chi(\phi^{n+1/2}-\phi^{n-1/2})/\Delta t\f$ with the two stored levels.
        KOKKOS_INLINE_FUNCTION double scalar(int i, int j, int k) const {
            const double change = op_m.potential_m(i, j, k)[0] - before_m(i, j, k)[0];
            return op_m.chi(i, j, k) * change * rate_m;
        }
        /// \f$D^-MA^n\f$.
        KOKKOS_INLINE_FUNCTION double divergence(int i, int j, int k) const {
            return staggeredDivergence(product_m, i, j, k, op_m.spacing_m);
        }
        /// The gauge residual \f$r^n\f$ with its sign.
        KOKKOS_INLINE_FUNCTION double value(int i, int j, int k) const {
            return divergence(i, j, k) + scalar(i, j, k);
        }
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            return terms_m ? Kokkos::abs(divergence(i, j, k)) + Kokkos::abs(scalar(i, j, k))
                           : Kokkos::abs(value(i, j, k));
        }
    };

    /// Magnitude of \f$D^-ME\f$ in one cell, or the sum of the magnitudes of its six terms.
    struct GaussResidual {
        /// \f$ME\f$ on the positive cell faces, with valid ghosts of other ranks and of periodic
        /// images.
        FaceView product_m;
        ippl::Vector<double, 3> spacing_m;
        bool terms_m;
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            double sum = 0, terms = 0;
            for (unsigned d = 0; d < 3; ++d) {
                material::CellIndex below(i, j, k);
                --below[d];
                const double upper = product_m(i, j, k)[d] / spacing_m[d];
                const double lower = product_m(below[0], below[1], below[2])[d] / spacing_m[d];
                sum += upper - lower;
                terms += Kokkos::abs(upper) + Kokkos::abs(lower);
            }
            return terms_m ? terms : Kokkos::abs(sum);
        }
    };

    /// Largest magnitude of the four potential components in one cell.
    struct PotentialSize {
        PotentialView::const_type potential_m;
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            double largest = 0;
            for (unsigned c = 0; c < 4; ++c)
                largest = Kokkos::max(largest, Kokkos::abs(potential_m(i, j, k)[c]));
            return largest;
        }
    };

    /// A cell value, or zero outside the local index range from first_m to last_m.
    template <class Value>
    struct Inside {
        Value value_m;
        Kokkos::Array<int, 3> first_m, last_m;
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            const bool inside = i >= first_m[0] && i <= last_m[0] && j >= first_m[1]
                                && j <= last_m[1] && k >= first_m[2] && k <= last_m[2];
            return inside ? value_m(i, j, k) : 0.0;
        }
    };

    /// Largest value over the owned cells of all ranks that lie skip layers inside every face of
    /// the box.
    template <class Value>
    double largestInside(const AJFourFieldsType& level, int skip, Value value) {
        const auto owned  = level.getLayout().getLocalNDIndex();
        const auto global = level.getLayout().getDomain();
        Inside<Value> inside{value, {}, {}};
        for (unsigned d = 0; d < 3; ++d) {
            inside.first_m[d] = global[d].first() + skip - owned[d].first() + 1;
            inside.last_m[d]  = global[d].last() - skip - owned[d].first() + 1;
        }
        return coreTest::globalMaximum(level, coreTest::localMaximum(level, inside));
    }

    /** @brief The products \f$MA^n\f$ and \f$ME\f$ of the law of a solver with its stored
     * potential level and its electric field, on the positive cell faces.
     * @details Collective. The constructor exchanges the halo of \f$A^n\f$. A ghost of
     * \f$ME\f$ beyond an open boundary is not valid: it keeps the ghost of the electric field,
     * which the solver does not write, and material::CoupledAction::apply() multiplies the
     * owned cell faces only. The measurement of an open box leaves out the cells that read
     * it. The caller keeps the object until the reductions that read its views have returned.
     */
    struct Products {
        material::CoupledAction law_m;
        material::FaceField ofPotential_m, ofElectric_m;
        explicit Products(Solver& solver)
            : law_m(lawOf(solver))
            , ofPotential_m(solver.A_n.get_mesh(), solver.A_n.getLayout())
            , ofElectric_m(solver.A_n.get_mesh(), solver.A_n.getLayout()) {
            solver.A_n.fillHalo();
            diagnostics::potentialProduct(law_m, solver.A_n.getView(), ofPotential_m);
            Kokkos::deep_copy(ofElectric_m.getView(), solver.electricField().getView());
            law_m.apply(material::MaterialProduct::Permittivity, ofElectric_m);
        }
    };

    /// Largest magnitudes of the two residuals, of their terms and of the potential, and the
    /// two potential invariants.
    struct Residuals {
        double gauge_m, gaugeTerms_m, gauss_m, gaussTerms_m, potential_m;
        diagnostics::EnergyRecord energy_m;
    };

    /// Measure the state of a solver in the cells that lie skip layers inside every face of
    /// the box.
    Residuals measure(Solver& solver, int skip) {
        const Products products(solver);
        solver.A_nm1.fillHalo();
        const auto op = solver.o1vsOperator(solver.A_n);
        const auto ma = products.ofPotential_m.getView(), me = products.ofElectric_m.getView();
        const auto before  = solver.A_nm1.getView();
        const double rate  = 1 / solver.getDt();
        const auto largest = [&](auto value) {
            return largestInside(solver.A_n, skip, value);
        };
        return {largest(GaugeResidual{op, ma, before, rate, false}),
                largest(GaugeResidual{op, ma, before, rate, true}),
                largest(GaussResidual{me, op.spacing_m, false}),
                largest(GaussResidual{me, op.spacing_m, true}),
                largest(PotentialSize{op.potential_m}),
                diagnostics::potentialEnergy(solver)};
    }

    /// Allocate the fields of a container in its place and return it.
    ChDRFieldContainer& allocated(ChDRFieldContainer& fields) {
        initializeFieldStorage(fields);
        return fields;
    }

    /// The gauge coefficient policy and the gauge parameter of one run.
    struct Gauge {
        GaugeCoefficient policy_m = GaugeCoefficient::Uniform;
        double alpha_m            = 1;
    };
    constexpr Gauge RAISED{GaugeCoefficient::RaisedForStability, 1};

    /** @brief The unit box of a run with its fields, the owner of a body of the permittivity 4
     * with one smoothing treatment, and the O1-VS solver of one gauge coefficient.
     * @details The members are constructed in their order. The object stays where it is,
     * because the fields refer to the mesh and the layout of the container.
     */
    template <class Geometry, SmoothingTreatment Treatment = DIAGONAL>
    struct Case {
        ChDRFieldContainer fields_m;
        material::MaterialOwner owner_m;
        Solver solver_m;
        Case(const Run& run, const Geometry& body, const Gauge& gauge)
            : fields_m(makeBoxFieldContainer(run.cells_m, {1, 1, 1}, 0, run.periodic_m))
            , owner_m(allocated(fields_m).getMesh(), fields_m.getFL(),
                      material::TwoMaterialMap<Geometry>{body, 4.0, 1.0},
                      material::Smoothing<Treatment>{})
            , solver_m(
                  fields_m.getJ(), fields_m.getE(), fields_m.getB(), EBReconstructionConvention::R2,
                  SpatialDiscretization::Staggered, owner_m,
                  FormulationParameters{MaterialFormulation::O1VS, gauge.alpha_m, gauge.policy_m}) {
        }
        /// Stability bound of the vacuum on the mesh of this box.
        double vacuumBound() { return maxStableTimeStep(fields_m.getHr(), Stencil::Standard); }
    };

    /** @brief The treatment is in effect, and the time-step bound is that of the policy.
     * @details TwoColor has a factor on every rank for the bodies of this file, and Diagonal
     * has none. The uniform coefficient needs a bound below that of the vacuum for these
     * bodies. With the raised coefficient at least one cell is raised, and the scalar bound is
     * one except for a rounding. The time-step bound is then that of the vacuum for Diagonal.
     * For TwoColor it is that of the vacuum divided by the square root of the transverse
     * bound. The value of this bound is the subject of the suite CoupledTransverseBound and
     * of Smoothing.CoupledBounds, not of this file.
     */
    template <class Geometry, SmoothingTreatment Treatment>
    void expectBoundOfPolicy(Case<Geometry, Treatment>& box, const Gauge& gauge) {
        const auto& law = box.solver_m.materialLaw();
        EXPECT_EQ(law.effective_m, Treatment);
        const auto* action = box.solver_m.coupledAction();
        EXPECT_EQ(action != nullptr, Treatment == TWO_COLOR);
        EXPECT_TRUE(!action || action->black().extent(0) + action->white().extent(0) > 0);
        if (gauge.policy_m == GaugeCoefficient::Uniform) {
            EXPECT_GT(law.scalarBound_m, 1);
            EXPECT_EQ(law.largestLocalAlpha_m, gauge.alpha_m);
        } else {
            const double transverse = Treatment == TWO_COLOR ? law.transverseBound_m : 1;
            EXPECT_GT(law.largestLocalAlpha_m, gauge.alpha_m);
            EXPECT_DOUBLE_EQ(law.scalarBound_m, 1);
            EXPECT_DOUBLE_EQ(box.solver_m.maxStableTimeStep(),
                             box.vacuumBound() / std::sqrt(transverse));
        }
    }

    /** @brief Solve from the start at rest and measure at the start and at the end.
     * @param vacuumStep Take 0.98 of the bound of the vacuum, which the solver does not check,
     * in the place of 0.98 of its own bound.
     */
    template <SmoothingTreatment Treatment, class Geometry>
    std::array<Residuals, 2> evolve(const Run& run, const Geometry& body, bool vacuumStep,
                                    const Gauge& gauge = {}) {
        Case<Geometry, Treatment> box(run, body, gauge);
        auto& solver = box.solver_m;
        expectBoundOfPolicy(box, gauge);
        if (vacuumStep)
            solver.setTimeStepUnchecked(0.98 * box.vacuumBound());
        else
            solver.setSafetyFactor(0.98);
        loadStartAtRest(solver);
        solver.evaluateInitialFields();
        const auto start = measure(solver, run.skip_m);
        for (int n = 0; n < run.solves_m; ++n)
            solver.solve();
        return {start, measure(solver, run.skip_m)};
    }

    /// The acceptance scale of a run, relative to the sum of the magnitudes of the terms.
    double acceptance(const Run& run) {
        return TERMS * (run.solves_m + 1) * std::numeric_limits<double>::epsilon();
    }

    /// Compare both residuals with the acceptance scale and print them relative to their terms.
    void expectRounding(const Run& run, const Residuals& end) {
        const double limit = acceptance(run);
        EXPECT_LT(end.gauge_m, limit * end.gaugeTerms_m);
        EXPECT_LT(end.gauss_m, limit * end.gaussTerms_m);
        if (ippl::Comm->rank() == 0)
            std::cout << "gauge residual " << end.gauge_m / end.gaugeTerms_m << ", Gauss residual "
                      << end.gauss_m / end.gaussTerms_m << " of their terms, limit " << limit
                      << std::endl;
    }

    /// Compare the change of both potential invariants over a run with the acceptance scale,
    /// and print it relative to the sum of the magnitudes of the terms.
    void expectInvariants(const Run& run, const Residuals& start, const Residuals& end) {
        using diagnostics::EnergyRecord;
        for (auto part : {&EnergyRecord::vector_m, &EnergyRecord::scalar_m}) {
            const auto before   = start.energy_m.*part;
            const double change = std::abs((end.energy_m.*part).total() - before.total());
            EXPECT_GT(before.total(), 0);
            EXPECT_LT(change, acceptance(run) * before.absolute_m);
            if (ippl::Comm->rank() == 0)
                std::cout << "invariant " << before.total() << " changes by "
                          << change / before.absolute_m << " of its terms" << std::endl;
        }
    }

    /** @brief A slab normal to x in the periodic box, with both sides at 0.3 of a cell.
     * @details The upper side cuts the layer 12, the first one of the second rank of two. The
     * centers of its cells lie in the vacuum. Their gauge coefficient is therefore one, while
     * four of their cell faces have a permittivity above one. This is the case that raises
     * the scalar stiffness above that of the vacuum.
     */
    const material::PlanarSlab SLAB{0, (8 + 0.3) / 24, (12 + 0.3) / 24};

    /// The run of a body in the periodic box at 0.98 of the bound of the solver: both
    /// residuals at rounding, both invariants at their start values and a bounded potential.
    template <SmoothingTreatment Treatment, class Geometry>
    void expectStableRun(const Geometry& body, const Gauge& gauge = {}) {
        const auto [start, end] = evolve<Treatment>(PERIODIC, body, false, gauge);
        expectRounding(PERIODIC, end);
        expectInvariants(PERIODIC, start, end);
        EXPECT_LT(end.potential_m, GROWTH * start.potential_m);
    }

    TEST(SmoothingResiduals, ShiftedSlab) {
        expectStableRun<DIAGONAL>(SLAB);
    }

    TEST(SmoothingResiduals, Ball) {
        expectStableRun<DIAGONAL>(Ball{0.3});
    }

    TEST(SmoothingResiduals, VacuumStepGrows) {
        const auto [start, end] = evolve<DIAGONAL>(PERIODIC, SLAB, true);
        EXPECT_GT(end.potential_m, GROWTH * start.potential_m);
    }

    TEST(SmoothingResiduals, OpenBoxInterior) {
        const auto [start, end] = evolve<DIAGONAL>(OPEN, Ball{0.15}, false);
        expectRounding(OPEN, end);
    }

    TEST(SmoothingResiduals, RaisedGauge) {
        expectStableRun<DIAGONAL>(SLAB, RAISED);
        expectStableRun<DIAGONAL>(Ball{0.3}, RAISED);
        expectStableRun<DIAGONAL>(SLAB, {GaugeCoefficient::RaisedForStability, 1.25});
    }

    TEST(SmoothingResiduals, RaisedGaugeOpenBoxInterior) {
        const auto [start, end] = evolve<DIAGONAL>(OPEN, Ball{0.15}, false, RAISED);
        expectRounding(OPEN, end);
    }

    TEST(SmoothingResiduals, TwoColor) {
        expectStableRun<TWO_COLOR>(SLAB);
        expectStableRun<TWO_COLOR>(Ball{0.3}, {GaugeCoefficient::Uniform, 1.25});
        expectStableRun<TWO_COLOR>(SLAB, RAISED);
        expectStableRun<TWO_COLOR>(Ball{0.3}, RAISED);
    }

    TEST(SmoothingResiduals, TwoColorOpenBoxInterior) {
        for (const Gauge& gauge : {Gauge{}, RAISED}) {
            const auto [start, end] = evolve<TWO_COLOR>(OPEN, Ball{0.15}, false, gauge);
            expectRounding(OPEN, end);
        }
    }

    /// Distance of the gauge residual from \f$(1-\chi/\varepsilon^2)D^-MA\f$, its value for
    /// the start at rest that is compatible with \f$\chi=\varepsilon^2\f$.
    struct StartDefectError {
        GaugeResidual residual_m;
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            const auto& op         = residual_m.op_m;
            const double epsilon   = op.epsilon_m(i, j, k);
            const double share     = 1 - op.chi(i, j, k) / (epsilon * epsilon);
            const double predicted = share * residual_m.divergence(i, j, k);
            return Kokkos::abs(residual_m.value(i, j, k) - predicted);
        }
    };

    TEST(SmoothingResiduals, StartOfTheOtherPolicy) {
        Case<material::PlanarSlab> box(PERIODIC, SLAB, RAISED);
        auto& solver = box.solver_m;
        solver.setSafetyFactor(0.98);
        loadStartAtRest(solver, true);
        solver.evaluateInitialFields();
        const Products products(solver);
        const auto residual = [&](bool terms) {
            return GaugeResidual{solver.o1vsOperator(solver.A_n), products.ofPotential_m.getView(),
                                 solver.A_nm1.getView(), 1 / solver.getDt(), terms};
        };
        const double scale = largestInside(solver.A_n, 0, residual(true));
        const double limit = TERMS * std::numeric_limits<double>::epsilon();
        const StartDefectError error{residual(false)};
        EXPECT_LT(largestInside(solver.A_n, 0, error), limit * scale);
        EXPECT_GT(largestInside(solver.A_n, 0, residual(false)), 1e-3 * scale);
    }
}  // namespace
