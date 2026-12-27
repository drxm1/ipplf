/** @file test_smoothing_residuals.cpp
 * @brief Check that O1-VS with the Diagonal treatment keeps the gauge and Gauss residuals at
 * rounding, and that the run needs the time-step bound of the solver.
 * @details The start has a random vector potential \f$A\f$ that is the same at both start
 * levels, \f$\phi^{-1/2}=0\f$ and \f$\phi^{1/2}=-\Delta t\,\chi^{-1}D^-MA\f$, with the face
 * permittivities \f$M\f$ and the gauge coefficient \f$\chi\f$ of ChdrSolver::o1vsOperator().
 * Deduction from the two update equations [chew2014generalizedgauge, Eqs. (16), (17), p. 3]:
 * the gauge residual \f$r^n=D^-MA^n+\chi(\phi^{n+1/2}-\phi^{n-1/2})/\Delta t\f$ of Eq. (15)
 * obeys
 * \f[ r^{n+1}-2r^n+r^{n-1}=\Delta t^2\,D^-MG\,(r^n/\chi). \f]
 * The two stored start levels are \f$(\phi^{-1/2},A^{-1})\f$ and \f$(\phi^{1/2},A^0)\f$. The
 * scalar update, stepped backward from \f$\phi^{-1/2}=0\f$, gives
 * \f$\phi^{-3/2}=-\phi^{1/2}\f$, so the start values of the recurrence are
 * \f$r^{-1}=r^0=D^-MA+\chi\phi^{1/2}/\Delta t\f$, and this start makes both zero. So
 * \f$r\f$ and, without charge, \f$D^-ME\f$ vanish at every later level in exact arithmetic,
 * for any face permittivities and any positive \f$\chi\f$. No solve and no projection is
 * needed for this start.
 *
 * The unit box has cells of three different widths. The body has the permittivity 4. The
 * gauge coefficient is GaugeCoefficient::Uniform unless a test names the other policy.
 * - ShiftedSlab, Ball: periodic box of 24 x 16 x 32 cells, 200 solves at 0.98 of
 *   ChdrSolver::maxStableTimeStep(). Both residuals stay at rounding, and the largest
 *   potential stays below GROWTH times its start value.
 * - VacuumStepGrows: the run of ShiftedSlab at 0.98 of the bound of the vacuum. The largest
 *   potential exceeds GROWTH times its start value. The bound of the solver is proved; this
 *   run shows that a test of it can fail.
 * - OpenBoxInterior: a ball inside a box of 32 x 32 x 32 cells with Mur faces, 8 solves. Mur
 *   rows change the outermost layer. The residual of a cell reads its own layer and the one
 *   below, and each solve carries a change one layer further. So both residuals stay at
 *   rounding in the cells that lie at least 10 layers inside every face.
 * - RaisedGauge: the runs of ShiftedSlab and Ball with RaisedForStability. The bound of the
 *   solver is that of the vacuum, so these are the runs of VacuumStepGrows with a coefficient
 *   that makes them stable. The start is compatible with the raised coefficient. The slab
 *   runs a second time with the gauge parameter 5/4, for which the reciprocal that the update
 *   reads and the factor \f$1/\alpha\f$ of the uniform coefficient differ.
 * - RaisedGaugeOpenBoxInterior: the run of OpenBoxInterior with RaisedForStability.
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
 *
 * The largest potential of a stable run may grow slowly: a part of the start that is constant
 * in space has the eigenvalue zero and grows linearly in time. GROWTH allows this.
 *
 * CTest entries: chdr.solver.formulation.o1vs.serial and chdr.solver.formulation.o1vs.mpi2.
 */
#include <array>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>

#include "core/material/PlanarSlab.h"
#include "core/material/Smoothing.h"
#include "core/solver/BoxSetup.h"
#include "core/solver/ChdrSolver.h"
#include "tests/core/solver/support/CoreTestSupport.h"
#include "tests/core/solver/support/RandomFields.h"

namespace {
    using namespace chdr;
    using namespace chdr::solver;
    using material::SmoothingTreatment;
    using Diagonal      = material::Smoothing<SmoothingTreatment::Diagonal>;
    using Solver        = ChdrSolver<StandardSolverPeriodic>;
    using PotentialView = AJFourFieldsType::view_type;

    /// Number of terms of the gauge residual: six of the divergence and two scalar potentials.
    constexpr int TERMS = 8;
    /// Factor between the largest potential of a bounded run and that of a growing one.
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

    /// Write the scalar potential of the two start levels for a vector potential at rest.
    struct CompatibleScalar {
        O1VSOperator op_m;
        PotentialView now_m, before_m;
        double step_m;
        /// Divide by \f$\varepsilon^2\f$, the uniform coefficient of \f$\alpha=1\f$
        /// [chew2014generalizedgauge, Eq. (18)], and not by the coefficient of op_m.
        bool uniform_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            const double epsilon = op_m.epsilon_m(i, j, k);
            const double chi     = uniform_m ? epsilon * epsilon : op_m.chi(i, j, k);
            before_m(i, j, k)[0] = 0;
            now_m(i, j, k)[0]    = -step_m * op_m.divergence(i, j, k, true) / chi;
        }
    };

    /** @brief Load one random vector potential into both start levels, then the scalar
     * potential that is compatible with it.
     * @param uniform Make the start compatible with \f$\chi=\varepsilon^2\f$ in the place of
     * the coefficient of the solver.
     * @details prepareHistories() exchanges the halos and closes the ghosts beyond an open
     * boundary. The divergence in the outermost cells reads them, and so does
     * ChdrSolver::evaluateInitialFields(). The copy gives both levels the same bits.
     */
    void loadStartAtRest(Solver& solver, bool uniform = false) {
        solver.markHistoryLoaded();
        test::randomize(solver.A_n, 17);
        Kokkos::deep_copy(solver.A_nm1.getView(), solver.A_n.getView());
        solver.prepareHistories();
        Kokkos::parallel_for("Compatible scalar potential", solver.A_n.getFieldRangePolicy(),
                             CompatibleScalar{solver.o1vsOperator(solver.A_n), solver.A_n.getView(),
                                              solver.A_nm1.getView(), solver.getDt(), uniform});
        solver.prepareHistories();
    }

    /// Magnitude of the gauge residual in one cell, or the sum of the magnitudes of its two parts.
    struct GaugeResidual {
        O1VSOperator op_m;
        PotentialView::const_type before_m;
        double rate_m;
        bool terms_m;
        /// \f$\chi(\phi^{n+1/2}-\phi^{n-1/2})/\Delta t\f$ with the two stored levels.
        KOKKOS_INLINE_FUNCTION double scalar(int i, int j, int k) const {
            const double change = op_m.potential_m(i, j, k)[0] - before_m(i, j, k)[0];
            return op_m.chi(i, j, k) * change * rate_m;
        }
        /// The gauge residual \f$r^n\f$ with its sign.
        KOKKOS_INLINE_FUNCTION double value(int i, int j, int k) const {
            return op_m.divergence(i, j, k, true) + scalar(i, j, k);
        }
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            return terms_m
                       ? Kokkos::abs(op_m.divergence(i, j, k, true)) + Kokkos::abs(scalar(i, j, k))
                       : Kokkos::abs(value(i, j, k));
        }
    };

    /// Magnitude of \f$D^-ME\f$ in one cell, or the sum of the magnitudes of its six terms.
    struct GaussResidual {
        O1VSOperator op_m;
        EMFieldsType::view_type electric_m;
        bool terms_m;
        KOKKOS_INLINE_FUNCTION double flux(int i, int j, int k, unsigned d) const {
            return op_m.face_m[d](i, j, k) * electric_m(i, j, k)[d] / op_m.spacing_m[d];
        }
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            double sum = 0, terms = 0;
            for (unsigned d = 0; d < 3; ++d) {
                const double upper = flux(i, j, k, d);
                const double lower = flux(i - (d == 0), j - (d == 1), k - (d == 2), d);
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

    /// Largest value over the owned cells of all ranks that lie skip layers inside every face.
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

    /// Largest magnitudes of the two residuals, of their terms and of the potential.
    struct Residuals {
        double gauge_m, gaugeTerms_m, gauss_m, gaussTerms_m, potential_m;
    };

    Residuals measure(Solver& solver, int skip) {
        auto& electric = solver.electricField();
        electric.fillHalo();
        solver.A_n.fillHalo();
        const auto op      = solver.o1vsOperator(solver.A_n);
        const auto before  = solver.A_nm1.getView();
        const double rate  = 1 / solver.getDt();
        const auto largest = [&](auto value) {
            return largestInside(solver.A_n, skip, value);
        };
        return {largest(GaugeResidual{op, before, rate, false}),
                largest(GaugeResidual{op, before, rate, true}),
                largest(GaussResidual{op, electric.getView(), false}),
                largest(GaussResidual{op, electric.getView(), true}),
                largest(PotentialSize{op.potential_m})};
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
     * with the Diagonal treatment, and the O1-VS solver of one gauge coefficient.
     * @details The members are constructed in their order. The object stays where it is,
     * because the fields refer to the mesh and the layout of the container.
     */
    template <class Geometry>
    struct Case {
        ChDRFieldContainer fields_m;
        material::MaterialOwner owner_m;
        Solver solver_m;
        Case(const Run& run, const Geometry& body, const Gauge& gauge)
            : fields_m(makeBoxFieldContainer(run.cells_m, {1, 1, 1}, 0, run.periodic_m))
            , owner_m(allocated(fields_m).getMesh(), fields_m.getFL(),
                      material::TwoMaterialMap<Geometry>{body, 4.0, 1.0}, Diagonal{})
            , solver_m(
                  fields_m.getJ(), fields_m.getE(), fields_m.getB(), EBReconstructionConvention::R2,
                  SpatialDiscretization::Staggered, owner_m,
                  FormulationParameters{MaterialFormulation::O1VS, gauge.alpha_m, gauge.policy_m}) {
        }
        /// Stability bound of the vacuum on the mesh of this box.
        double vacuumBound() { return maxStableTimeStep(fields_m.getHr(), Stencil::Standard); }
    };

    /** @brief The treatment is in effect, and the time-step bound is that of the policy.
     * @details The uniform coefficient needs a bound below that of the vacuum for the bodies
     * of this file. The raised coefficient has the bound of the vacuum except for a rounding,
     * and at least one cell is raised.
     */
    template <class Geometry>
    void expectBoundOfPolicy(Case<Geometry>& box, const Gauge& gauge) {
        const auto& law = box.solver_m.materialLaw();
        EXPECT_EQ(law.effective_m, SmoothingTreatment::Diagonal);
        if (gauge.policy_m == GaugeCoefficient::Uniform) {
            EXPECT_GT(law.scalarBound_m, 1);
            EXPECT_EQ(law.largestLocalAlpha_m, gauge.alpha_m);
        } else {
            EXPECT_GT(law.largestLocalAlpha_m, gauge.alpha_m);
            EXPECT_DOUBLE_EQ(box.solver_m.maxStableTimeStep(), box.vacuumBound());
        }
    }

    /** @brief Solve from the start at rest and measure at the start and at the end.
     * @param vacuumStep Take 0.98 of the bound of the vacuum, which the solver does not check,
     * in the place of 0.98 of its own bound.
     */
    template <class Geometry>
    std::array<Residuals, 2> evolve(const Run& run, const Geometry& body, bool vacuumStep,
                                    const Gauge& gauge = {}) {
        Case<Geometry> box(run, body, gauge);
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

    /// Compare both residuals with the acceptance scale and print them relative to their terms.
    void expectRounding(const Run& run, const Residuals& end) {
        const double limit = TERMS * (run.solves_m + 1) * std::numeric_limits<double>::epsilon();
        EXPECT_LT(end.gauge_m, limit * end.gaugeTerms_m);
        EXPECT_LT(end.gauss_m, limit * end.gaussTerms_m);
        if (ippl::Comm->rank() == 0)
            std::cout << "gauge residual " << end.gauge_m / end.gaugeTerms_m << ", Gauss residual "
                      << end.gauss_m / end.gaussTerms_m << " of their terms, limit " << limit
                      << std::endl;
    }

    /** @brief A slab normal to x in the periodic box, with both sides at 0.3 of a cell.
     * @details The upper side cuts the layer 12, the first one of the second rank of two. The
     * centers of its cells lie in the vacuum. Their gauge coefficient is therefore one, while
     * four of their cell faces have a permittivity above one. This is the case that raises
     * the scalar stiffness above that of the vacuum.
     */
    const material::PlanarSlab SLAB{0, (8 + 0.3) / 24, (12 + 0.3) / 24};

    TEST(SmoothingResiduals, ShiftedSlab) {
        const auto [start, end] = evolve(PERIODIC, SLAB, false);
        expectRounding(PERIODIC, end);
        EXPECT_LT(end.potential_m, GROWTH * start.potential_m);
    }

    TEST(SmoothingResiduals, Ball) {
        const auto [start, end] = evolve(PERIODIC, Ball{0.3}, false);
        expectRounding(PERIODIC, end);
        EXPECT_LT(end.potential_m, GROWTH * start.potential_m);
    }

    TEST(SmoothingResiduals, VacuumStepGrows) {
        const auto [start, end] = evolve(PERIODIC, SLAB, true);
        EXPECT_GT(end.potential_m, GROWTH * start.potential_m);
    }

    TEST(SmoothingResiduals, OpenBoxInterior) {
        const auto [start, end] = evolve(OPEN, Ball{0.15}, false);
        expectRounding(OPEN, end);
    }

    /// The run of a periodic body with the raised coefficient at 0.98 of the solver's bound.
    template <class Geometry>
    void expectRaisedRun(const Geometry& body, const Gauge& gauge = RAISED) {
        const auto [start, end] = evolve(PERIODIC, body, false, gauge);
        expectRounding(PERIODIC, end);
        EXPECT_LT(end.potential_m, GROWTH * start.potential_m);
    }

    TEST(SmoothingResiduals, RaisedGauge) {
        expectRaisedRun(SLAB);
        expectRaisedRun(Ball{0.3});
        expectRaisedRun(SLAB, {GaugeCoefficient::RaisedForStability, 1.25});
    }

    TEST(SmoothingResiduals, RaisedGaugeOpenBoxInterior) {
        const auto [start, end] = evolve(OPEN, Ball{0.15}, false, RAISED);
        expectRounding(OPEN, end);
    }

    /// Distance of the gauge residual from \f$(1-\chi/\varepsilon^2)D^-MA\f$, its value for
    /// the start at rest that is compatible with \f$\chi=\varepsilon^2\f$.
    struct StartDefectError {
        GaugeResidual residual_m;
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            const auto& op         = residual_m.op_m;
            const double epsilon   = op.epsilon_m(i, j, k);
            const double share     = 1 - op.chi(i, j, k) / (epsilon * epsilon);
            const double predicted = share * op.divergence(i, j, k, true);
            return Kokkos::abs(residual_m.value(i, j, k) - predicted);
        }
    };

    /// The gauge residual of the two stored levels of a solver, with its sign or as its terms.
    GaugeResidual gaugeResidual(Solver& solver, bool terms) {
        solver.A_n.fillHalo();
        return {solver.o1vsOperator(solver.A_n), solver.A_nm1.getView(), 1 / solver.getDt(), terms};
    }

    TEST(SmoothingResiduals, StartOfTheOtherPolicy) {
        Case<material::PlanarSlab> box(PERIODIC, SLAB, RAISED);
        auto& solver = box.solver_m;
        solver.setSafetyFactor(0.98);
        loadStartAtRest(solver, true);
        const double scale = largestInside(solver.A_n, 0, gaugeResidual(solver, true));
        const double limit = TERMS * std::numeric_limits<double>::epsilon();
        const StartDefectError error{gaugeResidual(solver, false)};
        EXPECT_LT(largestInside(solver.A_n, 0, error), limit * scale);
        EXPECT_GT(largestInside(solver.A_n, 0, gaugeResidual(solver, false)), 1e-3 * scale);
    }
}  // namespace
