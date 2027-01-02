/** @file test_o1vs_regression.cpp
 * @brief Vacuum bit patterns, uniform-medium source scaling and admissibility.
 * @details Tests of the O1-VS material formulation (MaterialFormulation::O1VS) with the
 * Standard stencil, staggered R2. equivalent() uses 8 x 6 x 10 cells, h = (1, 1.3, 0.8),
 * safety factor 0.9, split along x on two ranks, random initial potentials and fresh random
 * sources in each step (RandomFields.h).
 * - VacuumBits, OpenVacuumBits: at \f$\varepsilon_r \equiv 1\f$ and \f$\alpha = 1\f$, O1-VS
 *   gives A_n, E and B bit for bit equal to the owner-free vacuum ChdrSolver over 256 steps,
 *   in a periodic box and in a box with Mur on x and z, for random and for signed-zero data
 *   (bitwise regression).
 * - UniformMedium: at \f$\varepsilon_r = 2.13\f$, A_n of O1-VS matches the Homogeneous
 *   formulation within 1e-13 of the reference maximum over 20 steps.
 * - OpenUniformMediumLocalMurSpeed: as UniformMedium, with Mur on x and z, periodic y and
 *   MurSpeed::local() for O1-VS (self-consistency of the two Mur speed conversions).
 * - Refusals: validateMaterialUpdate() refuses \f$\alpha = 2\f$ on an open layout,
 *   \f$\alpha\f$ = 0.5 and NaN, NonStandard, collocated, R1, \f$\varepsilon_r\f$ = 0.5 and
 *   1e155, and a non-finite map; for \f$\alpha = 2\f$ at \f$\varepsilon_r\f$ = 1 and 2.13,
 *   Monitors::beforeSolve() throws std::logic_error.
 * - FiniteHarmonicFace: the x-face harmonic mean of 9e153 and 1e154 stays finite.
 * - SolverGivesEvolvedCoefficients: \f$\chi\f$ and its reciprocal from
 *   ChdrSolver::o1vsOperator() equal the expressions of the update bit for bit, for
 *   \f$\alpha = 1\f$ and \f$\alpha = 2\f$ on a map with four permittivities.
 * - CoefficientAccess: ChdrSolver::o1vsOperator() gives the views of the requested potential
 *   level and of the owner's face fields. It refuses a potential level on another layout or
 *   with a halo of two cells, a solver without material and a solver with the Homogeneous
 *   update.
 *
 * CTest: chdr.solver.formulation.o1vs.serial and chdr.solver.formulation.o1vs.mpi2 run the
 * executable test-chdr-formulation without a filter, so each entry runs the eight tests of this
 * file and those of the other test files of this directory.
 */
#include <array>
#include <cstdint>
#include <gtest/gtest.h>

#include "core/solver/BoxSetup.h"
#include "core/solver/formulation/O1VSOperator.h"
#include "opt-in/diagnostics/Monitors.h"
#include "tests/core/material/UniformMap.h"
#include "tests/core/solver/support/CoreTestSupport.h"
#include "tests/core/solver/support/RandomFields.h"

namespace {
    using namespace chdr;
    using namespace chdr::solver;
    using namespace chdr::solver::test;
    using namespace chdr::diagnostics;
    using material::test::UniformMap;
    using Solver             = ChdrSolver<StandardSolverPeriodic>;
    constexpr auto R2        = EBReconstructionConvention::R2;
    constexpr auto Staggered = SpatialDiscretization::Staggered;

    /// Permittivity 9e153 in the marked cells with x index below 4, and 1e154 in the others.
    struct LargeValueMap {
        KOKKOS_INLINE_FUNCTION double operator()(material::CellIndex cell, material::Position,
                                                 bool& marked) const {
            marked = cell[0] < 4;
            return marked ? 9e153 : 1e154;
        }
    };
    static_assert(material::PermittivitySampler<LargeValueMap>);

    /// Whether some owned cell of the solver layout holds a nonfinite coefficient: 1 or 0.
    double anyNonfinite(const AJFourFieldsType& field, material::ScalarFieldConstView value) {
        const double local = coreTest::localMaximum(
            field, KOKKOS_LAMBDA(int i, int j, int k) {
                return Kokkos::isfinite(value(i, j, k)) ? 0.0 : 1.0;
            });
        return coreTest::globalMaximum(field, local);
    }

    /// Compare all owned component bits, or global max error divided by global reference max.
    template <class Field>
    double difference(const Field& left, const Field& right, bool bits) {
        const auto a = left.getView(), b = right.getView();
        double error = coreTest::localMaximum(
            left, KOKKOS_LAMBDA(int i, int j, int k) {
                double value = 0;
                for (unsigned c = 0; c < Field::value_type::dim; ++c)
                    value = Kokkos::max(
                        value, bits ? double(Kokkos::bit_cast<std::uint64_t>(a(i, j, k)[c])
                                             != Kokkos::bit_cast<std::uint64_t>(b(i, j, k)[c]))
                                    : Kokkos::abs(a(i, j, k)[c] - b(i, j, k)[c]));
                return value;
            });
        error = coreTest::globalMaximum(left, error);
        if (bits)
            return error;
        const double scale = coreTest::globalMaximum(
            right, coreTest::localMaximum(
                       right, KOKKOS_LAMBDA(int i, int j, int k) {
                           double value = 0;
                           for (unsigned c = 0; c < Field::value_type::dim; ++c)
                               value = Kokkos::max(value, Kokkos::abs(b(i, j, k)[c]));
                           return value;
                       }));
        return scale == 0 ? error : error / scale;
    }
    /// Fresh sources share their physical values; both methods receive the same physical dt.
    void equivalent(double epsilon, bool signedZero,
                    std::array<bool, 3> periodic = {true, true, true},
                    MurSpeed murSpeed            = MurSpeed::matched()) {
        auto fields = makeBoxFieldContainer({8, 6, 10}, {8, 7.8, 8}, 0, periodic);
        initializeFieldStorage(fields);
        material::MaterialOwner owner(fields.getMesh(), fields.getFL(), UniformMap{epsilon});
        EMFieldsType e(fields.getMesh(), fields.getFL()), b(fields.getMesh(), fields.getFL());
        Solver candidate(fields.getJ(), fields.getE(), fields.getB(), R2, Staggered, owner,
                         {MaterialFormulation::O1VS, 1}, murSpeed);
        auto reference = coreTest::makeTestSolver<StandardSolverPeriodic>(
            fields.getJ(), e, b, R2, Staggered, epsilon == 1 ? 0 : epsilon);
        candidate.setSafetyFactor(0.9);
        reference->setTimeStepUnchecked(candidate.getDt());
        randomize(candidate.A_n, signedZero ? -1 : 23);
        randomize(candidate.A_nm1, signedZero ? -1 : 71);
        // Opposite zero signs make every first-step vacuum summand negative zero;
        // changing the effective source's zero sign then changes the result bits.
        if (signedZero)
            candidate.A_nm1 = 0.0;
        Kokkos::deep_copy(reference->A_n.getView(), candidate.A_n.getView());
        Kokkos::deep_copy(reference->A_nm1.getView(), candidate.A_nm1.getView());
        candidate.prepareHistories();
        reference->prepareHistories();
        double error = difference(candidate.A_nm1, reference->A_nm1, epsilon == 1);
        for (int step = 0; step < (epsilon == 1 ? 256 : 20); ++step) {
            randomize(fields.getJ(), signedZero ? -1 : 100 + step);
            candidate.solve();
            reference->solve();
            error = std::max(error, difference(candidate.A_n, reference->A_n, epsilon == 1));
            if (epsilon == 1)
                error = std::max({error, difference(fields.getE(), e, true),
                                  difference(fields.getB(), b, true)});
        }
        std::cout << "epsilon=" << epsilon << " signed_zero=" << signedZero << " error=" << error
                  << '\n';
        EXPECT_LE(error, epsilon == 1 ? 0 : 1e-13);
    }
    /// Periodic box, \f$\varepsilon_r \equiv 1\f$: A_n, E and B of O1-VS equal the vacuum
    /// ChdrSolver bit for bit over 256 steps, for random and for signed-zero data.
    TEST(O1VS, VacuumBits) {
        equivalent(1, false);
        equivalent(1, true);
    }
    /// As VacuumBits, in a box with Mur on x and z and periodic y.
    TEST(O1VS, OpenVacuumBits) {
        equivalent(1, false, {false, true, false});
        equivalent(1, true, {false, true, false});
    }
    /// Periodic box, \f$\varepsilon_r = 2.13\f$: A_n of O1-VS matches Homogeneous within 1e-13
    /// of the reference maximum over 20 steps.
    TEST(O1VS, UniformMedium) {
        equivalent(2.13, false);
    }
    /// As UniformMedium, with Mur on x and z and MurSpeed::local(). The Mur rows of O1-VS use
    /// \f$1/\sqrt{\varepsilon_r}\f$ with the physical step, and those of Homogeneous use one
    /// with the step divided by \f$\sqrt{\varepsilon_r}\f$. Both give the same speed times step.
    TEST(O1VS, OpenUniformMediumLocalMurSpeed) {
        equivalent(2.13, false, {false, true, false}, MurSpeed::local());
    }

    /** @brief Refuse invalid configurations from cached metadata before any solver
     * construction, then refuse the vacuum monitors on solvers with \f$\alpha = 2\f$.
     * @details Open axes require \f$\alpha = 1\f$, because otherwise transverse and
     * longitudinal waves have different speeds [chew2014generalizedgauge, section 2, text
     * after Eq. (22)]. \f$\varepsilon_r = 10^{155}\f$ is refused because
     * \f$\chi = \alpha\varepsilon^2\f$ [chew2014generalizedgauge, Eq. (18)] overflows.
     * The non-finite-map row restores valid extrema before clearing the finiteness flag.
     * The monitor part builds two solvers with
     * \f$\alpha = 2\f$, at \f$\varepsilon_r\f$ = 1 and 2.13; Monitors::beforeSolve() must throw
     * std::logic_error for both.
     */
    TEST(O1VS, Refusals) {
        auto fields = makeBoxFieldContainer({8, 6, 10}, {8, 7.8, 8});
        material::MapStatistics stats;
        stats.minimum_m = 1;
        stats.maximum_m = 2.13;
        const SolverDiscretizationSelection selected{Stencil::Standard, Staggered, R2};
        auto open = makeBoxFieldContainer({8, 6, 10}, {8, 7.8, 8}, 0, {false, true, false});
        EXPECT_THROW(
            validateMaterialUpdate({MaterialFormulation::O1VS, 2}, stats, selected, open.getFL()),
            IpplException);
        for (double alpha : {0.5, std::numeric_limits<double>::quiet_NaN()})
            EXPECT_THROW(validateMaterialUpdate({MaterialFormulation::O1VS, alpha}, stats, selected,
                                                fields.getFL()),
                         IpplException);
        for (auto invalid : {SolverDiscretizationSelection{Stencil::NonStandard, Staggered, R2},
                             SolverDiscretizationSelection{Stencil::Standard,
                                                           SpatialDiscretization::Collocated, R2},
                             SolverDiscretizationSelection{Stencil::Standard, Staggered,
                                                           EBReconstructionConvention::R1}})
            EXPECT_THROW(validateMaterialUpdate({MaterialFormulation::O1VS, 1}, stats, invalid,
                                                fields.getFL()),
                         IpplException);
        for (double bad : {0.5, 1e155}) {
            stats.minimum_m = stats.maximum_m = bad;
            EXPECT_THROW(validateMaterialUpdate({MaterialFormulation::O1VS, 1}, stats, selected,
                                                fields.getFL()),
                         IpplException);
        }
        stats.minimum_m   = 1;
        stats.maximum_m   = 2.13;
        stats.allFinite_m = false;
        EXPECT_THROW(
            validateMaterialUpdate({MaterialFormulation::O1VS, 1}, stats, selected, fields.getFL()),
            IpplException);
        initializeFieldStorage(fields);
        for (double epsilon : {1.0, 2.13}) {
            material::MaterialOwner owner(fields.getMesh(), fields.getFL(), UniformMap{epsilon});
            Solver solver(fields.getJ(), fields.getE(), fields.getB(), R2, Staggered, owner,
                          {MaterialFormulation::O1VS, 2});
            Monitors monitor(solver.A_n);
            EXPECT_THROW(monitor.beforeSolve(solver), std::logic_error);
        }
    }
    /// The x-face harmonic mean of the permittivities 9e153 (cells with x index below 4) and
    /// 1e154 (other cells) must be finite in every owned cell.
    TEST(O1VS, FiniteHarmonicFace) {
        auto fields = makeBoxFieldContainer({8, 6, 10}, {8, 6, 10});
        initializeFieldStorage(fields);
        material::MaterialOwner owner(fields.getMesh(), fields.getFL(), LargeValueMap{});
        EXPECT_EQ(anyNonfinite(fields.getJ(), owner.derive(material::HarmonicFace<0>{})), 0);
    }

    /// The permittivities 1, 2.13, 3.96 and 11.7, by one rule for every rank. For 3.96 the
    /// double \f$\varepsilon\varepsilon\f$ is not the reciprocal of the double
    /// \f$1/(\varepsilon\varepsilon)\f$.
    struct FourValueMap {
        KOKKOS_INLINE_FUNCTION double operator()(material::CellIndex cell, material::Position,
                                                 bool& marked) const {
            const int n = (cell[0] + cell[1] + cell[2]) & 3;
            marked      = n != 0;
            return n == 0 ? 1.0 : n == 1 ? 2.13 : n == 2 ? 3.96 : 11.7;
        }
    };
    static_assert(material::PermittivitySampler<FourValueMap>);

    /// The question that CoefficientComparison answers for one cell.
    enum class CoefficientQuestion {
        ChiDiffers,
        ReciprocalDiffers,
        ChiIsNotInverse
    };

    /** @brief Answer one question about the coefficients of ChdrSolver::o1vsOperator() in one
     * cell with 1 (yes) or 0 (no).
     * @details ChiDiffers: O1VSOperator::chi() differs in bits from
     * \f$(\alpha\varepsilon)\varepsilon\f$. ReciprocalDiffers: the reciprocal coefficient of
     * the update differs in bits from \f$(1/\alpha)(1/(\varepsilon\varepsilon))\f$.
     * ChiIsNotInverse: \f$\chi\f$ is not the reciprocal of that coefficient. The expected
     * values come from the cell permittivity of the MaterialOwner.
     */
    struct CoefficientComparison {
        O1VSOperator evolved_m;
        material::ScalarFieldConstView epsilon_m;
        double alpha_m;
        CoefficientQuestion question_m;
        KOKKOS_INLINE_FUNCTION static bool differ(double a, double b) {
            return Kokkos::bit_cast<std::uint64_t>(a) != Kokkos::bit_cast<std::uint64_t>(b);
        }
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            const double e = epsilon_m(i, j, k), chi = evolved_m.chi(i, j, k);
            const double reciprocal = evolved_m.inverseTimeDerivativeCoefficient(0, i, j, k);
            if (question_m == CoefficientQuestion::ChiDiffers)
                return differ(chi, alpha_m * e * e);
            if (question_m == CoefficientQuestion::ReciprocalDiffers)
                return differ(reciprocal, (1 / alpha_m) * (1 / (e * e)));
            return chi != 1 / reciprocal;
        }
    };

    /// Whether the answer is yes in some owned cell of some rank: 1 or 0.
    double anyCell(const Solver& solver, const material::MaterialOwner& owner, double alpha,
                   CoefficientQuestion question) {
        const CoefficientComparison comparison{solver.o1vsOperator(solver.A_n), owner.epsilon(),
                                               alpha, question};
        return coreTest::globalMaximum(solver.A_n, coreTest::localMaximum(solver.A_n, comparison));
    }

    /** @brief The solver gives a measurement the coefficients that its update reads.
     * @details Periodic box of 8 x 6 x 10 cells, FourValueMap, \f$\alpha = 1\f$ and
     * \f$\alpha = 2\f$. In every owned cell \f$\chi\f$ and its reciprocal equal the expressions
     * of the update bit for bit. In the cells with \f$\varepsilon = 3.96\f$ the two are not
     * exact reciprocals of each other. A measurement therefore calls the one that stands in its
     * formula.
     */
    TEST(O1VS, SolverGivesEvolvedCoefficients) {
        auto fields = makeBoxFieldContainer({8, 6, 10}, {8, 7.8, 8});
        initializeFieldStorage(fields);
        material::MaterialOwner owner(fields.getMesh(), fields.getFL(), FourValueMap{});
        for (double alpha : {1.0, 2.0}) {
            Solver solver(fields.getJ(), fields.getE(), fields.getB(), R2, Staggered, owner,
                          {MaterialFormulation::O1VS, alpha});
            EXPECT_EQ(anyCell(solver, owner, alpha, CoefficientQuestion::ChiDiffers), 0);
            EXPECT_EQ(anyCell(solver, owner, alpha, CoefficientQuestion::ReciprocalDiffers), 0);
            EXPECT_EQ(anyCell(solver, owner, alpha, CoefficientQuestion::ChiIsNotInverse), 1);
        }
    }

    /// The value of ChdrSolver::o1vsOperator() reads the requested potential level and the face
    /// fields of the owner: the allocations are the same, so nothing was copied or derived anew.
    void expectViewsOfSolver(const Solver& solver, const material::MaterialOwner& owner) {
        for (const auto* level : {&solver.A_n, &solver.A_nm1})
            EXPECT_EQ(solver.o1vsOperator(*level).potential_m.data(), level->getView().data());
        const auto faces = material::facePermittivity(owner);
        for (unsigned d = 0; d < 3; ++d)
            EXPECT_EQ(solver.o1vsOperator(solver.A_n).face_m[d].data(), faces[d].data());
    }

    /// ChdrSolver::o1vsOperator() gives the views of both potential slots of an O1-VS solver.
    /// It refuses a potential level on another layout or with a halo of two cells, a solver
    /// without material (the fixture value 0) and a solver with the Homogeneous update.
    TEST(O1VS, CoefficientAccess) {
        auto fields = makeBoxFieldContainer({8, 6, 10}, {8, 7.8, 8});
        auto other  = makeBoxFieldContainer({8, 6, 10}, {8, 7.8, 8});
        initializeFieldStorage(fields);
        initializeFieldStorage(other);
        {
            material::MaterialOwner owner(fields.getMesh(), fields.getFL(), FourValueMap{});
            Solver solver(fields.getJ(), fields.getE(), fields.getB(), R2, Staggered, owner,
                          {MaterialFormulation::O1VS, 1});
            expectViewsOfSolver(solver, owner);
            EXPECT_THROW(solver.o1vsOperator(other.getJ()), IpplException);
            AJFourFieldsType wide;
            wide.initialize(fields.getMesh(), fields.getFL(), 2);
            EXPECT_THROW(solver.o1vsOperator(wide), IpplException);
        }
        for (double epsilon : {0.0, 2.13}) {
            auto solver = coreTest::makeTestSolver<StandardSolverPeriodic>(
                fields.getJ(), fields.getE(), fields.getB(), R2, Staggered, epsilon);
            EXPECT_THROW(solver->o1vsOperator(solver->A_n), IpplException);
        }
    }
}  // namespace
