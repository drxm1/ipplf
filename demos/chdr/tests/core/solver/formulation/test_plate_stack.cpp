/** @file test_plate_stack.cpp
 * @brief Convergence of a standing wave in a periodic stack of dielectric plates.
 * @details One period of the coordinate u holds a plate of width 3/8 and permittivity 4
 * in vacuum. Its lower side is at \f$u=1/4+0.3/N\f$. The translation keeps the fractional
 * offset of both sides on refinement. Both tests load the exact vector potential at two
 * start levels. They take the number of solves nearest to two time units at 0.98 of
 * ChdrSolver::maxStableTimeStep(), with the uniform gauge parameter one.
 *
 * PlateStack.DiagonalIsSecondOrder has \f$u=x\f$ on N x 2 x 2 cells of widths
 * \f$(1,3/2,3/4)/N\f$. From N = 32 to 64 the maximum error of \f$A_y\f$ falls with the
 * order 2 to within 0.1 for Diagonal and with an order below 1.5 for Disabled. Diagonal
 * has the smaller error on both meshes.
 *
 * PlateStack.TwoColorTilted has \f$u=x+2y\f$ on N x N x 2 cells of the same widths.
 * Across the periodic box u changes by one along x and by three along y. Compare
 * \f$B_z\f$ at its R2 time and position at least 1/16 of a period from either side of a
 * plate. Divide the largest absolute error by the largest exact magnitude there.
 * From N = 64 to 128 the order must be at least 1.7 for TwoColor and at most 1.4 for
 * Diagonal and Disabled. TwoColor must have the smallest error on both meshes, although
 * the errors of TwoColor and Diagonal are close at 64. Rank zero prints all six errors.
 * Two meshes do not establish the asymptotic order of any treatment.
 *
 * CTest entries: chdr.solver.formulation.o1vs.serial and chdr.solver.formulation.o1vs.mpi2.
 */
#include <cmath>
#include <cstdio>
#include <gtest/gtest.h>

#include "core/material/PlanarSlab.h"
#include "core/material/Smoothing.h"
#include "core/solver/BoxSetup.h"
#include "core/solver/ChdrSolver.h"
#include "tests/core/solver/support/CoreTestSupport.h"

namespace {
    using namespace chdr;
    using namespace chdr::solver;
    using material::SmoothingTreatment;
    using Solver = ChdrSolver<StandardSolverPeriodic>;

    /// Refractive index and width of the plate, and half of this width.
    constexpr double INDEX = 2, WIDTH = 0.375, HALF_WIDTH = 0.5 * WIDTH;

    /// Signed distance in u from the middle of the nearest plate.
    KOKKOS_INLINE_FUNCTION double fromMiddle(double u, double middle) {
        const double turns = u - middle;
        return turns - Kokkos::round(turns);
    }

    /** @brief The lowest standing wave that is odd about the middle of the plate.
     * @details With the phases \f$\delta_H=nkw\f$ and \f$\delta_L=k(1-w)\f$ of a plate of width w
     * and of the vacuum between two plates, the Bloch condition for the period one is
     * \f[
     *   \frac{\cos(\delta_H+\delta_L)-\rho^2\cos(\delta_H-\delta_L)}{1-\rho^2}=\cos K
     * \f]
     * with \f$\rho=(n-1)/(n+1)\f$ [orfanidis2016ElectromagneticWavesAntennas, Eqs. (6.3.13),
     * (6.3.14), pp. 196-197]. The source treats \f$\cos K=-1\f$. Deduction for \f$K=0\f$: with
     * \f$\cos x=1-2\sin^2(x/2)\f$ the condition becomes
     * \f$\sin\frac{\delta_H+\delta_L}2=\pm\rho\sin\frac{\delta_H-\delta_L}2\f$. The upper sign
     * belongs to the waves that are odd about the middle of the plate:
     * \f$\sin(nk\xi)\f$ in the plate and \f$c\sin(k(\xi\mp\frac12))\f$ for
     * \f$\xi\gtrless0\f$ beside it, where \f$\xi\in[-\frac12,\frac12]\f$ is the distance from
     * the middle of the plate. The value and the slope are continuous at its sides.
     */
    struct StandingWave {
        double middle_m, k_m, outside_m;

        explicit StandingWave(double lowerSide)
            : middle_m(lowerSide + HALF_WIDTH)
            , k_m(lowestWaveNumber())
            , outside_m(std::sin(INDEX * k_m * HALF_WIDTH) / std::sin(k_m * (HALF_WIDTH - 0.5))) {}

        /// Shape \f$S(\xi)\f$ and its derivative in units of the period.
        KOKKOS_INLINE_FUNCTION double shape(double xi) const {
            return Kokkos::abs(xi) < HALF_WIDTH
                       ? Kokkos::sin(INDEX * k_m * xi)
                       : outside_m * Kokkos::sin(k_m * (xi - (xi > 0 ? 0.5 : -0.5)));
        }

        KOKKOS_INLINE_FUNCTION double slope(double xi) const {
            return Kokkos::abs(xi) < HALF_WIDTH
                       ? INDEX * k_m * Kokkos::cos(INDEX * k_m * xi)
                       : outside_m * k_m * Kokkos::cos(k_m * (xi - (xi > 0 ? 0.5 : -0.5)));
        }

        /// Component 2 is \f$A_y\f$. All other components vanish.
        KOKKOS_INLINE_FUNCTION double operator()(double x, double, double, double t,
                                                 unsigned component) const {
            if (component != 2)
                return 0;
            return shape(fromMiddle(x, middle_m)) * Kokkos::cos(k_m * t);
        }

    private:
        /// Zero of the condition above between 3 and 6, by bisection.
        static double lowestWaveNumber() {
            const auto defect = [](double k) {
                const double high = INDEX * k * HALF_WIDTH, low = k * (0.5 - HALF_WIDTH);
                const double rho = (INDEX - 1) / (INDEX + 1);
                return std::sin(high + low) - rho * std::sin(high - low);
            };
            double left = 3, right = 6;
            EXPECT_LT(defect(left) * defect(right), 0);
            for (int step = 0; step < 60; ++step) {
                const double middle                                = 0.5 * (left + right);
                (defect(middle) * defect(left) > 0 ? left : right) = middle;
            }
            return 0.5 * (left + right);
        }
    };
    static_assert(FieldComponentSampler<StandingWave>);

    /// Maximum of \f$\lvert A_y-A_y^{exact}\rvert\f$ over all cells; the amplitude is about one.
    struct ModeError {
        AJFourFieldsType::view_type::const_type computed_m, exact_m;
        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            return Kokkos::abs(computed_m(i, j, k)[2] - exact_m(i, j, k)[2]);
        }
    };

    /// Largest absolute error of \f$A_y\f$ at the time of the last solve.
    double waveError(Solver& solver, const StandingWave& wave) {
        AJFourFieldsType exact(solver.A_n.get_mesh(), solver.A_n.getLayout());
        const double time = solver.labelTime(Quantity::VectorPotential, solver.completedSolves());
        writeSamples(exact, wave, {time, time, time, time}, solver.levelContract());
        const ModeError error{solver.A_n.getView(), exact.getView()};
        return coreTest::globalMaximum(solver.A_n, coreTest::localMaximum(solver.A_n, error));
    }

    /// A plate in each period of \f$u=x+2y\f$.
    struct TiltedPlates {
        double middle_m;
        KOKKOS_INLINE_FUNCTION bool contains(double x, double y, double) const {
            return Kokkos::abs(fromMiddle(x + 2 * y, middle_m)) < HALF_WIDTH;
        }
    };

    /** @brief The standing wave along the tangent \f$(-2,1,0)/\sqrt5\f$.
     * @details One period in u has length \f$1/\sqrt5\f$ along the normal. Thus the
     * angular frequency of StandingWave becomes \f$\sqrt5\,k\f$ and the curl gives
     * \f$B_z=\sqrt5\,S'(\xi)\cos(\sqrt5\,kt)\f$ [chew2014generalizedgauge, Eq. (5)].
     *
     * Sampling the tangential potential need not give a discrete gauge residual of zero.
     * In the periodic box without current the curl C of the O1-VS vector equation gives
     * \f$\delta_{tt}(CA)=-CM^{-1}C^T(CA)\f$ with the centered time difference,
     * since \f$LA-GD^-A=-KA\f$ and \f$CG=0\f$. Here \f$K=C^TC\f$ is the matrix K
     * of O1VSUpdate::maxStableTimeStep().
     * Thus the curl at a fixed step is independent of the gauge coefficient and of the
     * initial scalar potential. We set the scalar potential to zero.
     */
    struct TiltedWave {
        StandingWave profile_m;
        double normalLength_m = std::sqrt(5.0);

        KOKKOS_INLINE_FUNCTION double operator()(double x, double y, double, double t,
                                                 unsigned component) const {
            if (component != 1 && component != 2)
                return 0;
            const double xi      = fromMiddle(x + 2 * y, profile_m.middle_m);
            const double tangent = (component == 1 ? -2 : 1) / normalLength_m;
            return tangent * profile_m.shape(xi) * Kokkos::cos(normalLength_m * profile_m.k_m * t);
        }

        KOKKOS_INLINE_FUNCTION double magnetic(double xi, double t) const {
            return normalLength_m * profile_m.slope(xi)
                   * Kokkos::cos(normalLength_m * profile_m.k_m * t);
        }
    };
    static_assert(FieldComponentSampler<TiltedWave>);

    /// Absolute error or exact magnitude at a z-directed cell edge.
    struct MagneticError {
        EMFieldsType::view_type::const_type field_m;
        TiltedWave wave_m;
        ippl::Vector<int, 3> first_m;
        int ghost_m;
        ippl::Vector<double, 3> origin_m, spacing_m;
        Kokkos::Array<double, 3> offset_m;
        double time_m;
        bool reference_m = false;

        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            // The distance restriction excludes large local errors, never a nonfinite field.
            const double value = field_m(i, j, k)[2];
            if (!reference_m && !Kokkos::isfinite(value))
                return value;
            const double x =
                origin_m[0] + (i + first_m[0] - ghost_m + .5 + offset_m[0]) * spacing_m[0];
            const double y =
                origin_m[1] + (j + first_m[1] - ghost_m + .5 + offset_m[1]) * spacing_m[1];
            const double xi = fromMiddle(x + 2 * y, wave_m.profile_m.middle_m);
            if (Kokkos::abs(Kokkos::abs(xi) - HALF_WIDTH) < 1. / 16)
                return 0;
            const double exact = wave_m.magnetic(xi, time_m);
            return Kokkos::abs(reference_m ? exact : value - exact);
        }
    };

    /// Relative maximum error at the position and time of the reconstructed magnetic field.
    double waveError(Solver& solver, const TiltedWave& wave) {
        const auto& level = solver.magneticField();
        MagneticError error{level.getView(),
                            wave,
                            level.getLayout().getLocalNDIndex().first(),
                            level.getNghost(),
                            level.get_mesh().getOrigin(),
                            level.get_mesh().getMeshSpacing(),
                            solver.levelContract().positionOffset(Quantity::Magnetic, 2),
                            solver.labelTime(Quantity::Magnetic, solver.completedSolves())};
        const double largest = coreTest::globalMaximum(level, coreTest::localMaximum(level, error));
        error.reference_m    = true;
        const double scale   = coreTest::globalMaximum(level, coreTest::localMaximum(level, error));
        return largest / scale;
    }

    /// Both stacks use the same material values, source-free update and time-step policy.
    template <SmoothingTreatment Treatment, class Geometry, FieldComponentSampler Wave>
    double stackError(ChDRFieldContainer& fields, Geometry geometry, const Wave& wave) {
        initializeFieldStorage(fields);
        const material::TwoMaterialMap<Geometry> plate{geometry, INDEX * INDEX, 1.0};
        const material::MaterialOwner owner(fields.getMesh(), fields.getFL(), plate,
                                            material::Smoothing<Treatment>{});
        Solver solver(fields.getJ(), fields.getE(), fields.getB(), EBReconstructionConvention::R2,
                      SpatialDiscretization::Staggered, owner, {MaterialFormulation::O1VS, 1});
        solver.setSafetyFactor(0.98);
        loadHistory(solver, wave);
        const int steps = std::lround(2 / solver.getDt());
        for (int step = 0; step < steps; ++step)
            solver.solve();
        const double error = waveError(solver, wave);
        EXPECT_TRUE(std::isfinite(error)) << material::smoothingTreatmentName(Treatment);
        return error;
    }

    /// Maximum error of the aligned wave on n cells along x.
    template <SmoothingTreatment Treatment>
    double errorAfterEvolution(int n) {
        auto fields            = makeBoxFieldContainer({n, 2, 2}, {1, 3.0 / n, 1.5 / n});
        const double lowerSide = 0.25 + 0.3 / n;
        const material::PlanarSlab plate{0, lowerSide, lowerSide + WIDTH};
        return stackError<Treatment>(fields, plate, StandingWave(lowerSide));
    }

    TEST(PlateStack, DiagonalIsSecondOrder) {
        const double coarse        = errorAfterEvolution<SmoothingTreatment::Diagonal>(32);
        const double fine          = errorAfterEvolution<SmoothingTreatment::Diagonal>(64);
        const double coarseControl = errorAfterEvolution<SmoothingTreatment::Disabled>(32);
        const double fineControl   = errorAfterEvolution<SmoothingTreatment::Disabled>(64);
        EXPECT_NEAR(std::log2(coarse / fine), 2.0, 0.1);
        EXPECT_LT(std::log2(coarseControl / fineControl), 1.5);
        EXPECT_LT(coarse, coarseControl);
        EXPECT_LT(fine, fineControl);
    }

    /// Maximum relative error of the tilted wave on n cells along each of x and y.
    template <SmoothingTreatment Treatment>
    double tiltedError(int n) {
        auto fields = makeBoxFieldContainer({n, n, 2}, {1, 1.5, 1.5 / n});
        const TiltedWave wave{StandingWave(0.25 + 0.3 / n)};
        const double error =
            stackError<Treatment>(fields, TiltedPlates{wave.profile_m.middle_m}, wave);
        if (ippl::Comm->rank() == 0)
            std::printf("Tilted stack, %s, N = %d, relative error of B_z %.17g\n",
                        material::smoothingTreatmentName(Treatment), n, error);
        return error;
    }

    /// Two errors at the same fractional offset of the plates.
    struct TiltedErrors {
        const char* treatment_m;
        double coarse_m, fine_m;
        double order() const { return std::log2(coarse_m / fine_m); }
    };

    template <SmoothingTreatment Treatment>
    TiltedErrors tiltedErrors() {
        return {material::smoothingTreatmentName(Treatment), tiltedError<Treatment>(64),
                tiltedError<Treatment>(128)};
    }

    TEST(PlateStack, TwoColorTilted) {
        const auto coupled = tiltedErrors<SmoothingTreatment::TwoColor>();
        EXPECT_GE(coupled.order(), 1.7);
        for (const auto& other : {tiltedErrors<SmoothingTreatment::Diagonal>(),
                                  tiltedErrors<SmoothingTreatment::Disabled>()}) {
            SCOPED_TRACE(other.treatment_m);
            EXPECT_LE(other.order(), 1.4);
            EXPECT_LT(coupled.coarse_m, other.coarse_m);
            EXPECT_LT(coupled.fine_m, other.fine_m);
        }
    }
}  // namespace
