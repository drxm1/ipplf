/** @file test_plate_stack.cpp
 * @brief Convergence of a standing wave in a periodic stack of dielectric plates.
 * @details The electric field is parallel to the plates and depends on x only. The box has the
 * length one in x and N x 2 x 2 cells of the widths (1, 3/2, 3/4)/N. It holds one plate of the
 * width 3/8 and the permittivity 4 in vacuum. For every N the plate is translated so that both of
 * its sides lie at 0.3 of a cell. The box is periodic in x, so the translation does not change the
 * wave. Its exact values are loaded at both start levels. After about two time units at 0.98 of
 * ChdrSolver::maxStableTimeStep(), \f$A_y\f$ is compared with the exact wave at the label of the
 * last solve.
 *
 * PlateStack.DiagonalIsSecondOrder: from N = 32 to 64 the maximum error falls with the order 2 to
 * within 0.1 for Diagonal and with an order less than 1.5 for Disabled. For both N the error of
 * Diagonal is smaller than that of Disabled.
 *
 * This is a case in which the projected face permittivity is second order. It shows nothing about
 * a tilted interface, where the order of this law is one.
 *
 * CTest entries: chdr.solver.formulation.o1vs.serial and chdr.solver.formulation.o1vs.mpi2.
 */
#include <cmath>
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

        /// Component 2 is \f$A_y\f$; all others are zero.
        KOKKOS_INLINE_FUNCTION double operator()(double x, double, double, double t,
                                                 unsigned component) const {
            if (component != 2)
                return 0;
            const double turns = x - middle_m, xi = turns - Kokkos::round(turns);
            const double shape = Kokkos::abs(xi) < HALF_WIDTH
                                     ? Kokkos::sin(INDEX * k_m * xi)
                                     : outside_m * Kokkos::sin(k_m * (xi - (xi > 0 ? 0.5 : -0.5)));
            return shape * Kokkos::cos(k_m * t);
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

    /// Maximum error after about two time units on n cells along x.
    template <SmoothingTreatment Treatment>
    double errorAfterEvolution(int n) {
        auto fields = makeBoxFieldContainer({n, 2, 2}, {1, 3.0 / n, 1.5 / n});
        initializeFieldStorage(fields);
        const double lowerSide = 0.25 + 0.3 / n;
        const material::TwoMaterialMap<material::PlanarSlab> plate{
            material::PlanarSlab{0, lowerSide, lowerSide + WIDTH}, INDEX * INDEX, 1.0};
        const material::MaterialOwner owner(fields.getMesh(), fields.getFL(), plate,
                                            material::Smoothing<Treatment>{});
        Solver solver(fields.getJ(), fields.getE(), fields.getB(), EBReconstructionConvention::R2,
                      SpatialDiscretization::Staggered, owner, {MaterialFormulation::O1VS, 1});
        solver.setSafetyFactor(0.98);
        const StandingWave wave(lowerSide);
        loadHistory(solver, wave);
        fields.getJ()   = 0.0;
        const int steps = std::lround(2 / solver.getDt());
        for (int step = 0; step < steps; ++step)
            solver.solve();
        AJFourFieldsType exact(fields.getMesh(), fields.getFL());
        const double time = solver.labelTime(Quantity::VectorPotential, steps);
        writeSamples(exact, wave, {time, time, time, time}, solver.levelContract());
        const ModeError error{solver.A_n.getView(), exact.getView()};
        return coreTest::globalMaximum(solver.A_n, coreTest::localMaximum(solver.A_n, error));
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
}  // namespace
