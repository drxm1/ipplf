/** @file test_rigid_charge.cpp
 * @brief Continuity, values and refusals of source::RigidChargeAlongZ.
 * @details The box has 4 by 4 by 16 cells of the width 0.5 and is periodic in all directions.
 * The vacuum solver uses the staggered placement, R2 and the safety factor 0.9.
 * ContinuityAtRounding uses a charge that is not Gaussian and not separable along z, moving with
 * \f$\beta = 0.6\f$. For the source indices 1, 26, 27, 2000 and \f$10^6\f$, the continuity
 * residual of opt-in/diagnostics/Monitors::continuity between the indices k-1 and k must be
 * below \f$10^{-14}\f$ (ratio of the largest residual to the largest scale). Between the
 * indices 26 and 27 the shift \f$\beta t\f$ passes half the z period, where the reduction by
 * whole periods changes. At the index \f$10^6\f$, \f$\beta t\f$ is about \f$1.6\cdot10^5\f$.
 * Measured on 2026-12-01: at most \f$6.7\cdot10^{-16}\f$. Without the reduction by whole
 * periods the ratio was \f$5.4\cdot10^{-12}\f$ at the index \f$10^6\f$; with face times
 * \f$t \pm h_t/2\f$ instead of \f$(k \pm 1/2)h_t\f$ it was \f$1.8\cdot10^{-14}\f$ at the
 * index 2000. UniformChargeValues checks the normalization: a uniform density 1.5
 * moving with \f$\beta = -0.4\f$ gives \f$\rho = 1.5\f$ and \f$J_z = -0.6\f$ in every cell
 * to \f$10^{-12}\f$, and \f$J_x = J_y = 0\f$. Refusals: the collocated placement, a solver
 * whose histories are not loaded, and \f$\beta = 1\f$ each throw std::invalid_argument.
 *
 * Reference: the integral form of the continuity equation; exact values of a uniform density.
 * CTest entries: chdr.source.unit.serial and chdr.source.unit.mpi2.
 */
#include <cmath>
#include <gtest/gtest.h>
#include <optional>

#include "core/simulation/ChDRSimulationManager.h"
#include "core/source/RigidChargeAlongZ.h"
#include "opt-in/diagnostics/Monitors.h"

namespace {
    using namespace chdr;
    using Simulation = simulation::ChDRSimulationManager<>;

    /// Vacuum everywhere.
    struct Vacuum {
        KOKKOS_INLINE_FUNCTION double operator()(material::CellIndex, material::Position,
                                                 bool& marked) const {
            marked = false;
            return 1.0;
        }
    };
    static_assert(material::PermittivitySampler<Vacuum>);

    /// Zero potentials; the test needs only a loaded history and therefore a final time step.
    struct ZeroPotential {
        KOKKOS_INLINE_FUNCTION double operator()(double, double, double, double, unsigned) const {
            return 0.0;
        }
    };
    static_assert(solver::FieldComponentSampler<ZeroPotential>);

    /** @brief A charge that is neither Gaussian nor a product of x, y and z factors.
     * @details The z part is the difference of the primitive \f$F(\zeta) = 0.2\zeta +
     * 0.3\sin(k\zeta) + 0.1\cos(2k\zeta + 0.3)\f$ with \f$k = 2\pi/8\f$, so Q is additive and
     * periodic with the z length 8 of the box. The transverse factor depends on the corners of
     * the cell column.
     */
    struct WavyCharge {
        KOKKOS_INLINE_FUNCTION double primitive(double zeta) const {
            const double wave = 2.0 * Kokkos::numbers::pi / 8.0;
            return 0.2 * zeta + 0.3 * Kokkos::sin(wave * zeta)
                   + 0.1 * Kokkos::cos(2.0 * wave * zeta + 0.3);
        }
        KOKKOS_INLINE_FUNCTION double operator()(double xLow, double xHigh, double yLow,
                                                 double yHigh, double zetaLow,
                                                 double zetaHigh) const {
            const double transverse =
                (xHigh - xLow) * (yHigh - yLow) * (1.0 + 0.2 * Kokkos::sin(xLow + 0.3 * yHigh));
            return transverse * (primitive(zetaHigh) - primitive(zetaLow));
        }
    };
    static_assert(source::RigidChargeModel<WavyCharge>);
    static_assert(solver::FieldComponentSampler<source::RigidChargeAlongZ<WavyCharge>>);

    /// A uniform density 1.5.
    struct UniformCharge {
        KOKKOS_INLINE_FUNCTION double operator()(double xLow, double xHigh, double yLow,
                                                 double yHigh, double zetaLow,
                                                 double zetaHigh) const {
            return 1.5 * (xHigh - xLow) * (yHigh - yLow) * (zetaHigh - zetaLow);
        }
    };
    static_assert(source::RigidChargeModel<UniformCharge>);

    const simulation::ChdrCartesianGridSettings BOX{{4, 4, 16}, {0.5, 0.5, 0.5}};

    /// Vacuum solver settings with the given spatial placement and the default R2 convention.
    simulation::ChdrSolverSettings vacuum(SpatialDiscretization spatial) {
        return {.spatial_m = spatial, .formulation_m = std::nullopt};
    }

    /// Continuity ratio of the sources of the indices index - 1 and index.
    template <class Source>
    double continuityRatio(Simulation& run, const Source& sample, long long index) {
        auto& current = run.solver().sourceField();
        AJFourFieldsType previous;
        previous.initialize(current.get_mesh(), current.getLayout());
        solver::writeSource(run.solver(), sample, index - 1);
        Kokkos::deep_copy(previous.getView(), current.getView());
        solver::writeSource(run.solver(), sample, index);
        return diagnostics::Monitors::continuity(current, previous, run.solver().getDt(), 1.0,
                                                 SpatialDiscretization::Staggered)
            .global_m;
    }

    TEST(RigidChargeAlongZ, ContinuityAtRounding) {
        Simulation run(BOX, Vacuum{}, vacuum(SpatialDiscretization::Staggered));
        run.load(ZeroPotential{});
        const auto sample = source::makeRigidChargeAlongZ(run.solver(), WavyCharge{}, 0.6);
        for (long long index : {1LL, 26LL, 27LL, 2000LL, 1000000LL})
            EXPECT_LT(continuityRatio(run, sample, index), 1e-14) << "source index " << index;
    }

    /// Largest deviation of the components of the source field from (rho, 0, 0, jz).
    double largestDeviation(AJFourFieldsType& field, double rho, double jz) {
        const auto view = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), field.getView());
        const auto local = field.getLayout().getLocalNDIndex();
        const double expected[4]{rho, 0.0, 0.0, jz};
        double deviation = 0.0;
        for (int i = 1; i <= static_cast<int>(local[0].length()); ++i)
            for (int j = 1; j <= static_cast<int>(local[1].length()); ++j)
                for (int k = 1; k <= static_cast<int>(local[2].length()); ++k)
                    for (unsigned c = 0; c < 4; ++c)
                        deviation = std::max(deviation, std::abs(view(i, j, k)[c] - expected[c]));
        return deviation;
    }

    TEST(RigidChargeAlongZ, UniformChargeValues) {
        Simulation run(BOX, Vacuum{}, vacuum(SpatialDiscretization::Staggered));
        run.load(ZeroPotential{});
        const auto sample = source::makeRigidChargeAlongZ(run.solver(), UniformCharge{}, -0.4);
        solver::writeSource(run.solver(), sample, 3);
        double deviation = largestDeviation(run.solver().sourceField(), 1.5, -0.6);
        MPI_Allreduce(MPI_IN_PLACE, &deviation, 1, MPI_DOUBLE, MPI_MAX,
                      run.solver().sourceField().getLayout().comm);
        EXPECT_LT(deviation, 1e-12);
    }

    TEST(RigidChargeAlongZ, Refusals) {
        Simulation collocated(BOX, Vacuum{}, vacuum(SpatialDiscretization::Collocated));
        collocated.load(ZeroPotential{});
        EXPECT_THROW(source::makeRigidChargeAlongZ(collocated.solver(), WavyCharge{}, 0.6),
                     std::invalid_argument);
        Simulation unloaded(BOX, Vacuum{}, vacuum(SpatialDiscretization::Staggered));
        EXPECT_THROW(source::makeRigidChargeAlongZ(unloaded.solver(), WavyCharge{}, 0.6),
                     std::invalid_argument);
        unloaded.load(ZeroPotential{});
        EXPECT_THROW(source::makeRigidChargeAlongZ(unloaded.solver(), WavyCharge{}, 1.0),
                     std::invalid_argument);
    }
}  // namespace
