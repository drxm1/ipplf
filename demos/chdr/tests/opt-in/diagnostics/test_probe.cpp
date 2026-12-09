/** @file test_probe.cpp
 * @brief Minimal closed-form and interface checks for the time-labelled Fourier probe.
 * @details Configuration: a periodic box of 8 by 8 by 16 cells with spacing 1/8,
 * decomposed along z, and the probe time step \f$\Delta t = 0.0625\f$. The tests check:
 * - the refusal of invalid boxes, channels, frequencies, gates and sample orders, with the
 *   named exception types (the R1 case with a nonzero \f$\Phi\f$ accepts any
 *   std::exception);
 * - FourierProbe::phase against an integer-arithmetic reference within
 *   \f$2 \times 10^{-15}\f$ at the half-step indices \f$2^{51}-7\f$ and \f$2^{52}-5\f$;
 * - the Hann weights against \f$\sin^2(\pi n/N)\f$ within \f$4 \times 10^{-16}\f$ for
 *   \f$N\f$ = 1, 2, 3, 5 and 4096, and the window sums: \f$N/2\f$ and \f$3N/8\f$ for
 *   \f$N \ge 3\f$, the exact sums 0, 0 for \f$N = 1\f$ and 1, 1 for \f$N = 2\f$;
 * - the refusal of a reported angular frequency that overflows;
 * - on two or more ranks, that a box without an owner makes gather() throw
 *   std::runtime_error on every rank;
 * - with a staggered R2 ChdrSolver and its own time step on the same box, that a current
 *   channel after the solve n holds the current that the test wrote before this solve, with
 *   the time label of that current, within \f$10^{-14}\f$ of the sum of the magnitudes of the
 *   terms, and that a current channel with a gate from step zero throws.
 * Reference: exact lattice value (integer phase reference, Hann closed form, the source
 * that the test wrote) and refusal.
 *
 * CTest: chdr.diagnostics.probe.serial (OwnershipFailureIsCollective skips) and
 * chdr.diagnostics.probe.mpi2.
 */
#include <complex>
#include <gtest/gtest.h>
#include <limits>
#include <utility>
#include <vector>

#include "core/base/SpatialDimension.h"
#include "core/solver/BoxSetup.h"
#include "core/solver/ChdrSolver.h"
#include "opt-in/diagnostics/FourierProbe.h"

static_assert(chdr::SpatialDim == 3,
              "test_probe.cpp requires three spatial dimensions for its Cartesian implementation");

namespace {
    using namespace chdr;
    using namespace chdr::solver;
    using namespace chdr::diagnostics;
    constexpr double PI = Kokkos::numbers::pi_v<double>;

    /// The periodic box of 8 by 8 by 16 cells with spacing 1/8, decomposed along z.
    ChDRFieldContainer probeGrid() {
        return makeBoxFieldContainer({8, 8, 16}, {1.0, 1.0, 2.0}, 2);
    }

    constexpr double DT = 0.0625;
    const ProbeBox POINT{{0, 0, 0}, {0, 0, 0}};
    const LevelContract R2{EBReconstructionConvention::R2}, R1{EBReconstructionConvention::R1};
    const ProbeChannel ELECTRIC{Quantity::Electric, 0};

    /// Keep the allocated field owner at its original address throughout each interface test.
    struct ProbeFixture {
        ChDRFieldContainer fields_m = probeGrid();
        ProbeFixture() { initializeFieldStorage(fields_m); }
        FourierProbe make(LevelContract levels, ProbeBox box, ProbeChannel channel,
                          double frequency, std::int64_t first, std::int64_t count,
                          bool phiIsZero = false) {
            return FourierProbe(fields_m.getE(), levels, DT, box, {channel}, {frequency}, first,
                                count, ProbeWindow::Rectangle, phiIsZero);
        }
        void sample(FourierProbe& probe, int step) {
            probe.sample(step, fields_m.getE(), fields_m.getB(), fields_m.getB(), fields_m.getJ(),
                         fields_m.getJ());
        }
    };

    void checkInvalidGeometryAndChannels(ProbeFixture& fixture) {
        EXPECT_THROW(fixture.make(R2, {{-1, 0, 0}, {0, 0, 0}}, ELECTRIC, 0.1, 0, 10),
                     std::invalid_argument);
        EXPECT_THROW(fixture.make(R2, {{0, 0, 0}, {8, 0, 0}}, ELECTRIC, 0.1, 0, 10),
                     std::invalid_argument);
        EXPECT_THROW(fixture.make(R2, POINT, {Quantity::Charge, 0}, 0.1, 0, 10),
                     std::invalid_argument);
        EXPECT_THROW(fixture.make(R2, POINT, {Quantity::Phi, 1}, 0.1, 0, 10),
                     std::invalid_argument);
        EXPECT_THROW(fixture.make(R2, POINT, {Quantity::Electric, SpatialDim}, 0.1, 0, 10),
                     std::invalid_argument);
        EXPECT_THROW(fixture.make(R1, POINT, ELECTRIC, 0.1, 0, 10), std::exception);
        EXPECT_NO_THROW(fixture.make(R1, POINT, ELECTRIC, 0.1, 0, 10, true));
    }

    void checkInvalidTimeGate(ProbeFixture& fixture) {
        for (double frequency : {0.0, 0.5, std::numeric_limits<double>::quiet_NaN()})
            EXPECT_THROW(fixture.make(R2, POINT, ELECTRIC, frequency, 0, 10),
                         std::invalid_argument);
        EXPECT_THROW(fixture.make(R2, POINT, ELECTRIC, 0.1, -1, 10), std::invalid_argument);
        EXPECT_THROW(fixture.make(R2, POINT, ELECTRIC, 0.1, 0, 0), std::invalid_argument);
    }

    /// Samples outside the gate are ignored; samples inside it must be complete and ordered.
    void checkGateSampling(ProbeFixture& fixture) {
        auto probe = fixture.make(R2, POINT, ELECTRIC, 0.1, 3, 2);
        EXPECT_THROW(probe.gather(), std::logic_error);
        EXPECT_NO_THROW(fixture.sample(probe, 0));
        EXPECT_THROW(fixture.sample(probe, 4), std::logic_error);
        fixture.sample(probe, 3);
        EXPECT_THROW(fixture.sample(probe, 3), std::logic_error);
        fixture.sample(probe, 4);
        EXPECT_NO_THROW(fixture.sample(probe, 5));
        EXPECT_NO_THROW(probe.gather());
    }

    /// Invalid boxes, channels, frequencies (0, 0.5, NaN) and gates throw
    /// std::invalid_argument; out-of-order samples inside the gate throw std::logic_error.
    TEST(FourierProbe, ValidatesConfiguration) {
        ProbeFixture fixture;
        checkInvalidGeometryAndChannels(fixture);
        checkInvalidTimeGate(fixture);
        checkGateSampling(fixture);
    }

    /** @brief Independent integer remainder for an exactly represented dyadic frequency.
     * @details Binary64 frequencies are integer multiples of powers of two. Repeated
     * modular doubling forms the exact product remainder without a floating product;
     * this is an integer-arithmetic reference for FourierProbe::phase's FMA correction.
     */
    double exactPhase(double frequency, std::uint64_t halfStep) {
        int exponent;
        const auto mantissa    = std::uint64_t(std::ldexp(std::frexp(frequency, &exponent), 53));
        const auto denominator = std::uint64_t{1} << (54 - exponent);
        std::uint64_t result = 0, term = mantissa;
        for (; halfStep; halfStep >>= 1, term = (2 * term) % denominator)
            if (halfStep & 1)
                result = (result + term) % denominator;
        const double cycles = double(result) / double(denominator);
        return 2 * PI * (cycles - std::nearbyint(cycles));
    }

    /// For three frequencies, the phase at half-step indices near \f$2^{51}\f$ and
    /// \f$2^{52}\f$ equals exactPhase() within 2e-15.
    TEST(FourierProbe, CorrectsLargeProductRounding) {
        for (double frequency : {0.1, 0.23456789, 0.499999999999})
            for (std::uint64_t step : {(std::uint64_t{1} << 51) - 7, (std::uint64_t{1} << 52) - 5})
                EXPECT_NEAR(FourierProbe::phase(frequency, step), exactPhase(frequency, step),
                            2e-15);
    }

    /** @brief Check Hann metadata independently of the recorded window choice.
     * @details The sine-square reference is a half-angle rewrite of
     * [heinzel2002SpectrumSpectralDensity, Eq. (17)]; sums follow Eqs. (19)-(20).
     */
    TEST(FourierProbe, HannWeightsAndSums) {
        ProbeFixture fixture;
        for (int count : {1, 2, 3, 5, 4096}) {
            FourierProbe probe(fixture.fields_m.getE(), R2, DT, POINT, {ELECTRIC}, {0.1}, 0, count,
                               ProbeWindow::Hann);
            EXPECT_EQ(probe.metadata().window_m, ProbeWindow::Hann);
            EXPECT_DOUBLE_EQ(probe.metadata().windowSum_m, count == 1 ? 0 : count / 2.0);
            EXPECT_DOUBLE_EQ(probe.metadata().windowSquareSum_m, count == 1   ? 0
                                                                 : count == 2 ? 1
                                                                              : 3 * count / 8.0);
            for (int sample = 0; sample < count; ++sample)
                EXPECT_NEAR(probe.weight(sample), std::pow(std::sin(PI * sample / count), 2),
                            4e-16);
        }
    }

    /// With \f$\Delta t\f$ the smallest subnormal double, the reported angular frequency
    /// \f$2\pi\cdot 0.25/\Delta t\f$ overflows; the constructor throws std::invalid_argument.
    TEST(FourierProbe, RejectsNonfiniteReportedFrequency) {
        ProbeFixture fixture;
        EXPECT_THROW(
            FourierProbe(fixture.fields_m.getE(), R2, std::numeric_limits<double>::denorm_min(),
                         POINT, {ELECTRIC}, {0.25}, 0, 1),
            std::invalid_argument);
    }

    /// Different per-rank boxes deliberately make one output index lack an owner. gather()
    /// throws std::runtime_error on every rank, and all ranks reach the next reduction.
    TEST(FourierProbe, OwnershipFailureIsCollective) {
        if (ippl::Comm->size() < 2)
            GTEST_SKIP() << "Ownership disagreement requires multiple ranks";
        ProbeFixture fixture;
        const auto& local = fixture.fields_m.getFL().getLocalNDIndex();
        const int outside = local[2].first() == 0 ? 15 : 0;
        auto probe = fixture.make(R2, {{0, 0, outside}, {0, 0, outside}}, ELECTRIC, 0.1, 0, 1);
        fixture.sample(probe, 0);
        EXPECT_THROW(probe.gather(), std::runtime_error);
        int reached = 1, ranks = 0;
        MPI_Allreduce(&reached, &ranks, 1, MPI_INT, MPI_SUM, fixture.fields_m.getFL().comm);
        EXPECT_EQ(ranks, ippl::Comm->size());
    }

    /// Zero charge density. The current component c at (x, y, z, t) is t + 2x + 3y + 5z + 7c,
    /// so a sample contains the time and the place at which writeSource() evaluated it.
    struct TimeStampCurrent {
        KOKKOS_INLINE_FUNCTION double operator()(double x, double y, double z, double t,
                                                 unsigned component) const {
            return component == 0 ? 0.0 : t + 2 * x + 3 * y + 5 * z + 7 * component;
        }
    };
    static_assert(FieldComponentSampler<TimeStampCurrent>);

    /// Zero potentials at both history levels.
    struct ZeroPotential {
        KOKKOS_INLINE_FUNCTION double operator()(double, double, double, double, unsigned) const {
            return 0.0;
        }
    };
    static_assert(FieldComponentSampler<ZeroPotential>);

    /** @brief Transform of one current channel, formed from the source times of the test.
     * @param sourceTime Time of the source that the last solve read, by completed-solve count.
     * @return The transform and the sum of the magnitudes of its terms.
     */
    std::pair<std::complex<double>, double> currentReference(
        const ProbeRecord& record, std::size_t cell, std::size_t channel, std::size_t frequency,
        const std::vector<double>& sourceTime) {
        const auto& place = record.coordinates_m[cell * record.channels_m.size() + channel];
        const unsigned sourceComponent = record.channels_m[channel].channel_m.component_m + 1;
        const double cycles            = record.frequencies_m[frequency] / record.dt_m;
        std::complex<double> sum       = 0.0;
        double magnitude               = 0.0;
        for (auto n = record.firstStep_m; n < record.firstStep_m + record.samples_m; ++n) {
            const double t = sourceTime[n];
            const double term =
                record.dt_m * TimeStampCurrent{}(place[0], place[1], place[2], t, sourceComponent);
            sum += term * std::polar(1.0, 2 * PI * cycles * t);
            magnitude += std::abs(term);
        }
        return {sum, magnitude};
    }

    /** @brief Compare every time label and every value of the record with the source times.
     * @details The label -2 is an independent entry of the time placement table: the
     * source for the solve after n - 1 completed solves is \f$J^{n-1}\f$ at \f$t_{n-1}\f$, two
     * half steps before the count n of the observation. It catches a wrong current label of
     * LevelContract, which would move the written times and the probe label together.
     */
    void checkCurrentRecord(const ProbeRecord& record, const std::vector<double>& sourceTime) {
        if (ippl::Comm->rank() != 0)
            return;
        for (const auto& channel : record.channels_m) {
            EXPECT_EQ(channel.halfStepLabel_m.count(), -2);
            for (auto n = record.firstStep_m; n < record.firstStep_m + record.samples_m; ++n)
                EXPECT_DOUBLE_EQ((n + 0.5 * channel.halfStepLabel_m.count()) * record.dt_m,
                                 sourceTime[n]);
        }
        for (std::size_t cell = 0; cell < record.indices_m.size(); ++cell)
            for (std::size_t c = 0; c < record.channels_m.size(); ++c)
                for (std::size_t f = 0; f < record.frequencies_m.size(); ++f) {
                    const auto [expected, magnitude] =
                        currentReference(record, cell, c, f, sourceTime);
                    EXPECT_LE(std::abs(record.value(cell, c, f) - expected), 1e-14 * magnitude);
                }
    }

    /// Before each of six solves the test writes the source index completedSolves(), as
    /// ChDRSimulationManager does, and the probe samples after the solve. A current channel
    /// with a gate from step 1, the first step with a written source, then holds the current
    /// that the last solve read, and its label gives the time at which writeSource() evaluated
    /// it. The check covers J_x and J_z on a column along z, which two ranks share. Tolerance:
    /// 1e-14 of the sum of the magnitudes of the terms. A current channel with a gate from step
    /// zero throws std::invalid_argument.
    TEST(FourierProbe, CurrentChannelReadsTheSourceOfTheLastSolve) {
        ProbeFixture fixture;
        auto& fields = fixture.fields_m;
        ChdrSolver<StandardSolverPeriodic> solver(fields.getJ(), fields.getE(), fields.getB(),
                                                  EBReconstructionConvention::R2,
                                                  SpatialDiscretization::Staggered);
        loadHistory(solver, ZeroPotential{});
        const ProbeBox column{{2, 3, 0}, {2, 3, 15}};
        const std::vector<ProbeChannel> currents{{Quantity::Current, 0}, {Quantity::Current, 2}};
        EXPECT_THROW(SolverFourierProbe(solver, column, currents, {0.1}, 0, 4),
                     std::invalid_argument);
        SolverFourierProbe probe(solver, column, currents, {0.1, 0.23}, 1, 5);
        std::vector<double> sourceTime(7, std::numeric_limits<double>::quiet_NaN());
        probe.sample();  // Step zero lies before the gate.
        for (int solve = 0; solve < 6; ++solve) {
            const auto index = solver.completedSolves();
            writeSource(solver, TimeStampCurrent{}, index);
            const double written = solver.labelTime(Quantity::Current, index);
            solver.solve();
            sourceTime[solver.completedSolves()] = written;
            probe.sample();
        }
        checkCurrentRecord(probe.gather(), sourceTime);
    }
}  // namespace
