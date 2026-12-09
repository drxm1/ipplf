/** @file test_spectral_flux.cpp
 * @brief Spectral flux of sampled lattice plane waves, without and with the solver.
 * @details SpectralFlux is the test suite of opt-in/diagnostics/SpectralFlux.h. With the
 * tangential axes \f$a\f$, \f$b\f$ of the normal \f$d\f$, the orientation \f$s\f$ and the area
 * \f$A\f$ of the rectangle \f$R\f$, the tests check:
 * - HostPlaneWave: hand-made records hold
 *   \f$\hat F_{c,\mathbf r}=F_{0,c}e^{i\mathbf k\cdot\mathbf x_{\mathbf r}}\f$ at the position of
 *   every sample, with free complex amplitudes, all three components of \f$\mathbf k\f$ nonzero and
 *   whole tangential periods over \f$R\f$. For the three normals and both orientations of the
 *   staggered reading the terms equal
 *   \f$\Phi_S^{(1)}=2sA\cos(k_dh_d/2)\,\mathrm{Re}(E_{0,a}B^*_{0,b})\f$ and
 *   \f$\Phi_S^{(2)}=-2sA\cos(k_dh_d/2)\,\mathrm{Re}(E_{0,b}B^*_{0,a})\f$ at two frequencies.
 *   The channel order of the records differs from that of fluxProbeChannels() and holds the
 *   normal E as well. The negative orientations list the cells in reverse order. The electric
 *   amplitude of one layer alone would give \f$\mathrm{Re}(E_{0,a}B^*_{0,b}e^{\mp ik_dh_d/2})\f$,
 *   so a missing mean is detected.
 * - HostRefusals: differing half-step labels, a missing channel, a missing layer, other
 *   component positions and the collocated reading (in the record and in fluxProbeBox()) throw
 *   std::invalid_argument.
 * - Subtract: subtract() gives the difference of the values and refuses records with other
 *   frequencies or another cell order.
 * - SolverPlaneWave: an O1-VS solver (R2, staggered, \f$\varepsilon_r=2.13\f$) evolves the
 *   lattice plane wave \f$\mathbf A=\mathbf A_0\cos(\mathbf k\cdot\mathbf x-\omega t)\f$ with
 *   \f$\phi=0\f$ in a periodic box of 8 by 6 by 10 cells, split along x. With
 *   \f$K_c=(2/h_c)\sin(k_ch_c/2)\f$, \f$\mathbf K\cdot\mathbf A_0=0\f$ and the time step
 *   \f$\Delta t=(2\sqrt{\varepsilon_r}/\lvert\mathbf K\rvert)\sin(\pi/N_p)\f$, one period is
 *   \f$N_p=16\f$ steps. A rectangle gate of \f$N=2N_p\f$ steps gives at \f$\nu_0=1/N_p\f$
 *   \f[\Phi_S^{(1)}=\frac{s}{2}T^2A\Omega\cos\frac{k_dh_d}{2}\cos\frac{\omega\Delta t}{2}
 *      A_{0,a}(\mathbf K\times\mathbf A_0)_b,\qquad
 *      \Phi_S^{(2)}=-\frac{s}{2}T^2A\Omega\cos\frac{k_dh_d}{2}\cos\frac{\omega\Delta t}{2}
 *      A_{0,b}(\mathbf K\times\mathbf A_0)_a,\f]
 *   with \f$T=N\Delta t\f$ and \f$\Omega=(2/\Delta t)\sin(\omega\Delta t/2)\f$, on three full
 *   cross-sections, one per normal. At \f$\nu=3/N\f$ the flux is zero. On two ranks the two layers
 *   of the surface normal to x lie on different ranks.
 *
 * Derivation of the solver values (deduction): the discrete time difference gives
 * \f$\hat{\mathbf E}=i\Omega\mathbf A_0\f$ at the time \f$(n-1/2)\Delta t\f$, the forward curl
 * gives \f$i\mathbf K\times\mathbf A_0\f$, and the R2 mean of two slots multiplies it by
 * \f$\cos(\omega\Delta t/2)\f$ [fallahi2020mithra20fullwavesimulation, Eqs. (3.50)-(3.52);
 * ryu2016potentialfdtd, Appendix A, Eqs. (19)-(24)]. The probe transform
 * [oskooi2010meep, Sec. 5.1, Eq. (6)] of a real field over whole periods at \f$\nu_0\f$ is
 * \f$T/2\f$ times the complex amplitude, and the gate sums of the other bin vanish. The mean over
 * two layers adds \f$\cos(k_dh_d/2)\f$. Insertion of the sampled wave into the leapfrog form of
 * the medium equations [chew2014generalizedgauge, Eqs. (11)-(13)] with the second differences of
 * the Standard stencil gives
 * \f$\varepsilon(2/\Delta t)^2\sin^2(\omega\Delta t/2)=\lvert\mathbf K\rvert^2\f$. The time step
 * solves this relation, so the solver evolves the sampled wave exactly up to rounding.
 *
 * Reference: exact lattice value; refusal.
 *
 * CTest: chdr.diagnostics.spectral-flux.serial and chdr.diagnostics.spectral-flux.mpi2.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

#include "core/base/SpatialDimension.h"
#include "core/material/MaterialOwner.h"
#include "core/solver/BoxSetup.h"
#include "core/solver/ChdrSolver.h"
#include "opt-in/diagnostics/SpectralFlux.h"
#include "tests/core/solver/accuracy/LorenzWave.h"

static_assert(
    chdr::SpatialDim == 3,
    "test_spectral_flux.cpp requires three spatial dimensions for its Cartesian implementation");

namespace {
    using namespace chdr;
    using namespace chdr::solver;
    using namespace chdr::diagnostics;
    using Complex       = std::complex<double>;
    constexpr double PI = Kokkos::numbers::pi_v<double>;

    /// Largest error of a host term divided by the sum of the magnitudes of its summands:
    /// 15 times the first measured 6.8e-15.
    constexpr double HOST_TOLERANCE = 1e-13;
    /// Largest relative error of a solver term at \f$\nu_0\f$: 8 times the first measured
    /// 1.3e-15 (one and two ranks).
    constexpr double SOLVER_TOLERANCE = 1e-14;
    /// Largest flux at the empty bin divided by the sums of the magnitudes at \f$\nu_0\f$: 90
    /// times the first measured 1.1e-30. The value is the product of two amplitudes of rounding
    /// size, so its rounding varies more than that of the other two quantities.
    constexpr double EMPTY_BIN_TOLERANCE = 1e-28;

    const LevelContract STAGGERED{EBReconstructionConvention::R2, SpatialDiscretization::Staggered};
    const LevelContract COLLOCATED{EBReconstructionConvention::R2,
                                   SpatialDiscretization::Collocated};

    /// Mesh spacing of the hand-made records; all three differ.
    constexpr std::array<double, SpatialDim> SPACING{0.5, 0.75, 0.4};

    /// Tangential axes \f$a\f$ and \f$b\f$ of the normal axis, as in SpectralFlux.h.
    unsigned axisA(unsigned normal) {
        return (normal + 1) % SpatialDim;
    }
    unsigned axisB(unsigned normal) {
        return (normal + 2) % SpatialDim;
    }

    /// Layer 2 and the rectangle of 4 by 5 cells from the index pair (1, 3).
    FluxSurface hostSurface(unsigned normal, int orientation) {
        return {normal, orientation, 2, {1, 3}, {4, 7}};
    }

    /// One period over the rectangle along a, two along b, and \f$k_dh_d=0.9\f$.
    std::array<double, SpatialDim> hostWaveNumber(unsigned normal) {
        std::array<double, SpatialDim> k{};
        k[normal]        = 0.9 / SPACING[normal];
        k[axisA(normal)] = 2 * PI / (4 * SPACING[axisA(normal)]);
        k[axisB(normal)] = 2 * 2 * PI / (5 * SPACING[axisB(normal)]);
        return k;
    }

    /** @brief Free amplitudes \f$E_{0,a}\f$, \f$E_{0,b}\f$, \f$B_{0,a}\f$, \f$B_{0,b}\f$ per
     * frequency index. The normal E gets a large amplitude, so that its use is visible.
     */
    Complex hostAmplitude(ProbeChannel channel, unsigned normal, std::size_t frequency) {
        static const Complex TABLE[2][4] = {{{0.7, -0.4}, {-0.3, 0.9}, {0.5, 0.25}, {-0.6, 0.35}},
                                            {{1.1, 0.2}, {0.4, -0.8}, {-0.9, 0.6}, {0.3, 1.2}}};
        if (channel.component_m == normal)
            return {10.0, -7.0};
        const unsigned slot = (channel.quantity_m == Quantity::Magnetic ? 2 : 0)
                              + (channel.component_m == axisA(normal) ? 0 : 1);
        return TABLE[frequency][slot];
    }

    /// Channels in an order other than that of fluxProbeChannels(), with the normal E added.
    std::vector<ProbeChannel> hostChannels(unsigned normal) {
        return {{Quantity::Magnetic, axisB(normal)},
                {Quantity::Electric, normal},
                {Quantity::Electric, axisB(normal)},
                {Quantity::Magnetic, axisA(normal)},
                {Quantity::Electric, axisA(normal)}};
    }

    /// Cells of the box in x, y, z order with z contiguous, or in the reverse order.
    std::vector<std::array<int, SpatialDim>> boxCells(const ProbeBox& box, bool reversed) {
        std::vector<std::array<int, SpatialDim>> cells;
        for (int i = box.first_m[0]; i <= box.last_m[0]; ++i)
            for (int j = box.first_m[1]; j <= box.last_m[1]; ++j)
                for (int k = box.first_m[2]; k <= box.last_m[2]; ++k)
                    cells.push_back({i, j, k});
        if (reversed)
            std::reverse(cells.begin(), cells.end());
        return cells;
    }

    /// Metadata of a hand-made record: labels and offsets of the contract, two frequencies.
    ProbeRecord hostMetadata(const LevelContract& contract, unsigned normal) {
        ProbeRecord record;
        record.dt_m          = 0.1;
        record.samples_m     = 64;
        record.levels_m      = contract;
        record.spacing_m     = SPACING;
        record.frequencies_m = {0.05, 0.2};
        for (const auto channel : hostChannels(normal))
            record.channels_m.push_back(
                {channel, contract.halfStepLabel(channel.quantity_m),
                 contract.positionOffset(channel.quantity_m, channel.component_m)});
        return record;
    }

    /// \f$F_{0,c}e^{i\mathbf k\cdot\mathbf x}\f$ at the position of the channel in the cell.
    Complex sampledAmplitude(const ProbeRecord& record, std::size_t cell, std::size_t channel,
                             std::size_t frequency, unsigned normal) {
        const auto& resolved = record.channels_m[channel];
        const auto k         = hostWaveNumber(normal);
        double phase         = 0;
        for (unsigned d = 0; d < SpatialDim; ++d)
            phase += k[d] * (record.indices_m[cell][d] + 0.5 + resolved.offset_m[d])
                     * record.spacing_m[d];
        return hostAmplitude(resolved.channel_m, normal, frequency) * std::polar(1.0, phase);
    }

    /// A record of the box that fluxProbeBox() gives, filled with the sampled amplitudes.
    ProbeRecord hostRecord(const LevelContract& contract, const FluxSurface& surface,
                           bool reversed) {
        auto record      = hostMetadata(contract, surface.normal_m);
        record.indices_m = boxCells(fluxProbeBox(surface, contract), reversed);
        for (std::size_t cell = 0; cell < record.indices_m.size(); ++cell)
            for (std::size_t c = 0; c < record.channels_m.size(); ++c)
                for (std::size_t f = 0; f < record.frequencies_m.size(); ++f) {
                    const auto value = sampledAmplitude(record, cell, c, f, surface.normal_m);
                    record.values_m.push_back(value.real());
                    record.values_m.push_back(value.imag());
                }
        return record;
    }

    /// Expected terms of HostPlaneWave. The mean over two layers gives the factor
    /// \f$\cos(k_dh_d/2)\f$ with \f$k_dh_d=0.9\f$ of hostWaveNumber().
    std::array<double, 2> hostExpected(const FluxSurface& surface, std::size_t frequency) {
        const unsigned d = surface.normal_m, a = axisA(d), b = axisB(d);
        const double area    = 4 * SPACING[a] * 5 * SPACING[b];
        const auto amplitude = [&](Quantity quantity, unsigned component) {
            return hostAmplitude({quantity, component}, d, frequency);
        };
        const double scale = 2 * surface.orientation_m * area * std::cos(0.45);
        const Complex first =
            amplitude(Quantity::Electric, a) * std::conj(amplitude(Quantity::Magnetic, b));
        const Complex second =
            amplitude(Quantity::Electric, b) * std::conj(amplitude(Quantity::Magnetic, a));
        return {scale * first.real(), -scale * second.real()};
    }

    /// Return the largest error of both terms over the frequencies, relative to the absolute sum.
    double hostError(const ProbeRecord& record, const FluxSurface& surface) {
        const auto spectrum = spectralFlux(record, surface);
        double error        = 0;
        for (std::size_t f = 0; f < record.frequencies_m.size(); ++f) {
            const auto expected = hostExpected(surface, f);
            const auto& terms   = spectrum.terms_m[f];
            const double first =
                std::abs(terms.firstTerm_m - expected[0]) / terms.firstTermAbsoluteSum_m;
            const double second =
                std::abs(terms.secondTerm_m - expected[1]) / terms.secondTermAbsoluteSum_m;
            error = std::max({error, first, second});
        }
        return error;
    }

    /// Three normals, both orientations and two frequencies in the staggered reading; error
    /// within 1e-13 of the absolute sum of each term.
    TEST(SpectralFlux, HostPlaneWave) {
        double error = 0;
        for (unsigned normal = 0; normal < SpatialDim; ++normal)
            for (int orientation : {1, -1}) {
                const auto surface = hostSurface(normal, orientation);
                const auto record  = hostRecord(STAGGERED, surface, orientation < 0);
                error              = std::max(error, hostError(record, surface));
            }
        std::cout << "spectral_flux host max_error/absolute_sum=" << std::setprecision(3) << error
                  << '\n';
        EXPECT_LE(error, HOST_TOLERANCE);
    }

    /// A magnetic label of R1, a missing \f$E_a\f$, a missing layer \f$i_S+2\f$, an \f$E_a\f$
    /// in the plane of \f$B_b\f$ and the collocated positions of all channels throw
    /// std::invalid_argument, and so does fluxProbeBox() for the collocated contract.
    TEST(SpectralFlux, HostRefusals) {
        const auto surface = hostSurface(0, 1);
        const auto record  = hostRecord(STAGGERED, surface, false);
        // Channel 0 is B_z = B_b and channel 4 is E_y = E_a (hostChannels for the normal x).
        std::vector<ProbeRecord> refused(4, record);
        refused[0].channels_m[0].halfStepLabel_m       = HalfStepOffset{0};
        refused[1].channels_m[4].channel_m.component_m = 0;
        refused[2].channels_m[4].offset_m[0]           = 0.5;
        for (auto& channel : refused[3].channels_m)
            channel.offset_m = COLLOCATED.positionOffset(channel.channel_m.quantity_m,
                                                         channel.channel_m.component_m);
        for (const auto& changed : refused)
            EXPECT_THROW(spectralFlux(changed, surface), std::invalid_argument);
        EXPECT_THROW(fluxProbeBox(surface, COLLOCATED), std::invalid_argument);
        auto beyond = surface;
        ++beyond.layer_m;
        EXPECT_THROW(spectralFlux(record, beyond), std::invalid_argument);
    }

    /// The difference equals the values subtracted one by one; other frequencies and another
    /// cell order throw std::invalid_argument.
    TEST(SpectralFlux, Subtract) {
        const auto record = hostRecord(STAGGERED, hostSurface(2, 1), false);
        auto other        = record;
        for (auto& value : other.values_m)
            value *= -0.375;
        auto difference = record;
        subtract(difference, other);
        for (std::size_t n = 0; n < record.values_m.size(); ++n)
            EXPECT_EQ(difference.values_m[n], record.values_m[n] - other.values_m[n]);
        auto frequencies             = other;
        frequencies.frequencies_m[1] = 0.21;
        auto reordered               = other;
        std::reverse(reordered.indices_m.begin(), reordered.indices_m.end());
        EXPECT_THROW(subtract(difference, frequencies), std::invalid_argument);
        EXPECT_THROW(subtract(difference, reordered), std::invalid_argument);
    }

    using Solver = ChdrSolver<StandardSolverPeriodic>;
    using Probe  = SolverFourierProbe<Solver>;

    /// Periodic box of the solver test: 8 by 6 by 10 cells with the spacings 1, 1.3 and 0.8.
    constexpr std::array<int, SpatialDim> CELLS{8, 6, 10};
    constexpr std::array<double, SpatialDim> LENGTHS{8.0, 7.8, 8.0};
    constexpr double EPSILON       = 2.13;
    constexpr int STEPS_PER_PERIOD = 16;
    constexpr int GATE_STEPS       = 2 * STEPS_PER_PERIOD;

    /** @brief Full cross-sections normal to x (layer 3), y (layer 2) and z (layer 8).
     * @details A split of the 8 cells along x on two ranks puts the layers 3 and 4 on different
     * ranks; checkSeam() confirms it. Layer 8 is the last layer along z with room for
     * \f$i_S+1\f$.
     */
    std::array<FluxSurface, SpatialDim> solverSurfaces() {
        return {{{0, 1, 3, {0, 0}, {5, 9}}, {1, -1, 2, {0, 0}, {9, 7}}, {2, 1, 8, {0, 0}, {7, 5}}}};
    }

    /// The line \f$\nu_0=1/N_p\f$ and the empty bin \f$3/N\f$ of the gate.
    std::vector<double> solverFrequencies() {
        return {1.0 / STEPS_PER_PERIOD, 3.0 / GATE_STEPS};
    }

    /// Lattice plane wave: one period along each axis, \f$\mathbf A_0=\mathbf K\times\mathbf w\f$.
    struct LatticeWave {
        ippl::Vector<double, SpatialDim> waveNumber_m, lattice_m, amplitude_m;
        double dt_m, omega_m;
    };

    LatticeWave latticeWave(const ippl::Vector<double, SpatialDim>& spacing) {
        LatticeWave wave;
        for (unsigned d = 0; d < SpatialDim; ++d) {
            wave.waveNumber_m[d] = 2 * PI / LENGTHS[d];
            wave.lattice_m[d]    = discreteWaveNumber(wave.waveNumber_m[d], spacing[d]);
        }
        wave.amplitude_m =
            crossProduct(wave.lattice_m, ippl::Vector<double, SpatialDim>(0.3, -0.8, 0.5));
        wave.dt_m = 2 * std::sqrt(EPSILON) * std::sin(PI / STEPS_PER_PERIOD)
                    / std::sqrt(dotProduct(wave.lattice_m, wave.lattice_m));
        wave.omega_m = 2 * PI / (STEPS_PER_PERIOD * wave.dt_m);
        return wave;
    }

    /// LorenzWave with the medium permittivity and zero scalar amplitudes samples
    /// \f$\mathbf A_0\cos(\mathbf k\cdot\mathbf x-\omega t)\f$ and \f$\phi=0\f$.
    LorenzWave potentialSampler(const LatticeWave& wave) {
        LorenzWave potential{wave.waveNumber_m, wave.amplitude_m,
                             ippl::Vector<double, SpatialDim>(0.0), wave.omega_m, 0.0};
        potential.epsilon_m = EPSILON;
        potential.requirePeriodic(LENGTHS);
        return potential;
    }

    /// O1-VS with \f$\alpha=1\f$, R2 and the staggered reading in the homogeneous medium.
    std::unique_ptr<Solver> makeSolver(ChDRFieldContainer& fields) {
        const double epsilon = EPSILON;
        const material::MaterialOwner owner(
            fields.getMesh(), fields.getFL(),
            KOKKOS_LAMBDA(material::CellIndex, material::Position, bool& marked) {
                marked = false;
                return epsilon;
            });
        return std::make_unique<Solver>(fields.getJ(), fields.getE(), fields.getB(),
                                        EBReconstructionConvention::R2,
                                        SpatialDiscretization::Staggered, owner,
                                        FormulationParameters{MaterialFormulation::O1VS, 1});
    }

    /// One probe per surface, with the box and channels from the solver's LevelContract.
    std::vector<std::unique_ptr<Probe>> makeProbes(Solver& solver) {
        std::vector<std::unique_ptr<Probe>> probes;
        for (const auto& surface : solverSurfaces())
            probes.push_back(std::make_unique<Probe>(
                solver, fluxProbeBox(surface, solver.levelContract()), fluxProbeChannels(surface),
                solverFrequencies(), 0, GATE_STEPS));
        return probes;
    }

    /// Sample every probe at the completed-solve counts 0 to N - 1.
    void runGate(Solver& solver, std::vector<std::unique_ptr<Probe>>& probes) {
        for (int step = 0; step < GATE_STEPS; ++step) {
            if (step > 0)
                solver.solve();
            for (auto& probe : probes)
                probe->sample();
        }
    }

    /// Rank that owns a global layer along x, the same value on every rank.
    int layerOwner(ChDRFieldContainer& fields, int layer) {
        const auto& local = fields.getFL().getLocalNDIndex();
        const int mine =
            local[0].first() <= layer && layer <= local[0].last() ? ippl::Comm->rank() : -1;
        int owner = -1;
        MPI_Allreduce(&mine, &owner, 1, MPI_INT, MPI_MAX, fields.getFL().comm);
        return owner;
    }

    /// On two or more ranks the layers \f$i_S\f$ and \f$i_S+1\f$ normal to x lie on two ranks.
    void checkSeam(ChDRFieldContainer& fields) {
        const int layer = solverSurfaces()[0].layer_m;
        const int lower = layerOwner(fields, layer), upper = layerOwner(fields, layer + 1);
        if (ippl::Comm->rank() == 0)
            std::cout << "spectral_flux solver owner(x=" << layer << ")=" << lower
                      << " owner(x=" << layer + 1 << ")=" << upper << '\n';
        if (ippl::Comm->size() > 1) {
            EXPECT_NE(lower, upper);
        }
    }

    /// Expected \f$\Phi_S^{(1)}\f$ and \f$\Phi_S^{(2)}\f$ at \f$\nu_0\f$, see the file comment.
    std::array<double, 2> solverExpected(const LatticeWave& wave, const FluxSurface& surface,
                                         const ippl::Vector<double, SpatialDim>& spacing) {
        const unsigned d = surface.normal_m, a = axisA(d), b = axisB(d);
        const double gate   = GATE_STEPS * wave.dt_m;
        const double half   = wave.omega_m * wave.dt_m / 2;
        const double omega  = 2 / wave.dt_m * std::sin(half);
        const double common = surface.orientation_m * 0.5 * gate * gate * LENGTHS[a] * LENGTHS[b]
                              * omega * std::cos(wave.waveNumber_m[d] * spacing[d] / 2)
                              * std::cos(half);
        const auto curl = crossProduct(wave.lattice_m, wave.amplitude_m);
        return {common * wave.amplitude_m[a] * curl[b], -common * wave.amplitude_m[b] * curl[a]};
    }

    /// On rank zero, compare both terms at \f$\nu_0\f$ and the flux at the empty bin.
    void checkSolverFlux(const ProbeRecord& record, const FluxSurface& surface,
                         const LatticeWave& wave, const ippl::Vector<double, SpatialDim>& spacing) {
        if (ippl::Comm->rank() != 0)
            return;
        const auto spectrum = spectralFlux(record, surface);
        const auto expected = solverExpected(wave, surface, spacing);
        const auto &line = spectrum.terms_m[0], &empty = spectrum.terms_m[1];
        const double first  = std::abs(line.firstTerm_m - expected[0]) / std::abs(expected[0]);
        const double second = std::abs(line.secondTerm_m - expected[1]) / std::abs(expected[1]);
        const double zero   = (std::abs(empty.firstTerm_m) + std::abs(empty.secondTerm_m))
                            / (line.firstTermAbsoluteSum_m + line.secondTermAbsoluteSum_m);
        std::cout << "spectral_flux solver normal=" << surface.normal_m << std::setprecision(3)
                  << " first_relative_error=" << first << " second_relative_error=" << second
                  << " empty_bin/absolute_sum=" << zero << '\n';
        EXPECT_LE(first, SOLVER_TOLERANCE);
        EXPECT_LE(second, SOLVER_TOLERANCE);
        EXPECT_LE(zero, EMPTY_BIN_TOLERANCE);
    }

    /// O1-VS solver, two periods of the lattice plane wave, three surfaces; both terms within
    /// 1e-14 of the expected value and the empty bin below 1e-28 of the absolute sums.
    TEST(SpectralFlux, SolverPlaneWave) {
        auto fields = makeBoxFieldContainer(CELLS, LENGTHS, 0);
        initializeFieldStorage(fields);
        auto solver        = makeSolver(fields);
        const auto spacing = fields.getMesh().getMeshSpacing();
        const auto wave    = latticeWave(spacing);
        solver->setTimeStepUnchecked(wave.dt_m);
        ASSERT_LT(wave.dt_m, solver->maxStableTimeStep());
        loadHistory(*solver, potentialSampler(wave));
        fields.getJ() = 0;
        auto probes   = makeProbes(*solver);
        runGate(*solver, probes);
        checkSeam(fields);
        const auto surfaces = solverSurfaces();
        for (unsigned s = 0; s < surfaces.size(); ++s)
            checkSolverFlux(probes[s]->gather(), surfaces[s], wave, spacing);
    }
}  // namespace
