/** @file SpectralFlux.h
 * @brief Spectral energy flux through a rectangle of cell faces, formed from one gathered
 * Fourier probe record.
 *
 * spectralFlux pairs the transformed tangential E and B amplitudes of a ProbeRecord in the same
 * way as the energy balance of the leapfrog scheme pairs the fields. subtract forms the difference
 * of two records, for example of a run with a structure and of a matched run without it. All
 * functions run on the host with the record that FourierProbe::gather() returns on communicator
 * rank zero. They contain no MPI call and no kernel.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <vector>

#include "core/base/LevelContract.h"
#include "core/base/SpatialDimension.h"
#include "opt-in/diagnostics/CompensatedSums.h"
#include "opt-in/diagnostics/FourierProbe.h"

static_assert(chdr::SpatialDim == 3,
              "SpectralFlux.h requires three spatial dimensions for its Cartesian implementation");

namespace chdr::diagnostics {

    /** @brief Rectangle of cells, one layer thick, that defines the surface of a flux.
     * @details normal_m is the normal axis \f$d\f$. The tangential axes are
     * \f$a=(d+1)\bmod 3\f$ and \f$b=(d+2)\bmod 3\f$, so that
     * \f$\mathbf e_a\times\mathbf e_b=\mathbf e_d\f$. The cells of the surface are
     * \f[\mathcal S=\{\mathbf i: i_d=i_S,\ (i_a,i_b)\in R\},\f]
     * with the global layer index \f$i_S\f$ (layer_m) and the inclusive rectangle \f$R\f$ of
     * global index pairs from first_m to last_m. Entry zero of both arrays is the index along
     * \f$a\f$, entry one the index along \f$b\f$. The surface \f$S\f$ is the set of the positive
     * cell faces normal to \f$d\f$ of these cells, in the staggered reading. The flux functions
     * refuse the collocated reading (fluxDetail::requireStaggered()). orientation_m is
     * \f$s=\pm1\f$: the flux along \f$s\,\mathbf e_d\f$ counts as positive.
     */
    struct FluxSurface {
        unsigned normal_m          = 0;
        int orientation_m          = 1;
        int layer_m                = 0;
        std::array<int, 2> first_m = {0, 0};
        std::array<int, 2> last_m  = {0, 0};
    };

    /** @brief The two terms of the spectral flux at one frequency and their cancellation scales.
     * @details firstTerm_m is \f$\Phi_S^{(1)}\f$ and secondTerm_m is \f$\Phi_S^{(2)}\f$, as
     * defined in spectralFlux(). firstTermAbsoluteSum_m and secondTermAbsoluteSum_m are the sums
     * of the magnitudes of the summands of each term. They give the scale of the cancellation in
     * each sum, which is large in a near field. They are not a flux.
     */
    struct FluxTerms {
        double firstTerm_m = 0, secondTerm_m = 0;
        double firstTermAbsoluteSum_m = 0, secondTermAbsoluteSum_m = 0;
        /// \f$\Phi_S=\Phi_S^{(1)}+\Phi_S^{(2)}\f$.
        double total() const { return firstTerm_m + secondTerm_m; }
    };

    /** @brief Spectral flux at every frequency of one record, and the summands on request.
     * @details terms_m holds one entry for each frequency of the record, in the order of the
     * record. summands_m is empty unless spectralFlux() was asked for the summands. Then it holds
     * the summands of \f$\Phi_S^{(1)}\f$ and \f$\Phi_S^{(2)}\f$ for each frequency and each cell
     * of \f$R\f$. The frequency is the outer index. The cells follow \f$i_a\f$, then \f$i_b\f$,
     * with \f$i_b\f$ contiguous. cellCount_m is the number \f$\lvert R\rvert\f$ of cells.
     */
    struct FluxSpectrum {
        std::vector<FluxTerms> terms_m;
        std::vector<std::array<double, 2>> summands_m;
        std::size_t cellCount_m = 0;
        /// Both summands of one cell of \f$R\f$ at one frequency index of the record.
        std::array<double, 2> summand(std::size_t frequency, std::size_t cell) const {
            return summands_m.at(frequency * cellCount_m + cell);
        }
    };

    namespace fluxDetail {
        using Offset = Kokkos::Array<double, SpatialDim>;
        /// Missing entry of the list of surface cells.
        constexpr std::size_t MISSING = std::numeric_limits<std::size_t>::max();
        /// Cell layers \f$i_S\f$ and \f$i_S+1\f$ along the normal that the flux reads.
        constexpr unsigned SURFACE_LAYERS = 2;

        /// Tangential axes \f$a\f$ and \f$b\f$ of the normal axis \f$d\f$, with
        /// \f$\mathbf e_a\times\mathbf e_b=\mathbf e_d\f$.
        inline std::array<unsigned, 2> tangentialAxes(unsigned normal) {
            return {(normal + 1) % SpatialDim, (normal + 2) % SpatialDim};
        }

        /// The paired channels in the order \f$E_a\f$, \f$B_b\f$, \f$E_b\f$, \f$B_a\f$.
        inline std::array<ProbeChannel, 4> pairedChannels(unsigned normal) {
            const auto [a, b] = tangentialAxes(normal);
            return {{{Quantity::Electric, a},
                     {Quantity::Magnetic, b},
                     {Quantity::Electric, b},
                     {Quantity::Magnetic, a}}};
        }

        /// Refuse a surface without a normal axis, an orientation of one sign, or cells.
        inline void validate(const FluxSurface& surface) {
            if (surface.normal_m >= SpatialDim
                || (surface.orientation_m != 1 && surface.orientation_m != -1)
                || surface.last_m[0] < surface.first_m[0] || surface.last_m[1] < surface.first_m[1])
                throw std::invalid_argument(
                    "Flux surface needs a normal axis, an orientation of +1 or -1 and cells");
        }

        /// Number \f$\lvert R\rvert\f$ of cells in the rectangle of a valid surface.
        inline std::size_t tangentialCount(const FluxSurface& surface) {
            return std::size_t(surface.last_m[0] - surface.first_m[0] + 1)
                   * std::size_t(surface.last_m[1] - surface.first_m[1] + 1);
        }

        /** @brief True for the staggered positions of one E-B pair of the flux.
         * @param electric Position offset of \f$E_a\f$ (or \f$E_b\f$) in mesh-spacing units.
         * @param magnetic Position offset of the paired \f$B_b\f$ (or \f$B_a\f$).
         * @param normal Normal axis \f$d\f$.
         * @details The tangential offsets agree, and the magnetic sample lies half a cell after
         * the electric sample along \f$+\mathbf e_d\f$. The electric samples of the layers
         * \f$i_S\f$ and \f$i_S+1\f$ then enclose the magnetic sample.
         */
        inline bool staggeredPair(const Offset& electric, const Offset& magnetic, unsigned normal) {
            for (unsigned axis : tangentialAxes(normal))
                if (electric[axis] != magnetic[axis])
                    return false;
            return magnetic[normal] - electric[normal] == 0.5;
        }

        /** @brief Refuse every component position except the staggered reading.
         * @param offsets Position offsets in the order of pairedChannels().
         * @param normal Normal axis \f$d\f$.
         * @details In the collocated reading no product of the E and B samples near the plane is
         * the energy flux of the update (deduction). The centered difference \f$D_c\f$ couples a
         * cell layer only with its two neighbours, so a summation by parts across the plane gives
         * products of E in one layer with B in the next layer. In addition, Ampère's law with the
         * centered curl does not hold, because the Laplacian of the update differs from
         * \f$D_c\cdot D_c\f$ (core/solver/README.md, section "Operators"). The energy balance of
         * a region therefore cannot close with E and B samples on its surface.
         * @throws std::invalid_argument For the collocated reading and every other combination.
         */
        inline void requireStaggered(const std::array<Offset, 4>& offsets, unsigned normal) {
            if (!staggeredPair(offsets[0], offsets[1], normal)
                || !staggeredPair(offsets[2], offsets[3], normal))
                throw std::invalid_argument(
                    "Spectral flux needs the staggered component positions");
        }

        /// Record position of the first channel with this quantity and component.
        inline std::size_t findChannel(const ProbeRecord& record, ProbeChannel wanted) {
            for (std::size_t c = 0; c < record.channels_m.size(); ++c) {
                const auto& channel = record.channels_m[c].channel_m;
                if (channel.quantity_m == wanted.quantity_m
                    && channel.component_m == wanted.component_m)
                    return c;
            }
            throw std::invalid_argument("Probe record lacks a tangential E or B channel");
        }

        /** @brief Find the paired channels and require one half-step label for all four.
         * @details Both factors of a product must belong to one time. Under R2 the labels of
         * `Electric` and `Magnetic` are both \f$-1\f$, because the magnetic output is the mean
         * of the raw fields of two adjacent potential slots
         * [fallahi2020mithra20fullwavesimulation, Eqs. (3.50)-(3.52)]. Under R1 they differ.
         */
        inline std::array<std::size_t, 4> pairedRecordChannels(const ProbeRecord& record,
                                                               unsigned normal) {
            const auto wanted = pairedChannels(normal);
            std::array<std::size_t, 4> channels{};
            for (unsigned n = 0; n < 4; ++n)
                channels[n] = findChannel(record, wanted[n]);
            const int label = record.channels_m[channels[0]].halfStepLabel_m.count();
            for (unsigned n = 1; n < 4; ++n)
                if (record.channels_m[channels[n]].halfStepLabel_m.count() != label)
                    throw std::invalid_argument(
                        "Spectral flux needs one half-step label of E and B");
            return channels;
        }

        /// Refuse a record whose channel positions are not the staggered reading; the probe
        /// resolved them from its LevelContract.
        inline void requireStaggeredRecord(const ProbeRecord& record,
                                           const std::array<std::size_t, 4>& channels,
                                           unsigned normal) {
            std::array<Offset, 4> offsets;
            for (unsigned n = 0; n < 4; ++n)
                offsets[n] = record.channels_m[channels[n]].offset_m;
            requireStaggered(offsets, normal);
        }

        /// Only communicator rank zero holds the gathered values of a record.
        inline void requireValues(const ProbeRecord& record) {
            if (record.values_m.size()
                != 2 * record.indices_m.size() * record.channels_m.size()
                       * record.frequencies_m.size())
                throw std::invalid_argument(
                    "Probe record has no complete values; use the record of rank zero");
        }

        /// Position of a global cell index in the layer-major list of surface cells, if any.
        inline std::optional<std::size_t> surfaceSlot(const std::array<int, SpatialDim>& index,
                                                      const FluxSurface& surface) {
            const auto [a, b]          = tangentialAxes(surface.normal_m);
            const std::int64_t l       = std::int64_t(index[surface.normal_m]) - surface.layer_m;
            const std::int64_t ia      = std::int64_t(index[a]) - surface.first_m[0];
            const std::int64_t ib      = std::int64_t(index[b]) - surface.first_m[1];
            const std::int64_t extentA = std::int64_t(surface.last_m[0]) - surface.first_m[0] + 1;
            const std::int64_t extentB = std::int64_t(surface.last_m[1]) - surface.first_m[1] + 1;
            if (l < 0 || l >= SURFACE_LAYERS || ia < 0 || ia >= extentA || ib < 0 || ib >= extentB)
                return std::nullopt;
            return std::size_t((l * extentA + ia) * extentB + ib);
        }

        /** @brief Record position of every cell that the surface needs, found by global index.
         * @details The entry \f$l\lvert R\rvert+n\f$ belongs to the layer \f$i_S+l\f$ and to the
         * tangential cell \f$n\f$ of FluxSpectrum. The record may hold more cells, in any order.
         */
        inline std::vector<std::size_t> surfaceCells(const ProbeRecord& record,
                                                     const FluxSurface& surface) {
            std::vector<std::size_t> cells(SURFACE_LAYERS * tangentialCount(surface), MISSING);
            for (std::size_t cell = 0; cell < record.indices_m.size(); ++cell) {
                const auto slot = surfaceSlot(record.indices_m[cell], surface);
                if (slot && cells[*slot] != MISSING)
                    throw std::invalid_argument("Probe record lists a cell twice");
                if (slot)
                    cells[*slot] = cell;
            }
            if (std::find(cells.begin(), cells.end(), MISSING) != cells.end())
                throw std::invalid_argument("Probe record lacks a cell of a required layer");
            return cells;
        }

        /** @brief Record positions of the channels and cells, and the factor \f$2sh_ah_b\f$.
         * @details channels_m follows pairedChannels(), cells_m follows surfaceCells(), and
         * cellCount_m is \f$\lvert R\rvert\f$.
         */
        struct Plan {
            std::array<std::size_t, 4> channels_m;
            std::vector<std::size_t> cells_m;
            std::size_t cellCount_m;
            double factor_m;
        };

        /// Validate the surface and the record, then resolve every position once.
        inline Plan makePlan(const ProbeRecord& record, const FluxSurface& surface) {
            validate(surface);
            requireValues(record);
            const auto channels = pairedRecordChannels(record, surface.normal_m);
            requireStaggeredRecord(record, channels, surface.normal_m);
            const auto [a, b] = tangentialAxes(surface.normal_m);
            const double factor =
                2.0 * surface.orientation_m * record.spacing_m[a] * record.spacing_m[b];
            return {channels, surfaceCells(record, surface), tangentialCount(surface), factor};
        }

        /// \f$\mathrm{Re}(u\,v^*)\f$, evaluated without a complex product.
        inline double realProduct(std::complex<double> u, std::complex<double> v) {
            return u.real() * v.real() + u.imag() * v.imag();
        }

        /** @brief Electric amplitude of one pair at the magnetic sample of tangential cell n.
         * @details This is the mean
         * \f$\frac{1}{2}(F_{\mathbf r-\mathbf e_d/2}+F_{\mathbf r+\mathbf e_d/2})\f$ over the
         * layers \f$i_S\f$ and \f$i_S+1\f$.
         */
        inline std::complex<double> pairedElectric(const ProbeRecord& record, const Plan& plan,
                                                   unsigned pair, std::size_t cell,
                                                   std::size_t frequency) {
            const auto channel = plan.channels_m[2 * pair];
            const auto lower   = record.value(plan.cells_m[cell], channel, frequency);
            const auto upper =
                record.value(plan.cells_m[plan.cellCount_m + cell], channel, frequency);
            return 0.5 * (lower + upper);
        }

        /// The summands of \f$\Phi_S^{(1)}\f$ and \f$\Phi_S^{(2)}\f$ of one tangential cell.
        inline std::array<double, 2> cellSummands(const ProbeRecord& record, const Plan& plan,
                                                  std::size_t cell, std::size_t frequency) {
            const auto electric = [&](unsigned pair) {
                return pairedElectric(record, plan, pair, cell, frequency);
            };
            const auto magnetic = [&](unsigned pair) {
                return record.value(plan.cells_m[cell], plan.channels_m[2 * pair + 1], frequency);
            };
            return {plan.factor_m * realProduct(electric(0), magnetic(0)),
                    -plan.factor_m * realProduct(electric(1), magnetic(1))};
        }

        /** @brief Compensated sums of both terms and of their magnitudes at one frequency.
         * @details CompensatedSums keeps the rounding error of each addition with TwoSum and adds
         * the errors in a cascade [ogita2005AccurateSumDot, Algorithms 3.1 and 4.1]. Slots zero
         * and one hold the two terms, slots two and three the sums of their magnitudes. The cells
         * are added one by one in the order of FluxSpectrum, so no merge occurs.
         */
        inline FluxTerms frequencyTerms(const ProbeRecord& record, const Plan& plan,
                                        std::size_t frequency,
                                        std::vector<std::array<double, 2>>* summands) {
            CompensatedSums<4> sums;
            for (std::size_t cell = 0; cell < plan.cellCount_m; ++cell) {
                const auto summand = cellSummands(record, plan, cell, frequency);
                for (unsigned term = 0; term < 2; ++term) {
                    sums.add(term, summand[term]);
                    sums.add(2 + term, std::abs(summand[term]));
                }
                if (summands)
                    summands->push_back(summand);
            }
            return {sums.value(0), sums.value(1), sums.value(2), sums.value(3)};
        }

        /// Channels agree in quantity, component, half-step label and position offset.
        inline bool sameChannel(const ProbeChannelRecord& u, const ProbeChannelRecord& v) {
            bool same = u.channel_m.quantity_m == v.channel_m.quantity_m
                        && u.channel_m.component_m == v.channel_m.component_m
                        && u.halfStepLabel_m.count() == v.halfStepLabel_m.count();
            for (unsigned d = 0; d < SpatialDim; ++d)
                same = same && u.offset_m[d] == v.offset_m[d];
            return same;
        }

        /// Gate, time step, window, LevelContract, frequencies and channels agree.
        inline bool sameAcquisition(const ProbeRecord& u, const ProbeRecord& v) {
            return u.dt_m == v.dt_m && u.firstStep_m == v.firstStep_m && u.samples_m == v.samples_m
                   && u.window_m == v.window_m
                   && u.levels_m.ebReconstructionConvention_m
                          == v.levels_m.ebReconstructionConvention_m
                   && u.levels_m.spatialDiscretization_m == v.levels_m.spatialDiscretization_m
                   && u.phiIsZero_m == v.phiIsZero_m && u.frequencies_m == v.frequencies_m
                   && std::equal(u.channels_m.begin(), u.channels_m.end(), v.channels_m.begin(),
                                 v.channels_m.end(), sameChannel);
        }

        /// The cell index lists agree in content and order, on the same mesh.
        inline bool sameBox(const ProbeRecord& u, const ProbeRecord& v) {
            return u.indices_m == v.indices_m && u.origin_m == v.origin_m
                   && u.spacing_m == v.spacing_m;
        }
    }  // namespace fluxDetail

    /** @brief Probe box that the flux through a surface requires under a LevelContract.
     * @param surface Normal axis, orientation, layer \f$i_S\f$ and rectangle \f$R\f$.
     * @param contract LevelContract of the solver whose fields the probe will read.
     * @return The layers \f$i_S\f$ and \f$i_S+1\f$ over \f$R\f$.
     * @details The contract must give the staggered positions of the four tangential channels,
     * with the rule of spectralFlux(). The FourierProbe constructor checks the box against the
     * global index range \f$[g_0,g_1]\f$ of each axis with two rules. First, the box must lie
     * inside the range, also on a periodic axis, so \f$i_S\f$ cannot be the last layer of an
     * axis. Second, on an axis that is not periodic, a box with an E, B or raw-B channel must
     * not start at \f$g_0\f$ and must not end at \f$g_1\f$. For the channels of
     * fluxProbeChannels() this requires \f$g_0<i_S\f$ and \f$i_S+1<g_1\f$ on a non-periodic
     * normal axis, and \f$R\f$ strictly inside \f$[g_0,g_1]\f$ on a non-periodic tangential axis.
     * @throws std::invalid_argument For an invalid surface or for a contract with other
     * component positions, for example the collocated reading.
     */
    inline ProbeBox fluxProbeBox(const FluxSurface& surface, const LevelContract& contract) {
        fluxDetail::validate(surface);
        const auto channels = fluxDetail::pairedChannels(surface.normal_m);
        std::array<fluxDetail::Offset, 4> offsets;
        for (unsigned n = 0; n < 4; ++n)
            offsets[n] = contract.positionOffset(channels[n].quantity_m, channels[n].component_m);
        fluxDetail::requireStaggered(offsets, surface.normal_m);
        const auto [a, b] = fluxDetail::tangentialAxes(surface.normal_m);
        ProbeBox box{};
        box.first_m[surface.normal_m] = surface.layer_m;
        box.last_m[surface.normal_m]  = surface.layer_m + int(fluxDetail::SURFACE_LAYERS) - 1;
        box.first_m[a]                = surface.first_m[0];
        box.last_m[a]                 = surface.last_m[0];
        box.first_m[b]                = surface.first_m[1];
        box.last_m[b]                 = surface.last_m[1];
        return box;
    }

    /** @brief The four tangential channels \f$E_a\f$, \f$E_b\f$, \f$B_a\f$ and \f$B_b\f$.
     * @details A caller may add channels, for example the normal components for a comparison of
     * the complex fields. spectralFlux() finds its channels by quantity and component.
     */
    inline std::vector<ProbeChannel> fluxProbeChannels(const FluxSurface& surface) {
        fluxDetail::validate(surface);
        const auto [a, b] = fluxDetail::tangentialAxes(surface.normal_m);
        return {{Quantity::Electric, a},
                {Quantity::Electric, b},
                {Quantity::Magnetic, a},
                {Quantity::Magnetic, b}};
    }

    /** @brief Spectral energy flux through a surface of cell faces, from one gathered record.
     * @param record Record of communicator rank zero after FourierProbe::gather(). It holds the
     * channels of fluxProbeChannels() and the cells of fluxProbeBox(), and may hold more channels
     * and cells in any order.
     * @param surface Normal axis, orientation, layer and rectangle.
     * @param withSummands Also return both summands of every cell of \f$R\f$.
     * @return FluxTerms for each frequency of the record.
     * @details For each frequency \f$\nu\f$ of the record the spectral flux is
     * \f$\Phi_S=\Phi_S^{(1)}+\Phi_S^{(2)}\f$ with
     * \f[\Phi_S^{(1)}=2sh_ah_b\sum_{\mathbf i\in\mathcal S}\mathrm{Re}\Bigl[
     *    \langle\hat E_a\rangle_{\mathbf i+\frac{1}{2}\mathbf e_d+\frac{1}{2}\mathbf e_a}\,
     *    \hat B^*_{b,\mathbf i+\frac{1}{2}\mathbf e_d+\frac{1}{2}\mathbf e_a}\Bigr],\f]
     * \f[\Phi_S^{(2)}=-2sh_ah_b\sum_{\mathbf i\in\mathcal S}\mathrm{Re}\Bigl[
     *    \langle\hat E_b\rangle_{\mathbf i+\frac{1}{2}\mathbf e_d+\frac{1}{2}\mathbf e_b}\,
     *    \hat B^*_{a,\mathbf i+\frac{1}{2}\mathbf e_d+\frac{1}{2}\mathbf e_b}\Bigr],\f]
     * where the mean along the normal has the position of its center,
     * \f[\langle F_c\rangle_{\mathbf r}=\frac{1}{2}\bigl(F_{c,\mathbf r-\frac{1}{2}\mathbf e_d}
     *    +F_{c,\mathbf r+\frac{1}{2}\mathbf e_d}\bigr).\f]
     * The hat denotes the transform of FourierProbe, with the time kernel
     * \f$e^{+i\omega t}\f$ and the forward factor one [oskooi2010meep, Sec. 5.1, Eq. (6)].
     * In the staggered reading \f$E_c\f$ lies on the positive cell face normal to \f$c\f$, and
     * \f$B_c\f$ on the cell edge parallel to \f$c\f$ that the positive cell faces normal to the
     * two other axes share [ryu2016potentialfdtd, Appendix A, Eqs. (19)-(24)]. The first term is
     * therefore sampled on the centers of the cell edges parallel to \f$b\f$ in the plane of
     * \f$S\f$, the second on the centers of the cell edges parallel to \f$a\f$.
     *
     * \f$\Phi_S\f$ is the discrete form of
     * \f[\frac{dW_S}{df}=2\int_S\mathrm{Re}\bigl(\tilde{\mathbf E}\times\tilde{\mathbf H}^*\bigr)
     *    \cdot\mathbf n\,dA\f]
     * at \f$f=\nu/\Delta t\ge0\f$, with \f$\mathbf n=s\mathbf e_d\f$ and \f$\mathbf H=\mathbf B\f$
     * in solver units. The integrand is that of [oskooi2010meep, Sec. 5.1, Eq. (5)], which puts
     * the conjugate on \f$\mathbf E\f$ and so has the same real part. The factor two is the
     * Parseval identity of a real signal, written for positive frequencies only (deduction). The
     * products are formed from transformed amplitudes, because the transform of the instantaneous
     * flux is not the flux of the transforms [oskooi2010meep, Sec. 5.1, footnote 3]. The unit of
     * \f$\Phi_S\f$ is the solver energy times the solver time. No division by the sample count,
     * the window sum or the area occurs.
     *
     * The pairing is the energy flux of the scheme (deduction). The reconstructed fields obey
     * \f$(B^n-B^{n-1})/\Delta t=-C_+E^{n-1/2}\f$ with the forward curl \f$C_+\f$. Where the charge,
     * the current and the gauge residual are zero, they also obey
     * \f$\varepsilon(E^{n+1/2}-E^{n-1/2})/\Delta t=C_-B^n\f$ with the backward curl \f$C_-\f$ and
     * the face permittivity \f$\varepsilon\f$. Insertion of both laws into the change of the
     * discrete field energy of a slab of cell layers leaves only the products on the two bounding
     * planes. The energy per time that crosses the plane of the layer \f$i_S\f$ is
     * \f[P^{n-1/2}=h_ah_b\sum_{\mathbf i\in\mathcal S}\bigl[
     *    \langle E_a\rangle\overline B_b-\langle E_b\rangle\overline B_a\bigr]^{n-1/2},\f]
     * with the positions above and the R2 magnetic mean \f$\overline B\f$ of two adjacent raw
     * fields. The permittivity cancels before the sums are rearranged, so the pairing also holds
     * where \f$S\f$ lies on a dielectric interface. The balance for continuous time on a closed
     * grid is printed in [schuhmann2001DiscreteEnergyFIT, Eq. (30)]. The text after that equation
     * states that the radiation term of a sub-domain needs a discrete energy-flow vector, for
     * which components of the discrete electric and magnetic voltages are interpolated locally.
     * The two-point mean of \f$E\f$ along the normal is such a local interpolation (deduction).
     *
     * The time and position of each factor come from the record. The four channels must have one
     * half-step label, which excludes R1. The paired components must have equal tangential
     * offsets, and the magnetic offset along \f$d\f$ must exceed the electric one by one half
     * (staggered reading). The function then forms the mean over the layers \f$i_S\f$ and
     * \f$i_S+1\f$. It refuses the collocated reading, for which the pairing above is not the
     * energy flux of the update (fluxDetail::requireStaggered()). The mean is linear, so it acts
     * on the transformed amplitudes and not on the time samples (deduction). Each sum is
     * compensated [ogita2005AccurateSumDot, Algorithms 3.1 and 4.1] and runs over the cells of
     * \f$R\f$ in the order of FluxSpectrum. The result therefore does not depend on the order of
     * cells and channels in the record.
     * @throws std::invalid_argument For an invalid surface, a record without complete values, a
     * missing tangential channel, half-step labels that differ, component positions other than
     * the staggered reading, or a required cell that is missing or listed twice.
     */
    inline FluxSpectrum spectralFlux(const ProbeRecord& record, const FluxSurface& surface,
                                     bool withSummands = false) {
        const auto plan = fluxDetail::makePlan(record, surface);
        FluxSpectrum spectrum;
        spectrum.cellCount_m = plan.cellCount_m;
        if (withSummands)
            spectrum.summands_m.reserve(record.frequencies_m.size() * plan.cellCount_m);
        for (std::size_t f = 0; f < record.frequencies_m.size(); ++f)
            spectrum.terms_m.push_back(fluxDetail::frequencyTerms(
                record, plan, f, withSummands ? &spectrum.summands_m : nullptr));
        return spectrum;
    }

    /** @brief Replace the amplitudes of record a by the difference of the records a and b.
     * @param a Record of the first run; its values become \f$\hat F_a-\hat F_b\f$.
     * @param b Record of the matched second run.
     * @details Two runs, one in the incident medium and one with the structure, give the
     * transform of the scattered field as the difference of their transforms on the surface
     * [oskooi2013sources, Sec. 4.3]. spectralFlux() of the difference is its flux. Both records
     * must come from rank zero and must agree in the gate, the time step, the window, the
     * LevelContract (with phiIsZero_m), the frequencies, the channels with their labels and
     * offsets, and the box: the list of cell indices in the same order, on the same origin and
     * spacing. The comparison is exact, because two matched runs produce the same values.
     * @throws std::invalid_argument If any of these differ or a record lacks its values.
     */
    inline void subtract(ProbeRecord& a, const ProbeRecord& b) {
        if (!fluxDetail::sameAcquisition(a, b) || !fluxDetail::sameBox(a, b))
            throw std::invalid_argument(
                "Subtracted probe records need the same gate, time step, window, contract, box, "
                "channels and frequencies");
        fluxDetail::requireValues(a);
        fluxDetail::requireValues(b);
        for (std::size_t n = 0; n < a.values_m.size(); ++n)
            a.values_m[n] -= b.values_m[n];
    }
}  // namespace chdr::diagnostics
