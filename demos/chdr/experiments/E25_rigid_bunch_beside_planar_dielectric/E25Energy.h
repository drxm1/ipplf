/** @file E25Energy.h
 * @brief E25.meas01 to E25.meas03 of E25.typ: the spectral fluxes through the closed surface
 * around the bunch and the work on the bunch.
 * @details The bottom \f$S_\mathrm D\f$ of the closed surface lies on the dielectric interface,
 * the top \f$S_\mathrm U\f$ on the plane \f$x = a + 8\sigma_\perp\f$, and the two side surfaces
 * \f$S_\pm\f$ on the planes \f$y = \pm Y_\mathrm{side}\f$ between them. A FourierProbe gates
 * the tangential fields on the two cell layers of each surface during one gate, and
 * diagnostics::spectralFlux() returns the two summands of every cell. The program applies the
 * factors of E25.meas02 to the summands: a product of one surface whose samples lie on the plane
 * of another surface gets the factor 1/2, and the added row or layer outside the surface gets
 * the factor zero for its other product. The work is the gated \f$E_z\f$ times the gated mean
 * current over the cells \f$\mathcal W\f$ (E25.typ, Eqs. (E25-mean-current) and (E25-work)).
 * The cell indices follow E25Setup.h: the mesh starts at zero, the track is the line
 * \f$(D, Y)\f$ in mesh coordinates, and the dielectric interface is the plane \f$x = D - a\f$.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <memory>
#include <mpi.h>
#include <stdexcept>
#include <utility>
#include <vector>

#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Output.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Gates.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Setup.h"
#include "opt-in/diagnostics/CompensatedSums.h"
#include "opt-in/diagnostics/FourierProbe.h"
#include "opt-in/diagnostics/SpectralFlux.h"

namespace chdr::experiments::e25 {
    using Probe = diagnostics::SolverFourierProbe<Solver>;

    /// The top surface and the set \f$\mathcal W\f$ of the work reach \f$8\sigma_\perp\f$ from
    /// the track (E25.typ, E25.meas02 and E25.meas03).
    inline constexpr double REACH_IN_WIDTHS = 8.0;

    /** @brief The cell indices of the energy measurements of one gap.
     * @details interfaceCell_m is the cell layer \f$0 < x < h_x\f$ above the dielectric
     * interface and topCell_m the cell layer above the plane \f$x = a + 8\sigma_\perp\f$.
     * sideRowLow_m and sideRowHigh_m are the cell rows above the planes
     * \f$y = -Y_\mathrm{side}\f$ and \f$y = Y_\mathrm{side}\f$. work_m holds the cells
     * \f$\mathcal W\f$: \f$\lvert x_i - a\rvert \le 8\sigma_\perp\f$, \f$x_i > 0\f$,
     * \f$\lvert y_j\rvert \le 8\sigma_\perp\f$ and all z, for the cell centers
     * \f$(x_i, y_j)\f$. cellsZ_m is the number of cells along z.
     */
    struct EnergyPlaces {
        double gap_m;
        int interfaceCell_m, topCell_m, sideRowLow_m, sideRowHigh_m, cellsZ_m;
        diagnostics::ProbeBox work_m;
    };

    /** @brief The cell indices of the energy measurements of the gap a in the box of a run.
     * @details Every plane of E25.meas01 to E25.meas03 is a plane of cell faces, so the index of
     * the cell above a plane is the number of cells between the mesh origin and the plane
     * (cellCount(), which refuses a plane that is not a plane of cell faces). A cell center lies
     * half a cell inside its faces, so the cells of \f$\mathcal W\f$ are those between the planes
     * \f$x = a \pm 8\sigma_\perp\f$ and \f$y = \pm 8\sigma_\perp\f$, and above the interface.
     */
    inline EnergyPlaces energyPlaces(const RunPlan& plan, double gap) {
        const auto& box = plan.case_m.box_m;
        const double p  = plan.level_m;
        const double reach =
            onCellFaces(REACH_IN_WIDTHS * plan.bunch_m.sigmaPerp_m, plan.level_m, "8 sigma_perp");
        const int interface = cellCount(interfaceMeshX(box, gap), p);
        const int top       = cellCount(box.dielectric_m + reach, p);
        const int cellsZ    = cellCount(LENGTH_Z, 2.0 * p);
        const diagnostics::ProbeBox work{
            {std::max(interface, cellCount(box.dielectric_m - reach, p)),
             cellCount(box.halfY_m - reach, p), 0},
            {top - 1, cellCount(box.halfY_m + reach, p) - 1, cellsZ - 1}};
        return {gap,
                interface,
                top,
                cellCount(box.halfY_m - box.side_m, p),
                cellCount(box.halfY_m + box.side_m, p),
                cellsZ,
                work};
    }

    /** @brief Refuse energy places whose probes would read the outermost cell layers along x or
     * y, or a set \f$\mathcal W\f$ that is empty or not inside the closed surface.
     * @param cells The number of cells of the box along x, y and z.
     * @details Each flux probe reads the cell layers \f$i_S\f$ and \f$i_S+1\f$ of its surface
     * and the added row or layer. FourierProbe refuses a field probe on the outermost layer of
     * an axis with Mur faces, but only when the gate opens, after the waiting time. This check
     * runs before the start.
     * @throws std::invalid_argument If the places do not fit.
     */
    inline void requireEnergyPlaces(const EnergyPlaces& places, const std::array<int, 3>& cells) {
        const auto& work = places.work_m;
        const bool inBox = places.interfaceCell_m >= 2 && places.topCell_m <= cells[0] - 2
                           && places.sideRowLow_m >= 2 && places.sideRowHigh_m <= cells[1] - 2
                           && places.cellsZ_m == cells[2];
        const bool workIn =
            places.interfaceCell_m <= work.first_m[0] && work.first_m[0] <= work.last_m[0]
            && work.last_m[0] < places.topCell_m && places.sideRowLow_m <= work.first_m[1]
            && work.first_m[1] <= work.last_m[1] && work.last_m[1] < places.sideRowHigh_m;
        if (!inBox || !workIn)
            throw std::invalid_argument("The E25 energy measurements do not fit into the box");
    }

    /// The gaps at whose places a run measures: its own, or every gap of GAPS for a control.
    inline std::vector<double> measuredGaps(const RunPlan& plan) {
        if (plan.gap_m)
            return {*plan.gap_m};
        return {GAPS.begin(), GAPS.end()};
    }

    /// The four parts of the closed surface: \f$S_\mathrm D\f$, \f$S_\mathrm U\f$, \f$S_-\f$ and
    /// \f$S_+\f$.
    enum class EnergySurface {
        Bottom,
        Top,
        SideMinus,
        SidePlus
    };
    inline constexpr std::array<EnergySurface, 4> ENERGY_SURFACES{
        EnergySurface::Bottom, EnergySurface::Top, EnergySurface::SideMinus,
        EnergySurface::SidePlus};

    /// True for \f$S_-\f$ and \f$S_+\f$, whose normal is the y axis.
    inline bool isSide(EnergySurface which) {
        return which == EnergySurface::SideMinus || which == EnergySurface::SidePlus;
    }

    /** @brief One part of the closed surface, with the row or layer that E25.meas02 adds.
     * @details \f$S_\mathrm D\f$ and \f$S_\mathrm U\f$ are the positive x-faces of the cell layer
     * below the interface and below \f$x = a + 8\sigma_\perp\f$, oriented along \f$-\mathbf e_x\f$
     * (into the dielectric) and \f$+\mathbf e_x\f$. Their rectangle runs along y (index a of
     * FluxSurface) from the added row below \f$y = -Y_\mathrm{side}\f$ to the last row below
     * \f$y = Y_\mathrm{side}\f$, and along z (index b) over the period. \f$S_\pm\f$ are the
     * positive y-faces of the cell row below \f$y = \pm Y_\mathrm{side}\f$, oriented along
     * \f$\pm\mathbf e_y\f$. Their rectangle runs along z (index a) over the period, and along x
     * (index b) from the added layer below the interface to the last layer below
     * \f$x = a + 8\sigma_\perp\f$.
     */
    inline diagnostics::FluxSurface fluxSurface(const EnergyPlaces& places, EnergySurface which) {
        if (!isSide(which)) {
            const bool bottom = which == EnergySurface::Bottom;
            return {0,
                    bottom ? -1 : 1,
                    (bottom ? places.interfaceCell_m : places.topCell_m) - 1,
                    {places.sideRowLow_m - 1, 0},
                    {places.sideRowHigh_m - 1, places.cellsZ_m - 1}};
        }
        const bool plus = which == EnergySurface::SidePlus;
        return {1,
                plus ? 1 : -1,
                (plus ? places.sideRowHigh_m : places.sideRowLow_m) - 1,
                {0, places.interfaceCell_m - 1},
                {places.cellsZ_m - 1, places.topCell_m - 1}};
    }

    /** @brief The factors of the two summands of one cell of a part of the closed surface
     * (E25.meas02).
     * @param position The index of the cell along the axis on which the factors depend, counted
     * from the first cell of the rectangle: y for \f$S_\mathrm D\f$ and \f$S_\mathrm U\f$, x for
     * \f$S_\pm\f$. The first cell is the added row or layer.
     * @param count The number of cells of the rectangle along that axis.
     * @details The first summand of spectralFlux() lies on the positive face of its cell normal
     * to the tangential axis a, the second on the positive face normal to b. On
     * \f$S_\mathrm D\f$ and \f$S_\mathrm U\f$ the first summand
     * \f$\langle\hat E_y\rangle\hat B_z^*\f$ therefore lies on \f$y = -Y_\mathrm{side}\f$ in the
     * added row and on \f$y = Y_\mathrm{side}\f$ in the last row, with the factor 1/2. The second
     * summand lies at the center of the row along y, outside the surface in the added row, with
     * the factor zero there. On \f$S_\pm\f$ the first summand
     * \f$\langle\hat E_z\rangle\hat B_x^*\f$ lies at the center of the layer along x, outside the
     * surface in the added layer. The second summand \f$\langle\hat E_x\rangle\hat B_z^*\f$ lies
     * on \f$x = 0\f$ in the added layer and on \f$x = a + 8\sigma_\perp\f$ in the last layer.
     */
    inline std::array<double, 2> summandFactors(EnergySurface which, int position, int count) {
        const bool added = position == 0, last = position == count - 1;
        const double onPlane = added || last ? 0.5 : 1.0, offPlane = added ? 0.0 : 1.0;
        if (isSide(which))
            return {offPlane, onPlane};
        return {onPlane, offPlane};
    }

    /** @brief The flux through one part of the closed surface at the frequency index f, with
     * the factors of summandFactors() and a compensated sum.
     * @details The summands of FluxSpectrum follow the cells of the rectangle along a, then b,
     * with b contiguous.
     */
    inline double weightedFlux(const diagnostics::FluxSpectrum& spectrum, EnergySurface which,
                               const diagnostics::FluxSurface& surface, std::size_t f) {
        const int countA = surface.last_m[0] - surface.first_m[0] + 1;
        const int countB = surface.last_m[1] - surface.first_m[1] + 1;
        diagnostics::CompensatedSums<1> sum;
        for (int a = 0; a < countA; ++a)
            for (int b = 0; b < countB; ++b) {
                const auto factors = isSide(which) ? summandFactors(which, b, countB)
                                                   : summandFactors(which, a, countA);
                const auto summand = spectrum.summand(f, std::size_t(a) * countB + b);
                sum.add(0, factors[0] * summand[0]);
                sum.add(0, factors[1] * summand[1]);
            }
        return sum.value(0);
    }

    /// The flux through one part of the closed surface at every frequency of its record.
    inline std::vector<double> surfaceFlux(const diagnostics::ProbeRecord& record,
                                           EnergySurface which, const EnergyPlaces& places) {
        const auto surface  = fluxSurface(places, which);
        const auto spectrum = diagnostics::spectralFlux(record, surface, true);
        std::vector<double> flux;
        for (std::size_t f = 0; f < record.frequencies_m.size(); ++f)
            flux.push_back(weightedFlux(spectrum, which, surface, f));
        return flux;
    }

    /// The channels of the work: \f$E_z\f$ and the current \f$J_z\f$.
    inline std::vector<diagnostics::ProbeChannel> workChannels() {
        return {{Quantity::Electric, 2}, {Quantity::Current, 2}};
    }

    /** @brief Refuse a record in which \f$E_z\f$ and \f$J_z\f$ do not share their place, or in
     * which the label of the current is not one half step before the label of \f$E_z\f$.
     * @details Eq. (E25-mean-current) needs \f$\boldsymbol\delta_z^J = \boldsymbol\delta_z^E\f$
     * and the current \f$J^{n-1}\f$ at \f$t_{n-1}\f$ beside \f$E^{n-1/2}\f$ at \f$t_{n-1/2}\f$.
     * The record holds both as its LevelContract gives them.
     */
    inline void requireWorkChannels(const diagnostics::ProbeRecord& record) {
        if (record.channels_m.size() != 2)
            throw std::invalid_argument("The E25 work needs the two channels E_z and J_z");
        const auto& electric = record.channels_m[0];
        const auto& current  = record.channels_m[1];
        bool samePlace       = electric.channel_m.quantity_m == Quantity::Electric
                         && current.channel_m.quantity_m == Quantity::Current
                         && electric.channel_m.component_m == 2
                         && current.channel_m.component_m == 2;
        for (unsigned d = 0; d < 3; ++d)
            samePlace = samePlace && electric.offset_m[d] == current.offset_m[d];
        if (!samePlace || electric.halfStepLabel_m.count() - current.halfStepLabel_m.count() != 1)
            throw std::invalid_argument(
                "The E25 work needs E_z and J_z at one place, J one half step before E");
    }

    /** @brief \f$W(\nu_m) = -2h_xh_yh_z\cos(\pi\nu_m)\sum_{\mathbf i\in\mathcal W}
     * \mathrm{Re}[\hat E_z\hat J_z^*]\f$ at every frequency of the record, with a compensated
     * sum (E25.typ, Eqs. (E25-mean-current) and (E25-work)).
     * @details \f$\cos(\pi\nu_m)\hat J_z\f$ is the transform of the mean current at
     * \f$t_{n-1/2}\f$. The factor is real, so it moves out of the real part.
     */
    inline std::vector<double> work(const diagnostics::ProbeRecord& record) {
        requireWorkChannels(record);
        const double volume = record.spacing_m[0] * record.spacing_m[1] * record.spacing_m[2];
        std::vector<double> result;
        for (std::size_t f = 0; f < record.frequencies_m.size(); ++f) {
            diagnostics::CompensatedSums<1> sum;
            for (std::size_t cell = 0; cell < record.indices_m.size(); ++cell) {
                const auto e = record.value(cell, 0, f), j = record.value(cell, 1, f);
                sum.add(0, e.real() * j.real() + e.imag() * j.imag());
            }
            const double mean = std::cos(Kokkos::numbers::pi_v<double> * record.frequencies_m[f]);
            result.push_back(-2.0 * volume * mean * sum.value(0));
        }
        return result;
    }

    /// The four quantities of energy.csv at the frequencies \f$f_m\f$ of one gate and one gap,
    /// in solver units: \f$\Phi_\mathrm D\f$, \f$\Phi_\mathrm U\f$, \f$\Phi_\mathrm{side}\f$
    /// and \f$W\f$.
    struct EnergyValues {
        std::vector<double> dielectric_m, upward_m, sides_m, work_m;
    };

    /// Give every rank the values of rank zero, so that all ranks write the same rows.
    inline EnergyValues broadcastValues(EnergyValues values, MPI_Comm communicator) {
        for (auto* data :
             {&values.dielectric_m, &values.upward_m, &values.sides_m, &values.work_m}) {
            data->resize(FREQUENCY_COUNT);
            MPI_Bcast(data->data(), FREQUENCY_COUNT, MPI_DOUBLE, 0, communicator);
        }
        return values;
    }

    /** @brief The probes of E25.meas01 to E25.meas03 of one gap during one gate.
     * @details One probe for each part of the closed surface and one for the work, all with the
     * periodic Hann window of the gate. Each probe holds the running transforms of its cells
     * until finish() gathers them on rank zero. Construct the probes at the first solve of the
     * gate, after the start is loaded.
     */
    class EnergyProbes {
    public:
        EnergyProbes(Solver& solver, const EnergyPlaces& places, const Gate& gate, int stepsPerPass)
            : places_m(places)
            , communicator_m(solver.A_n.getLayout().comm) {
            const auto frequencies = measuredFrequencies(stepsPerPass);
            for (EnergySurface which : ENERGY_SURFACES) {
                const auto surface = fluxSurface(places, which);
                flux_m.push_back(std::make_unique<Probe>(
                    solver, diagnostics::fluxProbeBox(surface, solver.levelContract()),
                    diagnostics::fluxProbeChannels(surface), frequencies, gate.firstSolve_m,
                    gate.solves_m, diagnostics::ProbeWindow::Hann));
            }
            work_m = std::make_unique<Probe>(solver, places.work_m, workChannels(), frequencies,
                                             gate.firstSolve_m, gate.solves_m,
                                             diagnostics::ProbeWindow::Hann);
        }

        /// Add the fields of the current solve to every transform.
        void sample() {
            for (auto& probe : flux_m)
                probe->sample();
            work_m->sample();
        }

        /** @brief Gather every probe and form the four quantities on rank zero.
         * @details Collective. The probes are gathered one after the other, so rank zero holds
         * one record at a time. \f$\Phi_\mathrm{side}\f$ is the sum of the fluxes through
         * \f$S_-\f$ and \f$S_+\f$.
         */
        EnergyValues finish() const {
            std::array<std::vector<double>, 4> fluxes;
            for (std::size_t s = 0; s < fluxes.size(); ++s)
                fluxes[s] = evaluateOnRoot(*flux_m[s], [&](const diagnostics::ProbeRecord& record) {
                    return surfaceFlux(record, ENERGY_SURFACES[s], places_m);
                });
            EnergyValues values{fluxes[0], fluxes[1], fluxes[2], evaluateOnRoot(*work_m, work)};
            for (std::size_t f = 0; f < fluxes[3].size(); ++f)
                values.sides_m.at(f) += fluxes[3][f];
            return broadcastValues(std::move(values), communicator_m);
        }

        double gap() const { return places_m.gap_m; }

    private:
        using Evaluation = std::function<std::vector<double>(const diagnostics::ProbeRecord&)>;

        /** @brief Gather one probe and evaluate its record on rank zero. The result is empty on
         * the other ranks.
         * @details Collective. A failure on rank zero throws on every rank
         * (e18e19::outputDetail::onRoot()).
         */
        std::vector<double> evaluateOnRoot(const Probe& probe, const Evaluation& evaluate) const {
            const auto record = probe.gather();
            std::vector<double> result;
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    result = evaluate(record);
                },
                "E25");
            return result;
        }

        EnergyPlaces places_m;
        MPI_Comm communicator_m;
        std::vector<std::unique_ptr<Probe>> flux_m;
        std::unique_ptr<Probe> work_m;
    };
}  // namespace chdr::experiments::e25
