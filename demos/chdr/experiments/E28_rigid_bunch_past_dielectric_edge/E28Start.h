/** @file E28Start.h
 * @brief The start of E28.typ: the steady state of the mesh in the vacuum for one bunch,
 * multiplied by a window that moves with the bunch.
 * @details The start of E25.typ (E25Start.h) is a Fourier series along z with the
 * wavenumbers \f$2\pi m/L_z\f$, \f$1 \le m \le m_\mathrm{max}\f$, and an integral over
 * \f$k_y\f$ on the open plane. E28.typ, section "start", changes it in three places.
 * 1. The wavenumbers are \f$k_z = 2\pi m/P\f$ with \f$P\f$ = START_PERIOD, also in
 *    \f$\hat\rho_m\f$ and \f$\hat J_m\f$ (e25::StartGeometry::periodZ_m). The sum is the state
 *    of a row of copies of the bunch with the spacing \f$P\f$.
 * 2. The term \f$m = 0\f$ enters once, with \f$\hat\rho_0 = Q/(h_xh_yP)\f$ and
 *    \f$\hat J_0 = \beta\hat\rho_0\f$. In its integral \f$\mathcal G_0\f$ is subtracted from
 *    \f$e^{ik_yy_j}\mathcal G_{i-i'}\f$ (e25::LineIntegral::integrateMean()). This changes
 *    \f$\phi\f$ by a constant c and \f$A_z\f$ by \f$\beta c\f$, which changes no field
 *    (E28.typ, start).
 * 3. Each value is multiplied by the window \f$W(\zeta)\f$, with \f$\zeta = z - \beta t\f$ of
 *    its place and its time (window()). The window removes all copies except the bunch itself.
 *
 * The constant of item 2 is then \f$cW\f$, which is not constant where W falls. There it adds
 * \f$-cW'/\gamma^2\f$ to \f$E_z\f$ and \f$-cW''/\gamma^2\f$ to the residual of Gauss's law
 * (deduction, as for the window in E28.typ: \f$\phi = cW(\zeta)\f$ and
 * \f$A_z = \beta cW(\zeta)\f$ give \f$E_z = -\partial_z\phi - \partial_tA_z\f$).
 *
 * All cells get these vacuum values, also the cells of the dielectric, where the window is
 * zero. The response of the dielectric starts from zero at t = 0.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "core/base/LevelContract.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Start.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Setup.h"

namespace chdr::experiments::e28 {
    using e25::Complex;

    /// \f$P\f$, the spacing of the wavenumbers \f$k_z = 2\pi m/P\f$ of the start, in millimeters.
    inline constexpr double START_PERIOD = 48.0;
    /// The window is one for \f$\lvert\zeta\rvert\f$ up to this multiple of \f$\sigma_z\f$.
    inline constexpr double WINDOW_INNER_SIGMAS = 6.0;
    /// The window is zero from this \f$\lvert\zeta\rvert\f$ on, in millimeters.
    inline constexpr double WINDOW_OUTER = 24.0;

    /** @brief The window \f$W(\zeta)\f$ of E28.typ, section "start", for the bunch length
     * \f$\sigma_z\f$.
     * @details \f$W = 1\f$ for \f$\lvert\zeta\rvert \le \zeta_\mathrm i\f$ with
     * \f$\zeta_\mathrm i\f$ = WINDOW_INNER_SIGMAS \f$\sigma_z\f$,
     * \f$W = \cos^2(\pi(\lvert\zeta\rvert - \zeta_\mathrm i)/(2(\zeta_\mathrm o -
     * \zeta_\mathrm i)))\f$ between \f$\zeta_\mathrm i\f$ and \f$\zeta_\mathrm o\f$ =
     * WINDOW_OUTER, and \f$W = 0\f$ beyond. W and its first derivative are continuous.
     * validateInput() keeps \f$\zeta_\mathrm i\f$ below \f$\zeta_\mathrm o\f$, because it
     * demands \f$8\sigma_z \le z_\mathrm M = \zeta_\mathrm o\f$.
     */
    inline double window(double zeta, double sigmaZ) {
        const double distance = std::abs(zeta), inner = WINDOW_INNER_SIGMAS * sigmaZ;
        if (distance <= inner)
            return 1.0;
        if (distance >= WINDOW_OUTER)
            return 0.0;
        const double c =
            std::cos(Kokkos::numbers::pi * (distance - inner) / (2.0 * (WINDOW_OUTER - inner)));
        return c * c;
    }

    /** @brief Refuse a geometry whose track is not on the plane between the two middle cell
     * layers along y.
     * @details The start integrates the half plane \f$y > 0\f$ and mirrors it
     * (e25::stateValue()), so it needs an even \f$N_y\f$ and the track at \f$N_yh_y/2\f$.
     * @throws std::invalid_argument If either is not so.
     */
    inline void requireTrackOnMiddlePlane(const e25::StartGeometry& geometry) {
        const double middle = 0.5 * geometry.cells_m[1] * geometry.spacing_m[1];
        if (geometry.cells_m[1] % 2 != 0 || std::abs(geometry.track_m[1] - middle) > 1e-12 * middle)
            throw std::invalid_argument("The E28 start needs the track on the middle plane in y");
    }

    /** @brief The geometry of the start of a run on the solver's mesh.
     * @details The track lies at the mesh coordinates of the physical point (a, 0), and the
     * wavenumbers along z have the spacing \f$2\pi/P\f$.
     * @throws std::invalid_argument If the track is not on the middle plane along y.
     */
    inline e25::StartGeometry startGeometry(Solver& solver, const RunPlan& plan) {
        const auto spacing = solver.A_n.get_mesh().getMeshSpacing();
        const auto& domain = solver.A_n.getLayout().getDomain();
        const auto track   = meshPoint(plan.case_m.box_m, plan.gap_m, 0.0, 0.0);
        const e25::StartGeometry geometry{{spacing[0], spacing[1], spacing[2]},
                                          solver.getDt(),
                                          plan.bunch_m,
                                          {int(domain[0].length()), int(domain[1].length())},
                                          {track[0], track[1]},
                                          START_PERIOD};
        requireTrackOnMiddlePlane(geometry);
        return geometry;
    }

    /** @brief The physical z of the samples of the owned cell layers, relative to the center of
     * the bunch at t = 0.
     * @details The layer k has its center at \f$z_0 + (k + 1/2)h_z\f$, with the lower face
     * \f$z_0\f$ of the box. The sample lies offsetZ cell widths from the center, as the
     * LevelContract gives it.
     */
    inline std::vector<double> layerPlaces(double lowerZ, double spacingZ,
                                           const ippl::Index& layers, double offsetZ) {
        std::vector<double> places;
        for (int k = layers.first(); k <= layers.last(); ++k)
            places.push_back(lowerZ + (k + 0.5 + offsetZ) * spacingZ);
        return places;
    }

    /** @brief \f$c_m e^{ik_z(z_k - \beta t)}W(z_k - \beta t)\f$ for every line
     * \f$0 \le m \le m_\mathrm{max}\f$ and every owned cell layer k.
     * @details The line m has the index m of a state with the line \f$m = 0\f$
     * (e25::StartState::firstLine_m = 0). \f$c_0 = \hat\rho_0\f$ and \f$c_m = 2\hat\rho_m\f$
     * for \f$m \ge 1\f$, or the same with \f$\hat J_m\f$ (coefficient 1): the line \f$m = 0\f$
     * enters once, the others with their conjugates \f$-m\f$ as twice the real part. In the
     * phase \f$\beta t\f$ is reduced by whole periods P, which leaves the phase of every
     * \f$k_z = 2\pi m/P\f$ unchanged. The window takes the unreduced \f$\zeta\f$.
     */
    inline Kokkos::View<Complex**> lineFactors(const e25::StartGeometry& geometry, int lines,
                                               const std::vector<double>& places, double time,
                                               unsigned coefficient) {
        Kokkos::View<Complex**> factors("E28 start line factors", lines, places.size());
        auto host          = Kokkos::create_mirror_view(factors);
        const double moved = geometry.bunch_m.beta_m * time, period = geometry.periodZ_m;
        const double shift = moved - std::round(moved / period) * period;
        for (int m = 0; m < lines; ++m) {
            const double kz = 2.0 * Kokkos::numbers::pi * m / period;
            const double c =
                (m == 0 ? 1.0 : 2.0) * e25::sourceCoefficients(geometry, kz)[coefficient];
            for (std::size_t k = 0; k < places.size(); ++k)
                host(m, k) = c * window(places[k] - moved, geometry.bunch_m.sigmaZ_m)
                             * e25::hostExp(Complex(0.0, kz * (places[k] - shift)));
        }
        Kokkos::deep_copy(factors, host);
        return factors;
    }

    /** @brief Write \f$\phi\f$ and \f$A_z\f$ of the start into the owned cells of one slot;
     * \f$A_x\f$ and \f$A_y\f$ are zero.
     * @throws std::invalid_argument If the state has no line \f$m = 0\f$.
     */
    inline void writeSlot(AJFourFieldsType& slot, const e25::StartState& state,
                          const e25::StartGeometry& geometry, const e25::SlotTimes& times,
                          double lowerZ) {
        if (state.firstLine_m != 0)
            throw std::invalid_argument("The E28 start needs the line m = 0");
        const auto& layers = slot.getLayout().getLocalNDIndex()[2];
        const int lines    = static_cast<int>(state.value_m.extent(0));
        const double hz    = geometry.spacing_m[2];
        e25::writeSlotValues(
            slot, state,
            lineFactors(geometry, lines, layerPlaces(lowerZ, hz, layers, times.offsetPhi_m),
                        times.timePhi_m, 0),
            lineFactors(geometry, lines, layerPlaces(lowerZ, hz, layers, times.offsetVector_m),
                        times.timeVector_m, 1));
    }

    /** @brief Load the start of E28.typ into both potential slots and reconstruct the fields.
     * @details The current slot gets the times of the completed-solve count 0, the previous
     * slot those of the count -1, both from the LevelContract: \f$\phi\f$ at \f$t_{1/2}\f$ and
     * \f$t_{-1/2}\f$, \f$A_z\f$ at \f$t_0\f$ and \f$t_{-1}\f$ for R2. prepareHistories() fills the
     * halos and the ghosts of the Mur faces, as solver::loadHistory() does.
     * @return The largest relative error estimate of the integrals.
     */
    inline double loadStart(Simulation& simulation, const RunPlan& plan) {
        auto& solver = simulation.solver();
        e25::requireStartContract(solver.levelContract());
        const auto geometry = startGeometry(solver, plan);
        const auto state    = e25::startState(geometry, solver.A_n.getLayout().comm, true);
        solver.markHistoryLoaded();
        for (long long count : {0LL, -1LL})
            writeSlot(count == 0 ? solver.A_n : solver.A_nm1, state, geometry,
                      e25::slotTimes(solver, count), plan.case_m.box_m.z_m[0]);
        solver.prepareHistories();
        solver.evaluateInitialFields();
        return state.integralError_m;
    }
}  // namespace chdr::experiments::e28
