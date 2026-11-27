/** @file E21Box.h
 * @brief The two open boxes and their common initial pulse in E21.typ.
 */
#pragma once

#include <array>
#include <memory>
#include <string>

#include "core/material/PlanarSlab.h"
#include "core/simulation/ChDRSimulationManager.h"
#include "experiments/E01E02E03E04_wave_pulses_in_homogeneous_dielectric/E03.h"

namespace chdr::experiments::e21 {
    using Simulation = simulation::ChDRSimulationManager<>;
    using Solver     = Simulation::Solver;

    inline constexpr int MARGIN_WIDTHS    = 6;
    inline constexpr double INTERFACE_X   = 3.5;
    inline constexpr int SMALL_HALF_WIDTH = 4;
    inline constexpr int SMALL_X_EXTENT   = 10;
    inline constexpr e03::E03Reference INITIAL_PULSE{1.0, 0.0, {8.0}};

    /** @brief Position of the physical origin in the manager's mesh coordinates.
     * @details The mesh starts at zero on all three axes. E21.typ places the low
     * corner at minus four in the small box and minus ten in the reference box.
     */
    inline constexpr double meshTranslation(bool reference) {
        return SMALL_HALF_WIDTH + (reference ? MARGIN_WIDTHS : 0);
    }

    /// Position of the physical dielectric plane in the selected mesh coordinates.
    inline constexpr double meshInterfaceX(bool reference) {
        return INTERFACE_X + meshTranslation(reference);
    }

    /// Construct the prescribed cubic mesh with all six domain faces open.
    inline simulation::ChdrCartesianGridSettings makeGrid(int cellsPerW, bool reference) {
        const int extraExtent = reference ? 2 * MARGIN_WIDTHS : 0;
        const double h        = 1.0 / cellsPerW;
        return {{(SMALL_X_EXTENT + extraExtent) * cellsPerW,
                 (2 * SMALL_HALF_WIDTH + extraExtent) * cellsPerW,
                 (2 * SMALL_HALF_WIDTH + extraExtent) * cellsPerW},
                {h, h, h},
                0,
                {false, false, false},
                0};
    }

    /** @brief Sample the half-space at the same physical plane in either mesh.
     * @details PlanarSlab uses mesh coordinates. Translating both bounds keeps the
     * interface at the physical position specified in E21.typ. Its upper bound is
     * the high domain face, so every owned cell beyond the interface is dielectric.
     * E21-V retains the geometric sets and gives both sets unit permittivity.
     */
    inline auto materialMap(bool reference, const std::string& caseName) {
        const double highX = SMALL_X_EXTENT + (reference ? 2 * MARGIN_WIDTHS : 0);
        return material::TwoMaterialMap<material::PlanarSlab>{
            {0, meshInterfaceX(reference), highX}, caseName == "E21-V" ? 1.0 : 2.13, 1.0};
    }

    /** @brief Select O1VS, its Standard stencil and the case's Mur speed.
     * @details The manager calls setSafetyFactor before it loads the histories,
     * as in E16S.typ. The remaining settings keep staggered placement, R2 and
     * unit gauge parameter. E21.typ specifies local speed for E21 and matched
     * speed for E21-M and E21-V.
     */
    inline simulation::ChdrSolverSettings solverSettings(const std::string& caseName) {
        return {.safetyFactor_m = 0.99,
                .murSpeed_m =
                    caseName == "E21" ? solver::MurSpeed::local() : solver::MurSpeed::matched()};
    }

    /** @brief Load one history from the E03 pulse at common physical sample positions.
     * @details Subtract the integer mesh translation before multiplying by the
     * spacing. A small-box cell and its reference cell then supply identical
     * coordinates to the existing E03 sampler, including on the nonbinary meshes.
     * Native offsets come from the constructed LevelContract. The pulse has
     * vacuum speed, its center at the physical origin and sharpness eight, as
     * specified in E21.typ and E03.typ, initialization.
     */
    inline void writePulseHistory(AJFourFieldsType& field, const LevelContract& contract,
                                  std::array<double, 4> times, int translationCells) {
        const auto view  = field.getView();
        const auto h     = field.get_mesh().getMeshSpacing();
        const auto local = field.getLayout().getLocalNDIndex();
        const ippl::Vector<int, 3> first(local[0].first(), local[1].first(), local[2].first());
        const ippl::Vector<double, 4> labels(times[0], times[1], times[2], times[3]);
        const int ghost  = field.getNghost();
        const auto pulse = INITIAL_PULSE;
        Kokkos::parallel_for(
            "E21 initial pulse histories", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k) {
                const ippl::Vector<int, 3> cell(i + first[0] - ghost - translationCells,
                                                j + first[1] - ghost - translationCells,
                                                k + first[2] - ghost - translationCells);
                for (unsigned c = 0; c < 4; ++c) {
                    const auto offset = contract.positionOffset(
                        c == 0 ? Quantity::Phi : Quantity::VectorPotential, c == 0 ? 0 : c - 1);
                    view(i, j, k)[c] = pulse((cell[0] + 0.5 + offset[0]) * h[0],
                                             (cell[1] + 0.5 + offset[1]) * h[1],
                                             (cell[2] + 0.5 + offset[2]) * h[2], labels[c], c);
                }
            });
        Kokkos::fence();
    }

    /** @brief Supply both native histories and reconstruct the initial R2 fields.
     * @details E03.typ defines direct sampling of both histories. Scalar and vector
     * labels are taken separately from LevelContract, and the preceding history
     * is one solver step earlier. prepareHistories supplies the physical ghost
     * closure used by the subsequent update and reconstruction.
     */
    inline void loadPulse(Simulation& simulation, int cellsPerW, bool reference) {
        auto& state = simulation.solver();
        state.markHistoryLoaded();
        const double a   = state.labelTime(Quantity::VectorPotential, 0);
        const double phi = state.labelTime(Quantity::Phi, 0), dt = state.getDt();
        const int translationCells = static_cast<int>(meshTranslation(reference)) * cellsPerW;
        writePulseHistory(state.A_n, state.levelContract(), {phi, a, a, a}, translationCells);
        writePulseHistory(state.A_nm1, state.levelContract(), {phi - dt, a - dt, a - dt, a - dt},
                          translationCells);
        state.prepareHistories();
        state.evaluateInitialFields();
    }

    /// Own one initialized box at a fixed address, so the reference box can be released early.
    inline std::unique_ptr<Simulation> makeBox(int cellsPerW, bool reference,
                                               const std::string& caseName) {
        auto box = std::make_unique<Simulation>(makeGrid(cellsPerW, reference),
                                                materialMap(reference, caseName),
                                                solverSettings(caseName));
        loadPulse(*box, cellsPerW, reference);
        return box;
    }
}  // namespace chdr::experiments::e21
