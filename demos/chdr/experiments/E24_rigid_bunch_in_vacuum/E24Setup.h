/** @file E24Setup.h
 * @brief The box, the material and the solver configuration of E24.typ.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <cmath>
#include <stdexcept>

#include "core/material/MaterialOwner.h"
#include "core/simulation/ChDRSimulationManager.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Bunch.h"

namespace chdr::experiments::e24 {
    /// O1VS over the Standard stencil, the solver of E24.typ, section "solver configuration".
    using Simulation = simulation::ChDRSimulationManager<>;
    using Solver     = Simulation::Solver;

    /// The levels: number p of cells per millimeter.
    inline constexpr std::array<int, 4> LEVELS{2, 4, 8, 12};

    /// Vacuum, \f$\varepsilon_r = 1\f$ in every cell.
    struct Vacuum {
        KOKKOS_INLINE_FUNCTION double operator()(material::CellIndex, material::Position,
                                                 bool& marked) const {
            marked = false;
            return 1.0;
        }
    };
    static_assert(material::PermittivitySampler<Vacuum>);

    /** @brief The periodic box of E24.typ with p cells per millimeter.
     * @details The cells are cubes of the width 1/p. The MPI decomposition is along z, so
     * every rank owns whole planes z = const.
     * @throws std::invalid_argument If p is not one of LEVELS.
     */
    inline simulation::ChdrCartesianGridSettings makeGrid(int cellsPerMillimeter) {
        bool known = false;
        for (int level : LEVELS)
            known = known || level == cellsPerMillimeter;
        if (!known)
            throw std::invalid_argument("E24 has the levels 2, 4, 8 and 12 cells per millimeter");
        std::array<int, 3> cells{};
        for (unsigned d = 0; d < 3; ++d)
            cells[d] = static_cast<int>(std::lround(BOX_LENGTH[d] * cellsPerMillimeter));
        const double h = 1.0 / cellsPerMillimeter;
        return {cells, {h, h, h}, 0, {true, true, true}, 2};
    }

    /** @brief O1VS with \f$\alpha = 1\f$, staggered placement, R2 and the safety factor 0.99.
     * @details The manager selects the time step with ChdrSolver::setSafetyFactor() before the
     * start is loaded, as in E16-S. The other values are the defaults of ChdrSolverSettings,
     * which E24.typ names explicitly. requireConfiguration() checks them after construction.
     */
    inline simulation::ChdrSolverSettings solverSettings() {
        return {
            .safetyFactor_m   = 0.99,
            .reconstruction_m = EBReconstructionConvention::R2,
            .spatial_m        = SpatialDiscretization::Staggered,
            .formulation_m = solver::FormulationParameters{solver::MaterialFormulation::O1VS, 1}};
    }

    /// Refuse a solver whose configuration differs from E24.typ.
    inline void requireConfiguration(const Solver& solver) {
        if (Solver::stencil() != solver::Stencil::Standard || !solver.hasMaterial()
            || solver.formulationParameters().formulation_m != solver::MaterialFormulation::O1VS
            || solver.formulationParameters().alpha_m != 1.0
            || solver.ebReconstructionConvention() != EBReconstructionConvention::R2
            || solver.spatialDiscretization() != SpatialDiscretization::Staggered
            || solver.homogeneousPermittivity() != 1.0)
            throw std::invalid_argument("E24 needs O1VS, alpha 1, Standard, R2, staggered, vacuum");
    }
}  // namespace chdr::experiments::e24
