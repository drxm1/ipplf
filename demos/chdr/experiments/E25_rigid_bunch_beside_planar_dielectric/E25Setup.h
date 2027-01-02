/** @file E25Setup.h
 * @brief The case, the box, the material, the solver configuration and the time step of
 * E25.typ, read from an input in SI units.
 * @details The program works in the normalized units of E25.typ, section "bunch, dielectric
 * and box": \f$L_0 = 1\f$ mm and \f$\rho_0 = \lvert Q\rvert/L_0^3\f$, so a length is in
 * millimeters, a time is the distance in millimeters that light travels in it, and the charge
 * of the bunch is \f$-1\f$. The core mesh starts at zero on every axis. E25.typ puts the lower
 * corner of the cell (0, 0, 0) at \f$(a - D, -Y, -L_z/2)\f$, with the distance \f$D\f$ of the
 * Mur face in the dielectric from the track and the half-width \f$Y\f$ of the box. In mesh
 * coordinates the track is therefore the line \f$(D, Y)\f$ for every gap, and the dielectric
 * interface is the plane \f$D - a\f$.
 */
#pragma once

#include <array>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <string>

#include "core/input/RunInput.h"
#include "core/material/MaterialOwner.h"
#include "core/material/PlanarSlab.h"
#include "core/simulation/ChDRSimulationManager.h"

namespace chdr::experiments::e25 {
    /// O1VS over the Standard stencil, E25.typ, section "solver configuration".
    using Simulation = simulation::ChDRSimulationManager<>;
    using Solver     = Simulation::Solver;

    /// Length \f$L_z\f$ of the periodic box along z, in millimeters.
    inline constexpr double LENGTH_Z = 37.5;
    /// The levels: p cells per millimeter along x and y, \f$h_z = h_x/2\f$.
    inline constexpr std::array<int, 4> LEVELS{2, 4, 6, 8};
    /// The gaps a of the main case in millimeters. A control run measures at the places of each.
    inline constexpr std::array<double, 4> GAPS{2.0, 3.0, 5.0, 8.0};
    /// The time step is the largest \f$L_z/(\beta M)\f$ that does not exceed this fraction of
    /// the stability bound.
    inline constexpr double SAFETY_LIMIT = 0.99;
    /// Rest energy \f$m_ec_\mathrm{vac}^2\f$ of the electron in eV: 0.51099895069 MeV of CODATA
    /// 2022 [mohr2025Codata2022, Table XXXIII, p. 025002-45], the value that chdr_1d.py takes
    /// from scipy.constants.
    inline constexpr double ELECTRON_REST_ENERGY_EV = 510998.95069;

    /** @brief The distances of the faces of a box and of the measurement planes from the track.
     * @details All values are in millimeters. vacuum_m is the distance of the Mur face in the
     * vacuum, dielectric_m that of the Mur face in the dielectric, halfY_m that of the two Mur
     * faces along y. side_m is \f$Y_\mathrm{side}\f$ of the closed flux surface and window_m
     * the half-width \f$Y_\mathrm w\f$ of the window along y (E25.typ, table of the box and
     * E25.meas02, E25.meas06).
     */
    struct BoxSize {
        double vacuum_m, dielectric_m, halfY_m, side_m, window_m;
    };
    /// The box of the main case.
    inline constexpr BoxSize STANDARD_BOX{80.0, 88.0, 80.0, 76.0, 79.0};
    /// The box of the box-size case E25-L.
    inline constexpr BoxSize LARGE_BOX{160.0, 168.0, 160.0, 156.0, 159.0};

    /** @brief A case of E25.typ (table "The cases of E25").
     * @details E25 and E25-W have the standard box, E25-L the large one. E25-C is the control
     * without the dielectric, which measures at the places of every gap of GAPS. E25-W differs
     * from E25 only in \f$\sigma_\perp\f$, which the input gives.
     */
    struct CasePlan {
        std::string name_m;
        bool control_m;
        BoxSize box_m;
    };

    /// The bunch in normalized units: \f$\gamma\f$, \f$\beta\f$, \f$Q\f$, \f$\sigma_z\f$ and
    /// \f$\sigma_\perp = \sigma_x = \sigma_y\f$.
    struct BunchParameters {
        double gamma_m, beta_m, charge_m, sigmaZ_m, sigmaPerp_m;
    };

    /** @brief What an input selects, in normalized units.
     * @details gap_m is empty for a control run. level_m is p. The geometry of a run is fixed by
     * the box and the level, because the mesh is fixed relative to the bunch.
     */
    struct RunPlan {
        CasePlan case_m;
        BunchParameters bunch_m;
        double epsilonR_m;
        std::optional<double> gap_m;
        int level_m;
    };

    /// E25 (main), E25-C (control), E25-L (large box), E25-W (bunch width).
    inline CasePlan casePlan(const std::string& name) {
        if (name == "E25" || name == "E25-W")
            return {name, false, STANDARD_BOX};
        if (name == "E25-C")
            return {name, true, STANDARD_BOX};
        if (name == "E25-L")
            return {name, false, LARGE_BOX};
        throw std::invalid_argument("The E25 cases are E25, E25-C, E25-L and E25-W");
    }

    /// A finite number parameter of the input.
    inline double numberParameter(const input::ChdrYamlRunInput& request, const char* name) {
        if (request.parameters_m.has_path(name)) {
            const auto node = request.parameters_m[name];
            if (node.dtype().is_number() && node.number_of_elements() == 1
                && std::isfinite(node.to_float64()))
                return node.to_float64();
        }
        throw std::invalid_argument(std::string("The input needs a finite number parameter ")
                                    + name);
    }

    /** @brief The value in normalized units of a whole multiple of 1/p, or an exception.
     * @details A value whose product with p differs from an integer by more than \f$10^{-9}\f$
     * is not a plane of cell faces of the level.
     */
    inline double onCellFaces(double value, int cellsPerMillimeter, const char* name) {
        const double cells = value * cellsPerMillimeter;
        if (std::abs(cells - std::round(cells)) > 1e-9)
            throw std::invalid_argument(std::string("The box needs ") + name
                                        + " on a plane of cell faces of the level");
        return std::round(cells) / cellsPerMillimeter;
    }

    /** @brief The level p from `cells_per_m`, the number of cells per meter along x and y.
     * @throws std::invalid_argument If p is not one of LEVELS.
     */
    inline int levelOf(const input::ChdrYamlRunInput& request) {
        const double perMillimeter =
            numberParameter(request, "cells_per_m") * request.units_m.lengthFactor();
        for (int level : LEVELS)
            if (std::abs(perMillimeter - level) <= 1e-9 * level)
                return level;
        throw std::invalid_argument("E25 has the levels of 2000, 4000, 6000 and 8000 cells per m");
    }

    /** @brief \f$\beta = \sqrt{1-\gamma^{-2}}\f$, evaluated as
     * \f$\sqrt{\gamma-1}\sqrt{\gamma+1}/\gamma\f$ as in chdr_1d.py.
     * @throws std::invalid_argument Unless \f$1 < \gamma\f$ is finite and \f$\beta < 1\f$.
     */
    inline double betaOf(double gamma) {
        const double beta =
            gamma > 1.0 ? std::sqrt(gamma - 1.0) * std::sqrt(gamma + 1.0) / gamma : 0.0;
        if (!std::isfinite(gamma) || !(beta > 0.0 && beta < 1.0))
            throw std::invalid_argument("The bunch needs a finite gamma > 1 with beta < 1");
        return beta;
    }

    /** @brief The bunch of the input in normalized units.
     * @details \f$\gamma = 1 + E_\mathrm{kin}/(m_ec_\mathrm{vac}^2)\f$ and \f$\beta\f$ as in
     * chdr_1d.py. The charge divided by UnitSystem::chargeFactor() is the normalized charge.
     */
    inline BunchParameters bunchOf(const input::ChdrYamlRunInput& request) {
        const double gamma =
            1.0 + numberParameter(request, "kinetic_energy_eV") / ELECTRON_REST_ENERGY_EV;
        const auto& units = request.units_m;
        return {gamma, betaOf(gamma), numberParameter(request, "charge_C") / units.chargeFactor(),
                numberParameter(request, "sigma_z_m") / units.lengthFactor(),
                numberParameter(request, "sigma_perp_m") / units.lengthFactor()};
    }

    /** @brief Refuse other scales than \f$L_0 = 1\f$ mm and \f$\rho_0 = \lvert Q\rvert/L_0^3\f$.
     * @details E25.typ fixes the scales, so that the normalized charge of the bunch is
     * \f$\pm1\f$ (\f$-1\f$ for the electrons of E25.typ) and the values on the mesh have the
     * size of those of E24.
     */
    inline void requireScales(const input::ChdrYamlRunInput& request) {
        const auto& units = request.units_m;
        if (!units.isSI() || std::abs(units.lengthFactor() - 1e-3) > 1e-15)
            throw std::invalid_argument("The input needs SI units with length_m 0.001");
        const double charge = std::abs(numberParameter(request, "charge_C"));
        if (std::abs(units.chargeFactor() - charge) > 1e-12 * charge)
            throw std::invalid_argument(
                "The input needs charge_density_C_m3 = |charge_C| / length_m^3");
    }

    /// Refuse a bunch that does not lie in the vacuum or a permittivity below one.
    inline void requirePhysicalValues(const RunPlan& plan) {
        const auto& bunch = plan.bunch_m;
        if (!(bunch.sigmaZ_m > 0.0) || !(bunch.sigmaPerp_m > 0.0) || !std::isfinite(bunch.charge_m)
            || bunch.charge_m == 0.0 || !(plan.epsilonR_m >= 1.0))
            throw std::invalid_argument("E25 needs positive widths, a charge and epsilon_r >= 1");
        if (plan.case_m.control_m && plan.epsilonR_m != 1.0)
            throw std::invalid_argument("The control E25-C needs epsilon_r 1");
        if (plan.gap_m
            && (*plan.gap_m < 4.0 * bunch.sigmaPerp_m
                || *plan.gap_m >= plan.case_m.box_m.dielectric_m))
            throw std::invalid_argument("E25 needs 4 sigma_perp <= a < the dielectric distance");
    }

    /** @brief The gap of a main run, on a plane of cell faces of its level.
     * @details The interface \f$x = 0\f$ and the track \f$x = a\f$ are planes of cell faces
     * (E25.typ, "Mesh"). The track lies at the mesh coordinate \f$D\f$, so this holds when
     * \f$ap\f$ and \f$Dp\f$ are integers.
     */
    inline std::optional<double> gapOf(const input::ChdrYamlRunInput& request, const CasePlan& plan,
                                       int level) {
        onCellFaces(plan.box_m.dielectric_m, level, "the Mur face in the dielectric");
        if (plan.control_m)
            return std::nullopt;
        return onCellFaces(numberParameter(request, "gap_m") / request.units_m.lengthFactor(),
                           level, "the gap");
    }

    /** @brief Check an input and convert it before any field is allocated.
     * @details The input names no observation: E25.typ fixes every measurement.
     */
    inline RunPlan validateInput(const input::ChdrYamlRunInput& request) {
        const auto plan = casePlan(request.caseName_m);
        input::validateObservationNames(request, {});
        if (plan.control_m)
            input::validateParameters(request, {"kinetic_energy_eV", "charge_C", "sigma_z_m",
                                                "sigma_perp_m", "epsilon_r", "cells_per_m"});
        else
            input::validateParameters(
                request, {"kinetic_energy_eV", "charge_C", "sigma_z_m", "sigma_perp_m", "epsilon_r",
                          "gap_m", "cells_per_m"});
        if (request.outputDirectory_m.empty() || request.duration_m)
            throw std::invalid_argument("E25 needs an output directory and no duration");
        requireScales(request);
        const int level = levelOf(request);
        const RunPlan run{plan, bunchOf(request), numberParameter(request, "epsilon_r"),
                          gapOf(request, plan, level), level};
        requirePhysicalValues(run);
        return run;
    }

    /// The number of cells of the length along an axis with this many cells per millimeter.
    inline int cellCount(double length, double cellsPerMillimeter) {
        const double cells = length * cellsPerMillimeter;
        if (std::abs(cells - std::round(cells)) > 1e-9)
            throw std::invalid_argument("An E25 box length is not a whole number of cells");
        return static_cast<int>(std::lround(cells));
    }

    /** @brief The box of E25.typ with p cells per millimeter along x and y.
     * @details \f$h_x = h_y = 1/p\f$, \f$h_z = h_x/2\f$. Mur faces along x and y, periodic
     * along z. The MPI decomposition is along z, so every rank owns whole planes z = const.
     */
    inline simulation::ChdrCartesianGridSettings makeGrid(int level, const BoxSize& box) {
        const double h = 1.0 / level;
        return {{cellCount(box.vacuum_m + box.dielectric_m, level),
                 cellCount(2.0 * box.halfY_m, level), cellCount(LENGTH_Z, 2.0 * level)},
                {h, h, 0.5 * h},
                0,
                {false, false, true},
                2};
    }

    /** @brief The mesh coordinate x of the dielectric interface of the gap a.
     * @details The track lies at the mesh coordinate \f$D\f$, so the interface \f$x = 0\f$ lies
     * at \f$D - a\f$.
     */
    inline double interfaceMeshX(const BoxSize& box, double gap) {
        return box.dielectric_m - gap;
    }

    /** @brief \f$\varepsilon_r\f$ in the cells whose centers have \f$x < 0\f$, one elsewhere.
     * @details A control run has no dielectric: the slab is empty, and every cell has one.
     * The centers lie half a cell from the interface, so no center lies on it.
     */
    inline material::TwoMaterialMap<material::PlanarSlab> materialMap(const RunPlan& plan) {
        if (!plan.gap_m)
            return {{0, 1.0, 0.0}, 1.0, 1.0};
        return {{0, 0.0, interfaceMeshX(plan.case_m.box_m, *plan.gap_m)}, plan.epsilonR_m, 1.0};
    }

    /** @brief \f$h_\mathrm{max} = (h_x^{-2}+h_y^{-2}+h_z^{-2})^{-1/2}\f$, the stability bound of
     * the Standard stencil in the vacuum (E25.typ, "Mesh"), from solver::maxStableTimeStep().
     * @details The program checks the time step against the bound of the constructed solver
     * (requireTimeStep()).
     */
    inline double stabilityBound(const std::array<double, 3>& spacing) {
        return solver::maxStableTimeStep({spacing[0], spacing[1], spacing[2]},
                                         solver::Stencil::Standard);
    }

    /** @brief M, the smallest integer with \f$L_z/(\beta M) \le 0.99\,h_\mathrm{max}\f$.
     * @details A pass, the time \f$L_z/\beta\f$ in which the bunch crosses the box once, is
     * then exactly M steps (E25.typ, "Mesh"). The loops correct the rounding of the ceiling.
     */
    inline int stepsPerPass(double beta, double bound) {
        const double limit = SAFETY_LIMIT * bound;
        int steps          = static_cast<int>(std::ceil(LENGTH_Z / (beta * limit)));
        while (LENGTH_Z / (beta * steps) > limit)
            ++steps;
        while (steps > 1 && LENGTH_Z / (beta * (steps - 1)) <= limit)
            --steps;
        return steps;
    }

    /// The time step \f$h_t = L_z/(\beta M)\f$ of a level.
    inline double timeStep(double beta, int level) {
        const double h = 1.0 / level;
        return LENGTH_Z / (beta * stepsPerPass(beta, stabilityBound({h, h, 0.5 * h})));
    }

    /** @brief O1VS with \f$\alpha = 1\f$, staggered placement, R2, Mur faces with the speed of
     * each cell and the time step \f$h_t = L_z/(\beta M)\f$.
     * @details The manager sets the explicit step before the start is loaded. It checks the
     * step against the bound of the solver, as ChdrSolver::setSafetyFactor() does, and takes it
     * without the rounding of a product of a factor and the bound.
     */
    inline simulation::ChdrSolverSettings solverSettings(double timeStep) {
        return {
            .reconstruction_m = EBReconstructionConvention::R2,
            .spatial_m        = SpatialDiscretization::Staggered,
            .formulation_m    = solver::FormulationParameters{solver::MaterialFormulation::O1VS, 1},
            .murSpeed_m       = solver::MurSpeed::local(),
            .timeStep_m       = timeStep};
    }

    /** @brief Refuse a solver whose scheme differs from solverSettings(): O1VS with
     * \f$\alpha = 1\f$, the Standard stencil, R2 and the staggered placement, with a material.
     * @details The residuals of E25.meas08 need this scheme, whatever the faces of the box are.
     */
    inline void requireScheme(const Solver& solver) {
        if (Solver::stencil() != solver::Stencil::Standard || !solver.hasMaterial()
            || solver.formulationParameters().formulation_m != solver::MaterialFormulation::O1VS
            || solver.formulationParameters().alpha_m != 1.0
            || solver.ebReconstructionConvention() != EBReconstructionConvention::R2
            || solver.spatialDiscretization() != SpatialDiscretization::Staggered)
            throw std::invalid_argument(
                "The solver must use O1VS, alpha 1, the Standard stencil, R2 and staggered");
    }

    /** @brief Operator for a measurement that needs one permittivity per cell face.
     * @throws std::invalid_argument If the material law couples cell faces. Then its
     * diagonal B alone would give the measurement of a different material.
     */
    inline solver::O1VSOperator pointwiseOperator(const Solver& state) {
        if (state.coupledAction())
            throw std::invalid_argument("The pointwise measurement needs a diagonal material law");
        return state.o1vsOperator(state.A_n);
    }

    /// Refuse a solver whose configuration differs from E25.typ, with its faces of the box.
    inline void requireConfiguration(const Solver& solver) {
        const auto& layout = solver.A_n.getLayout();
        if (layout.isPeriodic(0) || layout.isPeriodic(1) || !layout.isPeriodic(2))
            throw std::invalid_argument("E25 needs Mur faces along x and y and a periodic z");
        requireScheme(solver);
    }

    /** @brief Refuse a time step that is not \f$L_z/(\beta M)\f$ with the smallest M.
     * @details The bound is that of the constructed solver: \f$h_t \le 0.99\,h_\mathrm{max}\f$
     * and \f$L_z/(\beta(M-1)) > 0.99\,h_\mathrm{max}\f$.
     * @return M.
     */
    inline int requireTimeStep(const Solver& solver, double beta) {
        const double limit = SAFETY_LIMIT * solver.maxStableTimeStep();
        const double steps = LENGTH_Z / (beta * solver.getDt());
        if (!std::isfinite(steps) || !(steps >= 1.0))
            throw std::invalid_argument("E25 needs a positive time step and 0 < beta < 1");
        const int passSteps = static_cast<int>(std::lround(steps));
        if (std::abs(steps - passSteps) > 1e-9 * steps || solver.getDt() > limit
            || (passSteps > 1 && LENGTH_Z / (beta * (passSteps - 1)) <= limit))
            throw std::invalid_argument("E25 needs h_t = L_z / (beta M) with the smallest M");
        return passSteps;
    }
}  // namespace chdr::experiments::e25
