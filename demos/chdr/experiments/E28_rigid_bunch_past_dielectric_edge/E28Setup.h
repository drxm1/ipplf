/** @file E28Setup.h
 * @brief The case, the box, the material, the solver configuration and the time step of
 * E28.typ, read from an input in SI units.
 * @details The program works in the normalized units of E25.typ, section "bunch, dielectric
 * and box", which E28.typ takes over: \f$L_0 = 1\f$ mm and \f$\rho_0 = \lvert Q\rvert/L_0^3\f$,
 * so a length is in millimeters, a time is the distance in millimeters that light travels in
 * it, and the charge of the bunch is \f$-1\f$. The physical coordinates are those of E28.typ:
 * the track is the line \f$(x, y) = (a, 0)\f$, and the center of the bunch is at
 * \f$z = \beta t\f$. The core mesh starts at zero on every axis, at the lower corner of the box.
 * A physical point therefore has the mesh coordinates of its distances from the three lower
 * faces of the box (meshPoint()).
 */
#pragma once

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

#include "core/material/MaterialOwner.h"
#include "core/material/RectangleXZ.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Setup.h"

namespace chdr::experiments::e28 {
    /// O1VS over the Standard stencil, the solver of E25.typ (E28.typ, section "mesh, time step
    /// and runs").
    using Simulation = e25::Simulation;
    using Solver     = e25::Solver;
    using e25::BunchParameters;

    /// The levels: p cells per millimeter along x and y, \f$h_z = h_x/2\f$.
    inline constexpr std::array<int, 3> LEVELS{2, 4, 6};
    /// The time step is the largest \f$T/(M - 1/2)\f$ that does not exceed this fraction of the
    /// stability bound.
    inline constexpr double SAFETY_LIMIT = 0.99;
    /// \f$z_\mathrm M\f$, the plane of the entry interface, in millimeters.
    inline constexpr double ENTRY_Z = 24.0;
    /// \f$L_\mathrm d\f$, the length of the track beside the dielectric at the end of the run.
    inline constexpr double BESIDE_LENGTH = 36.0;
    /// The extra distance of each Mur face along x and y in the box of E28-L, in millimeters.
    inline constexpr double LARGE_MARGIN = 32.0;

    /// The lower and the upper face of the box along one axis, in physical millimeters.
    using FacePair = std::array<double, 2>;

    /// The faces of a box along x, y and z, in physical millimeters.
    struct BoxFaces {
        FacePair x_m, y_m, z_m;
    };
    /// The box of the main case (E28.typ, section "bunch, dielectric and box").
    inline constexpr BoxFaces STANDARD_BOX{{-84.0, 80.0}, {-64.0, 64.0}, {-25.0, 78.0}};

    /** @brief A case of E28.typ (table "The runs of E28").
     * @details E28 has the standard box. E28-L has Mur faces along x and y that are
     * LARGE_MARGIN farther out, and the same faces along z.
     */
    struct CasePlan {
        std::string name_m;
        BoxFaces box_m;
    };

    /** @brief What an input selects, in normalized units.
     * @details gap_m is a, level_m is p.
     */
    struct RunPlan {
        CasePlan case_m;
        BunchParameters bunch_m;
        double epsilonR_m, gap_m;
        int level_m;
    };

    /// E28 (main) and E28-L (Mur faces farther out along x and y).
    inline CasePlan casePlan(const std::string& name) {
        if (name == "E28")
            return {name, STANDARD_BOX};
        if (name == "E28-L") {
            const auto& box = STANDARD_BOX;
            return {name,
                    {{box.x_m[0] - LARGE_MARGIN, box.x_m[1] + LARGE_MARGIN},
                     {box.y_m[0] - LARGE_MARGIN, box.y_m[1] + LARGE_MARGIN},
                     box.z_m}};
        }
        throw std::invalid_argument("The E28 cases are E28 and E28-L");
    }

    /** @brief The level p from `cells_per_m`, the number of cells per meter along x and y.
     * @throws std::invalid_argument If p is not one of LEVELS.
     */
    inline int levelOf(const input::ChdrYamlRunInput& request) {
        const double perMillimeter =
            e25::numberParameter(request, "cells_per_m") * request.units_m.lengthFactor();
        for (int level : LEVELS)
            if (std::abs(perMillimeter - level) <= 1e-9 * level)
                return level;
        throw std::invalid_argument("E28 has the levels of 2000, 4000 and 6000 cells per m");
    }

    /** @brief Refuse a box whose faces or interfaces are not planes of cell faces of the level,
     * or whose middle plane along y is not \f$y = 0\f$.
     * @details The interfaces \f$x = 0\f$ and \f$z = z_\mathrm M\f$ are planes of cell faces on
     * every level (E28.typ, section "bunch, dielectric and box"). The start mirrors the half
     * plane \f$y > 0\f$ at the track \f$y = 0\f$.
     */
    inline void requireBoxOnCells(const BoxFaces& box, int level) {
        for (double value : {box.x_m[0], box.x_m[1], box.y_m[0], box.y_m[1]})
            e25::onCellFaces(value, level, "the faces along x and y");
        for (double value : {box.z_m[0], box.z_m[1], ENTRY_Z})
            e25::onCellFaces(value, 2 * level, "the faces along z and z_M");
        if (box.y_m[0] != -box.y_m[1])
            throw std::invalid_argument("E28 needs the track on the middle plane along y");
    }

    /// Refuse a bunch that does not lie in the vacuum beside the dielectric, or a permittivity
    /// below one.
    inline void requirePhysicalValues(const RunPlan& plan) {
        const auto& bunch = plan.bunch_m;
        const auto& box   = plan.case_m.box_m;
        if (!(bunch.sigmaZ_m > 0.0) || !(bunch.sigmaPerp_m > 0.0) || !std::isfinite(bunch.charge_m)
            || bunch.charge_m == 0.0 || !(plan.epsilonR_m >= 1.0))
            throw std::invalid_argument("E28 needs positive widths, a charge and epsilon_r >= 1");
        if (!(plan.gap_m >= 4.0 * bunch.sigmaPerp_m && plan.gap_m < box.x_m[1]))
            throw std::invalid_argument("E28 needs 4 sigma_perp <= a < the upper face along x");
    }

    /** @brief Refuse a bunch that is too long for the distances along z of E28.typ.
     * @details At t = 0 the center of the bunch is \f$z_\mathrm M \ge 8\sigma_z\f$ before the
     * dielectric, and at T it is \f$6\sigma_z\f$ or more before the Mur face ahead (E28.typ,
     * section "bunch, dielectric and box"). The bunch of E28.typ meets both bounds exactly, so
     * the comparison allows a relative rounding of \f$10^{-12}\f$.
     */
    inline void requireLongitudinalMargins(const RunPlan& plan) {
        const double length = plan.bunch_m.sigmaZ_m * (1.0 - 1e-12);
        const double ahead  = plan.case_m.box_m.z_m[1] - (ENTRY_Z + BESIDE_LENGTH);
        if (!(8.0 * length <= ENTRY_Z && 6.0 * length <= ahead))
            throw std::invalid_argument(
                "E28 needs z_M >= 8 sigma_z and 6 sigma_z before the Mur face ahead at T");
    }

    /** @brief Check an input and convert it before any field is allocated.
     * @details The input names no observation and no duration: E28.typ fixes every measurement
     * and the end of the run. The gap is rounded to the plane of cell faces that it lies on.
     */
    inline RunPlan validateInput(const input::ChdrYamlRunInput& request) {
        const auto plan = casePlan(request.caseName_m);
        input::validateObservationNames(request, {});
        input::validateParameters(request, {"kinetic_energy_eV", "charge_C", "sigma_z_m",
                                            "sigma_perp_m", "epsilon_r", "gap_m", "cells_per_m"});
        if (request.outputDirectory_m.empty() || request.duration_m || request.steps_m)
            throw std::invalid_argument("E28 needs an output directory and no duration or steps");
        e25::requireScales(request);
        const int level = levelOf(request);
        requireBoxOnCells(plan.box_m, level);
        const double gap = e25::onCellFaces(
            e25::numberParameter(request, "gap_m") / request.units_m.lengthFactor(), level,
            "the gap");
        const RunPlan run{plan, e25::bunchOf(request), e25::numberParameter(request, "epsilon_r"),
                          gap, level};
        requirePhysicalValues(run);
        requireLongitudinalMargins(run);
        return run;
    }

    /// The number of cells between two faces with this many cells per millimeter.
    inline int cellCount(const FacePair& faces, double cellsPerMillimeter) {
        return static_cast<int>(std::lround((faces[1] - faces[0]) * cellsPerMillimeter));
    }

    /** @brief The box of E28.typ with p cells per millimeter along x and y.
     * @details \f$h_x = h_y = 1/p\f$, \f$h_z = h_x/2\f$. Mur faces on all six sides of the box.
     * The MPI decomposition is along z, so every rank owns whole planes z = const.
     */
    inline simulation::ChdrCartesianGridSettings makeGrid(int level, const BoxFaces& box) {
        const double h = 1.0 / level;
        return {
            {cellCount(box.x_m, level), cellCount(box.y_m, level), cellCount(box.z_m, 2 * level)},
            {h, h, 0.5 * h},
            0,
            {false, false, false},
            2};
    }

    /// The mesh coordinates of the physical point (x, y, z).
    inline std::array<double, 3> meshPoint(const BoxFaces& box, double x, double y, double z) {
        return {x - box.x_m[0], y - box.y_m[0], z - box.z_m[0]};
    }

    /** @brief \f$\varepsilon_r\f$ in the cells whose centers have \f$x < 0\f$ and
     * \f$z > z_\mathrm M\f$, one elsewhere.
     * @details RectangleXZ takes mesh coordinates. Its bounds that are not interfaces lie one
     * millimeter outside the box, so that every cell beyond the two interfaces is selected. The
     * centers lie half a cell from the interfaces, so no center lies on one.
     */
    inline material::TwoMaterialMap<material::RectangleXZ> materialMap(const RunPlan& plan) {
        const auto& box   = plan.case_m.box_m;
        const auto corner = meshPoint(box, 0.0, 0.0, ENTRY_Z);
        return {{-1.0, corner[0], corner[2], box.z_m[1] - box.z_m[0] + 1.0}, plan.epsilonR_m, 1.0};
    }

    /** @brief \f$T = (z_\mathrm M + L_\mathrm d)/\beta\f$, the time at which the center of the
     * bunch reaches \f$z_T = z_\mathrm M + L_\mathrm d\f$ (E28.typ).
     */
    inline double endTime(double beta) {
        return (ENTRY_Z + BESIDE_LENGTH) / beta;
    }

    /** @brief M, the smallest integer with \f$T/(M - 1/2) \le 0.99\,h_\mathrm{max}\f$.
     * @details With \f$h_t = T/(M - 1/2)\f$ the R2 fields after the solve M have the time
     * \f$t_{M-1/2} = T\f$ (E28.typ, section "mesh, time step and runs"). The loops correct the
     * rounding of the ceiling.
     */
    inline int lastSolve(double beta, double bound) {
        const double limit = SAFETY_LIMIT * bound, end = endTime(beta);
        int solves = static_cast<int>(std::ceil(end / limit + 0.5));
        while (end / (solves - 0.5) > limit)
            ++solves;
        while (solves > 1 && end / (solves - 1.5) <= limit)
            --solves;
        return solves;
    }

    /// The time step \f$h_t = T/(M - 1/2)\f$ of a level.
    inline double timeStep(double beta, int level) {
        const double h = 1.0 / level;
        return endTime(beta) / (lastSolve(beta, e25::stabilityBound({h, h, 0.5 * h})) - 0.5);
    }

    /// Refuse a solver whose configuration differs from E28.typ, with its faces of the box.
    inline void requireConfiguration(const Solver& solver) {
        const auto& layout = solver.A_n.getLayout();
        if (layout.isPeriodic(0) || layout.isPeriodic(1) || layout.isPeriodic(2))
            throw std::invalid_argument("E28 needs Mur faces on all six sides of the box");
        if (Solver::stencil() != solver::Stencil::Standard || !solver.hasMaterial()
            || solver.formulationParameters().formulation_m != solver::MaterialFormulation::O1VS
            || solver.formulationParameters().alpha_m != 1.0
            || solver.ebReconstructionConvention() != EBReconstructionConvention::R2
            || solver.spatialDiscretization() != SpatialDiscretization::Staggered)
            throw std::invalid_argument("E28 needs O1VS, alpha 1, Standard, R2 and staggered");
    }

    /** @brief Refuse a time step that is not \f$T/(M - 1/2)\f$ with the smallest M.
     * @details The bound is that of the constructed solver: \f$h_t \le 0.99\,h_\mathrm{max}\f$
     * and \f$T/(M - 3/2) > 0.99\,h_\mathrm{max}\f$.
     * @return M.
     */
    inline int requireTimeStep(const Solver& solver, double beta) {
        const double limit = SAFETY_LIMIT * solver.maxStableTimeStep(), end = endTime(beta);
        const double solves = end / solver.getDt() + 0.5;
        if (!std::isfinite(solves) || !(solves >= 1.5))
            throw std::invalid_argument("E28 needs a positive time step and 0 < beta < 1");
        const int last = static_cast<int>(std::lround(solves));
        if (std::abs(solves - last) > 1e-9 * solves || solver.getDt() > limit
            || (last > 1 && end / (last - 1.5) <= limit))
            throw std::invalid_argument("E28 needs h_t = T / (M - 1/2) with the smallest M");
        return last;
    }
}  // namespace chdr::experiments::e28
