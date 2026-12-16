/** @file E25Output.h
 * @brief The files of E25.typ, section "saved output", that E25.meas01 to E25.meas03 need: the
 * rows of energy.csv and the keys of run.json.
 * @details Rank zero writes every file. All ranks call every function in the same order, and a
 * failure of rank zero is broadcast before any rank continues (e24::RootTable). A gated value
 * is that of one passage (E25.typ, Eq. (E25-passage)), in SI units.
 */
#pragma once

#include <array>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/input/RunInput.h"
#include "core/output/RunRecord.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Output.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Energy.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Gates.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Setup.h"

namespace chdr::experiments::e25 {
    using e24::RootTable;

    /** @brief The energy per trajectory length and per frequency of one passage in J/(m Hz),
     * from a flux or a work in solver units (E25.typ, Eq. (E25-flux-si)).
     * @details \f$P = (U_0/c_\mathrm{vac})\,\Phi/(25L_z)\f$, with the energy scale \f$U_0\f$ of
     * UnitSystem and \f$L_z\f$ in solver units. A flux or a work per frequency has the unit of
     * an energy times a time, the time scale is \f$L_0/c_\mathrm{vac}\f$, and the trajectory
     * length of a passage is \f$L_zL_0\f$, so \f$L_0\f$ cancels. The factor \f$1/25\f$ converts
     * the product of two gated transforms to that of two transforms of one passage.
     */
    inline double energyPerLength(double solverValue, const input::UnitSystem& units) {
        return units.energyFactor() / input::UnitSystem::SPEED_OF_LIGHT_SI * solverValue
               / (PASSAGE_DIVISOR * PASSAGE_DIVISOR * LENGTH_Z);
    }

    /** @brief The rows of one gate and one gap in energy.csv, in J/(m Hz).
     * @details The quantities are `dielectric` (\f$P_\mathrm D\f$), `upward`
     * (\f$P_\mathrm U\f$), `sides` (\f$P_\mathrm{side}\f$) and `work` (\f$P_\mathrm W\f$).
     * Every rank holds the same values, so every rank refuses a value that is not finite.
     * @throws std::runtime_error If a value is not finite.
     */
    inline void writeEnergy(RootTable& table, int gate, double gap, const EnergyValues& values,
                            int stepsPerPass, double timeStep, const input::UnitSystem& units) {
        const std::array<std::pair<const char*, const std::vector<double>*>, 4> quantities{
            {{"dielectric", &values.dielectric_m},
             {"upward", &values.upward_m},
             {"sides", &values.sides_m},
             {"work", &values.work_m}}};
        for (int m = 1; m <= FREQUENCY_COUNT; ++m)
            for (const auto& [name, data] : quantities) {
                const double value = energyPerLength(data->at(m - 1), units);
                if (!std::isfinite(value))
                    throw std::runtime_error(std::string("The E25 energy ") + name
                                             + " is not finite");
                table.row(gate, gap, m, frequencyHz(m, stepsPerPass, timeStep, units), name, value);
            }
        table.flush();
    }

    /// The scales under `effective.units`, the bunch under `effective.bunch`, in the units that
    /// each key names; the widths and the gap in millimeters, the solver unit of length.
    inline void recordCase(conduit_cpp::Node& effective, const input::UnitSystem& units,
                           const RunPlan& plan) {
        effective["case"]                      = plan.case_m.name_m;
        effective["units/length_m"]            = units.lengthFactor();
        effective["units/charge_density_C_m3"] = units.chargeDensityFactor();
        effective["bunch/gamma"]               = plan.bunch_m.gamma_m;
        effective["bunch/sigma_perp"]          = plan.bunch_m.sigmaPerp_m;
        effective["bunch/sigma_z"]             = plan.bunch_m.sigmaZ_m;
        effective["bunch/charge_C"]            = plan.bunch_m.charge_m * units.chargeFactor();
        if (plan.gap_m)
            effective["bunch/a"] = *plan.gap_m;
        effective["epsilon_r"] = plan.epsilonR_m;
    }

    /** @brief The passes under `effective.passes`, the gates under `effective.gates` and the
     * integral error of the start under `effective.start`.
     * @details The keys of the gates list all GATE_COUNT gates, also in a shorter run. A gate is
     * complete if `passes.last_step` reaches its last solve, and energy.csv holds the rows of
     * the complete gates only. A fixed length also keeps the keys arrays in run.json, which
     * writes an array of one element as a number.
     */
    inline void recordPasses(conduit_cpp::Node& effective, const Solver& solver, int stepsPerPass,
                             long long lastSolve, double integralError) {
        effective["passes/steps_per_pass"] = stepsPerPass;
        effective["passes/last_step"]      = static_cast<conduit_int64>(lastSolve);
        effective["passes/safety_factor"]  = solver.getDt() / solver.maxStableTimeStep();
        std::vector<conduit_int64> first, solves;
        for (const auto& gate : gates(stepsPerPass)) {
            first.push_back(gate.firstSolve_m);
            solves.push_back(gate.solves_m);
        }
        effective["gates/first_step"].set(first);
        effective["gates/steps"].set(solves);
        effective["start/integral_error"] = integralError;
    }
}  // namespace chdr::experiments::e25
