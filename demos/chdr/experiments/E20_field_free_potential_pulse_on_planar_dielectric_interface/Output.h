/** @file Output.h
 * @brief Native potential and field profiles and run metadata for E20.
 */
#pragma once

#include <array>

#include "core/output/RunRecord.h"
#include "experiments/E16E17_normal_incidence_on_planar_dielectric_interface/E16E17Output.h"
#include "experiments/E20_field_free_potential_pulse_on_planar_dielectric_interface/Setup.h"

namespace chdr::experiments::e20 {
    using MeasurementCsv = e16e17::MeasurementCsv;
    using ProfileCsv     = e16e17::ProfileCsv<Reference>;

    namespace outputDetail {
        /// Reference owns the analytic potentials and the mean of the two Az limits at the face.
        inline double referenceValue(const Reference& reference, Quantity quantity,
                                     const std::array<double, 3>& point, double time, unsigned) {
            if (quantity == Quantity::Phi)
                return reference.phi(point[2], time);
            return quantity == Quantity::VectorPotential ? reference.Az(point[2], time) : 0.0;
        }
    }  // namespace outputDetail

    /** @brief Save current phi and Az and reconstructed Ez at one completed step count.
     * @details The three channels use their own LevelContract times and positions.
     * ProfileCsv gathers the native samples on the E16 line and writes the shared CSV format.
     * The component names and storage indices follow E20.typ, section "saved output".
     */
    inline void observeProfiles(Solver& solver, ProfileCsv& profiles, const Checkpoint& point,
                                long long step) {
        profiles.writeComponent(solver.A_n, Quantity::Phi, 0, 0, "phi", point.name_m,
                                point.target_m, step, solver.labelTime(Quantity::Phi, step),
                                outputDetail::referenceValue);
        profiles.writeComponent(
            solver.A_n, Quantity::VectorPotential, 2, 3, "Az", point.name_m, point.target_m, step,
            solver.labelTime(Quantity::VectorPotential, step), outputDetail::referenceValue);
        profiles.writeComponent(
            solver.electricField(), Quantity::Electric, 2, 2, "Ez", point.name_m, point.target_m,
            step, solver.labelTime(Quantity::Electric, step), outputDetail::referenceValue);
    }

    /// Record the common observation steps and the actual times of all three channels.
    inline void recordTargets(output::RunRecordDescription& description, const Solver& solver,
                              const std::array<Checkpoint, 3>& points, int stride) {
        auto schedule              = description.effective_m["observations"];
        schedule["history_every"]  = stride;
        schedule["protocol_steps"] = points.back().fieldStep_m;
        for (const auto& point : points) {
            auto target           = schedule[point.name_m];
            target["target_time"] = point.target_m;
            target["step"]        = point.fieldStep_m;
            target["phi_time"]    = solver.labelTime(Quantity::Phi, point.fieldStep_m);
            target["potential_time"] =
                solver.labelTime(Quantity::VectorPotential, point.fieldStep_m);
            target["field_time"] = solver.labelTime(Quantity::Electric, point.fieldStep_m);
        }
    }

    /// Publish the completed configuration after both CSV writers have closed successfully.
    inline void recordRun(Simulation& simulation, const input::ChdrYamlRunInput& request,
                          const simulation::ChdrCartesianGridSettings& grid,
                          const Reference& reference, const std::array<Checkpoint, 3>& points,
                          int steps, int stride) {
        auto description =
            output::describeRun("chdr-experiment-e20", grid, simulation.solver(), steps,
                                "E20 field-free potential pulse at a planar dielectric interface");
        reference.record(description.effective_m["analytic_reference"], request.caseName_m);
        description.effective_m["material/epsilon_side1"] = reference.epsilon1_m;
        description.effective_m["material/epsilon_side2"] = reference.epsilon2_m;
        description.effective_m["material/interface_z"]   = reference.zf_m;
        description.effective_m["material/side2_cell_count"] =
            simulation.material().statistics().marked_m;
        description.effective_m["measurements/file"]        = "measurements.csv";
        description.effective_m["measurements/identifiers"] = "E20.meas01,E20.meas02,E20.meas03";
        description.effective_m["profiles/file"]            = "profiles.csv";
        description.effective_m["profiles/components"]      = "phi,Az,Ez";
        recordTargets(description, simulation.solver(), points, stride);
        output::writeRunRecord(request.outputDirectory_m, request, description,
                               simulation.solver().A_n.getLayout().comm);
    }
}  // namespace chdr::experiments::e20
