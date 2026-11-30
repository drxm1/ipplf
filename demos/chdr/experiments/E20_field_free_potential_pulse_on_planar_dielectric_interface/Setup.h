/** @file Setup.h
 * @brief E16 geometry and schedule with the difference histories prescribed by E20.typ.
 */
#pragma once

#include "experiments/E16E17_normal_incidence_on_planar_dielectric_interface/E16E17Setup.h"
#include "experiments/E20_field_free_potential_pulse_on_planar_dielectric_interface/Reference.h"

namespace chdr::experiments::e20 {
    using Simulation = e16e17::Simulation;
    using Solver     = e16e17::Solver;
    using Checkpoint = e16e17::Checkpoint;
    using e16e17::cellsPerPulse;
    using e16e17::makeGrid;
    using e16e17::selectedSteps;
    using e16e17::solverSettings;

    /// Validate the case and fixed observation protocol before allocating the fields.
    inline void validateInput(const input::ChdrYamlRunInput& request) {
        if (request.caseName_m != "E20" || request.units_m.system_m != "normalized"
            || request.outputDirectory_m.empty() || request.duration_m)
            throw std::invalid_argument("E20 requires its named case, normalized units and output");
        input::validateParameters(request, {"cells_per_pulse", "carrier_wavelength"});
        input::validateObservationNames(request, {});
    }

    /// The material and carrier are those of E16, as required by E20.typ.
    inline Reference makeReference(const input::ChdrYamlRunInput& request) {
        const double wavelength = request.parameters_m.has_path("carrier_wavelength")
                                      ? e16e17::scalarParameter(request, "carrier_wavelength")
                                      : 0.25;
        if (wavelength <= 0)
            throw std::invalid_argument("carrier_wavelength must be positive");
        return Reference(1, 2.13, 2.5, 4, wavelength);
    }

    /// Apply the E16 cell-centered material map to the E20 media.
    inline auto materialMap(const Reference& reference) {
        return e16e17::materialMap(reference.epsilon1_m, reference.epsilon2_m, reference.zf_m);
    }

    /// Use the E16 observation targets and nearest-field-state selection.
    inline std::array<Checkpoint, 3> checkpoints(const Solver& solver, const Reference& reference) {
        auto points = e16e17::checkpoints(solver, reference.v1_m);
        for (auto& point : points)
            point.potentialStep_m = point.fieldStep_m;
        return points;
    }

    /** @brief Evaluate the difference histories of E20-initialization at their stored labels.
     * @details BoxSetup supplies each component's position and physical slot time.
     * The contract offsets recover the associated cell center before sampling Lambda.
     * The two vector histories are forward spatial differences of Lambda.
     * The previous scalar history is its backward time difference, with a minus sign.
     * The current scalar history adds the scalar wave update of E20-initialization.
     * This update is the uniform-medium specialization of O1VS's discretization of
     * [chew2014generalizedgauge, Eq. (16)], derived in E20.typ.
     * At both Lambda times the complete support lies in medium 1.
     * The functor contains only values and is copied into the loading kernels.
     */
    struct InitialHistory {
        Reference reference_m;
        LevelContract contract_m;
        double spacing_m;
        double dt_m;
        double vectorTime_m;
        double phiTime_m;

        /// Return one of the two loaded histories in storage order phi, Ax, Ay, Az.
        KOKKOS_INLINE_FUNCTION double operator()(double, double, double z, double time,
                                                 unsigned component) const {
            const auto quantity = component == 0 ? Quantity::Phi : Quantity::VectorPotential;
            const auto offset =
                contract_m.positionOffset(quantity, component == 0 ? 0 : component - 1);
            const double centerZ = z - offset[2] * spacing_m;
            if (component == 0)
                return scalarHistory(centerZ, time);
            if (component != 3)
                return 0;
            return (reference_m.lambda(centerZ + spacing_m, time)
                    - reference_m.lambda(centerZ, time))
                   / spacing_m;
        }

    private:
        /// Apply the two scalar formulas of E20-initialization at the contract's slot times.
        KOKKOS_INLINE_FUNCTION double scalarHistory(double z, double time) const {
            const double currentLambda  = reference_m.lambda(z, vectorTime_m);
            const double previousLambda = reference_m.lambda(z, vectorTime_m - dt_m);
            const double previousPhi    = -(currentLambda - previousLambda) / dt_m;
            if (time != phiTime_m)
                return previousPhi;
            const double difference = reference_m.lambda(z + spacing_m, vectorTime_m)
                                      - 2 * currentLambda
                                      + reference_m.lambda(z - spacing_m, vectorTime_m);
            return previousPhi
                   - dt_m * difference / (reference_m.epsilon1_m * spacing_m * spacing_m);
        }
    };

    /// Read spatial placement and history times from the constructed solver before loading.
    inline InitialHistory makeInitialHistory(const Solver& solver, const Reference& reference) {
        const auto contract = solver.levelContract();
        if (contract.spatialDiscretization_m != SpatialDiscretization::Staggered
            || contract.ebReconstructionConvention_m != EBReconstructionConvention::R2)
            throw std::invalid_argument("E20 difference histories require staggered R2");
        return {reference,
                contract,
                solver.A_n.get_mesh().getMeshSpacing()[2],
                solver.getDt(),
                solver.labelTime(Quantity::VectorPotential, 0),
                solver.labelTime(Quantity::Phi, 0)};
    }
}  // namespace chdr::experiments::e20
