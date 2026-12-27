/** @file MaterialFormulation.h
 * @brief Material selection, validity and the single host factory registration point.
 *
 * Responsibility split:
 * - chdr::material stores and samples permittivity, manages ghosts and provides derived coefficient
 * fields.
 * - chdr::solver (here) selects the equations and the update algorithm that use the material data.
 */
#pragma once

#include <memory>

#include "core/base/LevelContract.h"
#include "core/material/MaterialOwner.h"
#include "core/solver/formulation/HomogeneousUpdate.h"
#include "core/solver/formulation/MaterialStepContext.h"
#include "core/solver/formulation/O1VSUpdate.h"
#include "core/solver/operators/Operators.h"

namespace chdr::solver {
    /// Available material equations; each formulation owns its validity rule.
    enum class MaterialFormulation {
        Homogeneous,
        O1VS
    };

    /// Stable host label written alongside formulation parameters in run records.
    inline const char* formulationName(MaterialFormulation formulation) {
        switch (formulation) {
            case MaterialFormulation::Homogeneous:
                return "Homogeneous";
            case MaterialFormulation::O1VS:
                return "O1VS";
        }
        return "Unknown";
    }

    /** @brief Select the material equations and their generalized-gauge coefficient.
     * @details alpha_m is the dimensionless gauge parameter of
     * [chew2014generalizedgauge, Eqs. (15) and (18), p. 3]. The implemented
     * homogeneous Lorenz update accepts unity only; O1-VS accepts finite alpha
     * at least one with representable chi on periodic layouts; open axes require
     * unity. It is not a time-step factor.
     * gauge_m selects how O1-VS forms \f$\chi\f$ from alpha_m (GaugeCoefficient). No
     * smoothing treatment and no other setting changes it. The homogeneous update accepts
     * GaugeCoefficient::Uniform only.
     */
    struct FormulationParameters {
        MaterialFormulation formulation_m = MaterialFormulation::Homogeneous;
        double alpha_m                    = 1.0;
        GaugeCoefficient gauge_m          = GaugeCoefficient::Uniform;
    };

    /** @brief Record the solver stencil, component placement and E/B reconstruction choices.
     * @details The stencil advances potentials, spatialDiscretization_m places
     * components on the grid, and ebReconstructionConvention_m selects the field
     * reconstruction's time labels. These are separate choices, checked together
     * before base construction or formulation workspace allocation.
     */
    struct SolverDiscretizationSelection {
        Stencil stencil_m;
        SpatialDiscretization spatialDiscretization_m;
        EBReconstructionConvention ebReconstructionConvention_m;
    };

    /** @brief Refuse unsupported material equations before any solver collective.
     * @details Reads only cached, rank-identical statistics. Every participating
     * rank must supply the same parameters and selection.
     * The statistics summarize owned relative-permittivity samples over all ranks.
     * No field scan or MPI call occurs here, so a rejected common selection throws
     * on all ranks before a caller can enter base-constructor communication.
     * HomogeneousUpdate implements the constant-coefficient, unit-gauge equations
     * documented in that class. Its supported range is finite relative permittivity
     * at least one and the Standard stencil; a heterogeneous map cannot use this
     * formulation. homogeneous() checks finiteness and bitwise-equal extrema.
     * Both spatial placements and all reconstruction conventions are accepted here;
     * they do not change the formulation's potential recurrence.
     */
    inline void validateMaterialUpdate(const FormulationParameters& parameters,
                                       const material::MapStatistics& statistics,
                                       const SolverDiscretizationSelection& selection) {
        if (parameters.formulation_m != MaterialFormulation::Homogeneous)
            throw IpplException("validateMaterialUpdate", "Unknown material formulation");
        if (selection.stencil_m != Stencil::Standard || parameters.alpha_m != 1.0
            || parameters.gauge_m != GaugeCoefficient::Uniform || !statistics.homogeneous()
            || statistics.minimum_m < 1.0)
            throw IpplException("validateMaterialUpdate",
                                "Homogeneous requires Standard, finite constant permittivity >= 1, "
                                "alpha = 1 and the uniform gauge coefficient");
    }

    /** @brief Validate O1-VS or delegate to the homogeneous validity rule.
     * @details O1-VS supports staggered R2 with Standard differences,
     * finite epsilon and alpha at least one, and representable \f$\chi=\alpha\varepsilon^2\f$
     * [chew2014generalizedgauge, Eq. (18)]. Cached extrema make refusals
     * identical on all ranks. The three-argument entry remains homogeneous-only.
     * For an owner with a smoothing treatment the extrema cover every position that the
     * interface reconstruction evaluated (material::MapStatistics). Such an owner can therefore
     * be refused for a permittivity below one between the cell centers, which an owner without
     * treatment does not see.
     * Open axes require alpha = 1: otherwise transverse and longitudinal waves have
     * different speeds [chew2014generalizedgauge, section 2, text after Eq. (22)].
     * GaugeCoefficient::RaisedForStability is admitted on an open axis. It raises
     * \f$\chi\f$ only in a cell with a cell face that a cut cell changed, and the outer
     * three cell layers of an open axis count as uncut (material::OPEN_MARGIN). The cells
     * of the two outermost layers, which a Mur row reads or writes, therefore keep the
     * uniform coefficient with the parameter one. A cell of the third layer and further
     * inside can have a local parameter above one, and the update of the vector component on
     * the cell face between the second and the third layer reads the coefficient of both. No
     * stability proof covers the Mur rows, with either gauge coefficient.
     * With MurSpeed::matched(), O1-VS Mur assumes vacuum permittivity in the outer
     * layers, and the outer permittivity is not checked. MurSpeed::local() gives each
     * Mur row the speed of the cell that it writes.
     */
    inline void validateMaterialUpdate(const FormulationParameters& parameters,
                                       const material::MapStatistics& statistics,
                                       const SolverDiscretizationSelection& selection,
                                       const material::Layout& layout) {
        if (parameters.formulation_m != MaterialFormulation::O1VS) {
            validateMaterialUpdate(parameters, statistics, selection);
            return;
        }
        for (unsigned d = 0; d < 3; ++d)
            if (!layout.isPeriodic(d) && parameters.alpha_m != 1.0)
                throw IpplException("validateMaterialUpdate", "Open O1VS requires alpha = 1");
        if (parameters.gauge_m != GaugeCoefficient::Uniform
            && parameters.gauge_m != GaugeCoefficient::RaisedForStability)
            throw IpplException("validateMaterialUpdate", "Unknown gauge coefficient");
        if (selection.stencil_m != Stencil::Standard
            || selection.spatialDiscretization_m != SpatialDiscretization::Staggered
            || selection.ebReconstructionConvention_m != EBReconstructionConvention::R2
            || !statistics.allFinite_m || statistics.minimum_m < 1
            || !std::isfinite(parameters.alpha_m) || parameters.alpha_m < 1
            || !std::isfinite(parameters.alpha_m * statistics.maximum_m * statistics.maximum_m))
            throw IpplException("validateMaterialUpdate",
                                "O1VS requires Standard staggered R2, finite epsilon >= 1 at "
                                "every evaluated position (a smoothing treatment also evaluates "
                                "positions between the cell centers), alpha >= 1 and chi");
    }

    /** @brief Validate and allocate formulation workspace on the prototype's mesh/layout.
     * @details The returned object owns its scratch storage. The prototype supplies
     * the allocation geometry; it is not a destination for this factory. Its mesh
     * and layout objects must outlive the returned update. Validation is repeated
     * here so direct factory callers cannot bypass the formulation's restrictions.
     * @pre The owner and prototype use the same mesh and layout objects.
     */
    inline std::unique_ptr<MaterialUpdate> makeMaterialUpdate(
        const FormulationParameters& parameters, const material::MaterialOwner& owner,
        const SolverDiscretizationSelection& selection, AJFourFieldsType& prototype) {
        validateMaterialUpdate(parameters, owner.statistics(), selection, owner.layout());
        if (parameters.formulation_m == MaterialFormulation::O1VS)
            return std::make_unique<O1VSUpdate>(owner, parameters.alpha_m, parameters.gauge_m,
                                                prototype);
        return std::make_unique<HomogeneousUpdate>(owner.homogeneousValue(), prototype);
    }
}  // namespace chdr::solver
