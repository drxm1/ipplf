/** @file test_run_record.cpp
 * @brief Check the entries of the run record that name the material law of the solver.
 * @details describeRun() is called for a ChDRSimulationManager on 16 x 8 x 8 cells of three
 * different widths. A slab is normal to x, and its lower side lies at 0.3 of the layer 4, which
 * has 64 cells, unless a test says otherwise.
 * - MaterialLawOfO1VS: with Diagonal the record has the treatment, the three cell counts, both
 *   bounds and their scope, in a periodic and in an open box. The gauge coefficient is the
 *   uniform one, and the largest local gauge parameter is the parameter itself.
 * - TwoColor: the treatment, raised policy and step bound for a coupled slab and for
 *   a slab with both interfaces on cell faces, where the effective treatment is Disabled.
 * - RaisedGaugeCoefficient: with RaisedForStability and the gauge parameter 5/4 the record
 *   names the policy, the parameter and the largest local gauge parameter, which is above
 *   the parameter.
 * - MaterialLawOfHomogeneous: a Homogeneous solver records the treatment of its owner with its
 *   counts, the uniform gauge coefficient, no bound and no local gauge parameter.
 * - MaterialLawWithFlaggedCells: a requested treatment that is not in effect records its
 *   counts, here 64 flagged cells.
 * - MaterialLawWithoutTreatment: without a treatment the record has no cell count.
 *
 * Reference: the values of ChdrSolver::materialLaw(). CTest entry: chdr.input.unit.serial.
 */
#include <gtest/gtest.h>
#include <string>

#include "core/material/PlanarSlab.h"
#include "core/material/Smoothing.h"
#include "core/output/RunRecord.h"
#include "core/simulation/ChDRSimulationManager.h"

namespace {
    using namespace chdr;
    using Manager  = simulation::ChDRSimulationManager<>;
    using Diagonal = material::Smoothing<material::SmoothingTreatment::Diagonal>;
    using Slab     = material::TwoMaterialMap<material::PlanarSlab>;

    simulation::ChdrCartesianGridSettings recordBox(bool periodic) {
        return {{16, 8, 8}, {1.0 / 16, 1.5 / 16, 0.75 / 16}, 0, {periodic, periodic, periodic}};
    }

    /// Slab normal to x from lower to upper, in cell widths.
    Slab recordSlab(double inside, double outside, double lower = 4.3, double upper = 10) {
        return {material::PlanarSlab{0, lower / 16, upper / 16}, inside, outside};
    }

    /** @brief The record of an O1-VS solver names the treatment, the cut cells and both bounds.
     * @details In the periodic box all 64 cut cells are smoothed. In the open box 60 of them
     * lie in the outer layers, and the bounds describe the interior only. The transverse bound
     * is one except for the rounding of a projected permittivity.
     */
    TEST(RunRecord, MaterialLawOfO1VS) {
        for (const bool periodic : {true, false}) {
            Manager run(recordBox(periodic), recordSlab(4, 1), {}, Diagonal{});
            auto record     = output::describeRun("test", recordBox(periodic), run.solver(), 0);
            auto solver     = record.effective_m["solver"];
            const auto& law = run.solver().materialLaw();
            EXPECT_EQ(solver["smoothing_requested"].as_string(), "diagonal");
            EXPECT_EQ(solver["smoothing"].as_string(), "diagonal");
            EXPECT_EQ(solver["cut_cells"].to_uint64(), 64u);
            EXPECT_EQ(solver["flagged_cells"].to_uint64(), 0u);
            EXPECT_EQ(solver["margin_cells"].to_uint64(), periodic ? 0u : 60u);
            EXPECT_GT(law.scalarBound_m, 1);
            EXPECT_EQ(solver["scalar_bound"].to_float64(), law.scalarBound_m);
            EXPECT_DOUBLE_EQ(law.transverseBound_m, 1);
            EXPECT_EQ(solver["transverse_bound"].to_float64(), law.transverseBound_m);
            EXPECT_EQ(solver["bound_scope"].as_string(), periodic ? "periodic_box" : "interior");
            EXPECT_EQ(solver["time_step_bound"].to_float64(), run.solver().maxStableTimeStep());
            EXPECT_EQ(solver["gauge_coefficient"].as_string(), "uniform");
            EXPECT_EQ(solver["local_alpha_max"].to_float64(), 1);
        }
    }

    /** @brief The record names the raised gauge coefficient and its largest local parameter.
     * @details The upper side of this slab lies at 0.3 of the layer 5, whose cell centers lie
     * in the vacuum, and the gauge parameter is 5/4. The cells of the layer 5 are raised. Their
     * local gauge parameter is above the gauge parameter, while the scalar bound is one except
     * for a rounding. So no two of the three entries can be taken for each other.
     */
    TEST(RunRecord, RaisedGaugeCoefficient) {
        simulation::ChdrSolverSettings settings;
        settings.formulation_m = solver::FormulationParameters{
            solver::MaterialFormulation::O1VS, 1.25, solver::GaugeCoefficient::RaisedForStability};
        Manager run(recordBox(true), recordSlab(4, 1, 2, 5.3), settings, Diagonal{});
        auto record     = output::describeRun("test", recordBox(true), run.solver(), 0);
        auto solver     = record.effective_m["solver"];
        const auto& law = run.solver().materialLaw();
        EXPECT_EQ(solver["gauge_coefficient"].as_string(), "raised_for_stability");
        EXPECT_EQ(solver["formulation_alpha"].to_float64(), 1.25);
        EXPECT_GT(law.largestLocalAlpha_m, 1.5);
        EXPECT_EQ(solver["local_alpha_max"].to_float64(), law.largestLocalAlpha_m);
        EXPECT_LT(law.scalarBound_m, 1.01);
        EXPECT_EQ(solver["scalar_bound"].to_float64(), law.scalarBound_m);
    }

    /// The tag names the construction. The flag says whether a factor acts on this mesh.
    TEST(RunRecord, TwoColor) {
        using TwoColor = material::Smoothing<material::SmoothingTreatment::TwoColor>;
        simulation::ChdrSolverSettings settings;
        settings.formulation_m->gauge_m = solver::GaugeCoefficient::RaisedForStability;
        for (bool cut : {true, false}) {
            Manager run(recordBox(true), recordSlab(4, 1, cut ? 4.3 : 4), settings, TwoColor{});
            auto record     = output::describeRun("test", recordBox(true), run.solver(), 0);
            auto solver     = record.effective_m["solver"];
            const auto& law = run.solver().materialLaw();
            EXPECT_EQ(solver["smoothing_requested"].as_string(), "two_color");
            EXPECT_EQ(solver["smoothing"].as_string(), cut ? "two_color" : "disabled");
            EXPECT_EQ(solver["coupled_permittivity"].to_int64(), cut ? 1 : 0);
            EXPECT_EQ(solver["gauge_coefficient"].as_string(), "raised_for_stability");
            EXPECT_EQ(solver["cut_cells"].to_uint64(), cut ? 64u : 0u);
            EXPECT_EQ(solver["scalar_bound"].to_float64(), law.scalarBound_m);
            EXPECT_EQ(solver["transverse_bound"].to_float64(), law.transverseBound_m);
            EXPECT_EQ(solver["time_step_bound"].to_float64(), run.solver().maxStableTimeStep());
        }
    }

    /// A Homogeneous solver records the treatment of its owner and no bound of O1-VS.
    TEST(RunRecord, MaterialLawOfHomogeneous) {
        simulation::ChdrSolverSettings settings;
        settings.formulation_m = solver::FormulationParameters{};
        Manager run(recordBox(true), recordSlab(2, 2), settings, Diagonal{});
        auto record = output::describeRun("test", recordBox(true), run.solver(), 0);
        auto solver = record.effective_m["solver"];
        EXPECT_EQ(solver["formulation"].as_string(), "Homogeneous");
        EXPECT_EQ(solver["smoothing_requested"].as_string(), "diagonal");
        EXPECT_EQ(solver["smoothing"].as_string(), "disabled");
        EXPECT_EQ(solver["cut_cells"].to_uint64(), 0u);
        EXPECT_FALSE(solver.has_child("scalar_bound"));
        EXPECT_FALSE(solver.has_child("transverse_bound"));
        EXPECT_FALSE(solver.has_child("bound_scope"));
        EXPECT_EQ(solver["gauge_coefficient"].as_string(), "uniform");
        EXPECT_FALSE(solver.has_child("local_alpha_max"));
    }

    /** @brief A requested treatment that is not in effect records its counts.
     * @details The sheet contains the cell centers of the layer 4 and none of its corners, so
     * its 64 cells are flagged and none is cut.
     */
    TEST(RunRecord, MaterialLawWithFlaggedCells) {
        Manager run(recordBox(true), recordSlab(4, 1, 4.25, 4.75), {}, Diagonal{});
        auto record = output::describeRun("test", recordBox(true), run.solver(), 0);
        auto solver = record.effective_m["solver"];
        EXPECT_EQ(solver["smoothing_requested"].as_string(), "diagonal");
        EXPECT_EQ(solver["smoothing"].as_string(), "disabled");
        EXPECT_EQ(solver["cut_cells"].to_uint64(), 0u);
        EXPECT_EQ(solver["flagged_cells"].to_uint64(), 64u);
        EXPECT_EQ(solver["margin_cells"].to_uint64(), 0u);
        EXPECT_EQ(solver["scalar_bound"].to_float64(), 1);
    }

    /// Without a treatment no interface was looked for, and the record has no cell count.
    TEST(RunRecord, MaterialLawWithoutTreatment) {
        Manager run(recordBox(true), recordSlab(4, 1));
        auto record = output::describeRun("test", recordBox(true), run.solver(), 0);
        auto solver = record.effective_m["solver"];
        EXPECT_EQ(solver["smoothing_requested"].as_string(), "disabled");
        EXPECT_EQ(solver["smoothing"].as_string(), "disabled");
        EXPECT_FALSE(solver.has_child("cut_cells"));
        EXPECT_FALSE(solver.has_child("flagged_cells"));
        EXPECT_FALSE(solver.has_child("margin_cells"));
        EXPECT_EQ(solver["scalar_bound"].to_float64(), 1);
        EXPECT_EQ(solver["bound_scope"].as_string(), "periodic_box");
    }
}  // namespace
