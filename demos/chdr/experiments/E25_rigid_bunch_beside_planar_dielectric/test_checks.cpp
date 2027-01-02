/** @file test_checks.cpp
 * @brief Checks of the E25 inputs, the runs with frames, the time step, the places of the
 * energy and field measurements, the material, the source, the start and the residuals of
 * E25.meas08.
 * @details Each check throws with the name of the failed relation. The program runs on one or
 * more MPI ranks; every reduction is global. The source checks use a box that is smaller than
 * the boxes of E25.typ, with the level p = 2 and the gap 2 mm.
 * A current impulse at a dielectric sphere tests both gauge policies with TwoColor.
 * It checks the residuals after 1 and 32 solves, the energies after the first solve
 * and the conservation of the vector potential energy.
 */
#include "Ippl.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "core/base/LevelContract.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Bunch.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Energy.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Fields.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Residuals.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Setup.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Start.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Video.h"
#include "opt-in/diagnostics/AlignedFieldEnergy.h"
#include "opt-in/diagnostics/FieldEnergy.h"

namespace {
    using namespace chdr;
    using namespace chdr::experiments::e25;

    /// Keep each check active in optimized builds and name the failed relation.
    void expectBelow(double value, double bound, const std::string& name) {
        if (!std::isfinite(value) || std::abs(value) > bound) {
            std::ostringstream message;
            message << "E25 " << name << ": got " << std::scientific << value << ", bound "
                    << bound;
            throw std::runtime_error(message.str());
        }
    }

    /// Expect that an action throws an exception of the type Refusal.
    template <class Refusal = std::invalid_argument, class Action>
    void expectRefusal(Action action, const std::string& name) {
        bool refused = false;
        try {
            action();
        } catch (const Refusal&) {
            refused = true;
        }
        expectBelow(refused ? 0.0 : 1.0, 0.0, "refusal of " + name);
    }

    /** @brief M of the four levels for 60 MeV: 186, 372, 557 and 743.
     * @details The numbers are those of the table of the levels in E25.typ, which the
     * specification computes with the same formula from \f$\gamma\f$ and \f$\beta\f$ of
     * chdr_1d.py.
     */
    void checkStepsPerPass() {
        const double beta = betaOf(1.0 + 6.0e7 / ELECTRON_REST_ENERGY_EV);
        const std::array<int, 4> expected{186, 372, 557, 743};
        for (std::size_t n = 0; n < LEVELS.size(); ++n) {
            const double h = 1.0 / LEVELS[n];
            expectBelow(stepsPerPass(beta, stabilityBound({h, h, 0.5 * h})) - expected[n], 0.0,
                        "steps per pass of p = " + std::to_string(LEVELS[n]));
        }
    }

    /// Name the failed relation if `holds` is false.
    void expectTrue(bool holds, const std::string& name) {
        expectBelow(holds ? 0.0 : 1.0, 0.0, name);
    }

    /** @brief The field places of a main input fit into its box and lie where E25.typ puts
     * them, in the coordinates of E25.typ.
     * @details The probe cell has the lower corner (-1, 0, 0) mm. The first cell center of the
     * profile along x is the first at or above -20 mm, its last the last at or below
     * \f$a - 4\sigma_\perp\f$. The profile q along y has its lower x-faces at \f$-(3q - 1)\f$ mm.
     */
    void checkFieldPlaces(const RunPlan& plan, const std::array<int, 3>& cells) {
        const auto places = fieldPlaces(plan);
        requireFieldPlaces(places, cells);
        const double h  = 1.0 / plan.level_m;
        const auto face = [&](int i) {
            return i * h + places.corner_m[0];
        };
        const auto& probe = places.probe_m.first_m;
        expectBelow(face(probe[0]) + PROBE_DEPTH, 1e-12, "lower x-face of the probe");
        expectBelow(probe[1] * h + places.corner_m[1], 1e-12, "lower y-face of the layer j_0");
        expectBelow(probe[2] * 0.5 * h + places.corner_m[2], 1e-12, "lower z-face of k_0");
        const double first = face(places.profileX_m.first_m[0]) + 0.5 * h;
        const double last  = face(places.profileX_m.last_m[0]) + 0.5 * h;
        const double end   = *plan.gap_m - PROFILE_CLEARANCE_IN_WIDTHS * plan.bunch_m.sigmaPerp_m;
        expectTrue(first >= -PROFILE_DEPTH - 1e-12 && first - h < -PROFILE_DEPTH,
                   "start of the profile along x");
        expectTrue(last <= end + 1e-12 && last + h > end, "end of the profile along x");
        for (int q = 1; q <= PROFILE_COUNT; ++q)
            expectBelow(face(places.profilesY_m[q - 1].first_m[0]) + PROFILE_SPACING * q - 1.0,
                        1e-12, "lower x-face of the profile " + std::to_string(q));
    }

    /** @brief The profile along x of a main run has its sample of \f$E_x\f$ on the interface in
     * the cell just below it, with the LevelContract of E25.typ (R2, staggered).
     */
    void checkInterfaceSample(const RunPlan& plan) {
        const LevelContract contract{EBReconstructionConvention::R2,
                                     SpatialDiscretization::Staggered};
        const auto places = fieldPlaces(plan);
        const auto cell   = interfaceSampleCell(places, contract, plan.level_m);
        expectBelow((cell[0] + 1.0) / plan.level_m + places.corner_m[0], 1e-12,
                    "upper x-face of the cell of the sample of E_x on the interface");
    }

    /** @brief Every input of the folder passes validateInput() and has the scales of E25.typ.
     * @details The folder holds one input for each run of the table of the runs of E25.typ.
     * The bunch of every input must have the normalized charge \f$-1\f$, the energy
     * measurements of every gap that the run measures must fit into its box, and so must the
     * field measurements of a main run.
     */
    void checkInputs() {
        int count = 0;
        for (const auto& entry : std::filesystem::directory_iterator(E25_INPUT_DIRECTORY)) {
            const auto plan  = validateInput(input::readRunInput(entry.path().string()));
            const auto cells = makeGrid(plan.level_m, plan.case_m.box_m).cells_m;
            expectBelow(plan.bunch_m.charge_m + 1.0, 1e-15,
                        "normalized charge of " + entry.path().filename().string());
            for (double gap : measuredGaps(plan))
                requireEnergyPlaces(energyPlaces(plan, gap), cells);
            if (plan.gap_m) {
                checkFieldPlaces(plan, cells);
                checkInterfaceSample(plan);
            }
            ++count;
        }
        expectBelow(count - 20, 0.0, "number of inputs");
    }

    /// Exactly the five inputs that the run table of E25.typ marks save frames, in its layers.
    void checkVideoRuns() {
        std::vector<std::string> marked;
        for (const auto& entry : std::filesystem::directory_iterator(E25_INPUT_DIRECTORY))
            if (const auto layer =
                    videoLayer(validateInput(input::readRunInput(entry.path().string()))))
                marked.push_back(entry.path().stem().string()
                                 + (*layer == VideoLayer::J0 ? " j_0" : " k_0"));
        std::sort(marked.begin(), marked.end());
        const std::vector<std::string> expected{"E25-a2-p4 j_0", "E25-a8-p2 k_0", "E25-a8-p4 j_0",
                                                "E25-control-p2 j_0", "E25-control-p4 j_0"};
        expectTrue(marked == expected, "inputs that save frames");
    }

    /// The plan of a main run of gap 2 mm on p = 2 in a small box.
    RunPlan smallPlan() {
        const double gamma = 1.0 + 6.0e7 / ELECTRON_REST_ENERGY_EV;
        return {{"E25", false, {5.0, 6.0, 5.0, 4.0, 4.5}},
                {gamma, betaOf(gamma), -1.0, 3.0, 0.5},
                2.13,
                2.0,
                2};
    }

    /// Read an input that differs from inputs/E25-a2-p2.yaml by one replaced text.
    input::ChdrYamlRunInput changedInput(const std::string& from, const std::string& to) {
        std::ifstream file(std::string(E25_INPUT_DIRECTORY) + "/E25-a2-p2.yaml");
        std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (text.find(from) == std::string::npos)
            throw std::runtime_error("E25 test input lacks " + from);
        text.replace(text.find(from), from.size(), to);
        const auto path = std::filesystem::temp_directory_path()
                          / ("e25-input-" + std::to_string(getpid()) + ".yaml");
        std::ofstream(path) << text;
        auto request = input::readRunInput(path.string());
        std::filesystem::remove(path);
        return request;
    }

    /// validateInput() refuses 10 inputs that each break one rule of E25.typ.
    void checkInputRefusals() {
        const std::vector<std::array<std::string, 2>> changes{
            {"case: E25", "case: E26"},
            {"length_m: 1.0e-3", "length_m: 2.0e-3"},
            {"charge_density_C_m3: 5.0", "charge_density_C_m3: 4.0"},
            {"gap_m: 2.0e-3", "gap_m: 2.25e-3"},
            {"case: E25", "case: E25-C"},
            {"epsilon_r: 2.13", "epsilon_r: 0.5"},
            {"cells_per_m: 2000", "cells_per_m: 3000"},
            {"gap_m: 2.0e-3", "gap_m: 1.0e-3"},
            {"output:", "observations: {video: {enabled: true}}\noutput:"},
            {"kinetic_energy_eV: 6.0e7", "kinetic_energy_eV: -1.0"}};
        for (const auto& [from, to] : changes)
            expectRefusal(
                [&] {
                    validateInput(changedInput(from, to));
                },
                "the input with " + to);
    }

    /** @brief requireExactlyZeroCopies() refuses a bunch whose omitted copies reach the box,
     * requireEnergyPlaces() refuses side surfaces whose probes reach the outermost cell rows, and
     * requireFieldPlaces() refuses the profiles of the small box, which reach below its Mur face
     * in the dielectric.
     */
    void checkBoxRefusals() {
        auto bunch     = smallPlan().bunch_m;
        bunch.sigmaZ_m = 15.0;
        expectRefusal(
            [&] {
                requireExactlyZeroCopies(bunch, 0.2);
            },
            "a bunch of 15 mm");
        auto plan                = smallPlan();
        plan.case_m.box_m.side_m = 4.5;
        expectRefusal(
            [&] {
                requireEnergyPlaces(energyPlaces(plan, 2.0),
                                    makeGrid(plan.level_m, plan.case_m.box_m).cells_m);
            },
            "side surfaces half a millimeter inside the Mur faces");
        expectRefusal(
            [&] {
                requireFieldPlaces(fieldPlaces(smallPlan()),
                                   makeGrid(plan.level_m, plan.case_m.box_m).cells_m);
            },
            "field probes below the Mur face in the dielectric");
    }

    /// Zero potentials. Loading them fixes the time step, which the amounts copy.
    struct ZeroPotential {
        KOKKOS_INLINE_FUNCTION double operator()(double, double, double, double, unsigned) const {
            return 0.0;
        }
    };
    static_assert(solver::FieldComponentSampler<ZeroPotential>);

    /** @brief The cells whose centers lie below the mesh coordinate `interface` have the
     * permittivity `inside`, all other owned cells one.
     * @details The count of the wrong cells is reduced over the ranks. The material field has
     * the layout and the ghost width of the potentials.
     */
    void checkMaterial(Simulation& simulation, double interface, double inside) {
        auto& solver       = simulation.solver();
        const auto epsilon = simulation.material().epsilon();
        const auto local   = solver.A_n.getLayout().getLocalNDIndex();
        const double h     = solver.A_n.get_mesh().getMeshSpacing()[0];
        const int g = solver.A_n.getNghost(), first = local[0].first();
        double wrong = 0.0;
        Kokkos::parallel_reduce(
            "E25 test material", solver.A_n.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& count) {
                const double expected = (i - g + first + 0.5) * h < interface ? inside : 1.0;
                count += epsilon(i, j, k) == expected ? 0.0 : 1.0;
            },
            wrong);
        MPI_Allreduce(MPI_IN_PLACE, &wrong, 1, MPI_DOUBLE, MPI_SUM, solver.A_n.getLayout().comm);
        expectBelow(wrong, 0.0, "cells with a wrong permittivity");
    }

    /** @brief The control has the empty slab: no marked cell and one in every cell.
     * @details The interface of the gap 2 mm of the main run lies 4 mm above the lower Mur face
     * of the small box; the main run must have the dielectric below it. \f$\varepsilon_x\f$ of
     * the sample of \f$E_x\f$ on the interface is the harmonic mean of 2.13 and 1.
     */
    void checkMaterials() {
        auto plan           = smallPlan();
        const auto grid     = makeGrid(plan.level_m, plan.case_m.box_m);
        const auto settings = solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m));
        Simulation main(grid, materialMap(plan), settings);
        checkMaterial(main, interfaceMeshX(plan.case_m.box_m, *plan.gap_m), 2.13);
        const auto sample =
            interfaceSampleCell(fieldPlaces(plan), main.solver().levelContract(), plan.level_m);
        expectBelow(facePermittivityX(main.solver(), sample) - 2 * 2.13 / 3.13, 1e-15,
                    "epsilon_x of the sample of E_x on the interface");
        plan.case_m.control_m = true;
        plan.epsilonR_m       = 1.0;
        plan.gap_m            = std::nullopt;
        Simulation control(grid, materialMap(plan), settings);
        expectBelow(double(control.material().statistics().marked_m), 0.0, "marked control cells");
        checkMaterial(control, 0.0, 1.0);
    }

    /** @brief Per column (i, j): the sum of a component over k and the sum of its magnitudes.
     * @details The columns are indexed by i N_y + j. The sums are reduced over the ranks,
     * which own whole planes z = const.
     */
    std::array<std::vector<double>, 2> columnSums(AJFourFieldsType& field, unsigned component,
                                                  const std::array<int, 3>& cells) {
        Kokkos::View<double**> sums("E25 test column sums", cells[0] * cells[1], 2);
        const auto view = field.getView();
        const int g = field.getNghost(), ny = cells[1];
        Kokkos::parallel_for(
            "E25 test column sums", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k) {
                const double value = view(i, j, k)[component];
                Kokkos::atomic_add(&sums((i - g) * ny + (j - g), 0), value);
                Kokkos::atomic_add(&sums((i - g) * ny + (j - g), 1), Kokkos::abs(value));
            });
        auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, sums);
        std::array<std::vector<double>, 2> result;
        for (unsigned s = 0; s < 2; ++s) {
            for (int c = 0; c < cells[0] * cells[1]; ++c)
                result[s].push_back(host(c, s));
            MPI_Allreduce(MPI_IN_PLACE, result[s].data(), int(result[s].size()), MPI_DOUBLE,
                          MPI_SUM, field.getLayout().comm);
        }
        return result;
    }

    /** @brief The source has no mean along z in any column (E25.typ, Eq. (E25-amounts)).
     * @details For \f$\rho\f$ and \f$J_z\f$, the largest column sum relative to the largest
     * column sum of the magnitudes must be at the level of the rounding error.
     */
    void checkColumnMean(AJFourFieldsType& field, const std::array<int, 3>& cells) {
        for (unsigned component : {0u, 3u}) {
            const auto sums = columnSums(field, component, cells);
            double sum = 0.0, scale = 0.0;
            for (std::size_t c = 0; c < sums[0].size(); ++c) {
                sum   = std::max(sum, std::abs(sums[0][c]));
                scale = std::max(scale, sums[1][c]);
            }
            expectBelow(sum / scale, 1e-14,
                        "column mean of component " + std::to_string(component));
        }
    }

    /// \f$\mathcal N_\sigma(u) = \tfrac12\operatorname{erf}(u/(\sqrt2\sigma))\f$ with std::erf.
    double cumulative(double u, double sigma) {
        return 0.5 * std::erf(u / (std::sqrt(2.0) * sigma));
    }

    /// \f$\sum_{l=-1}^{1}\mathcal N_{\sigma_z}(u - \beta t + lL_z)\f$, with \f$\beta t\f$
    /// reduced by whole periods.
    double train(double u, double time, const BunchParameters& bunch) {
        const double moved =
            bunch.beta_m * time - std::round(bunch.beta_m * time / LENGTH_Z) * LENGTH_Z;
        double sum = 0.0;
        for (int l = -1; l <= 1; ++l)
            sum += cumulative(u - moved + l * LENGTH_Z, bunch.sigmaZ_m);
        return sum;
    }

    /** @brief \f$\rho\f$ and \f$J_z\f$ of the cell with the global indices `cell` at the
     * source index n, evaluated independently from Eq. (E25-amounts) of E25.typ with std::erf.
     * @details The coordinates of the cell relative to the center of the bunch at t = 0 are
     * its mesh coordinates minus \f$(D, Y, L_z/2)\f$. The charge belongs to
     * \f$t_{n+1/2}\f$, the current to the interval from \f$t_{n-1/2}\f$ to \f$t_{n+1/2}\f$
     * through the upper z-face (R2).
     */
    std::array<double, 2> referenceAmounts(const RunPlan& plan, double timeStep, long long n,
                                           const std::array<int, 3>& cell) {
        const auto& b   = plan.bunch_m;
        const auto& box = plan.case_m.box_m;
        const double h = 1.0 / plan.level_m, hz = 0.5 * h;
        const double x = cell[0] * h - box.dielectric_m, y = cell[1] * h - box.halfY_m;
        const double z = cell[2] * hz - 0.5 * LENGTH_Z, after = (n + 0.5) * timeStep;
        const double wx   = cumulative(x + h, b.sigmaPerp_m) - cumulative(x, b.sigmaPerp_m);
        const double wy   = cumulative(y + h, b.sigmaPerp_m) - cumulative(y, b.sigmaPerp_m);
        const double line = b.charge_m * wx * wy / (h * h);
        const double rho =
            line * ((train(z + hz, after, b) - train(z, after, b)) / hz - 1.0 / LENGTH_Z);
        const double current =
            line
            * ((train(z + hz, after - timeStep, b) - train(z + hz, after, b)) / timeStep
               - b.beta_m / LENGTH_Z);
        return {rho, current};
    }

    /** @brief The value of a component of a field at a global cell index, reduced over the
     * ranks.
     * @details The ranks own whole planes z = const (makeGrid() splits along z), so the rank
     * whose z range holds the index owns the cell.
     */
    double valueAt(AJFourFieldsType& field, const std::array<int, 3>& global, unsigned component) {
        const auto local = field.getLayout().getLocalNDIndex();
        const int g      = field.getNghost();
        double value     = 0.0;
        if (global[2] >= local[2].first() && global[2] <= local[2].last()) {
            auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, field.getView());
            value     = host(global[0] - local[0].first() + g, global[1] - local[1].first() + g,
                             global[2] - local[2].first() + g)[component];
        }
        MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_SUM, field.getLayout().comm);
        return value;
    }

    /** @brief The sum of \f$\lvert J_x\rvert + \lvert J_y\rvert\f$ over the owned cells,
     * reduced over the ranks.
     */
    double transverseCurrent(AJFourFieldsType& field) {
        const auto view = field.getView();
        double sum      = 0.0;
        Kokkos::parallel_reduce(
            "E25 test transverse current", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& partial) {
                partial += Kokkos::abs(view(i, j, k)[1]) + Kokkos::abs(view(i, j, k)[2]);
            },
            sum);
        MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, field.getLayout().comm);
        return sum;
    }

    /** @brief \f$\rho\f$ and \f$J_z\f$ of three cells against referenceAmounts().
     * @details The cell (12, 10, 75) has its lower corner at the center of the bunch at
     * t = 0; the two others lie one cell away along each axis, so a shift of the bunch by one
     * cell changes their values. The bound \f$10^{-12}\f$ allows for the rounding of the
     * differences of erf, which are about \f$10^{-2}\f$ of their terms near the bunch. The
     * times \f$\beta t_{n\pm1/2}\f$ carry an absolute rounding of about \f$\epsilon\beta t\f$,
     * which the difference over one step in \f$J_z\f$ divides by \f$\beta h_t\f$, a relative
     * error of about \f$\epsilon n\f$. The bound grows by \f$10^{-15}n\f$ for it.
     */
    void checkCells(Solver& solver, const RunPlan& plan, long long n) {
        for (const std::array<int, 3>& cell :
             {std::array<int, 3>{12, 10, 75}, {13, 11, 76}, {11, 9, 74}}) {
            const auto reference = referenceAmounts(plan, solver.getDt(), n, cell);
            for (unsigned c = 0; c < 2; ++c)
                expectBelow(
                    (valueAt(solver.sourceField(), cell, c == 0 ? 0 : 3) - reference[c])
                        / reference[c],
                    1e-12 + 1e-15 * double(n),
                    (c == 0 ? "density" : "current") + std::string(", index ") + std::to_string(n));
        }
    }

    /** @brief Write the source of E25.typ in a small box and check it.
     * @details The source indices 0, 1 and 1000003 cover a time beyond many passes, where the
     * reduction by whole periods in RigidChargeAlongZ applies. The column means of
     * \f$\rho\f$ and \f$J_z\f$ must vanish to \f$10^{-14}\f$ of the column sums of the
     * magnitudes, the rounding of a sum of 150 terms. \f$J_x\f$ and \f$J_y\f$ must be zero.
     */
    void checkSource() {
        const auto plan = smallPlan();
        const auto grid = makeGrid(plan.level_m, plan.case_m.box_m);
        Simulation simulation(grid, materialMap(plan),
                              solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m)));
        auto& solver = simulation.solver();
        requireConfiguration(solver);
        requireTimeStep(solver, plan.bunch_m.beta_m);
        solver::loadHistory(solver, ZeroPotential{});
        const auto amounts = makeAmounts(solver, plan);
        for (long long n : {0LL, 1LL, 1000003LL}) {
            solver::writeSource(solver, amounts, n);
            checkColumnMean(solver.sourceField(), grid.cells_m);
            expectBelow(transverseCurrent(solver.sourceField()), 0.0, "J_x and J_y");
            checkCells(solver, plan, n);
        }
    }

    /** @brief The 16-point Gauss-Legendre rule integrates the powers up to 31 exactly.
     * @details \f$\int_{-1}^1 x^k\,\mathrm dx\f$ is \f$2/(k+1)\f$ for an even k and zero for
     * an odd k. The rule is exact up to the degree \f$2n - 1 = 31\f$ [abramowitz1964Handbook,
     * Eq. 25.4.29]. The 2n conditions fix the n nodes and the n weights, also their signs.
     */
    void checkGaussRule() {
        const GaussRule rule(GAUSS_NODES);
        for (int power = 0; power < 2 * GAUSS_NODES; ++power) {
            double sum = 0.0;
            for (std::size_t q = 0; q < rule.node_m.size(); ++q)
                sum += rule.weight_m[q] * std::pow(rule.node_m[q], power);
            expectBelow(sum - (power % 2 == 0 ? 2.0 / (power + 1) : 0.0), 1e-14,
                        "Gauss-Legendre integral of x^" + std::to_string(power));
        }
    }

    /** @brief decayConstant() is the limit of the decaying branch for \f$\xi^2 - i\epsilon\f$,
     * the causal choice of the start, and refuses \f$\xi^2 = 0\f$ and \f$\xi^2 \le -4/h^2\f$.
     * @details The comparison evaluates \f$2\operatorname{asinh}(h\sqrt{\xi^2 - i\epsilon}/2)\f$
     * with the principal branches of std::sqrt and std::asinh, which have a nonnegative real
     * part, so \f$e^{-\lambda\lvert n\rvert}\f$ decays for every \f$\epsilon > 0\f$. The values
     * of \f$\xi^2\f$ reach from the branch point to near the end \f$-4/h^2 = -16\f$ of the
     * radiating range, and one positive value checks the decaying range.
     */
    void checkCausalBranch() {
        const double h = 0.5;
        for (double xiSquared : {-1e-4, -0.3, -3.9, -15.0, 2.0}) {
            const std::complex<double> damped(xiSquared, -1e-12 * std::abs(xiSquared));
            const auto expected  = 2.0 * std::asinh(0.5 * h * std::sqrt(damped));
            const Complex lambda = decayConstant(xiSquared, h);
            expectBelow(std::abs(std::complex<double>(lambda.real(), lambda.imag()) - expected)
                            / std::abs(expected),
                        1e-9, "branch of lambda at xi^2 = " + std::to_string(xiSquared));
        }
        for (double xiSquared : {0.0, -16.0, -20.0})
            expectRefusal<std::domain_error>(
                [&] {
                    decayConstant(xiSquared, h);
                },
                "lambda at xi^2 = " + std::to_string(xiSquared));
    }

    /// The largest difference of two lines relative to the largest magnitude of the second,
    /// infinity if a value is not finite.
    double lineDifference(Kokkos::View<const Complex**, Kokkos::LayoutRight> line,
                          Kokkos::View<const Complex**, Kokkos::LayoutRight> reference) {
        double difference = 0.0, size = 0.0;
        Kokkos::parallel_reduce(
            "E25 test line difference",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {line.extent(0), line.extent(1)}),
            KOKKOS_LAMBDA(int i, int j, double& d, double& s) {
                d = Kokkos::max(d, finiteOrInfinity(Kokkos::abs(line(i, j) - reference(i, j))));
                s = Kokkos::max(s, finiteOrInfinity(Kokkos::abs(reference(i, j))));
            },
            Kokkos::Max<double>(difference), Kokkos::Max<double>(size));
        return difference / size;
    }

    /// \f$\Psi_m\f$ of one line with the n-point rule, and its relative error estimate.
    double integrateLine(const StartGeometry& geometry, const TransverseSource& source, int nodes,
                         int m, LineValues line) {
        const GaussRule rule(nodes);
        LineIntegral integral(geometry, source, rule);
        const double error = integral.integrate(lineMassSquared(geometry, m));
        Kokkos::deep_copy(line, integral.value());
        return error;
    }

    /** @brief The 10-point and the 16-point rule give the same \f$\Psi_m\f$ to
     * \f$10^{-11}\f$ of its largest value, on the standard box at p = 2.
     * @details checkStartKept() cannot see the error of the integral over \f$k_y\f$ in the
     * factor of the Green's function. The update of a node of the rule gives back its own
     * source \f$\hat w^y(k_y)\cos(k_yy_j)w^x_i\f$, so after one solve only the error of the
     * rule for the transform of \f$w^y\f$ remains. This check tests the accuracy instead. The two
     * rules have other nodes and bisect other panels, so they agree only if the error control works
     * for both. The lines are m = 1 (no branch point), m = 2 (branch point near \f$k_y = 0\f$) and
     * m = 19. The bound is ten times START_ACCURACY, for the two error estimates and the rounding
     * of the sums.
     */
    void checkIntegralRules() {
        const auto plan = smallPlan();
        const auto grid = makeGrid(2, STANDARD_BOX);
        const StartGeometry geometry{grid.spacing_m,
                                     timeStep(plan.bunch_m.beta_m, 2),
                                     plan.bunch_m,
                                     {grid.cells_m[0], grid.cells_m[1]},
                                     {STANDARD_BOX.dielectric_m, STANDARD_BOX.halfY_m}};
        const TransverseSource source(geometry);
        for (int m : {1, 2, 19}) {
            const std::string line = "line " + std::to_string(m);
            LineValues coarse("coarse", grid.cells_m[0], grid.cells_m[1] / 2);
            LineValues fine("fine", grid.cells_m[0], grid.cells_m[1] / 2);
            expectBelow(integrateLine(geometry, source, 10, m, coarse), START_ACCURACY,
                        "integral error of the 10-point rule, " + line);
            expectBelow(integrateLine(geometry, source, GAUSS_NODES, m, fine), START_ACCURACY,
                        "integral error of the 16-point rule, " + line);
            expectBelow(lineDifference(coarse, fine), 10.0 * START_ACCURACY,
                        "10-point against 16-point rule, " + line);
        }
    }

    /// The plan of the control without the dielectric on p = 2 in the small box.
    RunPlan smallControlPlan() {
        auto plan             = smallPlan();
        plan.case_m.control_m = true;
        plan.epsilonR_m       = 1.0;
        plan.gap_m            = std::nullopt;
        return plan;
    }

    /** @brief The largest difference between two potential components on the cells that are
     * not in an outermost layer along x or y, relative to the largest magnitude of the
     * component `scale` of the second, infinity if a value is not finite.
     */
    double interiorDifference(AJFourFieldsType& field, AJFourFieldsType& expected,
                              unsigned component, unsigned scale, const std::array<int, 3>& cells) {
        const auto a = field.getView(), b = expected.getView();
        const auto local = field.getLayout().getLocalNDIndex();
        const int g = field.getNghost(), firstX = local[0].first(), firstY = local[1].first();
        const int nx = cells[0], ny = cells[1];
        double difference = 0.0, size = 0.0;
        Kokkos::parallel_reduce(
            "E25 test interior difference", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& d, double& s) {
                const int x = i - g + firstX, y = j - g + firstY;
                if (x < 1 || x > nx - 2 || y < 1 || y > ny - 2)
                    return;
                const double difference = a(i, j, k)[component] - b(i, j, k)[component];
                d                       = Kokkos::max(d, finiteOrInfinity(Kokkos::abs(difference)));
                s = Kokkos::max(s, finiteOrInfinity(Kokkos::abs(b(i, j, k)[scale])));
            },
            Kokkos::Max<double>(difference), Kokkos::Max<double>(size));
        MPI_Allreduce(MPI_IN_PLACE, &difference, 1, MPI_DOUBLE, MPI_MAX, field.getLayout().comm);
        MPI_Allreduce(MPI_IN_PLACE, &size, 1, MPI_DOUBLE, MPI_MAX, field.getLayout().comm);
        return difference / size;
    }

    /** @brief One solve of the vacuum update keeps the start in every cell that the Mur update
     * does not write (E25.typ, section "start").
     * @details The start is the state that one step of the vacuum update moves by
     * \f$\beta h_t\f$ along z. After one solve with the source of E25, the current slot must
     * equal the start written at the times of the completed-solve count 1. The cells of the
     * outermost layers along x and y follow the Mur update, which the steady state of the open
     * plane does not satisfy, so they are excluded. The integral error of the start must be at
     * most START_ACCURACY. \f$\phi\f$ and \f$A_z\f$ must agree to START_ACCURACY of their
     * largest values, and \f$A_x\f$ and \f$A_y\f$ must stay zero to START_ACCURACY of the
     * largest \f$A_z\f$. The difference contains the rounding of one update and the error of
     * the rule for the transform of \f$w^y\f$ (checkIntegralRules()), which are both far
     * smaller.
     *
     * This check does not see a wrong branch of \f$\lambda\f$: the incoming wave satisfies
     * the same update. checkCausalBranch() tests the branch.
     */
    void checkStartKept() {
        const auto plan = smallControlPlan();
        const auto grid = makeGrid(plan.level_m, plan.case_m.box_m);
        Simulation simulation(grid, materialMap(plan),
                              solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m)));
        auto& solver = simulation.solver();
        expectBelow(loadStart(simulation, plan), START_ACCURACY, "integral error of the start");
        simulation.setSourceSampler(makeAmounts(solver, plan));
        simulation.advance(1, [](long long, Solver&, const material::MaterialOwner&) {});
        const auto geometry = startGeometry(solver, plan);
        AJFourFieldsType expected;
        expected.initialize(solver.A_n.get_mesh(), solver.A_n.getLayout());
        writeSlot(expected, startState(geometry, solver.A_n.getLayout().comm), geometry,
                  slotTimes(solver, 1));
        for (unsigned component : {0u, 1u, 2u, 3u})
            expectBelow(interiorDifference(solver.A_n, expected, component,
                                           component == 0 ? 0u : 3u, grid.cells_m),
                        START_ACCURACY,
                        "start after one solve, component " + std::to_string(component));
    }

    /// The sphere cuts the cells (15,16,16) and (16,16,16), on either side of the rank seam.
    struct InteriorBall {
        KOKKOS_INLINE_FUNCTION bool contains(double x, double y, double z) const {
            const double dx = x - 17.35, dy = y - 7.25, dz = z - 7.25;
            return dx * dx + dy * dy + dz * dz < 1.9 * 1.9;
        }
    };

    /** @brief Unit current through one x cell face at time zero.
     * @details With \f$h_x=1\f$, continuity (E25Residuals.h) gives the charge density
     * \f$-\Delta t\f$ in the lower cell and \f$+\Delta t\f$ in the upper one from
     * \f$t=\Delta t/2\f$ onwards. The sampler receives exactly representable coordinates.
     */
    struct CurrentImpulse {
        double step_m;
        static constexpr double FACE = 16, TRANSVERSE = 8.25;
        KOKKOS_INLINE_FUNCTION double operator()(double x, double y, double z, double t,
                                                 unsigned c) const {
            if (y != TRANSVERSE || z != TRANSVERSE)
                return 0;
            if (c == 0 && t > 0)
                return x == FACE - .5 ? -step_m : x == FACE + .5 ? step_m : 0;
            return c == 1 && x == FACE && t == 0 ? 1 : 0;
        }
    };
    static_assert(solver::FieldComponentSampler<CurrentImpulse>);

    /** @brief Energies after one solve from zero histories, from the work of the source.
     * @details Deduction from [chew2014generalizedgauge, Eqs. (16), (17)] and the discrete
     * sums of diagnostics::potentialEnergy(). The first update gives
     * \f$MA^1=\Delta t^2J^0\f$ and \f$\chi\phi^{3/2}=\Delta t^2\rho^{1/2}\f$.
     * The cross terms vanish. Thus twice the vector and scalar energies per cell volume are
     * \f$(A^1)^T J^0\f$ and \f$(\phi^{3/2})^T\rho^{1/2}\f$. Since
     * \f$E^{1/2}=-A^1/\Delta t\f$, the electric energy equals the vector energy at this time.
     */
    double firstEnergies(Solver& state, const material::MaterialOwner& owner) {
        const auto work         = ippl::innerProduct(state.A_n, state.sourceField());
        const auto squares      = ippl::innerProduct(state.magneticField(), state.magneticField());
        const double halfVolume = 0.125;
        const double vector = halfVolume * work[1], scalar = halfVolume * work[0];
        const double aligned = vector + halfVolume * (squares[0] + squares[1] + squares[2]);
        expectTrue(vector > 0 && scalar > 0, "nonzero work of the current and charge");
        const auto norm = ippl::innerProduct(state.A_n, state.A_n);
        expectTrue(norm[2] > 0 && norm[3] > 0, "coupling of the x impulse to y and z");
        const auto energy = diagnostics::potentialEnergy(state);
        expectBelow(energy.vector_m.total() / vector - 1, 1.e-10, "vector work");
        expectBelow(energy.scalar_m.total() / scalar - 1, 1.e-10, "scalar work");
        expectBelow(diagnostics::alignedFieldEnergy(state, owner) / aligned - 1, 1.e-10,
                    "aligned energy");
        return vector;
    }

    /// A single coefficient at an electric sample describes none of these three measurements.
    void checkPointwiseRefusals(Solver& state) {
        expectTrue(state.coupledAction() != nullptr, "a coupled law at the current impulse");
        expectRefusal(
            [&] {
                facePermittivityX(state, {15, 16, 16});
            },
            "one coefficient for M");
        expectRefusal(
            [&] {
                gaugeFormula(state);
            },
            "pointwise gauge formula for M");
        expectRefusal(
            [&] {
                gaussFormula(state, state.sourceField());
            },
            "pointwise Gauss formula for M");
    }

    /** @brief Measure the response to an impulse at the cell face between a black and a white
     * cut cell, on the rank boundary of two ranks.
     * @details The charge stays, so only the vector invariant must keep its value after the
     * first solve (diagnostics::potentialEnergy()). The residuals of E25 and E28 must vanish
     * to rounding at both times.
     */
    void checkCoupledResiduals(Simulation& run) {
        run.load(ZeroPotential{});
        auto& state = run.solver();
        checkPointwiseRefusals(state);
        const CurrentImpulse impulse{state.getDt()};
        run.setSourceSampler(impulse);
        Residuals check(state, experiments::e24::makeSourceWriter(impulse));
        double first = 0;
        run.advance(32, [&](long long n, Solver& current, const material::MaterialOwner& owner) {
            if (n != 1 && n != 32)
                return;
            if (n == 1)
                first = firstEnergies(current, owner);
            else
                expectBelow(diagnostics::potentialEnergy(current).vector_m.total() / first - 1,
                            1.e-10, "vector invariant");
            for (const auto& row : check.evaluate(current)) {
                expectBelow(row.rMax_m, 1.e-10, row.quantity_m);
                expectBelow(row.r2_m, 1.e-10, row.quantity_m);
            }
        });
    }

    /// The same compatible start and current on a periodic mesh, with each gauge policy.
    void checkCoupledMeasurements() {
        const simulation::ChdrCartesianGridSettings box{{32, 32, 32}, {1, .5, .5}};
        const material::TwoMaterialMap<InteriorBall> map{{}, 4., 1.};
        for (const auto policy :
             {solver::GaugeCoefficient::Uniform, solver::GaugeCoefficient::RaisedForStability}) {
            simulation::ChdrSolverSettings settings;
            settings.formulation_m->gauge_m = policy;
            Simulation run(box, map, settings,
                           material::Smoothing<material::SmoothingTreatment::TwoColor>{});
            if (ippl::Comm->size() == 2) {
                const auto x = run.solver().A_n.getLayout().getLocalNDIndex()[0];
                expectTrue(x.last() == 15 || x.first() == 16,
                           "current impulse at the rank boundary");
            }
            checkCoupledResiduals(run);
        }
    }

    /// \f$G^n\f$ of the solver's state in every owned cell, in a view with the potential's extents.
    Kokkos::View<double***> gaugeValues(Solver& solver) {
        const auto gauge = gaugeFormula(solver);
        const auto view  = solver.A_n.getView();
        Kokkos::View<double***> values("E25 test gauge", view.extent(0), view.extent(1),
                                       view.extent(2));
        Kokkos::parallel_for(
            "E25 test gauge values", solver.A_n.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k) { values(i, j, k) = gauge(i, j, k).value_m; });
        return values;
    }

    /** @brief The largest \f$\lvert\Gamma^{n-1/2} + (G^n - G^{n-1})/h_t\rvert\f$ on the cells of
     * E25.meas08 after the solve n, relative to the largest scale of \f$\Gamma^{n-1/2}\f$ there,
     * infinity if a value is not finite.
     */
    double identityDefect(Solver& solver, Kokkos::View<const double***> gaugeBefore) {
        const auto gauge         = gaugeFormula(solver);
        const auto gauss         = gaussFormula(solver, solver.sourceField());
        const auto cells         = interiorCells(solver.A_n);
        const double inverseStep = 1.0 / solver.getDt();
        double defect = 0.0, size = 0.0;
        Kokkos::parallel_reduce(
            "E25 test residual identity", solver.A_n.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& d, double& s) {
                if (!cells.contains(i, j, k))
                    return;
                const auto gamma    = gauss(i, j, k);
                const double change = (gauge(i, j, k).value_m - gaugeBefore(i, j, k)) * inverseStep;
                d = Kokkos::max(d, finiteOrInfinity(Kokkos::abs(gamma.value_m + change)));
                s = Kokkos::max(s, finiteOrInfinity(gamma.scale_m));
            },
            Kokkos::Max<double>(defect), Kokkos::Max<double>(size));
        MPI_Allreduce(MPI_IN_PLACE, &defect, 1, MPI_DOUBLE, MPI_MAX, solver.A_n.getLayout().comm);
        MPI_Allreduce(MPI_IN_PLACE, &size, 1, MPI_DOUBLE, MPI_MAX, solver.A_n.getLayout().comm);
        return defect / size;
    }

    /** @brief The gauge residual and the residual of Gauss's law of E25.meas08 satisfy
     * \f$\Gamma^{1/2} = -(G^1 - G^0)/h_t\f$ in the small box with the dielectric.
     * @details With R2, \f$\mathbf E^{1/2} = -(\mathbf A^1 - \mathbf A^0)/h_t - D^+\phi^{1/2}\f$.
     * Insert it into \f$\Gamma^{1/2}\f$, and insert the scalar update
     * \f$\chi(\phi^{3/2} - 2\phi^{1/2} + \phi^{-1/2})/h_t^2 = \sum_d D_d^-(\varepsilon_d D_d^+
     * \phi^{1/2}) + \rho^{1/2}\f$ into \f$G^1 - G^0\f$ (deduction). The identity then holds
     * in exact arithmetic in every cell whose scalar update is that of the O1VS interior. The
     * vacuum start gives a nonzero \f$G^0\f$ and \f$\Gamma^{1/2}\f$ in the dielectric (E25.typ,
     * section "Consequence for the residuals"), so the identity compares nonzero values. The
     * check sees a wrong sign, time level, face permittivity or \f$\chi\f$ in either residual,
     * and on two ranks a missing halo exchange. The bound \f$10^{-10}\f$ of the largest scale
     * leaves room for the rounding of the differences of the potentials divided by \f$h_t\f$.
     */
    void checkResidualIdentity() {
        const auto plan = smallPlan();
        Simulation simulation(makeGrid(plan.level_m, plan.case_m.box_m), materialMap(plan),
                              solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m)));
        auto& solver = simulation.solver();
        loadStart(simulation, plan);
        simulation.setSourceSampler(makeAmounts(solver, plan));
        const auto before = gaugeValues(solver);
        simulation.advance(1, [](long long, Solver&, const material::MaterialOwner&) {});
        expectBelow(identityDefect(solver, before), 1.0e-10, "Gamma^(1/2) + (G^1 - G^0)/h_t");
    }
}  // namespace

int main(int argc, char** argv) {
    ippl::initialize(argc, argv);
    int status = 0;
    try {
        checkStepsPerPass();
        checkInputs();
        checkVideoRuns();
        checkInputRefusals();
        checkBoxRefusals();
        checkMaterials();
        checkSource();
        checkGaussRule();
        checkCausalBranch();
        checkIntegralRules();
        checkStartKept();
        checkResidualIdentity();
        checkCoupledMeasurements();
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        status = 1;
    }
    ippl::finalize();
    return status;
}
