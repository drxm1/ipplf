/** @file test_checks.cpp
 * @brief Checks of the E25 inputs, the time step, the material and the source.
 * @details Each check throws with the name of the failed relation. The program runs on one or
 * more MPI ranks; every reduction is global. The source checks use a box that is smaller than
 * the boxes of E25.typ, with the level p = 2 and the gap 2 mm.
 */
#include "Ippl.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Bunch.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Setup.h"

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

    /** @brief Every input of the folder passes validateInput() and has the scales of E25.typ.
     * @details The folder holds one input for each run of the table of the runs of E25.typ.
     * The bunch of every input must have the normalized charge \f$-1\f$.
     */
    void checkInputs() {
        int count = 0;
        for (const auto& entry : std::filesystem::directory_iterator(E25_INPUT_DIRECTORY)) {
            const auto plan = validateInput(input::readRunInput(entry.path().string()));
            expectBelow(plan.bunch_m.charge_m + 1.0, 1e-15,
                        "normalized charge of " + entry.path().filename().string());
            ++count;
        }
        expectBelow(count - 20, 0.0, "number of inputs");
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

    /** @brief validateInput() refuses 10 inputs that each break one rule of E25.typ, and
     * requireExactlyZeroCopies() refuses a bunch whose omitted copies reach the box.
     */
    void checkRefusals() {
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
        for (const auto& [from, to] : changes) {
            bool refused = false;
            try {
                validateInput(changedInput(from, to));
            } catch (const std::invalid_argument&) {
                refused = true;
            }
            expectBelow(refused ? 0.0 : 1.0, 0.0, "refusal of the input with " + to);
        }
        auto bunch     = smallPlan().bunch_m;
        bunch.sigmaZ_m = 15.0;
        bool refused   = false;
        try {
            requireExactlyZeroCopies(bunch, 0.2);
        } catch (const std::invalid_argument&) {
            refused = true;
        }
        expectBelow(refused ? 0.0 : 1.0, 0.0, "refusal of a bunch of 15 mm");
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
     * of the small box; the main run must have the dielectric below it.
     */
    void checkMaterials() {
        auto plan           = smallPlan();
        const auto grid     = makeGrid(plan.level_m, plan.case_m.box_m);
        const auto settings = solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m));
        Simulation main(grid, materialMap(plan), settings);
        checkMaterial(main, interfaceMeshX(plan.case_m.box_m, *plan.gap_m), 2.13);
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
}  // namespace

int main(int argc, char** argv) {
    ippl::initialize(argc, argv);
    int status = 0;
    try {
        checkStepsPerPass();
        checkInputs();
        checkRefusals();
        checkMaterials();
        checkSource();
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        status = 1;
    }
    ippl::finalize();
    return status;
}
