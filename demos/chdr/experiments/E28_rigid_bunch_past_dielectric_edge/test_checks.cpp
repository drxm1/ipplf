/** @file test_checks.cpp
 * @brief Checks of the E28 inputs, the time step, the material and the source.
 * @details Each check throws with the name of the failed relation. The program runs on one or
 * more MPI ranks; every reduction is global. The material and source checks use a box that is
 * smaller than the box of E28.typ, with the level p = 2 and the gap 3 mm.
 */
#include "Ippl.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Bunch.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Setup.h"

namespace {
    using namespace chdr;
    using namespace chdr::experiments::e28;
    namespace e25 = chdr::experiments::e25;

    /// Keep each check active in optimized builds and name the failed relation.
    void expectBelow(double value, double bound, const std::string& name) {
        if (!std::isfinite(value) || std::abs(value) > bound) {
            std::ostringstream message;
            message << "E28 " << name << ": got " << std::scientific << value << ", bound "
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

    /// \f$\gamma\f$ of the electrons of 60 MeV, as in the inputs.
    double gamma60() {
        return 1.0 + 6.0e7 / e25::ELECTRON_REST_ENERGY_EV;
    }

    /// One run of the solver in the table of the runs of E28.typ: its input, the cell counts
    /// along x, y and z, and M.
    struct RunRow {
        std::string input_m;
        std::array<int, 3> cells_m;
        int lastSolve_m;
    };

    /** @brief The table of the runs of E28.typ, written out by hand.
     * @details The specification computes the cell counts from the box and M as the smallest
     * integer with \f$T/(M - 1/2) \le 0.99\,h_\mathrm{max}\f$, from the same \f$\gamma\f$.
     */
    const std::array<RunRow, 4> RUN_TABLE{{{"E28-p2", {328, 256, 412}, 298},
                                           {"E28-p4", {656, 512, 824}, 595},
                                           {"E28-p6", {984, 768, 1236}, 892},
                                           {"E28-large-p2", {456, 384, 412}, 298}}};

    /// The input of one row passes validateInput() and gives the cells and M of the row.
    void checkRun(const RunRow& row) {
        const auto request =
            input::readRunInput(std::string(E28_INPUT_DIRECTORY) + "/" + row.input_m + ".yaml");
        const auto plan = validateInput(request);
        const auto grid = makeGrid(plan.level_m, plan.case_m.box_m);
        const double h  = 1.0 / plan.level_m;
        expectBelow(plan.bunch_m.charge_m + 1.0, 1e-15, "normalized charge of " + row.input_m);
        expectBelow(request.outputDirectory_m == row.input_m ? 0.0 : 1.0, 0.0,
                    "output directory of " + row.input_m);
        for (unsigned axis = 0; axis < 3; ++axis)
            expectBelow(grid.cells_m[axis] - row.cells_m[axis], 0.0,
                        "cells along axis " + std::to_string(axis) + " of " + row.input_m);
        expectBelow(
            lastSolve(plan.bunch_m.beta_m, e25::stabilityBound({h, h, 0.5 * h})) - row.lastSolve_m,
            0.0, "last solve of " + row.input_m);
    }

    /** @brief The folder holds exactly the inputs of the table of the runs, and each gives its
     * row.
     */
    void checkInputs() {
        int count = 0;
        for ([[maybe_unused]] const auto& entry :
             std::filesystem::directory_iterator(E28_INPUT_DIRECTORY))
            ++count;
        expectBelow(count - int(RUN_TABLE.size()), 0.0, "number of inputs");
        for (const auto& row : RUN_TABLE)
            checkRun(row);
    }

    /// Read an input that differs from inputs/E28-p2.yaml by one replaced text.
    input::ChdrYamlRunInput changedInput(const std::string& from, const std::string& to) {
        std::ifstream file(std::string(E28_INPUT_DIRECTORY) + "/E28-p2.yaml");
        std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
        if (text.find(from) == std::string::npos)
            throw std::runtime_error("E28 test input lacks " + from);
        text.replace(text.find(from), from.size(), to);
        const auto path = std::filesystem::temp_directory_path()
                          / ("e28-input-" + std::to_string(getpid()) + ".yaml");
        std::ofstream(path) << text;
        auto request = input::readRunInput(path.string());
        std::filesystem::remove(path);
        return request;
    }

    /** @brief validateInput() refuses inputs that each break one rule of E28.typ.
     * @details Each input is read before the refusal is expected, so an input that the reader
     * refuses fails the check instead of passing it.
     */
    void checkRefusals() {
        const std::vector<std::array<std::string, 2>> changes{
            {"case: E28", "case: E29"},
            {"length_m: 1.0e-3", "length_m: 2.0e-3"},
            {"charge_density_C_m3: 5.0", "charge_density_C_m3: 4.0"},
            {"gap_m: 3.0e-3", "gap_m: 3.25e-3"},
            {"gap_m: 3.0e-3", "gap_m: 1.5e-3"},
            {"epsilon_r: 2.13", "epsilon_r: 0.5"},
            {"cells_per_m: 2000", "cells_per_m: 8000"},
            {"sigma_z_m: 3.0e-3", "sigma_z_m: 3.5e-3"},
            {"output:", "run: {steps: 10}\noutput:"},
            {"output:", "run: {duration: 10.0}\noutput:"},
            {"output:", "observations: {video: {enabled: true}}\noutput:"},
            {"kinetic_energy_eV: 6.0e7", "kinetic_energy_eV: -1.0"}};
        for (const auto& [from, to] : changes) {
            const auto request = changedInput(from, to);
            expectRefusal(
                [&] {
                    validateInput(request);
                },
                "the input with " + to);
        }
    }

    /** @brief The plan of a main run of the gap 3 mm on p = 2 in a small box.
     * @details The box holds the bunch at t = 0, both interfaces and the edge.
     */
    RunPlan smallPlan() {
        const double gamma = gamma60();
        return {{"E28", {{-6.0, 6.0}, {-4.0, 4.0}, {-12.0, 30.0}}},
                {gamma, e25::betaOf(gamma), -1.0, 3.0, 0.5},
                2.13,
                3.0,
                2};
    }

    /** @brief The cells whose centers have \f$x < 0\f$ and \f$z > 24\f$ mm have the
     * permittivity 2.13 of the plan, all other owned cells one.
     * @details The count of the wrong cells is reduced over the ranks. The center of the cell
     * with the global indices (i, j, k) has the physical coordinates of its distance
     * \f$((i + 1/2)h_x, (k + 1/2)h_z)\f$ from the lower faces of the box. The values of
     * \f$z_\mathrm M\f$ and \f$\varepsilon_r\f$ are those of E28.typ, written out by hand.
     */
    void checkMaterial() {
        const auto plan = smallPlan();
        Simulation simulation(makeGrid(plan.level_m, plan.case_m.box_m), materialMap(plan),
                              e25::solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m)));
        const auto& solver = simulation.solver();
        const auto epsilon = simulation.material().epsilon();
        const auto local   = solver.A_n.getLayout().getLocalNDIndex();
        const auto h       = solver.A_n.get_mesh().getMeshSpacing();
        const int g = solver.A_n.getNghost(), firstX = local[0].first(), firstZ = local[2].first();
        const double lowX = plan.case_m.box_m.x_m[0], lowZ = plan.case_m.box_m.z_m[0];
        double wrong = 0.0;
        Kokkos::parallel_reduce(
            "E28 test material", solver.A_n.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& count) {
                const double x = lowX + (i - g + firstX + 0.5) * h[0];
                const double z = lowZ + (k - g + firstZ + 0.5) * h[2];
                count += epsilon(i, j, k) == (x < 0.0 && z > 24.0 ? 2.13 : 1.0) ? 0.0 : 1.0;
            },
            wrong);
        MPI_Allreduce(MPI_IN_PLACE, &wrong, 1, MPI_DOUBLE, MPI_SUM, solver.A_n.getLayout().comm);
        expectBelow(wrong, 0.0, "cells with a wrong permittivity");
    }

    /// \f$\mathcal N_\sigma(u) = \tfrac12\operatorname{erf}(u/(\sqrt2\sigma))\f$ with std::erf.
    double cumulative(double u, double sigma) {
        return 0.5 * std::erf(u / (std::sqrt(2.0) * sigma));
    }

    /** @brief \f$\rho\f$ and \f$J_z\f$ of the cell with the global indices `cell` at the
     * source index n, evaluated independently from Eq. (E25-amounts) of E25.typ for the copy
     * \f$l = 0\f$ without the mean, with std::erf.
     * @details The lower corner of the cell has the physical coordinates of its indices times
     * the cell widths plus the lower faces of the box. The charge belongs to \f$t_{n+1/2}\f$,
     * the current to the interval from \f$t_{n-1/2}\f$ to \f$t_{n+1/2}\f$ through the upper
     * z-face (R2).
     */
    std::array<double, 2> referenceAmounts(const RunPlan& plan, double timeStep, long long n,
                                           const std::array<int, 3>& cell) {
        const auto& b   = plan.bunch_m;
        const auto& box = plan.case_m.box_m;
        const double h = 1.0 / plan.level_m, hz = 0.5 * h;
        const double x = box.x_m[0] + cell[0] * h - plan.gap_m, y = box.y_m[0] + cell[1] * h;
        const double z = box.z_m[0] + cell[2] * hz, after = b.beta_m * (n + 0.5) * timeStep;
        const double before = b.beta_m * (n - 0.5) * timeStep;
        const double wx     = cumulative(x + h, b.sigmaPerp_m) - cumulative(x, b.sigmaPerp_m);
        const double wy     = cumulative(y + h, b.sigmaPerp_m) - cumulative(y, b.sigmaPerp_m);
        const double line   = b.charge_m * wx * wy / (h * h);
        const auto alongZ   = [&](double low, double high) {
            return cumulative(high, b.sigmaZ_m) - cumulative(low, b.sigmaZ_m);
        };
        return {line * alongZ(z - after, z + hz - after) / hz,
                line * alongZ(z + hz - after, z + hz - before) / timeStep};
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
            "E28 test transverse current", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& partial) {
                partial += Kokkos::abs(view(i, j, k)[1]) + Kokkos::abs(view(i, j, k)[2]);
            },
            sum);
        MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, field.getLayout().comm);
        return sum;
    }

    /** @brief \f$\rho\f$ and \f$J_z\f$ of three cells against referenceAmounts().
     * @details In the box of smallPlan() the cell (18, 8, 48 + c) has its lower corner on the
     * track at \f$z = c\,h_z\f$. With \f$c = \mathrm{round}(\beta t_n/h_z)\f$ it lies within
     * one cell of the center of the bunch at the source index n. The two other cells lie one
     * cell away along each axis. The bound \f$10^{-12}\f$ allows for the rounding of the
     * differences of erf, which are about \f$10^{-2}\f$ of their terms near the bunch.
     */
    void checkCells(Solver& solver, const RunPlan& plan, long long n) {
        const int c = static_cast<int>(std::lround(plan.bunch_m.beta_m * n * solver.getDt() * 4.0));
        for (const std::array<int, 3>& cell :
             {std::array<int, 3>{18, 8, 48 + c}, std::array<int, 3>{19, 9, 49 + c},
              std::array<int, 3>{17, 7, 47 + c}}) {
            const auto reference = referenceAmounts(plan, solver.getDt(), n, cell);
            for (unsigned k = 0; k < 2; ++k)
                expectBelow(
                    (valueAt(solver.sourceField(), cell, k == 0 ? 0 : 3) - reference[k])
                        / reference[k],
                    1e-12,
                    (k == 0 ? "density" : "current") + std::string(", index ") + std::to_string(n));
        }
    }

    /// Zero potentials. Loading them fixes the time step, which the amounts copy.
    struct ZeroPotential {
        KOKKOS_INLINE_FUNCTION double operator()(double, double, double, double, unsigned) const {
            return 0.0;
        }
    };
    static_assert(solver::FieldComponentSampler<ZeroPotential>);

    /** @brief Write the source of E28.typ in a small box and check it.
     * @details The source indices 0, 1 and 100 put the center of the bunch at z = 0, at
     * \f$z = \beta h_t\f$ and at about z = 20 mm. \f$J_x\f$ and \f$J_y\f$ must be zero.
     */
    void checkSource() {
        const auto plan = smallPlan();
        Simulation simulation(makeGrid(plan.level_m, plan.case_m.box_m), materialMap(plan),
                              e25::solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m)));
        auto& solver = simulation.solver();
        requireConfiguration(solver);
        requireTimeStep(solver, plan.bunch_m.beta_m);
        solver::loadHistory(solver, ZeroPotential{});
        const auto amounts = makeAmounts(solver, plan);
        for (long long n : {0LL, 1LL, 100LL}) {
            solver::writeSource(solver, amounts, n);
            expectBelow(transverseCurrent(solver.sourceField()), 0.0, "J_x and J_y");
            checkCells(solver, plan, n);
        }
    }

    /** @brief requireTimeStep() refuses a time step that is not \f$T/(M - 1/2)\f$, and
     * requireConfiguration() and makeAmounts() refuse a box that is periodic along z.
     */
    void checkSolverRefusals() {
        const auto plan = smallPlan();
        const double dt = timeStep(plan.bunch_m.beta_m, plan.level_m);
        auto grid       = makeGrid(plan.level_m, plan.case_m.box_m);
        Simulation other(grid, materialMap(plan), e25::solverSettings(1.001 * dt));
        expectRefusal(
            [&] {
                requireTimeStep(other.solver(), plan.bunch_m.beta_m);
            },
            "a time step of 1.001 h_t");
        grid.periodic_m[2] = true;
        Simulation periodic(grid, materialMap(plan), e25::solverSettings(dt));
        expectRefusal(
            [&] {
                requireConfiguration(periodic.solver());
            },
            "a box periodic along z");
        expectRefusal(
            [&] {
                makeAmounts(periodic.solver(), plan);
            },
            "the source in a box periodic along z");
    }
}  // namespace

int main(int argc, char** argv) {
    ippl::initialize(argc, argv);
    int status = 0;
    try {
        checkInputs();
        checkRefusals();
        checkMaterial();
        checkSource();
        checkSolverRefusals();
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        status = 1;
    }
    ippl::finalize();
    return status;
}
