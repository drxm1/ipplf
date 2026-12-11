/** @file test_checks.cpp
 * @brief Checks of the E28 inputs, the time step, the material, the source, the start, the
 * compared window, the planes and the cells of the residuals.
 * @details Each check throws with the name of the failed relation. The program runs on one or
 * more MPI ranks; every reduction is global. The material, source and start checks use a box
 * that is smaller than the box of E28.typ, with the level p = 2 and the gap 3 mm. Only the
 * check of the line m = 0 integrates on the box of E28.typ.
 */
#include "Ippl.h"

#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Residuals.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Bunch.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Output.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Planes.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Setup.h"
#include "experiments/E28_rigid_bunch_past_dielectric_edge/E28Start.h"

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

    /** @brief window() is that of E28.typ, section "start", on both sides of the bunch, for
     * \f$\sigma_z\f$ = 3 mm.
     * @details At \f$\lvert\zeta\rvert\f$ = 19.5, 21 and 22.5 mm the argument of the cosine is
     * \f$\pi/8\f$, \f$\pi/4\f$ and \f$3\pi/8\f$, so \f$W = (1 + \sqrt2/2)/2\f$, 1/2 and
     * \f$(1 - \sqrt2/2)/2\f$.
     */
    void checkWindow() {
        const double root = std::sqrt(0.5);
        const std::array<std::array<double, 2>, 7> values{{{0.0, 1.0},
                                                           {18.0, 1.0},
                                                           {19.5, 0.5 * (1.0 + root)},
                                                           {21.0, 0.5},
                                                           {22.5, 0.5 * (1.0 - root)},
                                                           {24.0, 0.0},
                                                           {30.0, 0.0}}};
        for (const auto& [zeta, expected] : values)
            for (double side : {-1.0, 1.0})
                expectBelow(window(side * zeta, 3.0) - expected, 1e-15,
                            "window at zeta = " + std::to_string(side * zeta));
    }

    /// The largest difference of two lines relative to the largest magnitude of the second,
    /// infinity if a value is not finite.
    double lineDifference(e25::LineValues line, e25::LineValues reference) {
        double difference = 0.0, size = 0.0;
        Kokkos::parallel_reduce(
            "E28 test line difference",
            Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {line.extent(0), line.extent(1)}),
            KOKKOS_LAMBDA(int i, int j, double& d, double& s) {
                d = Kokkos::max(d,
                                e25::finiteOrInfinity(Kokkos::abs(line(i, j) - reference(i, j))));
                s = Kokkos::max(s, e25::finiteOrInfinity(Kokkos::abs(reference(i, j))));
            },
            Kokkos::Max<double>(difference), Kokkos::Max<double>(size));
        return difference / size;
    }

    /// \f$\Psi_0\f$ with the n-point rule, and its relative error estimate.
    double integrateMean(const e25::StartGeometry& geometry, const e25::TransverseSource& source,
                         int nodes, e25::LineValues line) {
        const e25::GaussRule rule(nodes);
        e25::LineIntegral integral(geometry, source, rule);
        const double error = integral.integrateMean();
        Kokkos::deep_copy(line, integral.value());
        return error;
    }

    /** @brief The 10-point and the 16-point rule give the same \f$\Psi_0\f$ to \f$10^{-11}\f$
     * of its largest value, in the box of E28 at p = 2.
     * @details The line \f$m = 0\f$ has its own integrand, with \f$\mathcal G_0\f$ subtracted
     * (e25::LineIntegral::integrateMean()). The two rules have other nodes and bisect other
     * panels, so they agree only if the error control works for this integrand. The bound is
     * that of the E25 checks for the other lines: ten times START_ACCURACY, for the two error
     * estimates and the rounding of the sums.
     */
    void checkMeanLine() {
        const auto plan  = smallPlan();
        const auto grid  = makeGrid(2, STANDARD_BOX);
        const auto track = meshPoint(STANDARD_BOX, plan.gap_m, 0.0, 0.0);
        e25::StartGeometry geometry{grid.spacing_m,
                                    timeStep(plan.bunch_m.beta_m, 2),
                                    plan.bunch_m,
                                    {grid.cells_m[0], grid.cells_m[1]},
                                    {track[0], track[1]}};
        geometry.periodZ_m = START_PERIOD;
        const e25::TransverseSource source(geometry);
        e25::LineValues coarse("coarse", grid.cells_m[0], grid.cells_m[1] / 2);
        e25::LineValues fine("fine", grid.cells_m[0], grid.cells_m[1] / 2);
        expectBelow(integrateMean(geometry, source, 10, coarse), e25::START_ACCURACY,
                    "integral error of the 10-point rule, line 0");
        expectBelow(integrateMean(geometry, source, e25::GAUSS_NODES, fine), e25::START_ACCURACY,
                    "integral error of the 16-point rule, line 0");
        expectBelow(lineDifference(coarse, fine), 10.0 * e25::START_ACCURACY,
                    "10-point against 16-point rule, line 0");
    }

    /** @brief The cells of the start check: in no outermost layer of the box, and with the
     * global layer index along z from firstLayer_m to lastLayer_m.
     */
    struct CheckedCells {
        std::array<int, 3> cells_m;
        int firstLayer_m, lastLayer_m;

        KOKKOS_INLINE_FUNCTION bool contains(int x, int y, int z) const {
            return x >= 1 && x <= cells_m[0] - 2 && y >= 1 && y <= cells_m[1] - 2
                   && z >= firstLayer_m && z <= lastLayer_m;
        }
    };

    /** @brief The largest difference between two potential components on the checked cells,
     * relative to the largest magnitude of the component `scale` of the second there, reduced
     * over the ranks; infinity if a value is not finite.
     */
    double checkedDifference(AJFourFieldsType& field, AJFourFieldsType& expected,
                             unsigned component, unsigned scale, const CheckedCells& checked) {
        const auto a = field.getView(), b = expected.getView();
        const auto local = field.getLayout().getLocalNDIndex();
        const int g = field.getNghost(), firstX = local[0].first(), firstY = local[1].first();
        const int firstZ  = local[2].first();
        double difference = 0.0, size = 0.0;
        Kokkos::parallel_reduce(
            "E28 test checked difference", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& d, double& s) {
                if (!checked.contains(i - g + firstX, j - g + firstY, k - g + firstZ))
                    return;
                const double change = a(i, j, k)[component] - b(i, j, k)[component];
                d                   = Kokkos::max(d, e25::finiteOrInfinity(Kokkos::abs(change)));
                s = Kokkos::max(s, e25::finiteOrInfinity(Kokkos::abs(b(i, j, k)[scale])));
            },
            Kokkos::Max<double>(difference), Kokkos::Max<double>(size));
        MPI_Allreduce(MPI_IN_PLACE, &difference, 1, MPI_DOUBLE, MPI_MAX, field.getLayout().comm);
        MPI_Allreduce(MPI_IN_PLACE, &size, 1, MPI_DOUBLE, MPI_MAX, field.getLayout().comm);
        return difference / size;
    }

    /// The start of the run written at the times of the completed-solve count `count`.
    void writeStartAt(AJFourFieldsType& slot, Solver& solver, const RunPlan& plan,
                      long long count) {
        slot.initialize(solver.A_n.get_mesh(), solver.A_n.getLayout());
        const auto geometry = startGeometry(solver, plan);
        writeSlot(slot, e25::startState(geometry, solver.A_n.getLayout().comm, true), geometry,
                  e25::slotTimes(solver, count), plan.case_m.box_m.z_m[0]);
    }

    /** @brief One solve keeps the start in the vacuum cells with \f$z \le 16\f$ mm of the
     * small box (E28.typ, start).
     * @details Where \f$W = 1\f$ the start is the steady state of the mesh for the row of
     * copies of the bunch with the spacing P. The checked cells have centers with
     * \f$z \le 16\f$ mm, so they are at least 32 mm from the nearest copy, and its charge there
     * is below \f$e^{-56}\f$ of that of the bunch. The update with the source of one bunch
     * therefore keeps the state. The checked cells and their neighbors have
     * \f$\lvert\zeta\rvert < 18\f$ mm at the times of both slots and of the next solve. They
     * lie in no outermost layer of the box, which the Mur update writes, and in the vacuum.
     * After one solve the current slot must equal the start written at the times of the
     * completed-solve count 1, to START_ACCURACY as in the E25 checks. \f$A_x\f$ and \f$A_y\f$
     * must stay zero to START_ACCURACY of the largest \f$A_z\f$. The constant of the line
     * \f$m = 0\f$ cannot show here, because the update keeps every constant.
     */
    void checkStartKept() {
        const auto plan = smallPlan();
        const auto grid = makeGrid(plan.level_m, plan.case_m.box_m);
        Simulation simulation(grid, materialMap(plan),
                              e25::solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m)));
        auto& solver = simulation.solver();
        expectBelow(loadStart(simulation, plan), e25::START_ACCURACY,
                    "integral error of the start");
        simulation.setSourceSampler(makeAmounts(solver, plan));
        simulation.advance(1, [](long long, Solver&, const material::MaterialOwner&) {});
        AJFourFieldsType expected;
        writeStartAt(expected, solver, plan, 1);
        const int layersPerMm = 2 * plan.level_m;
        const CheckedCells checked{grid.cells_m, 1,
                                   int((16.0 - plan.case_m.box_m.z_m[0]) * layersPerMm) - 1};
        for (unsigned component : {0u, 1u, 2u, 3u})
            expectBelow(checkedDifference(solver.A_n, expected, component, component == 0 ? 0u : 3u,
                                          checked),
                        e25::START_ACCURACY,
                        "start after one solve, component " + std::to_string(component));
    }

    /** @brief The sum of the magnitudes of all components of one slot in the cells of the
     * dielectric, reduced over the ranks.
     */
    double dielectricPotentials(AJFourFieldsType& slot, const material::MaterialOwner& material) {
        const auto epsilon = material.epsilon();
        const auto view    = slot.getView();
        double sum         = 0.0;
        Kokkos::parallel_reduce(
            "E28 test dielectric potentials", slot.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& partial) {
                if (epsilon(i, j, k) != 1.0)
                    for (unsigned c = 0; c < 4; ++c)
                        partial += Kokkos::abs(view(i, j, k)[c]);
            },
            sum);
        MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, slot.getLayout().comm);
        return sum;
    }

    /** @brief The start leaves every cell of the dielectric at exactly zero (E28.typ, start).
     * @details The samples of a cell beyond \f$z_\mathrm M\f$ lie at least \f$h_z/2\f$ beyond
     * it. The latest time of a sample of the two slots is \f$t_{1/2}\f$ (\f$\phi\f$ of the
     * current slot), and \f$\beta h_t/2 < h_z/2\f$ because \f$\beta < 1\f$ and
     * \f$h_t \le h_\mathrm{max} = h_x/\sqrt6 < h_z\f$ for \f$h_y = h_x\f$ and \f$h_z = h_x/2\f$
     * (deduction). So
     * every sample in the dielectric has \f$\zeta >\f$ WINDOW_OUTER \f$= z_\mathrm M\f$, where
     * \f$W = 0\f$.
     */
    void checkDielectricAtZero() {
        const auto plan = smallPlan();
        Simulation simulation(makeGrid(plan.level_m, plan.case_m.box_m), materialMap(plan),
                              e25::solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m)));
        loadStart(simulation, plan);
        auto& solver = simulation.solver();
        for (AJFourFieldsType* slot : {&solver.A_n, &solver.A_nm1})
            expectBelow(dielectricPotentials(*slot, simulation.material()), 0.0,
                        "potentials of the start in the dielectric");
    }

    /** @brief Expect count samples along the axis d, the first and the last inside
     * [low, high] and their neighbors outside.
     * @details "Inside" allows \f$10^{-9}\f$ cell widths, as indexRange() does.
     */
    void checkAxis(const SampleWindow& window, unsigned d, int count, double low, double high,
                   const std::string& name) {
        const int first        = window.first_m[d];
        const int actual       = window.count_m[d];
        const int last         = first + actual - 1;
        const double tolerance = 1e-9 * window.spacing_m[d];
        const bool inside =
            window.place(d, first) >= low - tolerance && window.place(d, last) <= high + tolerance;
        const bool neighborsOutside = window.place(d, first - 1) < low - tolerance
                                      && window.place(d, last + 1) > high + tolerance;
        if (actual != count || !inside || !neighborsOutside)
            throw std::runtime_error("E28 window along axis " + std::to_string(d) + ", " + name);
    }

    /** @brief On every level each window holds the samples of E28.meas01, with the bounds
     * \f$-20 \le x \le 15\f$ mm and \f$12 \le z \le 69\f$ mm of the gap 3 mm and
     * \f$\sigma_z\f$ = 3 mm written out by hand, at \f$y = h_y/2\f$.
     * @details Along x, \f$E_z\f$ lies on the cell centers (35p samples), \f$E_x\f$ and
     * \f$B_y\f$ on the cell faces (35p + 1, both bounds included). Along z, \f$E_x\f$ lies on
     * the centers (114p), \f$E_z\f$ and \f$B_y\f$ on the faces (114p + 1). The places come from
     * the LevelContract of the staggered R2 solver.
     */
    void checkWindowPlaces() {
        auto plan         = smallPlan();
        plan.case_m.box_m = STANDARD_BOX;
        const LevelContract contract{EBReconstructionConvention::R2,
                                     SpatialDiscretization::Staggered};
        const std::array<std::array<int, 2>, 3> faceSamples{{{1, 0}, {0, 1}, {1, 1}}};
        for (int p : LEVELS)
            for (std::size_t c = 0; c < SAMPLED_COMPONENTS.size(); ++c) {
                const double h = 1.0 / p;
                const auto window =
                    sampleWindow(plan, {h, h, 0.5 * h}, contract, SAMPLED_COMPONENTS[c]);
                const auto name =
                    std::string(SAMPLED_COMPONENTS[c].name_m) + " at p = " + std::to_string(p);
                checkAxis(window, 0, 35 * p + faceSamples[c][0], -20.0, 15.0, name);
                checkAxis(window, 2, 114 * p + faceSamples[c][1], 12.0, 69.0, name);
                expectBelow(window.place(1, window.first_m[1]) - 0.5 * h, 1e-12,
                            "y of the window, " + name);
                expectBelow(window.count_m[1] - 1, 0.0, "one cell layer along y, " + name);
            }
    }

    /// requireInsideBox() refuses the window of E28.meas01 in the small box, which is too narrow.
    void checkWindowRefusal() {
        const auto plan = smallPlan();
        const LevelContract contract{EBReconstructionConvention::R2,
                                     SpatialDiscretization::Staggered};
        const auto window = sampleWindow(plan, {0.5, 0.5, 0.25}, contract, SAMPLED_COMPONENTS[0]);
        const auto cells  = makeGrid(plan.level_m, plan.case_m.box_m).cells_m;
        expectRefusal(
            [&] {
                requireInsideBox(window, cells);
            },
            "a window beyond the box");
    }

    /// The offset of the test values of B against those of E.
    inline constexpr double MAGNETIC_OFFSET = 1e8;

    /// \f$i + 100j + 10^4k + 10^7c\f$ plus the offset in the component c of each owned cell,
    /// with the global indices.
    void writeIndexValues(EMFieldsType& field, double offset) {
        const auto view  = field.getView();
        const auto local = field.getLayout().getLocalNDIndex();
        const int g = field.getNghost(), shiftX = local[0].first() - g,
                  shiftY = local[1].first() - g, shiftZ = local[2].first() - g;
        Kokkos::parallel_for(
            "E28 test index values", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k) {
                for (int c = 0; c < 3; ++c)
                    view(i, j, k)[c] =
                        offset + (i + shiftX) + 100.0 * (j + shiftY) + 1e4 * (k + shiftZ) + 1e7 * c;
            });
        Kokkos::fence();
    }

    /// The value of writeIndexValues() at the sample with the global indices.
    double indexValue(const SampledComponent& component, const std::array<int, 3>& index) {
        const double offset = component.quantity_m == Quantity::Magnetic ? MAGNETIC_OFFSET : 0.0;
        return offset + index[0] + 100.0 * index[1] + 1e4 * index[2] + 1e7 * component.component_m;
    }

    /// The number of values that gatherWindow() returns on this rank: all on rank zero.
    std::size_t gatheredSize(const SampleWindow& window, MPI_Comm comm) {
        int rank = 0;
        MPI_Comm_rank(comm, &rank);
        return rank == 0 ? window.size() : 0;
    }

    /// The largest difference between a gathered window and its values of writeIndexValues(),
    /// reduced over the ranks; infinity if a value is not finite or a rank has the wrong number
    /// of values.
    double gatheredDifference(Solver& solver, const SampleWindow& window) {
        const auto values = gatherWindow(fieldOf(solver, window), window);
        const auto& count = window.count_m;
        double difference = values.size() == gatheredSize(window, solver.A_n.getLayout().comm)
                                ? 0.0
                                : std::numeric_limits<double>::infinity();
        for (std::size_t n = 0; n < values.size(); ++n) {
            const int c = int(n) % count[2], b = int(n) / count[2] % count[1],
                      a = int(n) / (count[2] * count[1]);
            const std::array<int, 3> index{window.first_m[0] + a, window.first_m[1] + b,
                                           window.first_m[2] + c};
            const double expected = indexValue(window.component_m, index);
            difference =
                std::max(difference, e25::finiteOrInfinity(std::abs(values[n] - expected)));
        }
        MPI_Allreduce(MPI_IN_PLACE, &difference, 1, MPI_DOUBLE, MPI_MAX,
                      solver.A_n.getLayout().comm);
        return difference;
    }

    /** @brief Four windows of the small box (24, 16 and 168 cells): part of the middle y-layer
     * over both halves along z and in the lower half only, a whole x-layer, and a whole z-layer
     * in the upper half; as {first, count}.
     * @details On two ranks the box is split at the cell layer 84 along z.
     */
    std::array<std::array<std::array<int, 3>, 2>, 4> gatherBlocks(const std::array<int, 3>& cells) {
        return {{{{{1, cells[1] / 2, 5}, {10, 1, 150}}},
                 {{{1, cells[1] / 2, 5}, {10, 1, 60}}},
                 {{{3, 0, 0}, {1, cells[1], cells[2]}}},
                 {{{0, 0, cells[2] - 20}, {cells[0], cells[1], 1}}}}};
    }

    /** @brief gatherWindow() assembles on rank zero the samples of each component from the
     * field and the cells that hold it, also over the split of the box along z.
     * @details Every component of \f$E\f$ and \f$B\f$ gets a value of its global indices, its
     * component and its field (writeIndexValues()), so a wrong index, layer, component, field
     * or rank shows. Two of the windows of gatherBlocks() extend over both ranks; in the third
     * the upper rank owns no sample, in the fourth the lower rank, as for the z-layers of
     * planes.bin.
     */
    void checkWindowGather() {
        const auto plan = smallPlan();
        const auto grid = makeGrid(plan.level_m, plan.case_m.box_m);
        Simulation simulation(grid, materialMap(plan),
                              e25::solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m)));
        auto& solver = simulation.solver();
        writeIndexValues(solver.electricField(), 0.0);
        writeIndexValues(solver.magneticField(), MAGNETIC_OFFSET);
        for (const auto& [first, count] : gatherBlocks(grid.cells_m))
            for (const auto& component : PLANE_COMPONENTS) {
                const SampleWindow window{component, first, count, {}, {}, {}};
                expectBelow(gatheredDifference(solver, window), 0.0,
                            "gathered window of " + std::string(component.name_m)
                                + " from the cell " + std::to_string(first[0]) + ", "
                                + std::to_string(first[1]) + ", " + std::to_string(first[2]));
            }
    }

    /// The layers of planes.bin in file order, written out by hand from E28.typ: the axis across
    /// each layer and its lower face in mm.
    inline constexpr std::array<unsigned, 11> EXPECTED_AXES{1, 1, 1, 1, 1, 0, 0, 0, 2, 2, 2};
    inline constexpr std::array<double, 11> EXPECTED_FACES{0, 4, 8, 16, 32, -8, -2, 1, 36, 48, 60};

    /// The deviation of an array of planes.bin from one cell layer with its lower face at the
    /// face along the axis, over the whole box along the other axes; zero if it is that layer.
    double planeDeviation(const SampleWindow& window,
                          const simulation::ChdrCartesianGridSettings& grid, unsigned axis,
                          double face) {
        double deviation =
            std::abs(window.lowerFaces_m[axis] + window.first_m[axis] * grid.spacing_m[axis] - face)
            + std::abs(window.count_m[axis] - 1);
        for (unsigned d = 0; d < 3; ++d)
            if (d != axis)
                deviation +=
                    std::abs(window.first_m[d]) + std::abs(window.count_m[d] - grid.cells_m[d]);
        return deviation;
    }

    /** @brief On every level planes.bin holds the 66 arrays of E28.typ, in the box of E28 and of
     * E28-L: for each layer of EXPECTED_AXES and EXPECTED_FACES the six components, each one
     * whole cell layer of the box. A layer between cell faces is refused: 0.3 mm is 0.6 cell
     * widths at p = 2.
     */
    void checkPlaneLayers() {
        const LevelContract contract{EBReconstructionConvention::R2,
                                     SpatialDiscretization::Staggered};
        for (const char* name : {"E28", "E28-L"})
            for (int p : LEVELS) {
                auto plan         = smallPlan();
                plan.case_m       = casePlan(name);
                const auto grid   = makeGrid(p, plan.case_m.box_m);
                const auto planes = planeArrays(grid.cells_m, grid.spacing_m, plan, contract);
                const auto label =
                    std::string("planes of ") + name + " at p = " + std::to_string(p);
                expectBelow(std::abs(double(planes.size()) - 66.0), 0.0, "number of " + label);
                for (std::size_t n = 0; n < planes.size(); ++n) {
                    const std::size_t layer = n / PLANE_COMPONENTS.size();
                    expectBelow(planeDeviation(planes[n].window_m, grid, EXPECTED_AXES[layer],
                                               EXPECTED_FACES[layer]),
                                1e-12, label);
                }
            }
        expectRefusal(
            [] {
                layerIndex(0.0, 0.5, 0.3);
            },
            "a plane between cell faces");
    }

    /** @brief The number of owned cells whose membership in e25::interiorCells() differs from
     * the cells with the global indices \f$m_d \le n_d < N_d - m_d\f$ along every axis d, with
     * the margins \f$m_d\f$; summed over the ranks.
     */
    double residualCellMismatches(Solver& solver, const std::array<int, 3>& margin) {
        auto& field       = solver.A_n;
        const auto cells  = e25::interiorCells(field);
        const auto local  = field.getLayout().getLocalNDIndex();
        const auto domain = field.getLayout().getDomain();
        const int g       = field.getNghost();
        Kokkos::Array<int, 3> shift, low, high;
        for (unsigned d = 0; d < 3; ++d) {
            shift[d] = local[d].first() - g;
            low[d]   = margin[d];
            high[d]  = int(domain[d].length()) - margin[d];
        }
        double mismatches = 0.0;
        Kokkos::parallel_reduce(
            "E28 test residual cells", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& sum) {
                const int index[3] = {i + shift[0], j + shift[1], k + shift[2]};
                bool expected      = true;
                for (unsigned d = 0; d < 3; ++d)
                    expected = expected && index[d] >= low[d] && index[d] < high[d];
                sum += expected != cells.contains(i, j, k) ? 1.0 : 0.0;
            },
            mismatches);
        MPI_Allreduce(MPI_IN_PLACE, &mismatches, 1, MPI_DOUBLE, MPI_SUM, field.getLayout().comm);
        return mismatches;
    }

    /** @brief The residuals use exactly the cells at least two cells from every Mur face: in the
     * small box with Mur faces on all six sides (E28.meas03), and all cells along z when z is
     * periodic, as in E25.meas08; checked cell by cell.
     */
    void checkResidualCells() {
        const auto plan     = smallPlan();
        auto grid           = makeGrid(plan.level_m, plan.case_m.box_m);
        const auto settings = e25::solverSettings(timeStep(plan.bunch_m.beta_m, plan.level_m));
        Simulation mur(grid, materialMap(plan), settings);
        expectBelow(residualCellMismatches(mur.solver(), {2, 2, 2}), 0.0,
                    "residual cells with Mur faces along z");
        grid.periodic_m[2] = true;
        Simulation periodic(grid, materialMap(plan), settings);
        expectBelow(residualCellMismatches(periodic.solver(), {2, 2, 0}), 0.0,
                    "residual cells with a periodic z");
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
        checkWindow();
        checkMeanLine();
        checkStartKept();
        checkDielectricAtZero();
        checkWindowPlaces();
        checkWindowRefusal();
        checkWindowGather();
        checkPlaneLayers();
        checkResidualCells();
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        status = 1;
    }
    ippl::finalize();
    return status;
}
