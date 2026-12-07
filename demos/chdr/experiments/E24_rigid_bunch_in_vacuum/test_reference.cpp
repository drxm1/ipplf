/** @file test_reference.cpp
 * @brief Checks of the E24 source, its Fourier sums and its start on the coarsest level.
 * @details Each check throws with the name of the failed relation. The program runs on one
 * or more MPI ranks; every reduction is global.
 */
#include "Ippl.h"

#include <array>
#include <cmath>
#include <complex>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "experiments/E24_rigid_bunch_in_vacuum/E24Bunch.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Fourier.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Measurements.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24PlaneModes.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Setup.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Start.h"

namespace {
    using namespace chdr;
    using namespace chdr::experiments::e24;

    /// Keep each check active in optimized builds and name the failed relation.
    void expectBelow(double value, double bound, const std::string& name) {
        if (!std::isfinite(value) || std::abs(value) > bound) {
            std::ostringstream message;
            message << "E24 " << name << ": got " << std::scientific << value << ", bound "
                    << bound;
            throw std::runtime_error(message.str());
        }
    }

    /// Zero potentials. Loading them fixes the time step, which the amounts copy.
    struct ZeroPotential {
        KOKKOS_INLINE_FUNCTION double operator()(double, double, double, double, unsigned) const {
            return 0.0;
        }
    };
    static_assert(solver::FieldComponentSampler<ZeroPotential>);

    /// Sum over all owned cells of one component of the source field, reduced over the ranks.
    double sourceSum(AJFourFieldsType& field, unsigned component) {
        const auto view = field.getView();
        double sum      = 0.0;
        Kokkos::parallel_reduce(
            "E24 test source sum", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& partial) {
                partial += view(i, j, k)[component];
            },
            sum);
        MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, field.getLayout().comm);
        return sum;
    }

    /** @brief The box holds no net charge and no net current, E24.typ, Eq. (E24-source).
     * @details The charge of the box is the sum of \f$\rho h^3\f$, and its current the sum
     * of \f$J_z h^3\f$. For the amounts both are \f$Q - Q\f$ up to rounding. For the point
     * values the sum is a trapezoidal rule of a periodic Gaussian with \f$\sigma/h \ge 2\f$,
     * whose error is far below the bound (deduction). The bound is the rounding error of a
     * sum of \f$3.5\cdot10^5\f$ values whose partial sums are of the size Q. On 2026-12-01
     * the net current of the amounts was \f$2.4\cdot10^{-12}\f$ in this sum, while a sum of
     * the Gaussian part and of the background part along z alone gave \f$7.5\cdot10^{-15}\f$
     * and \f$3.8\cdot10^{-15}\f$. A missing background or a missing copy gives an error of
     * order one. The source indices include one far beyond a pass.
     */
    template <class Source>
    void checkNeutral(Simulation& run, const Source& source, const std::string& name) {
        auto& solver    = run.solver();
        const double h3 = std::pow(solver.sourceField().get_mesh().getMeshSpacing()[0], 3);
        for (long long index : {0LL, 7LL, 100000LL}) {
            solver::writeSource(solver, source, index);
            const auto label = name + " at the source index " + std::to_string(index);
            expectBelow(sourceSum(solver.sourceField(), 0) * h3 / CHARGE, 1e-10,
                        "net charge of the " + label);
            expectBelow(sourceSum(solver.sourceField(), 3) * h3 / (beta() * CHARGE), 1e-10,
                        "net current of the " + label);
        }
    }

    /// Both sources of E24 on the coarsest level, and the omitted copies on every level.
    void checkSources() {
        Simulation run(makeGrid(2), Vacuum{}, solverSettings());
        requireConfiguration(run.solver());
        run.load(ZeroPotential{});
        checkNeutral(run, makeAmounts(run.solver()), "amounts");
        checkNeutral(run, makePointValues(run.solver()), "point values");
        for (int level : LEVELS)
            requireExactlyZeroCopies(0.99 / (level * std::sqrt(3.0)));
    }

    using Complex = std::complex<double>;

    /** @brief The complex amplitude of one quantity for one signed term, written out again.
     * @details Continuum: E24.typ, Eqs. (E24-reference-potentials), (E24-reference-fields).
     * Mesh (amounts): Eqs. (E24-mesh-state), (E24-source-coefficients) and the fields of
     * Eq. (E24-field-formula) for one term. This is a second implementation of the formulas,
     * independent of foldedCoefficient().
     */
    /// Symbols, potentials and \f$E_z\f$ factor of one signed term.
    struct TermValues {
        std::array<double, 3> K;
        double c, phi, az, ez;
    };

    /// Continuum values, or the steady state of the mesh for the amounts.
    TermValues termValues(const std::array<double, 3>& k, double rho, bool mesh, double h,
                          double ht) {
        const double b = beta(), g2 = GAMMA * GAMMA;
        if (!mesh) {
            const double phi = rho / (k[0] * k[0] + k[1] * k[1] + k[2] * k[2] / g2);
            return {k, 1.0, phi, b * phi, k[2] * phi / g2};
        }
        auto symbol = [](double kd, double width) {
            return 2.0 / width * std::sin(kd * width / 2);
        };
        const std::array<double, 3> K{symbol(k[0], h), symbol(k[1], h), symbol(k[2], h)};
        const double omega  = symbol(b * k[2], ht);
        const double D      = K[0] * K[0] + K[1] * K[1] + K[2] * K[2] - omega * omega;
        const double across = sinc(k[0] * h / 2) * sinc(k[1] * h / 2);
        const double phi    = rho * across * sinc(k[2] * h / 2) / D;
        const double az     = b * rho * across * sinc(b * k[2] * ht / 2) / D;
        return {K, std::cos(b * k[2] * ht / 2), phi, az, K[2] * phi - omega * az};
    }

    Complex amplitude(SeriesQuantity quantity, const std::array<double, 3>& k, double rho,
                      bool mesh, double h, double ht) {
        const auto v = termValues(k, rho, mesh, h, ht);
        const Complex i(0.0, 1.0);
        switch (quantity) {
            case SeriesQuantity::ScalarPotential:
                return v.phi;
            case SeriesQuantity::VectorPotentialZ:
                return v.az;
            case SeriesQuantity::ElectricX:
                return -i * v.K[0] * v.phi;
            case SeriesQuantity::ElectricY:
                return -i * v.K[1] * v.phi;
            case SeriesQuantity::ElectricZ:
                return -i * v.ez;
            case SeriesQuantity::MagneticX:
                return i * v.K[1] * v.c * v.az;
            case SeriesQuantity::MagneticY:
                return -i * v.K[0] * v.c * v.az;
        }
        return 0.0;
    }

    /// Direct sum over every signed term at one place; also returns the sum of magnitudes.
    std::array<double, 2> directSum(SeriesQuantity quantity, const std::array<double, 3>& place,
                                    bool mesh, double h, double ht) {
        const LatticeSpectrum spectrum;
        const auto& M = spectrum.largest();
        Complex sum   = 0.0;
        double scale  = 0.0;
        for (int mx = -M[0]; mx <= M[0]; ++mx)
            for (int my = -M[1]; my <= M[1]; ++my)
                for (int mz = -M[2]; mz <= M[2]; ++mz) {
                    if (!spectrum.included({std::abs(mx), std::abs(my), std::abs(mz)}))
                        continue;
                    const auto k = spectrum.waveVector({mx, my, mz});
                    const Complex term =
                        amplitude(quantity, k, spectrum.density({mx, my, mz}), mesh, h, ht)
                        * std::exp(
                            Complex(0.0, k[0] * place[0] + k[1] * place[1] + k[2] * place[2]));
                    sum += term;
                    scale += std::abs(term);
                }
        return {sum.real(), scale};
    }

    /** @brief The folded sums equal the direct sums over all signed terms.
     * @details Two boxes of 2 by 2 by 2 cells on the level p = 2, one at the bunch and one far
     * from it, at a time of about 15 passes. The place of a sample is computed here from the
     * cell index and the offset of the LevelContract. The bound is \f$10^{-13}\f$ of the sum of
     * the magnitudes of the terms.
     */
    /// The level p = 2 of the folded-sum check, at a time of about 15 passes.
    struct SumCase {
        double h = 0.5, ht = 0.99 * 0.5 / std::sqrt(3.0), time = 1101.5 * ht;
        LevelContract contract{EBReconstructionConvention::R2, SpatialDiscretization::Staggered};
    };

    /// \f$(x-a, y, z-\beta t)\f$ of the sample of a cell, computed here without reduction.
    std::array<double, 3> placeOf(const SumCase& c, SeriesQuantity quantity,
                                  const std::array<int, 3>& cell) {
        const auto [place, component] = samplePlace(quantity);
        const auto offset             = c.contract.positionOffset(place, component);
        return {-24.0 + (cell[0] + 0.5 + offset[0]) * c.h - AXIS_X,
                -12.0 + (cell[1] + 0.5 + offset[1]) * c.h,
                -18.75 + (cell[2] + 0.5 + offset[2]) * c.h - beta() * c.time};
    }

    /// Compare every sample of a box of 2 by 2 by 2 cells for one quantity and one solution.
    void compareBox(const SumCase& c, const IndexBox& box, SeriesQuantity quantity, bool mesh) {
        const MeshSymbols symbols{{c.h, c.h, c.h}, c.ht, beta()};
        const auto solution = mesh ? PlaneWaveSolution::meshState(symbols, SourceKind::Amounts)
                                   : PlaneWaveSolution::continuum();
        const auto sampled =
            sampleSeries(foldSeries(LatticeSpectrum{}, solution, quantity),
                         sampleCoordinates(c.contract, quantity, c.time, box, {c.h, c.h, c.h}));
        const auto host =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, sampled.partial_m);
        const auto z = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, sampled.zBasis_m);
        for (int n = 0; n < 8; ++n) {
            const int i = n / 4, j = (n / 2) % 2, k = n % 2;
            double folded = 0.0;
            for (int m = 0; m < static_cast<int>(host.extent(0)); ++m)
                folded += host(m, j, i) * z(m, k);
            const std::array<int, 3> cell{box.first_m[0] + i, box.first_m[1] + j,
                                          box.first_m[2] + k};
            const auto [direct, scale] =
                directSum(quantity, placeOf(c, quantity, cell), mesh, c.h, c.ht);
            expectBelow((folded - direct) / scale, 1e-12,
                        "folded sum of the quantity " + std::to_string(static_cast<int>(quantity))
                            + (mesh ? " on the mesh" : " in the continuum"));
        }
    }

    /** @brief The folded sums equal the direct sums over all signed terms.
     * @details Two boxes of 2 by 2 by 2 cells on the level p = 2, one at the bunch and one far
     * from it, at a time of about 15 passes. The place of a sample is computed here from the
     * cell index and the offset of the LevelContract, and \f$\beta t\f$ is not reduced. The
     * bound is \f$10^{-12}\f$ of the sum of the magnitudes of the terms. It allows for the
     * rounding of phases of up to 1000 in the direct sum.
     */
    void checkFoldedSums() {
        const SumCase c;
        for (const IndexBox& box :
             {IndexBox{{57, 23, 30}, {2, 2, 2}}, IndexBox{{3, 40, 70}, {2, 2, 2}}})
            for (bool mesh : {false, true})
                for (int q = 0; q <= static_cast<int>(SeriesQuantity::MagneticY); ++q)
                    compareBox(c, box, static_cast<SeriesQuantity>(q), mesh);
    }

    /// Largest difference of one component from a series over the owned cells, divided by the
    /// largest magnitude of the series, reduced over the ranks.
    template <class Field>
    double relativeDifference(Field& field, unsigned component, const SampledSeries& series) {
        const auto view = field.getView();
        const int g     = field.getNghost();
        double result[2]{0.0, 0.0};
        Kokkos::parallel_reduce(
            "E24 test difference", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& difference, double& size) {
                const double expected = series(i - g, j - g, k - g);
                difference =
                    Kokkos::max(difference, Kokkos::abs(view(i, j, k)[component] - expected));
                size = Kokkos::max(size, Kokkos::abs(expected));
            },
            Kokkos::Max<double>(result[0]), Kokkos::Max<double>(result[1]));
        MPI_Allreduce(MPI_IN_PLACE, result, 2, MPI_DOUBLE, MPI_MAX, field.getLayout().comm);
        return result[0] / result[1];
    }

    /** @brief The solver's initial fields equal the field sums of the steady state of the mesh.
     * @details loadStart() writes the potentials, and the solver reconstructs E and B with
     * Eq. (E24-field-formula). The sums of E24Fourier.h give the same fields term by term.
     * This checks the symbols \f$K_d\f$, \f$\Omega\f$ and \f$\cos(\beta k_zh_t/2)\f$ against the
     * reconstruction of the solver. The bound is \f$10^{-11}\f$, and \f$10^{-9}\f$ for
     * \f$E_z\f$: the potentials of the terms with \f$k_x = k_y = 0\f$ are about
     * \f$\gamma^2/k_z \approx 8\cdot10^4\f$ times larger than \f$E_z\f$, and the reconstruction
     * divides their rounding error by \f$h_t\f$ or h. That gives about \f$5\cdot10^{-11}\f$
     * (deduction). Measured on 2026-12-01: \f$9.0\cdot10^{-11}\f$ (amounts) and
     * \f$2.0\cdot10^{-10}\f$ (point values) for \f$E_z\f$, at most \f$3.1\cdot10^{-12}\f$ for
     * the other components.
     */
    void checkStartFields(SourceKind kind) {
        Simulation run(makeGrid(2), Vacuum{}, solverSettings());
        auto& solver        = run.solver();
        const auto solution = PlaneWaveSolution::meshState(meshSymbols(solver), kind);
        loadStart(run, solution);
        for (auto quantity : FIELD_QUANTITIES) {
            const auto [place, component] = samplePlace(quantity);
            auto& field                   = fieldOf(solver, place);

            const auto series       = sampleBox(field, ownedBox(field), solution, quantity,
                                                solver.levelContract(), solver.labelTime(place, 0));
            const double difference = relativeDifference(field, component, series);
            expectBelow(difference, quantity == SeriesQuantity::ElectricZ ? 1e-9 : 1e-11,
                        "start field " + std::to_string(static_cast<int>(quantity)));
        }
    }

    /** @brief One solve with the source keeps the steady state of the mesh.
     * @details The update maps the state of Eq. (E24-mesh-state) at the steps -1 and 0 to the
     * state at the step 1 (deduction in E24.typ). After one solve, the current slot must hold
     * the sums at the times of the completed-solve count 1. This checks \f$D_{\mathbf k}\f$
     * and the coefficients of both sources against the update and the source of the program.
     * Measured on 2026-12-01: at most \f$2.9\cdot10^{-15}\f$ for both sources.
     */
    void checkSteadyStep(SourceKind kind) {
        Simulation run(makeGrid(2), Vacuum{}, solverSettings());
        auto& solver        = run.solver();
        const auto solution = PlaneWaveSolution::meshState(meshSymbols(solver), kind);
        loadStart(run, solution);
        if (kind == SourceKind::Amounts)
            run.setSourceSampler(makeAmounts(solver));
        else
            run.setSourceSampler(makePointValues(solver));
        run.advance(1, {});
        for (auto [quantity, component] : {std::pair{SeriesQuantity::ScalarPotential, 0u},
                                           std::pair{SeriesQuantity::VectorPotentialZ, 3u}}) {
            const double time = solver.labelTime(samplePlace(quantity).first, 1);
            const auto series = sampleBox(solver.A_n, ownedBox(solver.A_n), solution, quantity,
                                          solver.levelContract(), time);
            const double difference = relativeDifference(solver.A_n, component, series);
            expectBelow(difference, 1e-12,
                        "steady step of the potential component " + std::to_string(component));
        }
    }

    /// Overwrite E and B with the continuum fields at their places and the time of step 0.
    void writeContinuumFields(Solver& solver) {
        const auto continuum   = PlaneWaveSolution::continuum();
        solver.magneticField() = 0.0;
        for (auto quantity : FIELD_QUANTITIES) {
            const auto [place, component] = samplePlace(quantity);
            auto& field                   = fieldOf(solver, place);

            const auto series = sampleBox(field, ownedBox(field), continuum, quantity,
                                          solver.levelContract(), solver.labelTime(place, 0));
            const auto view   = field.getView();
            const int g       = field.getNghost();
            Kokkos::parallel_for(
                "E24 test continuum field", field.getFieldRangePolicy(),
                KOKKOS_LAMBDA(int i, int j, int k) {
                    view(i, j, k)[component] = series(i - g, j - g, k - g);
                });
        }
        Kokkos::fence();
    }

    /** @brief The measurements of the continuum field: \f$c_F = 1\f$ and \f$r_C = 0\f$.
     * @details The plane coefficients read the field of the solver on its layer, while the
     * reference coefficients come from the sums. A wrong layer, a shift of the indices or a
     * wrong phase gives \f$c_F \ne 1\f$ for \f$n_y > 0\f$. The lines whose reference is below
     * \f$10^{-8}\f$ of the largest reference of their component are rounding noise and are
     * not checked. E24.meas03 must give \f$r_C\f$ at the rounding level.
     */
    void checkMeasurements() {
        Simulation run(makeGrid(2), Vacuum{}, solverSettings());
        auto& solver = run.solver();
        loadStart(run, PlaneWaveSolution::continuum());
        writeContinuumFields(solver);
        PlaneModes modes(solver, PlaneWaveSolution::continuum());
        const auto coefficients = modes.sample(solver);
        const auto lines        = planeLines();
        double largest          = 0.0;
        for (std::size_t n = 0; n < lines.size(); ++n)
            largest = std::max(largest, modes.referenceAbs(n));
        for (std::size_t n = 0; n < lines.size(); ++n)
            if (modes.referenceAbs(n) > 1e-8 * largest)
                expectBelow(std::abs(coefficients[n] - 1.0), 1e-10,
                            "plane coefficient " + lines[n].component_m + " n_y "
                                + std::to_string(lines[n].ny_m) + " m "
                                + std::to_string(lines[n].m_m));
        const auto mesh = PlaneWaveSolution::meshState(meshSymbols(solver), SourceKind::Amounts);
        expectBelow(fieldErrors(solver, mesh, PlaneWaveSolution::continuum()).continuum_m, 1e-14,
                    "r_C of the continuum field");
    }
}  // namespace

int main(int argc, char** argv) {
    ippl::initialize(argc, argv);
    int status = 0;
    try {
        checkSources();
        checkFoldedSums();
        for (auto kind : {SourceKind::Amounts, SourceKind::PointValues}) {
            checkStartFields(kind);
            checkSteadyStep(kind);
        }
        checkMeasurements();
        std::cout << "E24 source, Fourier, start and measurement checks passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    ippl::finalize();
    return status;
}
