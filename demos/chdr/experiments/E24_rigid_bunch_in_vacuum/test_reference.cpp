/** @file test_reference.cpp
 * @brief Checks of the E24 source, its Fourier sums and its start on the coarsest level.
 * @details Each check throws with the name of the failed relation. The program runs on one
 * or more MPI ranks; every reduction is global.
 */
#include "Ippl.h"

#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "experiments/E24_rigid_bunch_in_vacuum/E24Bunch.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Setup.h"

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
}  // namespace

int main(int argc, char** argv) {
    ippl::initialize(argc, argv);
    int status = 0;
    try {
        checkSources();
        std::cout << "E24 source checks passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        status = 1;
    }
    ippl::finalize();
    return status;
}
