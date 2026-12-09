/** @file E24Measurements.h
 * @brief E24.meas01 (continuity, gauge condition and Gauss's law) and E24.meas03 (field that
 * does not move with the bunches, and total error) of E24.typ.
 * @details Both measurements run after a solve, in the observer of the simulation manager.
 * After the solve n the R2 fields have the time \f$t_{n-1/2}\f$, and the source field still
 * holds the source of the solve n, which is the source index n-1
 * (LevelContract::sourceIndexAtObservation).
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <mpi.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/solver/BoxSetup.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Start.h"
#include "opt-in/diagnostics/MonitorRecords.h"
#include "opt-in/diagnostics/Monitors.h"

namespace chdr::experiments::e24 {
    /// Writes the source of one source index into a four-component field.
    using SourceWriter = std::function<void(Solver&, AJFourFieldsType&, long long)>;

    /** @brief Write a sampler at the places and the times of a source index.
     * @details The times are those of solver::writeSource(): the charge at
     * LevelContract::labelTime(Charge, index), the current at labelTime(Current, index).
     */
    template <solver::FieldComponentSampler Sampler>
    SourceWriter makeSourceWriter(Sampler sample) {
        return [sample](Solver& solver, AJFourFieldsType& field, long long index) {
            const double current = solver.labelTime(Quantity::Current, index);
            solver::writeSamples(
                field, sample,
                {solver.labelTime(Quantity::Charge, index), current, current, current},
                solver.levelContract());
        };
    }

    /// One row of residuals.csv: the residual, its time and the ratios of E24-residual-metrics.
    struct ResidualRow {
        std::string quantity_m;
        double time_m, rMax_m, r2_m;
    };

    /** @brief \f$r_\max\f$ = `global_m` and \f$r_2\f$ = `l2_m / scaleL2_m`.
     * @details A zero residual with a zero scale gives zero, as ResidualMetrics does for
     * `cell_m`. A nonzero residual with a zero scale gives infinity.
     */
    inline ResidualRow residualRow(const char* quantity, double time,
                                   const diagnostics::ResidualMetrics& metrics) {
        const double r2 =
            metrics.scaleL2_m > 0.0
                ? metrics.l2_m / metrics.scaleL2_m
                : (metrics.l2_m == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
        return {quantity, time, metrics.global_m, r2};
    }

    /** @brief E24.meas01: the residuals \f$C^{n-1}\f$, \f$G^n\f$ and \f$\Gamma^{n-1/2}\f$.
     * @details The expressions are those of opt-in/diagnostics: Monitors::continuity,
     * Monitors::gauge with the gauge weight of the LevelContract, and gaussDefect(). The
     * charge \f$\rho^{n-3/2}\f$ of the source index n-2 belongs to a solve that is not
     * observed, so evaluate() writes it again into a separate field. At step 0 that field holds
     * the source index -1, whose charge \f$\rho^{-1/2}\f$ belongs to \f$\Gamma^{-1/2}\f$, and
     * \f$C\f$ does not exist (E24.typ, E24.meas01).
     */
    class Residuals {
    public:
        Residuals(Solver& solver, SourceWriter writer)
            : writer_m(std::move(writer)) {
            previous_m.initialize(solver.sourceField().get_mesh(),
                                  solver.sourceField().getLayout());
        }

        std::vector<ResidualRow> evaluate(Solver& solver) {
            const long long n    = solver.completedSolves();
            const long long live = LevelContract::sourceIndexAtObservation(n);
            writer_m(solver, previous_m, n == 0 ? live : live - 1);
            std::vector<ResidualRow> rows;
            if (n >= 1)
                rows.push_back(continuity(solver, live));
            rows.push_back(
                residualRow("gauge", solver.labelTime(Quantity::VectorPotential, n),
                            diagnostics::Monitors::gauge(solver.A_n, solver.A_nm1, solver.getDt(),
                                                         solver.levelContract().gaugeWeight(),
                                                         solver.spatialDiscretization())));
            rows.push_back(gauss(solver, n, live, n == 0 ? previous_m : solver.sourceField()));
            return rows;
        }

    private:
        /// \f$C^{n-1}\f$ of the live source index `live` = n-1 and the rewritten index n-2.
        ResidualRow continuity(Solver& solver, long long live) {
            return residualRow(
                "continuity", solver.labelTime(Quantity::Current, live),
                diagnostics::Monitors::continuity(solver.sourceField(), previous_m, solver.getDt(),
                                                  solver.levelContract().gaugeWeight(),
                                                  solver.spatialDiscretization()));
        }

        /// \f$\Gamma^{n-1/2}\f$ with the charge of the source index `live` = n-1; refuse other
        /// times.
        ResidualRow gauss(Solver& solver, long long n, long long live, AJFourFieldsType& charge) {
            const double time = solver.labelTime(Quantity::Electric, n);
            if (solver.labelTime(Quantity::Charge, live) != time)
                throw std::logic_error("E24 Gauss residual needs the charge at the field time");
            return residualRow("gauss", time,
                               diagnostics::gaussDefect(solver.electricField(), charge,
                                                        solver.spatialDiscretization()));
        }

        SourceWriter writer_m;
        AJFourFieldsType previous_m;
    };

    /** @brief Sums over the owned cells of one component: \f$\sum F^2\f$,
     * \f$\sum (F - F^\mathrm M)^2\f$, \f$\sum (F^\mathrm M)^2\f$, \f$\sum (F - F^\mathrm{ref})^2\f$
     * and \f$\sum (F^\mathrm{ref})^2\f$.
     */
    template <class Field>
    std::array<double, 5> componentSums(Field& field, unsigned component, const SampledSeries& mesh,
                                        const SampledSeries& continuum) {
        const auto view = field.getView();
        const int g     = field.getNghost();
        std::array<double, 5> s{};
        Kokkos::parallel_reduce(
            "E24 field error sums", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& f, double& dM, double& fM, double& dC,
                          double& fC) {
                const double value = view(i, j, k)[component];
                const double m = mesh(i - g, j - g, k - g), c = continuum(i - g, j - g, k - g);
                f += value * value;
                dM += (value - m) * (value - m);
                fM += m * m;
                dC += (value - c) * (value - c);
                fC += c * c;
            },
            s[0], s[1], s[2], s[3], s[4]);
        return s;
    }

    /// \f$\sum B_z^2\f$ over the owned cells; \f$B_z\f$ is zero in both sums.
    inline double squareSum(EMFieldsType& field, unsigned component) {
        const auto view = field.getView();
        double sum      = 0.0;
        Kokkos::parallel_reduce(
            "E24 field square sum", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& partial) {
                partial += view(i, j, k)[component] * view(i, j, k)[component];
            },
            sum);
        return sum;
    }

    /// One row of field_errors.csv.
    struct FieldErrors {
        double meshState_m, continuum_m, energy_m;
    };

    /** @brief E24.meas03 after the solve n: \f$r_\mathrm M^n\f$, \f$r_\mathrm C^n\f$ and \f$U^n\f$.
     * @details The energy is \f$U = \frac{h^3}{2}\sum_{\mathbf i, c}(E_c^2 + B_c^2)\f$ with
     * every component at its own place (Eq. (E24-energy)). \f$E^\mathrm M, B^\mathrm M\f$ are the
     * field sums of the steady state of the mesh, \f$E^\mathrm{ref}, B^\mathrm{ref}\f$ those of
     * the continuum, both at the place and the time of each sample (Eq. (E24-field-residuals)).
     * The sums are reduced over the ranks; every rank gets the same values.
     */
    inline FieldErrors fieldErrors(Solver& solver, const PlaneWaveSolution& meshState,
                                   const PlaneWaveSolution& continuum) {
        const long long n = solver.completedSolves();
        std::array<double, 5> sums{};
        for (auto quantity : FIELD_QUANTITIES) {
            const auto [place, component] = samplePlace(quantity);
            auto& field                   = fieldOf(solver, place);
            const double time             = solver.labelTime(place, n);
            const auto box                = ownedBox(field);
            const auto part               = componentSums(
                field, component,
                sampleBox(field, box, meshState, quantity, solver.levelContract(), time),
                sampleBox(field, box, continuum, quantity, solver.levelContract(), time));
            for (unsigned s = 0; s < 5; ++s)
                sums[s] += part[s];
        }
        const double bz = squareSum(solver.magneticField(), 2);
        for (unsigned s : {0u, 1u, 3u})
            sums[s] += bz;
        MPI_Allreduce(MPI_IN_PLACE, sums.data(), 5, MPI_DOUBLE, MPI_SUM,
                      solver.A_n.getLayout().comm);
        const auto h = spacingOf(solver.A_n);
        return {std::sqrt(sums[1] / sums[2]), std::sqrt(sums[3] / sums[4]),
                0.5 * h[0] * h[1] * h[2] * sums[0]};
    }
}  // namespace chdr::experiments::e24
