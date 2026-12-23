/** @file ExactPulse.h
 * @brief A charged periodic solution with a jump of the normal electric field.
 */
#pragma once

#include <fstream>
#include <nlohmann/json.hpp>

#include "core/solver/ChdrSolver.h"

namespace chdr::interface {
    using PeriodicSolver = solver::ChdrSolver<solver::StandardSolverPeriodic>;
    using Signals        = ippl::Vector<double, 6>;

    /** @brief Use the same defining function for the source and the exact field.
     * @details Let F be negative inside the dielectric. Then
     * \f$ E=g\nabla(F/\epsilon),\ D=g\nabla F,\ B=0,\ J=-g'\nabla F,\ \rho=g\Delta F \f$
     * satisfy the curl equations and transmission conditions by substitution
     * [chew2014generalizedgauge, Sec. 3]. Both F and F divided by epsilon are
     * continuous. Their endpoint differences give exact electric link integrals
     * and a second-order approximation to the displacement flux.
     */
    struct ShapeFunction {
        ippl::Vector<double, 3> shift_m, amplitude_m;
        double epsilon_m, h_m;

        KOKKOS_INLINE_FUNCTION double value(ippl::Vector<double, 3> x) const {
            double result = 1.6;
            for (unsigned j = 0; j < 3; ++j)
                result -=
                    amplitude_m[j] * Kokkos::cos(2 * Kokkos::numbers::pi * (x[j] - shift_m[j]));
            return result;
        }

        KOKKOS_INLINE_FUNCTION double potential(double f) const {
            return f < 0 ? f / epsilon_m : f;
        }

        KOKKOS_INLINE_FUNCTION double derivative(ippl::Vector<double, 3> x, unsigned j) const {
            const double k = 2 * Kokkos::numbers::pi;
            return k * amplitude_m[j] * Kokkos::sin(k * (x[j] - shift_m[j]));
        }
    };

    struct Profile {
        double charge_m, gradient_m[3], exact_m[3], weight_m[3];
        int channel_m[3];
    };
    using Profiles = Kokkos::View<Profile***>;

    /// Compute all six receiver weights at their actual electric sample points.
    KOKKOS_INLINE_FUNCTION Profile profile(ShapeFunction f, LevelContract contract,
                                           ippl::Vector<double, 3> x) {
        Profile p{};
        const double v = f.value(x), h = f.h_m;
        for (unsigned j = 0; j < 3; ++j) {
            auto next = x, back = x, mid = x;
            next[j] += h;
            back[j] -= h;
            const auto shift = contract.positionOffset(Quantity::Electric, j);
            for (unsigned d = 0; d < 3; ++d)
                mid[d] += shift[d] * h;
            const double w = f.value(next), z = f.value(mid);
            p.gradient_m[j] = (w - v) / h;
            p.charge_m += (p.gradient_m[j] - (v - f.value(back)) / h) / h;
            p.exact_m[j]   = (f.potential(w) - f.potential(v)) / h;
            p.channel_m[j] = (z < 0 ? 0 : 3) + j;
            p.weight_m[j]  = h * h * h * Kokkos::pow(Kokkos::max(0., Kokkos::abs(z) - .25), 8)
                            * f.derivative(mid, j);
        }
        return p;
    }

    /// Precompute the time-independent profiles on a cube centered at the origin.
    inline Profiles profiles(PeriodicSolver& solver, const nlohmann::json& input) {
        const auto& body = input.at("body");
        const double h   = 1. / input.at("cells_per_unit").get<int>();
        const auto shape = body.at("amplitude").get<std::array<double, 3>>();
        const auto c     = body.at("center").get<std::array<double, 3>>();
        const ShapeFunction f{
            {c[0], c[1], c[2]}, {shape[0], shape[1], shape[2]}, input.at("eps"), h};
        const auto contract = solver.levelContract();
        auto& source        = solver.sourceField();
        auto view           = source.getView();
        const int g         = source.getNghost();
        Profiles p("Charged pulse profiles", view.extent(0), view.extent(1), view.extent(2));
        Kokkos::parallel_for(
            "Charged pulse", source.getFieldRangePolicy(), KOKKOS_LAMBDA(int i, int j, int k) {
                p(i, j, k) =
                    profile(f, contract, {h * (i - g) - .5, h * (j - g) - .5, h * (k - g) - .5});
            });
        return p;
    }

    inline double envelope(double time) {
        if (time <= 0 || time >= 1)
            return 0;
        return std::pow(std::sin(Kokkos::numbers::pi * time), 8);
    }

    /** @brief Enforce discrete continuity by differencing adjacent charge labels.
     * @details Use the same forward spatial differences before the backward
     * divergence [ryu2016potentialfdtd, App. A]. The discrete source obeys
     * the continuity relation of [christlieb2024GaugeConserving, Eq. (28)].
     */
    inline void loadPulse(PeriodicSolver& solver, Profiles p) {
        const auto m        = solver.completedSolves();
        const double now    = envelope(solver.labelTime(Quantity::Charge, m));
        const double last   = envelope(solver.labelTime(Quantity::Charge, m - 1));
        const double change = (now - last) / solver.getDt();
        auto& source        = solver.sourceField();
        auto view           = source.getView();
        Kokkos::parallel_for(
            "Charge and current", source.getFieldRangePolicy(), KOKKOS_LAMBDA(int i, int j, int k) {
                auto& q          = p(i, j, k);
                view(i, j, k)[0] = q.charge_m * now;
                for (int d = 0; d < 3; ++d)
                    view(i, j, k)[d + 1] = -q.gradient_m[d] * change;
            });
    }

    /// Compute the receiver integrals of the error or their unit-pulse normalizations.
    inline Signals integrals(PeriodicSolver& solver, Profiles p, bool reference) {
        auto& field    = solver.electricField();
        const auto e   = field.getView();
        const double g = envelope(solver.labelTime(Quantity::Electric, solver.completedSolves()));
        Signals result(0.);
        Kokkos::parallel_reduce(
            "Smooth receivers", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, Signals& sum) {
                auto& q = p(i, j, k);
                for (int d = 0; d < 3; ++d) {
                    const double v = reference ? q.exact_m[d] : e(i, j, k)[d] - g * q.exact_m[d];
                    sum[q.channel_m[d]] += q.weight_m[d] * v;
                }
            },
            result);
        return result;
    }

    inline std::array<double, 6> arrayOf(Signals values) {
        std::array<double, 6> out;
        for (int i = 0; i < 6; ++i) {
            if (!std::isfinite(values[i]))
                throw std::runtime_error("Nonfinite integral");
            out[i] = values[i];
        }
        return out;
    }

    inline void exactPulse(PeriodicSolver& solver, const nlohmann::json& input, const char* file) {
        const auto p        = profiles(solver, input);
        nlohmann::json data = {{"reference", arrayOf(integrals(solver, p, true))},
                               {"bound", solver.maxStableTimeStep()},
                               {"dt", solver.getDt()}};
        const int steps     = input.at("steps");
        for (int i = 0; i < steps; ++i) {
            loadPulse(solver, p);
            solver.solve();
            data["error"].push_back(arrayOf(integrals(solver, p, false)));
            data["time"].push_back(solver.labelTime(Quantity::Electric, solver.completedSolves()));
        }
        std::ofstream output(file);
        output << data.dump() << '\n';
        if (!output)
            throw std::runtime_error("Cannot save smooth measurements");
    }
}  // namespace chdr::interface
