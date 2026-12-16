/** @file E25Gates.h
 * @brief The gates of E25.typ and the frequencies \f$f_m\f$ at which they transform.
 * @details A run has 10 passes of waiting time and then 4 gates of 10 passes each. A pass is
 * M steps. The gate g = 1, ..., 4 contains the solves n with \f$n_g \le n < n_g + N\f$,
 * \f$n_g = 10gM\f$ and \f$N = 10M\f$. The frequency \f$f_m\f$ is \f$\nu_m = m/M\f$ cycles per
 * step (E25.typ, section "gates").
 */
#pragma once

#include <array>
#include <vector>

#include "core/input/UnitSystem.h"

namespace chdr::experiments::e25 {
    /// Passes of the waiting time, passes of one gate and the number of gates.
    inline constexpr int WAIT_PASSES = 10, GATE_PASSES = 10, GATE_COUNT = 4;
    /// The measured frequencies are \f$f_m\f$ for m = 1 to FREQUENCY_COUNT.
    inline constexpr int FREQUENCY_COUNT = 4;
    /** @brief The divisor that converts a gated transform to the transform of one passage.
     * @details \f$\tilde F(f_m) = (L_z/\beta)/(Nh_t)\cdot 2\hat F = \hat F/5\f$: the periodic
     * Hann window gives half the transform of the rectangle window at \f$\nu_m\f$, and the gate
     * holds 10 passages (E25.typ, Eq. (E25-passage)).
     */
    inline constexpr double PASSAGE_DIVISOR = GATE_PASSES / 2.0;

    /// The gate g: its first solve \f$n_g\f$ and its number of solves N.
    struct Gate {
        int index_m;
        long long firstSolve_m, solves_m;
    };

    /// The gates of a level with M steps per pass. The gate g starts after the waiting time and
    /// g - 1 gates, which is \f$n_g = 10gM\f$ of E25.typ.
    inline std::array<Gate, GATE_COUNT> gates(int stepsPerPass) {
        std::array<Gate, GATE_COUNT> result;
        const long long wait   = static_cast<long long>(WAIT_PASSES) * stepsPerPass;
        const long long solves = static_cast<long long>(GATE_PASSES) * stepsPerPass;
        for (int g = 1; g <= GATE_COUNT; ++g)
            result[g - 1] = {g, wait + (g - 1) * solves, solves};
        return result;
    }

    /// The last solve of a run, \f$(10 + 4 \cdot 10)M = 50M\f$.
    inline long long lastSolve(int stepsPerPass) {
        return static_cast<long long>(WAIT_PASSES + GATE_PASSES * GATE_COUNT) * stepsPerPass;
    }

    /// \f$\nu_m = m/M\f$ for m = 1 to FREQUENCY_COUNT, in cycles per step.
    inline std::vector<double> measuredFrequencies(int stepsPerPass) {
        std::vector<double> result;
        for (int m = 1; m <= FREQUENCY_COUNT; ++m)
            result.push_back(static_cast<double>(m) / stepsPerPass);
        return result;
    }

    /// \f$f_m = \nu_m/h_t\f$ in Hz, with the frequency factor \f$c_\mathrm{vac}/L_0\f$.
    inline double frequencyHz(int m, int stepsPerPass, double timeStep,
                              const input::UnitSystem& units) {
        return static_cast<double>(m) / (stepsPerPass * timeStep) * units.frequencyFactor();
    }
}  // namespace chdr::experiments::e25
