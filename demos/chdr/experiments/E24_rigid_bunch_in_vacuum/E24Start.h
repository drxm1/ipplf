/** @file E24Start.h
 * @brief The two starts of E24.typ: the steady state of the mesh (E24 and E24-P) and the
 * continuum potentials (E24-C).
 * @details The solver needs \f$A_z\f$ at \f$t_0\f$ and \f$t_{-1}\f$, and \f$\phi\f$ at
 * \f$t_{1/2}\f$ and \f$t_{-1/2}\f$ (E24.typ, section "start"). The LevelContract of the solver
 * gives these times and the places of the samples. Both starts write the sums of
 * E24Fourier.h at exactly these places and times; \f$A_x\f$ and \f$A_y\f$ are zero.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <array>

#include "core/base/LevelContract.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Fourier.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Setup.h"

namespace chdr::experiments::e24 {
    /// The owned cells of a field as a box of global indices.
    template <class Field>
    IndexBox ownedBox(const Field& field) {
        const auto local = field.getLayout().getLocalNDIndex();
        IndexBox box{};
        for (unsigned d = 0; d < 3; ++d) {
            box.first_m[d] = local[d].first();
            box.count_m[d] = local[d].length();
        }
        return box;
    }

    /// The mesh widths of a field.
    template <class Field>
    std::array<double, 3> spacingOf(const Field& field) {
        const auto h = field.get_mesh().getMeshSpacing();
        return {h[0], h[1], h[2]};
    }

    /// \f$h\f$, \f$h_t\f$ and \f$\beta\f$ of the solver's level.
    inline MeshSymbols meshSymbols(Solver& solver) {
        return {spacingOf(solver.A_n), solver.getDt(), beta()};
    }

    /// The electric field for Quantity::Electric, the magnetic field otherwise.
    inline EMFieldsType& fieldOf(Solver& solver, Quantity place) {
        return place == Quantity::Electric ? solver.electricField() : solver.magneticField();
    }

    /// One quantity of a solution at the samples of a box of a field, at the given time.
    template <class Field>
    SampledSeries sampleBox(const Field& field, const IndexBox& box,
                            const PlaneWaveSolution& solution, SeriesQuantity quantity,
                            const LevelContract& contract, double time) {
        return sampleSeries(foldSeries(LatticeSpectrum{}, solution, quantity),
                            sampleCoordinates(contract, quantity, time, box, spacingOf(field)));
    }

    /** @brief Write \f$\phi\f$ and \f$A_z\f$ of a solution into one potential slot.
     * @param phiTime The time of the scalar potential of this slot.
     * @param vectorTime The time of the vector potential of this slot.
     */
    inline void writePotentials(AJFourFieldsType& slot, const PlaneWaveSolution& solution,
                                const LevelContract& contract, double phiTime, double vectorTime) {
        const auto box = ownedBox(slot);
        const auto phi =
            sampleBox(slot, box, solution, SeriesQuantity::ScalarPotential, contract, phiTime);
        const auto vector =
            sampleBox(slot, box, solution, SeriesQuantity::VectorPotentialZ, contract, vectorTime);
        const auto view = slot.getView();
        const int g     = slot.getNghost();
        Kokkos::parallel_for(
            "E24 start potentials", slot.getFieldRangePolicy(), KOKKOS_LAMBDA(int i, int j, int k) {
                view(i, j, k)[0] = phi(i - g, j - g, k - g);
                view(i, j, k)[1] = 0.0;
                view(i, j, k)[2] = 0.0;
                view(i, j, k)[3] = vector(i - g, j - g, k - g);
            });
        Kokkos::fence();
    }

    /** @brief Load both potential slots from a solution and reconstruct the initial fields.
     * @details The current slot gets the times of the completed-solve count 0, the previous
     * slot those of the count -1, both from the LevelContract. prepareHistories() fills the
     * halos, as solver::loadHistory() does.
     */
    inline void loadStart(Simulation& simulation, const PlaneWaveSolution& solution) {
        auto& solver = simulation.solver();
        solver.markHistoryLoaded();
        const auto& contract = solver.levelContract();
        for (long long count : {0LL, -1LL})
            writePotentials(count == 0 ? solver.A_n : solver.A_nm1, solution, contract,
                            solver.labelTime(Quantity::Phi, count),
                            solver.labelTime(Quantity::VectorPotential, count));
        solver.prepareHistories();
        solver.evaluateInitialFields();
    }
}  // namespace chdr::experiments::e24
