/** @file Smoothing.h
 * @brief Select the treatment of cells that a dielectric interface cuts, and construct the
 * MaterialOwner for it.
 */
#pragma once
#include <utility>

#include "core/material/CoupledSetup.h"
#include "core/material/InterfaceReconstruction.h"
#include "core/material/MaterialOwner.h"
#include "core/material/ProjectedFaces.h"

namespace chdr::material {
    /** @brief Tag that carries a SmoothingTreatment as a constant of the program.
     * @details A program writes, for example,
     * `MaterialOwner owner(mesh, layout, map, Smoothing<SmoothingTreatment::Diagonal>{})`.
     * The treatment is then known where the constructor is compiled, and a program that
     * selects Disabled contains no code of the interface reconstruction.
     */
    template <SmoothingTreatment Treatment>
    struct Smoothing {};

    /** @details The three-argument constructor forms the cell centers, their statistics and
     * both checksums, so these are the same for every treatment.
     *
     * Diagonal and TwoColor reconstruct one plane per cut cell from point values of the
     * sampler (reconstruction::reconstruct()). They treat the cut cells in the three outer
     * layers of an open axis as uncut (leaveOpenMarginUncut()). The extrema of statistics()
     * then cover every evaluated position.
     *
     * Diagonal stores the projected permittivity of each cell face (projectedFaces()).
     * TwoColor stores the diagonal B and the factors of coupledLaw(). With at least one
     * cut cell outside the margin it requires an even number of cells on each periodic
     * axis. If no factor remains, the three fields of B still give the smoothed law.
     *
     * If no cut cell remains over all ranks, no face field is allocated. The owner then gives
     * the harmonic face permittivity as an owner without treatment does, and
     * effectiveTreatment() is Disabled. This holds for a homogeneous medium and for interfaces
     * that lie on cell faces.
     */
    template <class Sampler, SmoothingTreatment Treatment>
        requires PermittivitySamplerFor<Sampler, Treatment>
    MaterialOwner::MaterialOwner(Mesh& mesh, Layout& layout, const Sampler& samplePermittivity,
                                 Smoothing<Treatment>)
        : MaterialOwner(mesh, layout, samplePermittivity) {
        requested_m = Treatment;
        if constexpr (Treatment != SmoothingTreatment::Disabled) {
            auto cells   = reconstruction::reconstruct(*this, samplePermittivity);
            statistics_m = cells.statistics_m;
            counts_m     = {cells.cut_m, cells.flagged_m, leaveOpenMarginUncut(*this, cells)};
            if (counts_m.smoothed() == 0)
                return;
            if constexpr (Treatment == SmoothingTreatment::Diagonal)
                diagonal_m = {projectedFaces<0>(*this, cells), projectedFaces<1>(*this, cells),
                              projectedFaces<2>(*this, cells)};
            else {
                static_assert(Treatment == SmoothingTreatment::TwoColor);
                auto [base, action] = coupledLaw(*this, cells);
                diagonal_m          = std::move(base);
                couplingBytes_m     = action.factorBytes();
                if (!action.empty())
                    coupled_m = std::make_shared<const CoupledAction>(action);
            }
        }
    }
}  // namespace chdr::material
