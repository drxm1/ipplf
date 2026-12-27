/** @file Smoothing.h
 * @brief Select the treatment of cells that a dielectric interface cuts, and construct the
 * MaterialOwner for it.
 */
#pragma once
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
     * Diagonal then reconstructs one interface plane per cut cell from point values of the
     * sampler (reconstruction::reconstruct()), treats the cut cells in the outer layers of an
     * open axis as uncut (leaveOpenMarginUncut()) and stores the projected permittivity of the
     * three face orientations (projectedFaces()). The extrema of statistics() then cover every
     * evaluated position.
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
        if constexpr (Treatment == SmoothingTreatment::Diagonal) {
            auto cells                 = reconstruction::reconstruct(*this, samplePermittivity);
            statistics_m               = cells.statistics_m;
            const std::uint64_t margin = leaveOpenMarginUncut(*this, cells);
            counts_m                   = {cells.cut_m, cells.flagged_m, margin};
            if (counts_m.smoothed() == 0)
                return;
            diagonal_m = {projectedFaces<0>(*this, cells), projectedFaces<1>(*this, cells),
                          projectedFaces<2>(*this, cells)};
        }
    }
}  // namespace chdr::material
