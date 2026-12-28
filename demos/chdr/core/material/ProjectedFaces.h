/** @file ProjectedFaces.h
 * @brief Face permittivities that are averaged over the cell face and along the normal link.
 */
#pragma once
#include <concepts>

#include "core/material/InterfaceReconstruction.h"
#include "core/material/O1VSCoefficients.h"

namespace chdr::material {
    /// Cells of the outermost layers of an open axis that are treated as uncut.
    inline constexpr int OPEN_MARGIN = 3;

    /** @brief The permittivity of one cell, formed and used within one kernel.
     * @details interface_m points into Reconstruction::cells_m. It is null for a cell that is
     * treated as uncut. Such a cell has the permittivity of its center everywhere.
     */
    struct CellMaterial {
        double center_m;
        const reconstruction::CellInterface* interface_m;

        /// Mean of \f$1/\varepsilon\f$ on the half link from the cell center to the center of
        /// one of its cell faces, numbered +x, +y, +z, -x, -y, -z.
        KOKKOS_INLINE_FUNCTION double inverseOnHalfLink(unsigned face) const {
            if (!interface_m)
                return 1 / center_m;
            const double high = interface_m->halfLink_m[face];
            return high / interface_m->high_m + (1 - high) / interface_m->low_m;
        }
    };

    /** @brief Projected permittivity at the cell face between two cells, at least one of them cut.
     * @param axis Axis d normal to the cell face.
     * @param lower The cell below the cell face.
     * @param upper The cell above the cell face.
     * @return \f$\varepsilon_d\f$ with
     * \f[
     *   \frac{1}{\varepsilon_d} = n_d^2\,\langle\varepsilon^{-1}\rangle_\mathrm{link}
     *     + \frac{1-n_d^2}{\langle\varepsilon\rangle_\mathrm{face}} .
     * \f]
     * @details The form is that of the diagonal entry d of the inverse tensor
     * \f$P\langle\varepsilon^{-1}\rangle+(1-P)\langle\varepsilon\rangle^{-1}\f$ with
     * \f$P_{ij}=n_in_j\f$ and the interface normal \f$\mathbf n\f$
     * [farjadpour2006subpixel, Eq. (1), p. 2972]. There both means are taken over one voxel.
     * Deduction for the two means here: each is taken where a discrete integral of Maxwell's
     * equations takes it. In two dimensions, for an interface parallel or perpendicular to the
     * field component, the flux of D across a line has the mean of \f$\varepsilon\f$ on that line,
     * and the integral of E along a line has the mean of \f$\varepsilon^{-1}\f$ on it
     * [mohammadi2005ContourPathPermittivities, Eqs. (4)-(5), pp. 10372-10373]. In three
     * dimensions the cell face takes the place of the first line. The second one is the link
     * between the two cell centers.
     *
     * If both cells are cut, the mean on the cell face is the mean of their two values.
     * \f$\mathbf n\f$ is the direction of the sum of the two interface vector areas. If this sum
     * is zero, no normal exists and \f$n_d^2=0\f$.
     * \f$1/\varepsilon_d\f$ is a convex combination of means of \f$1/\varepsilon\f$ and of the
     * reciprocal of a mean of \f$\varepsilon\f$. So \f$\varepsilon_d\f$ lies between the
     * smallest and the largest value that entered, except for rounding.
     */
    KOKKOS_INLINE_FUNCTION double projectedPermittivity(unsigned axis, const CellMaterial& lower,
                                                        const CellMaterial& upper) {
        const auto *below = lower.interface_m, *above = upper.interface_m;
        double onFace = 0, square = 0, normalSquare = 0;
        if (below)
            onFace += below->mean(below->face_m[axis]);
        if (above)
            onFace += above->mean(above->face_m[axis + 3]);
        if (below && above)
            onFace *= 0.5;
        for (unsigned d = 0; d < 3; ++d) {
            const double area = (below ? below->area_m[d] : 0) + (above ? above->area_m[d] : 0);
            square += area * area;
            if (d == axis)
                normalSquare = area * area;
        }
        const double share = square > 0 ? normalSquare / square : 0;
        const double onLink =
            0.5 * (lower.inverseOnHalfLink(axis) + upper.inverseOnHalfLink(axis + 3));
        return 1 / (share * onLink + (1 - share) / onFace);
    }

    /** @brief Treat the cut cells in the outermost layers of every open axis as uncut.
     * @return Number of owned cut cells that changed, over all ranks. Reconstruction::cut_m
     * remains the measured count, so their difference is the number of owned cells that still
     * have an interface.
     * @details The stability bounds of the smoothed laws are proved for periodic boxes only. This
     * margin keeps the harmonic permittivity at all six cell faces of every cell in the two
     * outermost layers, and with it the scalar bound of these cells. The update in the second
     * layer also reads the third layer, whose inner cell faces can differ from the harmonic
     * value. A periodic axis has no margin. Collective.
     */
    inline std::uint64_t leaveOpenMarginUncut(const MaterialOwner& owner,
                                              reconstruction::Reconstruction& cells) {
        const auto coordinates = detail::coordinates(owner.mesh(), owner.layout());
        const auto index       = cells.index_m;
        const CellIndex last(int(index.extent(0)) - 1, int(index.extent(1)) - 1,
                             int(index.extent(2)) - 1);
        std::uint64_t changed = 0;
        Kokkos::parallel_reduce(
            "Leave the open margin uncut", ippl::getRangePolicy(index),
            KOKKOS_LAMBDA(int i, int j, int k, std::uint64_t& count) {
                const CellIndex local(i, j, k), global = coordinates.global(i, j, k);
                bool margin = false, owned = true;
                for (unsigned d = 0; d < 3; ++d) {
                    const int layer = global[d] - coordinates.lower_m[d];
                    margin          = margin
                             || (!coordinates.periodic_m[d]
                                 && (layer < OPEN_MARGIN
                                     || layer >= coordinates.count_m[d] - OPEN_MARGIN));
                    owned = owned && local[d] > 0 && local[d] < last[d];
                }
                if (!margin || index(i, j, k) < 0)
                    return;
                index(i, j, k) = reconstruction::PURE;
                count += owned;
            },
            changed);
        MPI_Allreduce(MPI_IN_PLACE, &changed, 1, MPI_UINT64_T, MPI_SUM, owner.layout().comm);
        return changed;
    }

    /// Read access to the permittivity and the interface of every allocated cell.
    struct CellMaterialReader {
        ScalarFieldConstView epsilon_m;
        Kokkos::View<const int***> index_m;
        Kokkos::View<const reconstruction::CellInterface*> cells_m;

        KOKKOS_INLINE_FUNCTION CellMaterial operator()(CellIndex c) const {
            const int number = index_m(c[0], c[1], c[2]);
            return {epsilon_m(c[0], c[1], c[2]), number < 0 ? nullptr : &cells_m(number)};
        }
    };

    /// A device functor that gives the permittivity at a cell face from its axis, its lower and its
    /// upper cell.
    template <class T>
    concept CutFaceRule = requires(const T& rule, unsigned axis, const CellMaterial& cell) {
        { rule(axis, cell, cell) } -> std::convertible_to<double>;
    };

    /** @brief Overwrite the harmonic permittivity at the owned cell faces beside a cut cell.
     * @details The functor visits owned cells. The upper neighbor of the last owned cell is a
     * ghost cell, whose interface the reconstruction supplies with the bits of its owner.
     */
    template <CutFaceRule Rule>
    struct CutFaceWriter {
        ScalarField::view_type face_m;
        CellMaterialReader cell_m;
        Rule rule_m;
        unsigned axis_m;

        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            CellIndex next(i, j, k);
            ++next[axis_m];
            const CellMaterial lower = cell_m(CellIndex(i, j, k)), upper = cell_m(next);
            if (lower.interface_m || upper.interface_m)
                face_m(i, j, k) = rule_m(axis_m, lower, upper);
        }
    };

    /** @brief Permittivity at the positive cell faces normal to axis d, from a rule beside a cut
     * cell and harmonic elsewhere.
     * @param owner Cell permittivity and harmonic rule.
     * @param cells Interfaces of the same mesh, after leaveOpenMarginUncut().
     * @param rule Permittivity at a cell face with at least one cut cell beside it.
     * @details The field starts as the complete harmonic field, with its ghosts and with the
     * correction at the lower boundary of the box on an open axis
     * (MaterialOwner::fixLowerFace()). So every cell face without a cut cell beside it has the
     * bits of HarmonicFace. No cut cell lies beside an open boundary, so only the ghosts of other
     * ranks and of periodic images need a new exchange. Collective.
     *
     * The kernel has finished when the function returns, so the caller can then release the
     * cells. The fence is needed for this: fillHalo() does nothing on one rank without a
     * periodic axis.
     */
    template <unsigned d, CutFaceRule Rule>
    std::unique_ptr<ScalarField> cutFaces(const MaterialOwner& owner,
                                          const reconstruction::Reconstruction& cells,
                                          const Rule& rule) {
        auto field = owner.evaluate(HarmonicFace<d>{});
        Kokkos::parallel_for(
            "Permittivity at the faces of cut cells", field->getFieldRangePolicy(),
            CutFaceWriter<Rule>{
                field->getView(), {owner.epsilon(), cells.index_m, cells.cells_m}, rule, d});
        Kokkos::fence();
        field->fillHalo();
        return field;
    }

    /// projectedPermittivity() as a rule of cutFaces().
    struct ProjectedFaceRule {
        KOKKOS_INLINE_FUNCTION double operator()(unsigned axis, const CellMaterial& lower,
                                                 const CellMaterial& upper) const {
            return projectedPermittivity(axis, lower, upper);
        }
    };
    static_assert(CutFaceRule<ProjectedFaceRule>);

    /// The projected permittivity at the positive cell faces normal to axis d, by cutFaces().
    template <unsigned d>
    std::unique_ptr<ScalarField> projectedFaces(const MaterialOwner& owner,
                                                const reconstruction::Reconstruction& cells) {
        return cutFaces<d>(owner, cells, ProjectedFaceRule{});
    }
}  // namespace chdr::material
