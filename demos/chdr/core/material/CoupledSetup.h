/** @file CoupledSetup.h
 * @brief Build the coupled permittivity matrix of a distributed mesh from its cell interfaces.
 */
#pragma once
#include <concepts>

#include "core/material/CoupledAction.h"
#include "core/material/PlaneFactors.h"

namespace chdr::material {
    /// The face fields of the diagonal B and the action of the coupled matrix.
    struct CoupledLaw {
        std::array<std::unique_ptr<ScalarField>, 3> base_m;
        CoupledAction action_m;
    };

    namespace detail {
        /// Read access to everything that a factor of one cell depends on.
        struct FactorInput {
            CellMaterialReader cell_m;
            Kokkos::Array<ScalarFieldConstView, 3> base_m;
            Coordinates coordinates_m;

            KOKKOS_INLINE_FUNCTION PlaneMeans means(CellIndex c) const {
                return planeMeans(cell_m(c), coordinates_m.spacing_m);
            }
            /// The cell on the other side of the cell face f.
            KOKKOS_INLINE_FUNCTION static CellIndex neighbor(CellIndex c, unsigned f) {
                c[f % 3] += f < 3 ? 1 : -1;
                return c;
            }
            /// Black cells have an even sum of global indices, counted from the lower corner.
            KOKKOS_INLINE_FUNCTION bool black(CellIndex c) const {
                const CellIndex g = coordinates_m.global(c[0], c[1], c[2]);
                return ((g[0] - coordinates_m.lower_m[0] + g[1] - coordinates_m.lower_m[1] + g[2]
                         - coordinates_m.lower_m[2])
                        & 1)
                       == 0;
            }
            KOKKOS_INLINE_FUNCTION Kokkos::Array<double, 6> bases(CellIndex c) const {
                Kokkos::Array<double, 6> result;
                for (unsigned f = 0; f < 6; ++f) {
                    const CellIndex at = f < 3 ? c : neighbor(c, f);
                    result[f]          = base_m[f % 3](at[0], at[1], at[2]);
                }
                return result;
            }
            /// The vectors of a cut cell; reads the diagonal B on its six cell faces.
            KOKKOS_INLINE_FUNCTION FactorVectors vectors(CellIndex c) const {
                return FactorVectors(cell_m(c).interface_m->normal_m, means(c), bases(c));
            }
        };

        /// coupledBase() as a rule of cutFaces().
        struct CoupledBaseRule {
            Position spacing_m;
            KOKKOS_INLINE_FUNCTION double operator()(unsigned axis, const CellMaterial& lower,
                                                     const CellMaterial& upper) const {
                return coupledBase(axis, planeMeans(lower, spacing_m),
                                   planeMeans(upper, spacing_m));
            }
        };
        static_assert(CutFaceRule<CoupledBaseRule>);

        /// Whether a number can be the eigenvalue of a factor.
        KOKKOS_INLINE_FUNCTION bool validEigenvalue(double lambda) {
            return lambda > 0 && Kokkos::isfinite(lambda) && Kokkos::isfinite(1 / lambda);
        }

        /// A device functor that writes the factor of one owned cell and counts an invalid one.
        template <class T>
        concept FactorStage =
            requires(const T& stage, int i, long& invalid) { stage(i, i, i, invalid); };

        /** @brief First stage: write the coefficient k of the owned black cells with a factor.
         * @details It counts the cells whose factor is not positive and finite. Such a cell must
         * not pass as one without a factor, so the test comes before the value is stored.
         */
        struct BlackStage {
            FactorInput input_m;
            ScalarField::view_type factor_m;
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, long& invalid) const {
                const CellIndex c(i, j, k);
                if (!input_m.cell_m(c).interface_m || !input_m.black(c))
                    return;
                const FactorVectors own = input_m.vectors(c);
                invalid += !own.finite();
                if (!own.active())
                    return;
                Kokkos::Array<double, 6> ratio;
                for (unsigned f = 0; f < 6; ++f)
                    ratio[f] = input_m.means(FactorInput::neighbor(c, f)).ratio_m[(f + 3) % 6];
                const double coefficient = blackCoefficient(own, ratio);
                invalid += !(coefficient > 0 && validEigenvalue(blackEigenvalue(own, coefficient)));
                factor_m(i, j, k) = coefficient;
            }
        };
        static_assert(FactorStage<BlackStage>);

        /** @brief Second stage: write the eigenvalue of the owned white cells with a factor.
         * @details It counts invalid factors as the first stage does. It reads k of the six black
         * neighbors, so it follows a halo exchange. It writes white cells only and shares the field
         * with the first stage.
         */
        struct WhiteStage {
            FactorInput input_m;
            ScalarField::view_type factor_m;
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, long& invalid) const {
                const CellIndex c(i, j, k);
                if (!input_m.cell_m(c).interface_m || input_m.black(c))
                    return;
                const FactorVectors own = input_m.vectors(c);
                invalid += !own.finite();
                if (!own.active())
                    return;
                Kokkos::Array<double, 6> reduction;
                for (unsigned f = 0; f < 6; ++f) {
                    const CellIndex next = FactorInput::neighbor(c, f);
                    const double value   = factor_m(next[0], next[1], next[2]);
                    reduction[f] =
                        value == 0 ? 1 : 1 - value * input_m.means(next).ratio_m[(f + 3) % 6];
                }
                const double lambda = whiteEigenvalue(own, reduction);
                invalid += !validEigenvalue(lambda);
                factor_m(i, j, k) = lambda;
            }
        };
        static_assert(FactorStage<WhiteStage>);

        /** @brief Run one stage of the factors and exchange its result.
         * @throws std::runtime_error On every rank, if a factor of any rank is not positive and
         * finite.
         */
        template <FactorStage Stage>
        void runFactorStage(const char* name, ScalarField& factor, const Stage& stage) {
            long invalid = 0;
            Kokkos::parallel_reduce(name, factor.getFieldRangePolicy(), stage, invalid);
            MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_LONG, MPI_SUM, factor.getLayout().comm);
            if (invalid)
                throw std::runtime_error(
                    "A coupled permittivity factor is not positive and finite");
            factor.fillHalo();
        }

        /// A numbered set of candidates, a test that selects some of them, and the item of each.
        template <class T>
        concept ItemList = requires(const T& list, std::int64_t n) {
            { list.candidates() } -> std::same_as<std::int64_t>;
            { list.selected(n) } -> std::same_as<bool>;
            { list.item(n) } -> std::same_as<typename T::Item>;
        };

        /** @brief The blocks of one color, for the owned cells and the upper ghost cells.
         * @details These are all cells whose factor acts on an owned cell face. A ghost cell gets
         * the bits of its owner, because all values that enter have been exchanged.
         */
        struct BlockList {
            using Item = CoupledBlock;
            FactorInput input_m;
            ScalarFieldConstView factor_m;
            CellIndex end_m;  ///< Indices of the upper ghost cells.
            bool black_m;

            KOKKOS_INLINE_FUNCTION std::int64_t candidates() const {
                return std::int64_t(end_m[0]) * end_m[1] * end_m[2];
            }
            KOKKOS_INLINE_FUNCTION CellIndex cell(std::int64_t n) const {
                const std::int64_t row = n / end_m[2];
                return CellIndex(int(row / end_m[1]) + 1, int(row % end_m[1]) + 1,
                                 int(n % end_m[2]) + 1);
            }
            /// A cell above the owned ones along two axes has no owned cell face.
            KOKKOS_INLINE_FUNCTION bool selected(std::int64_t n) const {
                const CellIndex c = cell(n);
                return (c[0] == end_m[0]) + (c[1] == end_m[1]) + (c[2] == end_m[2]) < 2
                       && factor_m(c[0], c[1], c[2]) != 0 && input_m.black(c) == black_m;
            }
            KOKKOS_INLINE_FUNCTION CoupledBlock item(std::int64_t n) const {
                const CellIndex c       = cell(n);
                const FactorVectors own = input_m.vectors(c);
                const auto base         = input_m.bases(c);
                const double value      = factor_m(c[0], c[1], c[2]),
                             length     = Kokkos::sqrt(own.square_m),
                             lambda     = black_m ? blackEigenvalue(own, value) : value;
                CoupledBlock block{c[0], c[1], c[2], lambda - 1, 1 / lambda - 1, {}, {}};
                for (unsigned f = 0; f < 6; ++f) {
                    const double root = Kokkos::sqrt(base[f]), v = own.own_m[f] / length;
                    block.p_m[f] = root * v;
                    block.q_m[f] = v / root;
                }
                return block;
            }
        };
        static_assert(ItemList<BlockList>);

        /// The owned cell faces beside a cell with a factor.
        struct ActiveFaceList {
            using Item = FaceIndex;
            ScalarFieldConstView factor_m;
            CellIndex end_m;  ///< Indices of the upper ghost cells.

            KOKKOS_INLINE_FUNCTION std::int64_t candidates() const {
                return 3 * std::int64_t(end_m[0] - 1) * (end_m[1] - 1) * (end_m[2] - 1);
            }
            KOKKOS_INLINE_FUNCTION FaceIndex item(std::int64_t n) const {
                const std::int64_t cell = n / 3, row = cell / (end_m[2] - 1);
                return {int(row / (end_m[1] - 1)) + 1, int(row % (end_m[1] - 1)) + 1,
                        int(cell % (end_m[2] - 1)) + 1, int(n % 3)};
            }
            KOKKOS_INLINE_FUNCTION bool selected(std::int64_t n) const {
                const FaceIndex f = item(n);
                const CellIndex next =
                    FactorInput::neighbor(CellIndex(f.i_m, f.j_m, f.k_m), unsigned(f.axis_m));
                return factor_m(f.i_m, f.j_m, f.k_m) != 0
                       || factor_m(next[0], next[1], next[2]) != 0;
            }
        };
        static_assert(ItemList<ActiveFaceList>);

        /// Store the selected items of a list in the order of its candidates.
        template <ItemList List>
        Kokkos::View<typename List::Item*> collect(const char* name, const List& list) {
            const Kokkos::RangePolicy<Kokkos::IndexType<std::int64_t>> all(0, list.candidates());
            std::int64_t count = 0;
            Kokkos::parallel_reduce(
                name, all,
                KOKKOS_LAMBDA(std::int64_t n, std::int64_t& sum) { sum += list.selected(n); },
                count);
            Kokkos::View<typename List::Item*> items(name, count);
            Kokkos::parallel_scan(
                name, all, KOKKOS_LAMBDA(std::int64_t n, std::int64_t& slot, bool final) {
                    if (!list.selected(n))
                        return;
                    if (final)
                        items(slot) = list.item(n);
                    ++slot;
                });
            return items;
        }

        /** @brief List the blocks and the active cell faces of the completed factors.
         * @details All kernels have finished when the function returns. Collective.
         */
        inline CoupledAction collectAction(const FactorInput& input, const ScalarField& factor) {
            const auto view = factor.getView();
            const CellIndex end(int(view.extent(0)) - 1, int(view.extent(1)) - 1,
                                int(view.extent(2)) - 1);
            const auto black    = collect("Black factors", BlockList{input, view, end, true});
            const auto white    = collect("White factors", BlockList{input, view, end, false});
            const auto active   = collect("Active faces", ActiveFaceList{view, end});
            std::int64_t blocks = black.extent(0) + white.extent(0);
            MPI_Allreduce(MPI_IN_PLACE, &blocks, 1, MPI_INT64_T, MPI_SUM, factor.getLayout().comm);
            Kokkos::fence();
            return {input.base_m, black, white, active, blocks == 0};
        }

        /** @brief Refuse a periodic axis with an odd number of cells.
         * @details There the last and the first cell of a row have the same color and share a cell
         * face, so the factors of one color would not act on different cell faces.
         */
        inline void requireTwoColors(const Coordinates& coordinates) {
            for (unsigned d = 0; d < 3; ++d)
                if (coordinates.periodic_m[d] && coordinates.count_m[d] % 2 != 0)
                    throw std::invalid_argument(
                        "The coupled permittivity needs an even number of cells on a periodic "
                        "axis");
        }
    }  // namespace detail

    /** @brief Build the coupled law of a mesh.
     * @param owner Cell permittivity and harmonic rule.
     * @param cells Interfaces of the same mesh, after leaveOpenMarginUncut().
     * @details Stages: the diagonal B on the cell faces, the coefficient k of the black cells, the
     * eigenvalues of the white cells, and the blocks. A halo exchange follows each of the first
     * three. The upper ghost cells then give the same bits as their owners, and no value of a
     * second ghost layer is needed. All kernels have finished when the function returns, so the
     * caller can then release the cells. Collective.
     * @throws std::invalid_argument For an odd number of cells on a periodic axis.
     * @throws std::runtime_error On every rank, if a factor of any rank is not positive and finite.
     */
    inline CoupledLaw coupledLaw(const MaterialOwner& owner,
                                 const reconstruction::Reconstruction& cells) {
        const auto coordinates = detail::coordinates(owner.mesh(), owner.layout());
        detail::requireTwoColors(coordinates);
        const detail::CoupledBaseRule rule{coordinates.spacing_m};
        std::array base{cutFaces<0>(owner, cells, rule), cutFaces<1>(owner, cells, rule),
                        cutFaces<2>(owner, cells, rule)};
        const detail::FactorInput input{
            {owner.epsilon(), cells.index_m, cells.cells_m},
            {base[0]->getView(), base[1]->getView(), base[2]->getView()},
            coordinates};
        // Zero in every cell without a factor. The two stages write the other cells only.
        ScalarField factor(owner.mesh(), owner.layout());
        detail::runFactorStage("Black factors", factor,
                               detail::BlackStage{input, factor.getView()});
        detail::runFactorStage("White factors", factor,
                               detail::WhiteStage{input, factor.getView()});
        return {std::move(base), detail::collectAction(input, factor)};
    }
}  // namespace chdr::material
