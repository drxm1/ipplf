/** @file InterfaceReconstruction.h
 * @brief Distributed reconstruction of the dielectric interfaces during material setup.
 */
#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>

#include "core/material/CellReconstruction.h"

namespace chdr::material::reconstruction {
    inline constexpr int PURE = -1, FLAGGED = -2;

    /** @brief Temporary cell geometry for the material coefficients.
     * @details index_m covers the allocation of the cell permittivity. A nonnegative entry
     * selects a cut cell in cells_m. PURE and FLAGGED both use the center permittivity.
     * The counts include owned cells on all ranks, before any boundary margin. The extrema
     * include the probes. Occupancy and fingerprints still describe only the centers.
     */
    struct Reconstruction {
        Kokkos::View<int***> index_m;
        Kokkos::View<CellInterface*> cells_m;
        std::uint64_t cut_m = 0, flagged_m = 0;
        MapStatistics statistics_m;
    };

    namespace detail {
        inline constexpr int CANDIDATE = -3;

        /// A rank reduces the two passes separately. No sample value leaves its device
        /// except for the extrema.
        struct Survey {
            SampleRange range_m;
            std::uint64_t cut_m = 0, flagged_m = 0;
            bool consistent_m = true;

            KOKKOS_INLINE_FUNCTION void merge(const Survey& other) {
                range_m.minimum_m = Kokkos::min(range_m.minimum_m, other.range_m.minimum_m);
                range_m.maximum_m = Kokkos::max(range_m.maximum_m, other.range_m.maximum_m);
                range_m.valid_m   = range_m.valid_m && other.range_m.valid_m;
                consistent_m      = consistent_m && other.consistent_m;
                cut_m += other.cut_m;
                flagged_m += other.flagged_m;
            }
        };

        /** @brief Locate cells with a jump, or reconstruct the candidates of the first pass.
         * @details An MPI or periodic ghost is evaluated at the identical global source
         * center as on its owning rank. As in MaterialOwner::verify(), the sampler must
         * return the same bits there. No interface is reconstructed outside an open box.
         */
        template <bool Locate, PermittivityFunction Function>
        struct CellPass {
            using value_type = Survey;
            Function sample_m;
            material::detail::Coordinates coordinates_m;
            ScalarFieldConstView epsilon_m;
            Kokkos::View<int***> index_m;
            Kokkos::View<CellInterface*> cells_m;
            CellTopology topology_m{};

            KOKKOS_INLINE_FUNCTION void init(Survey& result) const { result = Survey{}; }
            KOKKOS_INLINE_FUNCTION void join(Survey& result, const Survey& other) const {
                result.merge(other);
            }

            KOKKOS_INLINE_FUNCTION bool outside(CellIndex global) const {
                for (unsigned d = 0; d < 3; ++d) {
                    const int layer = global[d] - coordinates_m.lower_m[d];
                    if (!coordinates_m.periodic_m[d]
                        && (layer < 0 || layer >= coordinates_m.count_m[d]))
                        return true;
                }
                return false;
            }

            /// Check the position overload once per owned center. Always use the stored
            /// value in the edge searches so it agrees with the cell map.
            KOKKOS_INLINE_FUNCTION void locate(const Position& center, double value, bool owned,
                                               int& index, Survey& result) const {
                if (owned
                    && Kokkos::bit_cast<std::uint64_t>(value)
                           != Kokkos::bit_cast<std::uint64_t>(sample_m(center)))
                    result.consistent_m = false;
                Probes<Function> probes{topology_m,     sample_m, center, coordinates_m.spacing_m,
                                        result.range_m, {}};
                index = probes.search(value, nullptr) ? CANDIDATE : PURE;
            }

            /// A flagged cell loses its index. Its unused slot lives only until setup ends.
            KOKKOS_INLINE_FUNCTION void reconstructCell(const Position& center, double value,
                                                        bool owned, int& index,
                                                        Survey& result) const {
                const auto cell = readCell(topology_m, sample_m, center, value,
                                           coordinates_m.spacing_m, result.range_m);
                if (cell.kind_m == CellKind::Cut) {
                    cells_m(index) = cell;
                    result.cut_m += owned;
                } else {
                    if (cell.kind_m == CellKind::Pure)
                        result.consistent_m = false;
                    index = FLAGGED;
                    result.flagged_m += owned;
                }
            }

            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, Survey& result) const {
                int& index = index_m(i, j, k);
                if (!Locate && index < 0)
                    return;
                const auto global = coordinates_m.global(i, j, k);
                if (Locate && outside(global)) {
                    index = PURE;
                    return;
                }
                const auto center = coordinates_m.centre(coordinates_m.source(global));
                const bool owned  = i > 0 && j > 0 && k > 0 && i + 1 < int(index_m.extent(0))
                                   && j + 1 < int(index_m.extent(1))
                                   && k + 1 < int(index_m.extent(2));
                if constexpr (Locate)
                    locate(center, epsilon_m(i, j, k), owned, index, result);
                else
                    reconstructCell(center, epsilon_m(i, j, k), owned, index, result);
            }
        };

        /** @brief Give each candidate a reproducible slot with the z index varying fastest.
         * @details Count in 64 bits. The caller checks the count on all ranks before using
         * the narrower indices, so a local overflow cannot leave a rank in a collective.
         * This is an in-place exclusive scan [kokkos2026ParallelDispatch, lines 246-271].
         * Each invocation reads its own marker. Only the final pass replaces the marker
         * by the preceding count, before incrementing that count.
         */
        inline std::int64_t numberCandidates(Kokkos::View<int***> index) {
            using Range              = Kokkos::RangePolicy<Kokkos::IndexType<std::int64_t>>;
            const std::int64_t depth = index.extent(2), plane = depth * index.extent(1);
            constexpr auto limit = std::numeric_limits<int>::max();
            std::int64_t count   = 0;
            Kokkos::parallel_scan(
                "Number cells with a material jump", Range(0, index.size()),
                KOKKOS_LAMBDA(std::int64_t n, std::int64_t& slot, bool final) {
                    int& entry = index(n / plane, (n % plane) / depth, n % depth);
                    if (entry == CANDIDATE) {
                        if (final && slot < limit)
                            entry = int(slot);
                        ++slot;
                    }
                },
                count);
            return count;
        }

        /// Every rank makes the same decision, including those without any local jump.
        inline void checkSurvey(const Survey& result, std::int64_t slots, MPI_Comm comm) {
            int invalid[3]{!result.range_m.valid_m, !result.consistent_m,
                           slots > std::numeric_limits<int>::max()};
            MPI_Allreduce(MPI_IN_PLACE, invalid, 3, MPI_INT, MPI_MAX, comm);
            if (invalid[0])
                throw std::invalid_argument(
                    "Material reconstruction requires finite positive permittivity at every "
                    "sampled position");
            if (invalid[1])
                throw std::invalid_argument(
                    "Material sampler disagrees between center and position calls or repeated edge "
                    "searches");
            if (invalid[2])
                throw std::overflow_error("Too many interface cells for local material indices");
        }

        /// Reduce counts by sum, and extrema by minimum after negating the maximum.
        inline void summarize(Reconstruction& cells, const Survey& result, MPI_Comm comm) {
            std::uint64_t counts[2]{result.cut_m, result.flagged_m};
            double extrema[2]{result.range_m.minimum_m, -result.range_m.maximum_m};
            MPI_Allreduce(MPI_IN_PLACE, counts, 2, MPI_UINT64_T, MPI_SUM, comm);
            MPI_Allreduce(MPI_IN_PLACE, extrema, 2, MPI_DOUBLE, MPI_MIN, comm);
            cells.cut_m                  = counts[0];
            cells.flagged_m              = counts[1];
            cells.statistics_m.minimum_m = extrema[0];
            cells.statistics_m.maximum_m = -extrema[1];
        }

        template <bool Locate, PermittivityFunction Function>
        Survey survey(const MaterialOwner& owner, const Function& sample,
                      const Reconstruction& cells) {
            const auto coordinates = material::detail::coordinates(owner.mesh(), owner.layout());
            const auto epsilon     = owner.epsilon();
            const Policy allocation({0, 0, 0}, {int(epsilon.extent(0)), int(epsilon.extent(1)),
                                                int(epsilon.extent(2))});
            Survey result;
            Kokkos::parallel_reduce(
                Locate ? "Locate material jumps" : "Measure dielectric interfaces", allocation,
                CellPass<Locate, Function>{sample, coordinates, epsilon, cells.index_m,
                                           cells.cells_m},
                result);
            return result;
        }
    }  // namespace detail

    /** @brief Reconstruct the interfaces of the owner's material function on all ranks.
     * @details A resolved interface separates probes of at least one edge and its jump
     * straddles the mean of the two end values. A thin layer can lie between all probes.
     * Two crossings on an edge can be missed. Neither the counts nor a homogeneous result
     * prove that the mesh resolves every body. A caller with a known geometry can compare
     * the cut, flagged and marked counts with the expected coverage.
     *
     * The first pass stops at the first jump. A smooth variation can require searches on
     * all 50 edges, each with up to 40 additional samples. Only cells with a jump need a
     * second pass and a slot for the measured geometry. The sampler is used only at setup.
     * @pre The same deterministic map as in the owner, callable on the device.
     * @throws std::invalid_argument A sampled value is not finite and positive, the two
     * sampler overloads disagree at a center, or a repeated search loses the jump.
     * @throws std::overflow_error A local list of candidate cells exceeds the index range.
     */
    template <PermittivitySampler Function>
        requires PermittivityFunction<Function>
    Reconstruction reconstruct(const MaterialOwner& owner, const Function& sample) {
        const auto epsilon = owner.epsilon();
        Reconstruction cells;
        cells.statistics_m = owner.statistics();
        cells.index_m      = Kokkos::View<int***>("Cell interface indices", epsilon.extent(0),
                                                  epsilon.extent(1), epsilon.extent(2));
        auto result        = detail::survey<true>(owner, sample, cells);
        const auto count   = detail::numberCandidates(cells.index_m);
        detail::checkSurvey(result, count, owner.layout().comm);
        if (count) {
            cells.cells_m = Kokkos::View<CellInterface*>("Cell interfaces", count);
            result.merge(detail::survey<false>(owner, sample, cells));
        }
        detail::checkSurvey(result, count, owner.layout().comm);
        detail::summarize(cells, result, owner.layout().comm);
        return cells;
    }
}  // namespace chdr::material::reconstruction
