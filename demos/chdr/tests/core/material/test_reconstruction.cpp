/** @file test_reconstruction.cpp
 * @brief Check the interface in one rectangular cell and on a distributed mesh.
 * @details The cell has widths (1/4, 1/2, 1) and its center lies on the z axis.
 * Moving all probes towards the origin by the relative amount \f$10^{-6}\f$ moves a plane
 * with offset \f$b\f$ to \f$b/(1-10^{-6})\f$ in the reconstructed geometry. The comparisons
 * allow for the finite edge bisections and the rounding of the areas.
 *
 * CTest entries chdr.material.Reconstruction.serial and chdr.material.Reconstruction.mpi2
 * run MaterialReconstruction.*.
 */
#include <array>
#include <cmath>
#include <gtest/gtest.h>

#include "core/material/CellReconstruction.h"
#include "core/material/InterfaceReconstruction.h"
#include "core/material/PlanarSlab.h"
#include "tests/core/material/OwnerOracles.h"
#include "tests/core/material/OwnerTestSupport.h"

namespace chdr::material::test {
    namespace {
        using namespace reconstruction;

        enum class Profile {
            Shifted,
            Oblique,
            Aligned,
            Graded,
            Junction,
            Sheet
        };

        /// The graded profile has no jump. The sheet has two interfaces with opposite normals.
        struct Sample {
            Profile profile_m;
            KOKKOS_INLINE_FUNCTION double operator()(Position p) const {
                if (profile_m == Profile::Graded)
                    return 2 + p[0];
                if (profile_m == Profile::Junction)
                    return p[0] > 0.025 ? 4 : (p[1] > 0.05 ? 2 : 1);
                if (profile_m == Profile::Sheet)
                    return Kokkos::abs(p[0]) < 0.05 ? 4 : 1;
                if (profile_m == Profile::Oblique)
                    return 4 * p[0] - 2 * p[1] + p[2] > 0.5 ? 4 : 1;
                const PlanarSlab slab{2, profile_m == Profile::Shifted ? 0.25 : 0.5, 1.0};
                return TwoMaterialMap{slab, 4., 1.}(p);
            }
        };
        static_assert(PermittivityFunction<Sample>);
        static_assert(PermittivityFunction<TwoMaterialMap<PlanarSlab>>);

        struct ReadCell {
            CellTopology topology_m;
            Sample sample_m;
            double z_m;
            Kokkos::View<CellInterface> result_m;
            KOKKOS_INLINE_FUNCTION void operator()(int) const {
                const Position center(0, 0, z_m), spacing(0.25, 0.5, 1.0);
                SampleRange range;
                result_m() =
                    readCell(topology_m, sample_m, center, sample_m(center), spacing, range);
            }
        };

        /// Evaluate one cell on the same execution space as the material map.
        CellInterface inspect(Profile profile, double z = 0) {
            Kokkos::View<CellInterface> result("Cell interface");
            Kokkos::parallel_for("Read one cell", 1, ReadCell{{}, {profile}, z, result});
            Kokkos::fence();
            return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), result)();
        }

        /// A plane parallel to the xy plane cuts the four side faces in the volume fraction.
        TEST(MaterialReconstruction, ShiftedPlane) {
            const auto cut = inspect(Profile::Shifted);
            ASSERT_EQ(cut.kind_m, CellKind::Cut);
            const double offset = 0.25 / (1 - 1e-6), fraction = 0.5 - offset;
            EXPECT_NEAR(cut.distance_m, -offset, 1e-11);
            EXPECT_NEAR(cut.volume_m, fraction, 1e-11);
            EXPECT_NEAR(cut.mean(cut.volume_m), 1 + 3 * fraction, 1e-10);
            for (unsigned d = 0; d < 3; ++d) {
                EXPECT_NEAR(cut.area_m[d], d == 2 ? 1 : 0, 1e-10);
                EXPECT_NEAR(cut.face_m[d], d == 2 ? 1 : fraction, 1e-11);
                EXPECT_NEAR(cut.face_m[d + 3], d == 2 ? 0 : fraction, 1e-11);
                EXPECT_NEAR(cut.halfLink_m[d], d == 2 ? 2 * fraction : 0, 1e-11);
                EXPECT_EQ(cut.halfLink_m[d + 3], 0);
            }
            const auto above = inspect(Profile::Shifted, 0.5);
            ASSERT_EQ(above.kind_m, CellKind::Cut);
            EXPECT_NEAR(above.distance_m, offset, 1e-11);
            EXPECT_NEAR(above.halfLink_m[5], 2 * offset, 1e-11);
        }

        /** @brief A plane cuts off one vertex of the box.
         * @details In units of the cell widths the high phase is a tetrahedron with three
         * perpendicular edges of length \f$\ell=3/2-1/(2(1-10^{-6}))\f$. Its volume is
         * \f$\ell^3/6\f$. The physical unit normal follows from the plane equation in Sample.
         */
        TEST(MaterialReconstruction, ObliquePlane) {
            const auto cut = inspect(Profile::Oblique);
            ASSERT_EQ(cut.kind_m, CellKind::Cut);
            const double offset = 0.5 / (1 - 1e-6), length = 1.5 - offset;
            EXPECT_NEAR(cut.distance_m, -offset / std::sqrt(21.), 1e-11);
            EXPECT_NEAR(cut.volume_m, length * length * length / 6, 1e-11);
            const double normal[3] = {4, -2, 1};
            for (unsigned d = 0; d < 3; ++d) {
                EXPECT_NEAR(cut.normal_m[d], normal[d] / std::sqrt(21.), 1e-10);
                EXPECT_NEAR(cut.face_m[d == 1 ? d + 3 : d], length * length / 2, 1e-11);
                EXPECT_EQ(cut.face_m[d == 1 ? d : d + 3], 0);
            }
        }

        /// A cell face and a smooth change need no plane. Opposite cuts cannot give one normal.
        TEST(MaterialReconstruction, AlignedGradedAndFlagged) {
            EXPECT_EQ(inspect(Profile::Aligned).kind_m, CellKind::Pure);
            EXPECT_EQ(inspect(Profile::Graded).kind_m, CellKind::Pure);
            EXPECT_EQ(inspect(Profile::Sheet).kind_m, CellKind::Flagged);
            EXPECT_EQ(inspect(Profile::Junction).kind_m, CellKind::Flagged);
        }

        /// Line, triangle and tetrahedron fractions, also when a projected width vanishes.
        TEST(MaterialReconstruction, PlaneFractions) {
            EXPECT_NEAR(volumeAbove(0.25, {1, 0, 0}), 0.75, 1e-14);
            EXPECT_EQ(areaAbove(0, 0, 0), 0.5);
            EXPECT_NEAR(volumeAbove(0.25, {0, -1, 1e-14}), 0.75, 1e-14);
            EXPECT_NEAR(volumeAbove(0, {1, 1, 1e-14}), 0.5, 1e-14);
            EXPECT_NEAR(volumeAbove(0, {1, 1, 2 * Kokkos::denorm_min_v<double>}), 0.5, 1e-14);
            EXPECT_NEAR(areaAbove(-0.25, 1, 1), 0.75 * 0.75 / 2, 1e-14);
            EXPECT_NEAR(volumeAbove(-0.75, {1, 1, 1}), 0.75 * 0.75 * 0.75 / 6, 1e-14);
        }

        /// One quarter of a cell, ending at a cell face. No cell center lies in the material.
        TwoMaterialMap<PlanarSlab> thinSlab(unsigned d, int layer) {
            const Position origin(-0.5, 1, 2), spacing(0.125, 0.25, 0.5);
            const double end = origin[d] + (layer + 1) * spacing[d];
            return {PlanarSlab{d, end - 0.25 * spacing[d], end}, 2.13, 1.0};
        }
        static_assert(PermittivitySampler<TwoMaterialMap<PlanarSlab>>);

        /// A physical ghost has no interface. Every other ghost uses the global source cell.
        bool inSlab(CellIndex global, unsigned d, int layer, const Layout& layout) {
            for (unsigned a = 0; a < 3; ++a)
                if (!layout.isPeriodic(a) && (global[a] < 0 || global[a] >= Cells[a]))
                    return false;
            return sourceIndex(global[d], Cells[d], layout.isPeriodic(d)) == layer;
        }

        /// Check every allocation entry, including the edges and corners of the ghost layer.
        void checkSlab(const Reconstruction& result, const MaterialOwner& owner, unsigned d,
                       int layer, CellKind kind) {
            const Kokkos::HostSpace host;
            const auto first = owner.layout().getLocalNDIndex().first();
            const auto index = Kokkos::create_mirror_view_and_copy(host, result.index_m);
            const auto cells = Kokkos::create_mirror_view_and_copy(host, result.cells_m);
            int found        = 0;
            for (int i = 0; i < int(index.extent(0)); ++i)
                for (int j = 0; j < int(index.extent(1)); ++j)
                    for (int k = 0; k < int(index.extent(2)); ++k) {
                        const CellIndex g(i + first[0] - 1, j + first[1] - 1, k + first[2] - 1);
                        const bool inside =
                            kind != CellKind::Pure && inSlab(g, d, layer, owner.layout());
                        const int expected = kind == CellKind::Cut ? found : FLAGGED;
                        const int n        = index(i, j, k);
                        EXPECT_EQ(n, inside ? expected : PURE);
                        found += inside;
                        if (n >= 0 && n < int(cells.extent(0))) {
                            EXPECT_EQ(cells(n).kind_m, CellKind::Cut);
                            EXPECT_NEAR(cells(n).normal_m[d], 1, 1e-11);
                        }
                    }
            EXPECT_EQ(found, int(cells.extent(0)));
        }

        /// The probes see a layer missed by every center. Only the range of the map changes.
        void checkRange(const MaterialOwner& owner, const MapStatistics& map) {
            EXPECT_TRUE(owner.statistics().homogeneous());
            EXPECT_FALSE(map.homogeneous());
            EXPECT_TRUE(map.allFinite_m);
            EXPECT_EQ(map.minimum_m, 1.0);
            EXPECT_EQ(map.maximum_m, 2.13);
            EXPECT_EQ(map.marked_m, 0u);
            EXPECT_EQ(map.markedChecksum_m, owner.statistics().markedChecksum_m);
            EXPECT_EQ(map.mapChecksum_m, owner.statistics().mapChecksum_m);
        }

        /// A slab meets the split between two ranks and, separately, the periodic seam.
        TEST(MaterialReconstruction, DistributedSlab) {
            using Axes = std::array<bool, 3>;
            for (unsigned d = 0; d < 3; ++d)
                for (auto axes : {Axes{false, false, false}, Axes{true, true, true},
                                  Axes{false, true, false}}) {
                    auto grid       = makeGrid(d, axes);
                    const int layer = axes[d] ? Cells[d] - 1 : Cells[d] / 2 - 1;
                    const auto map  = thinSlab(d, layer);
                    const MaterialOwner owner(grid.getMesh(), grid.getFL(), map);
                    const auto result = reconstruct(owner, map);
                    EXPECT_EQ(result.cut_m, Cells[(d + 1) % 3] * Cells[(d + 2) % 3]);
                    EXPECT_EQ(result.flagged_m, 0u);
                    checkRange(owner, result.statistics_m);
                    checkSlab(result, owner, d, layer, CellKind::Cut);
                }
        }

        enum class MapCase {
            Smooth,
            DoubleCut,
            BadMidpoint,
            BadNode,
            Nonpositive,
            LowPocket,
            Mismatch
        };

        /** @brief Maps on the rectangular grid of OwnerTestSupport.h.
         * @details Cell (4, 0, 0) has center (0.0625, 1.125, 2.25). In BadMidpoint the first
         * half link finds a jump. The third bisection towards the upper vertex samples
         * 5/8 of that edge. Only the second pass on the rank that owns the cell sees the
         * invalid value there. LowPocket gives a finite value below one at the same point.
         */
        struct TestMap {
            MapCase case_m;
            KOKKOS_INLINE_FUNCTION double operator()(Position p) const {
                if (case_m == MapCase::DoubleCut) {
                    const double distance = Kokkos::abs(p[0] - 0.0625);
                    return distance < 0.02 ? 4 : (distance < 0.0625 ? 0.5 : 1);
                }
                if (case_m == MapCase::BadNode && Kokkos::abs(p[0]) < 1e-5)
                    return Kokkos::infinity_v<double>;
                if (case_m == MapCase::Nonpositive && p[0] == 0.0625)
                    return 0;
                if (case_m != MapCase::BadMidpoint && case_m != MapCase::LowPocket)
                    return 0.875 + p[0];
                if (Kokkos::abs(p[0] - 0.1015625) < 1e-5 && Kokkos::abs(p[1] - 1.203125) < 1e-5
                    && Kokkos::abs(p[2] - 2.40625) < 1e-5)
                    return case_m == MapCase::LowPocket ? 0.5 : Kokkos::quiet_NaN_v<double>;
                return p[0] > 0.09375 ? 4 : 1;
            }
            KOKKOS_INLINE_FUNCTION double operator()(CellIndex c, Position p, bool& marked) const {
                marked = case_m == MapCase::DoubleCut && c[0] == 4;
                return case_m == MapCase::Mismatch && c[0] == 4 ? 7.0 : (*this)(p);
            }
        };
        static_assert(PermittivityFunction<TestMap>);
        static_assert(PermittivitySampler<TestMap>);

        /// A smooth profile uses no slots. A sheet with two opposite cuts gives one flagged layer.
        TEST(MaterialReconstruction, SmoothAndDoubleCut) {
            auto grid = makeGrid(0, std::array<bool, 3>{false, true, false});
            for (auto profile : {MapCase::Smooth, MapCase::DoubleCut}) {
                const TestMap map{profile};
                const MaterialOwner owner(grid.getMesh(), grid.getFL(), map);
                const auto result = reconstruct(owner, map);
                EXPECT_EQ(result.cut_m, 0u);
                EXPECT_EQ(result.flagged_m, profile == MapCase::Smooth ? 0 : Cells[1] * Cells[2]);
                EXPECT_LT(result.statistics_m.minimum_m, owner.statistics().minimum_m);
                if (profile == MapCase::Smooth) {
                    checkSlab(result, owner, 0, 4, CellKind::Pure);
                    EXPECT_GT(result.statistics_m.maximum_m, owner.statistics().maximum_m);
                } else {
                    EXPECT_EQ(result.statistics_m.minimum_m, 0.5);
                    checkSlab(result, owner, 0, 4, CellKind::Flagged);
                    EXPECT_EQ(result.statistics_m.marked_m, Cells[1] * Cells[2]);
                    EXPECT_NE(owner.statistics().markedChecksum_m, 0u);
                    EXPECT_EQ(result.statistics_m.markedChecksum_m,
                              owner.statistics().markedChecksum_m);
                }
            }
        }

        /// The range includes a minimum reached only in the second pass during an edge search.
        TEST(MaterialReconstruction, RangeIncludesEdgeSearch) {
            auto grid = makeGrid(0, false);
            const TestMap map{MapCase::LowPocket};
            const MaterialOwner owner(grid.getMesh(), grid.getFL(), map);
            EXPECT_EQ(owner.statistics().minimum_m, 1);
            EXPECT_EQ(reconstruct(owner, map).statistics_m.minimum_m, 0.5);
        }

        /// A bad probe or a disagreement at an owned center must stop setup on all ranks.
        TEST(MaterialReconstruction, CollectiveRefusals) {
            auto grid = makeGrid(0, false);
            for (auto profile : {MapCase::BadMidpoint, MapCase::BadNode, MapCase::Nonpositive,
                                 MapCase::Mismatch}) {
                const TestMap map{profile};
                const MaterialOwner owner(grid.getMesh(), grid.getFL(), map);
                EXPECT_THROW(reconstruct(owner, map), std::invalid_argument);
            }
        }
    }  // namespace
}  // namespace chdr::material::test
