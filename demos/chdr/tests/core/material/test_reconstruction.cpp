/** @file test_reconstruction.cpp
 * @brief Check the plane and the measured fractions in one rectangular cell.
 * @details The cell has widths (1/4, 1/2, 1) and its center lies on the z axis.
 * Moving all probes towards the origin by the relative amount \f$10^{-6}\f$ moves a plane
 * with offset \f$b\f$ to \f$b/(1-10^{-6})\f$ in the reconstructed geometry. The comparisons
 * allow for the finite edge bisections and the rounding of the areas.
 *
 * CTest entries chdr.material.Reconstruction.serial and chdr.material.Reconstruction.mpi2
 * run MaterialReconstruction.*.
 */
#include <cmath>
#include <gtest/gtest.h>

#include "core/material/CellReconstruction.h"
#include "core/material/PlanarSlab.h"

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
    }  // namespace
}  // namespace chdr::material::test
