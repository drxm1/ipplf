/** @file test_projected_faces.cpp
 * @brief Compare the projected face permittivity with closed forms and with an evaluation that
 * uses no field.
 * @details The grid of OwnerTestSupport.h has 12 x 14 x 16 cells of the widths (1/8, 1/4, 1/2).
 * The maps are in InterfaceMaps.h.
 * - AlignedSlab: no cell is cut, and every allocated cell of the three fields has the bits of
 *   the harmonic face permittivity.
 * - ShiftedSlab: the cell faces beside the cut cells have the arithmetic mean over the cell face
 *   if they are parallel to the interface normal, and the inverse mean over the link if they are
 *   perpendicular to it.
 * - TiltedNormal, OppositeNormals: the formula for one cell face, with one or both cells cut,
 *   against plain fractions.
 * - EveryPartition: for a tilted slab and an ellipsoid every allocated cell, ghosts included,
 *   equals the value that FaceFromMap computes from the global index alone, to 1e-10. Open and
 *   periodic grids and one that is open along y only, each split axis. The three outer layers of
 *   an open axis are uncut, and the number of cut cells in them is the returned one. FaceFromMap
 *   calls projectedPermittivity(), so this case checks the indices, the ghosts and the margin and
 *   not the formula.
 *
 * CTest entries: chdr.material.ProjectedFaces.serial and chdr.material.ProjectedFaces.mpi2.
 */
#include <gtest/gtest.h>

#include "tests/core/material/InterfaceMaps.h"
#include "tests/core/material/OwnerOracles.h"

namespace chdr::material::test {
    namespace {
        using reconstruction::CellInterface;
        using reconstruction::CellKind;

        /** @brief Evaluate one cell face on the host from the map and a global index.
         * @details The two cells are read again for each cell face. No field, no ghost cell and
         * no rank enters. A cell in the three outer layers of an open axis is uncut.
         */
        struct FaceFromMap {
            InterfaceMap map_m;
            detail::Coordinates coordinates_m;
            unsigned axis_m;
            reconstruction::CellTopology topology_m{};

            bool inMargin(CellIndex cell) const {
                bool margin = false;
                for (unsigned d = 0; d < 3; ++d)
                    margin = margin
                             || (!coordinates_m.periodic_m[d]
                                 && (cell[d] < 3 || cell[d] >= Cells[d] - 3));
                return margin;
            }
            CellInterface read(CellIndex cell) const {
                const Position center = coordinates_m.centre(cell);
                reconstruction::SampleRange range;
                return reconstruction::readCell(topology_m, map_m, center, map_m(center),
                                                coordinates_m.spacing_m, range);
            }
            double operator()(CellIndex lower) const {
                CellIndex upper = lower;
                ++upper[axis_m];
                CellInterface cut[2];
                CellMaterial cell[2];
                for (int side = 0; side < 2; ++side) {
                    const CellIndex source =
                        sourceCell(side ? upper : lower, Cells, coordinates_m.periodic_m);
                    cut[side]  = read(source);
                    cell[side] = {map_m(coordinates_m.centre(source)), nullptr};
                    if (cut[side].kind_m == CellKind::Cut && !inMargin(source))
                        cell[side].interface_m = &cut[side];
                }
                return cell[0].interface_m || cell[1].interface_m
                           ? projectedPermittivity(axis_m, cell[0], cell[1])
                           : harmonicMean(cell[0].center_m, cell[1].center_m);
            }
        };

        /// Cut cells of the whole domain that lie in the three outer layers of an open axis.
        std::uint64_t cutCellsInMargin(const FaceFromMap& reference) {
            std::uint64_t count = 0;
            for (int i = 0; i < Cells[0]; ++i)
                for (int j = 0; j < Cells[1]; ++j)
                    for (int k = 0; k < Cells[2]; ++k) {
                        const CellIndex cell(i, j, k);
                        count += reference.inMargin(cell)
                                 && reference.read(cell).kind_m == CellKind::Cut;
                    }
            return count;
        }

        TEST(MaterialProjectedFaces, AlignedSlab) {
            const InterfaceMap map{Body::AlignedSlab};
            for (bool periodic : {false, true})
                for (unsigned split = 0; split < 3; ++split) {
                    auto grid = makeGrid(split, periodic);
                    const MaterialOwner owner(grid.getMesh(), grid.getFL(), map);
                    const ProjectedMap projected(owner, map);
                    EXPECT_EQ(projected.uncut_m, 0U);
                    const auto harmonic = facePermittivity(owner);
                    const auto first    = owner.layout().getLocalNDIndex().first();
                    for (unsigned axis = 0; axis < 3; ++axis) {
                        const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),
                                                                              harmonic[axis]);
                        const auto expected = [&](CellIndex g) {
                            return host(g[0] - first[0] + 1, g[1] - first[1] + 1,
                                        g[2] - first[2] + 1);
                        };
                        EXPECT_EQ(mismatches(projected.views()[axis], owner.layout(), expected),
                                  0U);
                    }
                }
        }

        /// The cell faces beside the cut cells have the closed forms of ShiftedSlabFaces, all
        /// others the harmonic mean of their two cells. The slab is normal to each axis in turn.
        TEST(MaterialProjectedFaces, ShiftedSlab) {
            for (unsigned normal = 0; normal < 3; ++normal) {
                const InterfaceMap map{Body::ShiftedSlab, normal};
                auto grid = makeGrid(1, true);
                const MaterialOwner owner(grid.getMesh(), grid.getFL(), map);
                const ProjectedMap projected(owner, map);
                for (unsigned axis = 0; axis < 3; ++axis) {
                    const auto expected = [&](CellIndex g) {
                        const int index = ShiftedSlabFaces::fromLowerCut(g[normal], normal);
                        return axis == normal ? ShiftedSlabFaces::link(index)
                                              : ShiftedSlabFaces::parallel(index);
                    };
                    EXPECT_EQ(mismatches(projected.views()[axis], owner.layout(), expected, 1e-10),
                              0U);
                }
            }
        }

        /// A cut cell with the permittivities 1 and 4.
        CellInterface cutCell(const Kokkos::Array<double, 3>& area,
                              const Kokkos::Array<double, 6>& face,
                              const Kokkos::Array<double, 6>& halfLink) {
            CellInterface cell;
            cell.kind_m     = CellKind::Cut;
            cell.low_m      = 1;
            cell.high_m     = 4;
            cell.area_m     = area;
            cell.face_m     = face;
            cell.halfLink_m = halfLink;
            return cell;
        }

        /// The three quantities that enter the projected permittivity of one cell face.
        struct ProjectedMeans {
            double normalSquare_m, inverseOnLink_m, onFace_m;
            double permittivity() const {
                return 1 / (normalSquare_m * inverseOnLink_m + (1 - normalSquare_m) / onFace_m);
            }
        };

        /** @brief The formula for the cell faces normal to each axis, against plain fractions.
         * @details Permittivities 1 and 4. The interface vector areas (1, 2, 2) of the lower and
         * (1, 1, 4) of the upper cell have the sum (2, 3, 6), with the squared lengths 9, 18
         * and 49. The high phase fills f of a cell face and g of a half link, whose means are
         * \f$1+3f\f$ and \f$1-\frac34g\f$. An uncut neighbor has the permittivity 4 above and 1
         * below. All fractions of a cell on the other side of the cell face are one, and they
         * must not enter.
         */
        TEST(MaterialProjectedFaces, TiltedNormal) {
            const CellInterface below = cutCell({1, 2, 2}, {1. / 4, 1. / 2, 3. / 4, 1, 1, 1},
                                                {2. / 5, 4. / 5, 1. / 5, 1, 1, 1});
            const CellInterface above =
                cutCell({1, 1, 4}, {1, 1, 1, 3. / 4, 0, 1. / 2}, {1, 1, 1, 4. / 5, 1. / 5, 2. / 5});
            const ProjectedMeans lowerCut[3] = {{1. / 9, 19. / 40, 7. / 4},
                                                {4. / 9, 13. / 40, 5. / 2},
                                                {4. / 9, 11. / 20, 13. / 4}};
            const ProjectedMeans upperCut[3] = {
                {1. / 18, 7. / 10, 13. / 4}, {1. / 18, 37. / 40, 1}, {8. / 9, 17. / 20, 5. / 2}};
            const ProjectedMeans bothCut[3] = {{4. / 49, 11. / 20, 5. / 2},
                                               {9. / 49, 5. / 8, 7. / 4},
                                               {36. / 49, 31. / 40, 23. / 8}};
            for (unsigned axis = 0; axis < 3; ++axis) {
                EXPECT_NEAR(projectedPermittivity(axis, {1, &below}, {4, nullptr}),
                            lowerCut[axis].permittivity(), 1e-14);
                EXPECT_NEAR(projectedPermittivity(axis, {1, nullptr}, {1, &above}),
                            upperCut[axis].permittivity(), 1e-14);
                EXPECT_NEAR(projectedPermittivity(axis, {1, &below}, {1, &above}),
                            bothCut[axis].permittivity(), 1e-14);
            }
        }

        /// Two opposite interface vector areas have no common normal, and the mean over the cell
        /// face remains.
        TEST(MaterialProjectedFaces, OppositeNormals) {
            const CellInterface below = cutCell({1, 2, 2}, {1. / 4}, {});
            const CellInterface above = cutCell({-1, -2, -2}, {0, 0, 0, 3. / 4}, {});
            EXPECT_NEAR(projectedPermittivity(0, {1, &below}, {1, &above}), 5. / 2, 1e-14);
        }

        /** @brief All allocated cells against FaceFromMap.
         * @details The host and the device can round the map differently, so the bisections of
         * an edge can end in neighboring brackets of \f$2^{-40}\approx9\cdot10^{-13}\f$ of its
         * length. The coefficient depends on the crossing through the contrast 3 and, for the
         * direction of the normal, through the inverse of the length that the body cuts off. The
         * tolerance 1e-10 leaves a factor of 100 for both.
         */
        TEST(MaterialProjectedFaces, EveryPartition) {
            for (Body body : {Body::TiltedSlab, Body::Ellipsoid})
                for (const std::array<bool, 3> periodic :
                     {std::array{false, false, false}, {true, true, true}, {true, false, true}})
                    for (unsigned split = 0; split < 3; ++split) {
                        const InterfaceMap map{body};
                        auto grid = makeGrid(split, periodic);
                        const MaterialOwner owner(grid.getMesh(), grid.getFL(), map);
                        const ProjectedMap projected(owner, map);
                        FaceFromMap reference{map,
                                              detail::coordinates(owner.mesh(), owner.layout()), 0};
                        EXPECT_EQ(projected.uncut_m, cutCellsInMargin(reference));
                        for (unsigned axis = 0; axis < 3; ++axis) {
                            reference.axis_m = axis;
                            EXPECT_EQ(mismatches(projected.views()[axis], owner.layout(), reference,
                                                 1e-10),
                                      0U);
                        }
                    }
        }
    }  // namespace
}  // namespace chdr::material::test
