/** @file InterfaceMaps.h
 * @brief Two-valued permittivity maps with cut cells on the grid of OwnerTestSupport.h, and their
 * projected face permittivity.
 */
#pragma once
#include <array>
#include <memory>

#include "core/material/ProjectedFaces.h"
#include "tests/core/material/OwnerOracles.h"
#include "tests/core/material/OwnerTestSupport.h"

namespace chdr::material::test {
    enum class Body {
        AlignedSlab,  ///< The cells N-5 to N-2 of the N cells along one axis.
        ShiftedSlab,  ///< AlignedSlab moved by 0.7 cells. It cuts the cells N-5 and N-1.
        TiltedSlab,   ///< Normal (1, 0.3, 0.1). It reaches all boundaries of the domain. A slot
                      ///< inside the second cell layer below the upper z boundary gives flagged
                      ///< cells there.
        TiltedPlane,  ///< The half space below the plane x + 0.3 y + 0.1 z = 0.01, with the origin
                      ///< in the middle of the domain.
        Ellipsoid     ///< It crosses the middle of the domain on every axis.
    };

    /** @brief Permittivity 4 in the body and 1 outside. The body occurs in the marked cells.
     * @details No side passes through a cell center. There the rounding would decide the phase,
     * and a device can round the expression differently from the host.
     */
    struct InterfaceMap {
        Body body_m;
        /// Axis normal to the sides of AlignedSlab and ShiftedSlab.
        unsigned axis_m = 0;

        KOKKOS_INLINE_FUNCTION double operator()(const Position& p) const {
            const double x = p[0] - 0.25, y = p[1] - 2.75, z = p[2] - 6;
            bool inside = false;
            if (body_m == Body::Ellipsoid)
                inside = x * x / 0.16 + y * y / 1.44 + z * z / 6.25 < 1;
            else if (body_m == Body::TiltedSlab)
                inside = Kokkos::abs(x + 0.3 * y + 0.1 * z) < 0.41 && Kokkos::abs(z - 3.25) > 0.1;
            else if (body_m == Body::TiltedPlane)
                inside = x + 0.3 * y + 0.1 * z < 0.01;
            else {
                const Position upper(1.0, 4.5, 10.0), spacing(0.125, 0.25, 0.5);
                const double cells = (p[axis_m] - upper[axis_m]) / spacing[axis_m] + 5;
                const double shift = body_m == Body::ShiftedSlab ? 0.7 : 0;
                inside             = cells > shift && cells < 4 + shift;
            }
            return inside ? 4 : 1;
        }
        KOKKOS_INLINE_FUNCTION double operator()(CellIndex, Position center, bool& marked) const {
            const double epsilon = (*this)(center);
            marked               = epsilon > 1;
            return epsilon;
        }
    };
    static_assert(PermittivityFunction<InterfaceMap>);
    static_assert(PermittivitySampler<InterfaceMap>);

    /** @brief Closed forms of the projected face permittivity of ShiftedSlab in a periodic grid.
     * @details Both sides lie 0.2 cell widths above the center of the cell that they cut. The
     * reconstruction samples at \f$1-10^{-6}\f$ of the distance from the center and thus finds
     * them at \f$s=0.2/(1-10^{-6})\f$. The center of the lower cut cell lies outside the body,
     * which fills \f$\frac12-s\f$ of this cell and \f$1-2s\f$ of its upper half link. The center
     * of the upper cut cell lies in the body, which fills \f$\frac12+s\f$ of this cell and
     * \f$2s\f$ of its upper half link. So the first cell has cell faces above their harmonic mean
     * and the second one below. All other cells are uncut.
     *
     * The index on the axis is counted from the lower cut cell and can be unwrapped.
     */
    struct ShiftedSlabFaces {
        static constexpr double SIDE           = 0.2 / (1 - 1e-6);
        static constexpr double LOWER_PARALLEL = 1 + 3 * (0.5 - SIDE);
        static constexpr double UPPER_PARALLEL = 1 + 3 * (0.5 + SIDE);
        static constexpr double LOWER_LINK     = 2 / (2 * SIDE + (1 - 2 * SIDE) / 4 + 0.25);
        static constexpr double UPPER_LINK     = 2 / (2 * SIDE / 4 + (1 - 2 * SIDE) + 1);

        /// Count the global index on an axis from the lower cut cell.
        static int fromLowerCut(int global, unsigned axis) {
            return (global + 5 + Cells[axis]) % Cells[axis];
        }
        static double center(int index) { return index > 0 && index < 5 ? 4 : 1; }
        /// Mean over the cell faces that are parallel to the axis.
        static double parallel(int index) {
            return index == 0 ? LOWER_PARALLEL : index == 4 ? UPPER_PARALLEL : center(index);
        }
        /// Inverse mean over the link to the next cell.
        static double link(int index) {
            return index == 0   ? LOWER_LINK
                   : index == 4 ? UPPER_LINK
                                : harmonicMean(center(index), center(index + 1));
        }
    };

    /// The projected face permittivity of a map and the count of leaveOpenMarginUncut().
    struct ProjectedMap {
        std::array<std::unique_ptr<ScalarField>, 3> face_m;
        std::uint64_t uncut_m;

        ProjectedMap(const MaterialOwner& owner, InterfaceMap map) {
            auto cells = reconstruction::reconstruct(owner, map);
            uncut_m    = leaveOpenMarginUncut(owner, cells);
            face_m     = {projectedFaces<0>(owner, cells), projectedFaces<1>(owner, cells),
                          projectedFaces<2>(owner, cells)};
        }
        Kokkos::Array<ScalarFieldConstView, 3> views() const {
            return {face_m[0]->getView(), face_m[1]->getView(), face_m[2]->getView()};
        }
    };
}  // namespace chdr::material::test
