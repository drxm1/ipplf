/** @file CoupledProblem.h
 * @brief One mesh with its coupled permittivity matrix and fields on its cell faces, for tests.
 */
#pragma once
#include "core/base/FieldContainer.h"
#include "core/material/CoupledSetup.h"
#include "tests/core/material/InterfaceMaps.h"

namespace chdr::material::test {
    /// Values between -1/2 and 1/2 from the global index, the component and a seed.
    struct RandomFaces {
        EMFieldsType::view_type field_m;
        detail::Coordinates coordinates_m;
        int seed_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            const auto id = coordinates_m.id(coordinates_m.global(i, j, k));
            for (unsigned d = 0; d < 3; ++d)
                field_m(i, j, k)[d] =
                    double(detail::hash(3 * id + d + 100000 * seed_m) % 10007) / 10007 - 0.5;
        }
    };

    /// Sum of the products of all owned components.
    struct InnerProduct {
        EMFieldsType::view_type left_m, right_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, double& sum) const {
            for (unsigned d = 0; d < 3; ++d)
                sum += left_m(i, j, k)[d] * right_m(i, j, k)[d];
        }
    };

    /// One mesh with its interfaces, its coupled law and fields on its cell faces.
    struct CoupledProblem {
        FELFieldContainer<double, 3> grid_m;
        MaterialOwner owner_m;
        reconstruction::Reconstruction cells_m;
        detail::Coordinates coordinates_m;
        CoupledLaw law_m;

        CoupledProblem(unsigned split, InterfaceMap map,
                       std::array<bool, 3> periodic = {true, true, true}, CellIndex cells = Cells)
            : grid_m(makeGrid(split, periodic, cells))
            , owner_m(grid_m.getMesh(), grid_m.getFL(), map)
            , cells_m(interfaces(owner_m, map))
            , coordinates_m(detail::coordinates(owner_m.mesh(), owner_m.layout()))
            , law_m(coupledLaw(owner_m, cells_m)) {}
        /// The interfaces of the map without those in the open margin.
        static reconstruction::Reconstruction interfaces(const MaterialOwner& owner,
                                                         InterfaceMap map) {
            auto cells = reconstruction::reconstruct(owner, map);
            leaveOpenMarginUncut(owner, cells);
            return cells;
        }
        std::unique_ptr<EMFieldsType> zero() const {
            return std::make_unique<EMFieldsType>(owner_m.mesh(), owner_m.layout());
        }
        std::unique_ptr<EMFieldsType> random(int seed) const {
            auto field = zero();
            Kokkos::parallel_for("Random faces", field->getFieldRangePolicy(),
                                 RandomFaces{field->getView(), coordinates_m, seed});
            return field;
        }
        double inner(const EMFieldsType& a, const EMFieldsType& b) const {
            double sum = 0;
            Kokkos::parallel_reduce("Inner product", a.getFieldRangePolicy(),
                                    InnerProduct{a.getView(), b.getView()}, sum);
            MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, owner_m.layout().comm);
            return sum;
        }
    };
}  // namespace chdr::material::test
