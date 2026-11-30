/** @file test_comparison.cpp
 * @brief Check the reference offset and side sets of E21 with two prescribed samples.
 */
#include "Ippl.h"

#include <cmath>
#include <iostream>
#include <stdexcept>

#include "core/material/PlanarSlab.h"
#include "core/solver/BoxSetup.h"
#include "experiments/E21_planar_dielectric_interface_through_open_faces/E21Measurements.h"
#include "experiments/E21_planar_dielectric_interface_through_open_faces/E21MoviePlane.h"

namespace {
    using namespace chdr;
    using namespace chdr::experiments::e21;

    /// The reference stores these same two cells two indices farther along every axis.
    void plant(EMFieldsType& field, int margin, double first, double second) {
        field           = 0;
        const auto view = field.getView();
        const int shift = field.getNghost() + margin;
        Kokkos::parallel_for(
            "E21 prescribed comparison samples", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k) {
                if (i == shift + 1 && j == shift + 1 && k == shift + 1)
                    view(i, j, k)[0] = first;
                if (i == shift + 2 && j == shift + 2 && k == shift + 2)
                    view(i, j, k)[1] = second;
            });
    }

    /** @brief Check one frame of the plane output with the same two samples.
     * @details Only the y component lies in the central cell layer, in the cell (2, 2).
     * Its permittivity is 4, so the difference density is \f$\tfrac12\cdot4\cdot2^2=8\f$
     * and the field density \f$\tfrac12\cdot4\cdot3^2=18\f$. Every other cell of the frame
     * is zero. A wrong layer, reference offset or density factor changes these values.
     */
    void checkPlaneFrame(auto& small, auto& reference, const material::MaterialOwner& owner) {
        const PlaneFrame frame{makeDifferenceMap(small.getE()), makeDifferenceMap(small.getE())};
        samplePlane(small.getE(), small.getB(), reference.getE(), reference.getB(), owner, 2,
                    frame);
        const auto field = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, frame.field_m);
        const auto difference =
            Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, frame.difference_m);
        double others = 0;
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i)
                if (i != 2 || j != 2)
                    others += field(i, j) + difference(i, j);
        if (std::abs(field(2, 2) - 18.0) > 1e-13 || std::abs(difference(2, 2) - 8.0) > 1e-13
            || others != 0)
            throw std::runtime_error("E21 plane frame has a wrong layer, offset or density");
    }

    /** @brief Compare two isolated electric samples across the dielectric interface.
     * @details The x component stored in side 1 lies on the interface and uses
     * harmonic permittivity 1.6. The y component is in side 2 with permittivity 4.
     * With differences 1 and 2, E21.meas01 gives energies 0.8 and 8.
     * These values also detect an incorrect reference offset in any coordinate.
     */
    void checkComparison() {
        auto small = solver::makeBoxFieldContainer({4, 4, 4}, {4, 4, 4}, 0, {false, false, false});
        auto reference =
            solver::makeBoxFieldContainer({8, 8, 8}, {8, 8, 8}, 0, {false, false, false});
        initializeFieldStorage(small);
        initializeFieldStorage(reference);
        const material::MaterialOwner owner(
            small.getMesh(), small.getFL(),
            material::TwoMaterialMap{material::PlanarSlab{0, 2, 4}, 4.0, 1.0});
        plant(small.getE(), 0, 2, 3);
        plant(reference.getE(), 2, 1, 1);
        small.getB()      = 0;
        reference.getB()  = 0;
        auto map          = makeDifferenceMap(small.getE());
        const auto result = measureComparison(small.getE(), small.getB(), reference.getE(),
                                              reference.getB(), owner, 2, 2, map, false);
        if (!std::isfinite(result.difference_m[0]) || !std::isfinite(result.difference_m[1])
            || std::abs(result.difference_m[0] - 0.8) > 1e-13
            || std::abs(result.difference_m[1] - 8.0) > 1e-13)
            throw std::runtime_error("E21 comparison offset or side energy is incorrect");
        checkPlaneFrame(small, reference, owner);
    }
}  // namespace

int main(int argc, char** argv) {
    ippl::initialize(argc, argv);
    int failed = 0;
    try {
        checkComparison();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        failed = 1;
    }
    if (!failed)
        std::cout << "E21 comparison offset and side sets passed\n";
    ippl::finalize();
    return failed;
}
