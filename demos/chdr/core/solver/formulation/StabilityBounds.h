/** @file StabilityBounds.h
 * @brief Scale and collective maximum for the stability bounds of O1-VS.
 */
#pragma once
#include <cmath>
#include <concepts>

#include "Utility/IpplException.h"

#include "core/base/FieldContainer.h"

namespace chdr::solver {
    /** @brief Upper bound \f$\kappa^2=4\sum_d h_d^{-2}\f$ of the eigenvalues of the negative
     * Standard Laplacian in a periodic box.
     * @details In the spatial symbol of [fallahi2020mithra20fullwavesimulation, Eq. (3.17)]
     * each term contains \f$\sin^2(k_d h_d/2)\le 1\f$ (see laplacianSymbol()).
     * Equality on every axis is possible when all three cell counts are even. Then the mode
     * with alternating signs along each axis attains this bound.
     */
    inline double standardStiffnessScale(const ippl::Vector<double, 3>& h) {
        double kappa2 = 0;
        for (unsigned d = 0; d < 3; ++d)
            kappa2 += 4 / (h[d] * h[d]);
        return kappa2;
    }

    /// A device functor that gives one value for the owned cell with local indices (i, j, k).
    template <class T>
    concept CellValue = requires(const T& value, int i) {
        { value(i, i, i) } -> std::convertible_to<double>;
    };

    namespace detail {
        /** @brief Reduce the largest value of a cell quantity that must be positive and finite.
         * @details A value that is not positive and finite enters the maximum as infinity. A
         * maximum would lose a NaN otherwise. The kernel holds its own constant: device code
         * cannot refer to the variable Kokkos::Experimental::infinity_v itself.
         */
        template <CellValue Value>
        struct LargestPositive {
            Value value_m;
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, double& largest) const {
                constexpr double infinity = Kokkos::Experimental::infinity_v<double>;
                const double value        = value_m(i, j, k);
                const bool valid          = value > 0 && Kokkos::isfinite(value);
                largest                   = Kokkos::max(largest, valid ? value : infinity);
            }
        };
    }  // namespace detail

    /// A field that supplies the owned index range and the communicator of a stability calculation.
    template <class Field>
    concept StabilityField =
        std::same_as<Field, AJFourFieldsType> || std::same_as<Field, EMFieldsType>;

    /** @brief Largest value of a cell quantity over the owned cells of all ranks.
     * @param level A field on the same layout, with the same halo width as the quantity.
     * It supplies the cell range and communicator. No field value is read.
     * @details Collective. One device reduction and one MPI reduction.
     * @throws IpplException On every rank, if the quantity is not positive and finite in a cell
     * of any rank, or if no rank has an owned cell. A stability bound from such a value would
     * be no bound.
     */
    template <CellValue Value, StabilityField Field>
    double largestPositive(const Field& level, const Value& value) {
        double largest = 0;
        Kokkos::parallel_reduce("Largest positive cell value", level.getFieldRangePolicy(),
                                detail::LargestPositive<Value>{value},
                                Kokkos::Max<double>(largest));
        MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPI_DOUBLE, MPI_MAX, level.getLayout().comm);
        if (!(largest > 0 && std::isfinite(largest)))
            throw IpplException("largestPositive",
                                "A stability bound of the material law is not positive and finite");
        return largest;
    }
}  // namespace chdr::solver
