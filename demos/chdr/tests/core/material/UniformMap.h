/** @file UniformMap.h
 * @brief One relative permittivity in every cell, for tests of the material and the solver.
 */
#pragma once
#include "core/material/MaterialOwner.h"

namespace chdr::material::test {
    /** @brief Return the same relative permittivity in every cell and mark no cell.
     * @details This is a functor because NVCC refuses an extended device lambda in a private
     * member function, such as the body of a GoogleTest test, and in a function with a deduced
     * return type.
     */
    struct UniformMap {
        double value_m;
        KOKKOS_INLINE_FUNCTION double operator()(CellIndex, Position, bool& marked) const {
            marked = false;
            return value_m;
        }
    };
    static_assert(PermittivitySampler<UniformMap>);
}  // namespace chdr::material::test
