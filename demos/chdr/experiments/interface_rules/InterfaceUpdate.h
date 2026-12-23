/** @file InterfaceUpdate.h
 * @brief O1-VS with sparse corrections on one periodic CPU rank.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <vector>

#include "core/solver/ChdrSolver.h"

namespace chdr::interface {
    using namespace chdr::solver;
    using Shape = std::array<int, 3>;
    using Field = AJFourFieldsType::view_type;

    /// Read one array from the local setup program. All arrays use native byte order.
    template <typename T>
    std::vector<T> readArray(std::istream& input, int size) {
        std::vector<T> values(size);
        if (size && !input.read(reinterpret_cast<char*>(values.data()), size * sizeof(T)))
            throw std::runtime_error("Incomplete material table");
        return values;
    }

    /// Center samples shared with the stock O1-VS comparison.
    struct CenterMap {
        const double* values_m;
        int ny_m, nz_m;
        KOKKOS_INLINE_FUNCTION double operator()(material::CellIndex cell, material::Position,
                                                 bool& marked) const {
            double value = values_m[(cell[0] * ny_m + cell[1]) * nz_m + cell[2]];
            marked       = value > 1.;
            return value;
        }
    };
    static_assert(material::PermittivitySampler<CenterMap>);

    /** @brief Translate the component index in the material file to a native field offset.
     * @details Potential and source arrays have the same layout. Respect its strides
     * including the ghosts. Negative column numbers select the source.
     */
    struct Address {
        Shape shape_m;
        Field view_m;
        int ghost_m;
        int operator()(int code) const {
            const long id = code < 0 ? -1L - code : code;
            long cell = id / 4, offset = 0;
            for (int d = 2; d >= 0; --d) {
                offset += (ghost_m + cell % shape_m[d]) * view_m.stride(d);
                cell /= shape_m[d];
            }
            long index = 4 * offset + id % 4;
            if (cell || index >= std::numeric_limits<int>::max())
                throw std::runtime_error("Invalid material row or unsupported field size");
            return code < 0 ? -1 - index : index;
        }
    };

    /** @brief Coefficients of the additional acceleration in the interface region.
     * @details One thread writes one component of one cell. The sources and
     * potentials are read in the fixed order of the prepared row. Host storage
     * remains resident for all calls. The enclosing program requires a CPU build.
     */
    struct Band {
        std::vector<int> rows_m, begin_m, columns_m;
        std::vector<double> weights_m;

        void read(std::istream& input, Address address, int rows, int entries) {
            rows_m    = readArray<int>(input, rows);
            begin_m   = readArray<int>(input, rows + 1);
            columns_m = readArray<int>(input, entries);
            weights_m = readArray<double>(input, entries);
            if (begin_m.front() != 0 || begin_m.back() != entries
                || !std::is_sorted(begin_m.begin(), begin_m.end()))
                throw std::runtime_error("Invalid material row offsets");
            for (auto& row : rows_m) {
                if (row < 0)
                    throw std::runtime_error("Negative material row");
                row = address(row);
            }
            for (auto& col : columns_m)
                col = address(col);
            for (auto value : weights_m)
                if (!std::isfinite(value))
                    throw std::runtime_error("Nonfinite material coefficient");
        }

        /// Multiply the spatial part by the inverse square spacing once, at setup.
        void scale(double h) {
            for (std::size_t i = 0; i < weights_m.size(); ++i)
                if (columns_m[i] >= 0)
                    weights_m[i] /= h * h;
        }

        void apply(MaterialStepContext& context) const {
            const auto* rows      = rows_m.data();
            const auto* begin     = begin_m.data();
            const auto* columns   = columns_m.data();
            const auto* weights   = weights_m.data();
            auto* out             = context.next().getView().data();
            const auto* potential = context.current().getView().data();
            const auto* source    = context.source().getView().data();
            const double dt2      = context.dt() * context.dt();
            Kokkos::parallel_for(
                "O1-VS interface rows", rows_m.size(), KOKKOS_LAMBDA(int row) {
                    double correction = 0.;
                    for (int p = begin[row]; p < begin[row + 1]; ++p) {
                        const int c  = columns[p];
                        const int id = c < 0 ? -1 - c : c;
                        correction +=
                            weights[p]
                            * (c < 0 ? source[id / 4][id % 4] : potential[id / 4][id % 4]);
                    }
                    out[rows[row] / 4][rows[row] % 4] += dt2 * correction;
                });
        }
    };

    /** @brief Periodic O1-VS with overlapping electric components at a dielectric interface.
     * @details In each cell first apply the constant-medium update of
     * [chew2014generalizedgauge, Eqs. (16)-(18)] at its center permittivity.
     * Then add the difference between the complete staggered operator and that
     * update. See prepare.py, corrections(). Both steps use the same two
     * histories and unmodified physical source. Finish the new halos once.
     */
    class InterfaceUpdate final : public MaterialUpdate {
    public:
        InterfaceUpdate(std::istream& input, AJFourFieldsType& source, Shape shape)
            : shape_m(shape)
            , h_m(source.get_mesh().getMeshSpacing()[0]) {
            static_assert(sizeof(int) == 4 && sizeof(double) == 8);
            static_assert(Kokkos::SpaceAccessibility<Kokkos::DefaultExecutionSpace,
                                                     Kokkos::HostSpace>::accessible);
            auto header = readArray<int>(input, 5);
            if (!std::equal(shape.begin(), shape.end(), header.begin()) || header[3] < 0
                || header[4] < 0)
                throw std::runtime_error("Incompatible material table");
            step_m = readArray<double>(input, 1).front();
            if (!(step_m > 0 && step_m <= 1))
                throw std::runtime_error("Invalid stability certificate");
            values_m = readArray<double>(input, shape[0] * shape[1] * shape[2]);
            for (double v : values_m)
                if (!std::isfinite(v) || v < 1)
                    throw std::runtime_error("Invalid permittivity");
            band_m.read(input, {shape, source.getView(), source.getNghost()}, header[3], header[4]);
            band_m.scale(h_m);
        }

        CenterMap centers() const { return {values_m.data(), shape_m[1], shape_m[2]}; }

        /// Apply the checked fraction of the Standard vacuum bound
        /// [werner2007StableFdtdAnisotropic, Eq. (33)].
        double maxStableTimeStep(const ippl::Vector<double, 3>& spacing) const override {
            for (int j = 0; j < 3; ++j)
                if (std::abs(spacing[j] / h_m - 1) > 1e-13)
                    throw std::runtime_error("Need cubic cells");
            return step_m * solver::maxStableTimeStep(spacing, Stencil::Standard);
        }

        void advance(MaterialStepContext& context) override {
            const auto h = context.current().get_mesh().getMeshSpacing();
            if (!(context.dt() < maxStableTimeStep(h)))
                throw std::runtime_error("Uncertified step");
            const auto a = context.current().getView(), previous = context.previous().getView();
            const auto source = context.source().getView(), out = context.next().getView();
            const auto medium = centers();
            const int ghost   = context.current().getNghost();
            const double dt2  = context.dt() * context.dt();
            Kokkos::parallel_for(
                "O1-VS bulk", context.current().getFieldRangePolicy(),
                KOKKOS_LAMBDA(int i, int j, int k) {
                    bool marked;
                    const double inv = 1. / medium({i - ghost, j - ghost, k - ghost}, {}, marked);
                    for (unsigned c = 0; c < 4; ++c) {
                        const auto sample = [&](int x, int y, int z) {
                            return a(x, y, z)[c];
                        };
                        const double lap   = laplacian<Stencil::Standard>(sample, i, j, k, h);
                        const double drive = source(i, j, k)[c] * (c == 0 ? inv : 1.);
                        out(i, j, k)[c] =
                            2. * a(i, j, k)[c] - previous(i, j, k)[c] + dt2 * inv * (lap + drive);
                    }
                });
            band_m.apply(context);
            context.finishStep();
        }

    private:
        Shape shape_m;
        double h_m, step_m;
        std::vector<double> values_m;
        Band band_m;
    };
}  // namespace chdr::interface
