/** @file Certificate.h
 * @brief Local sufficient bounds for the two periodic O1-VS wave operators.
 * @details See the derivation in the accompanying research note, protocol.org.
 * The halo for assembling one row at setup is wider than the halo in a time step.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <mpi.h>
#include <stdexcept>
#include <vector>

#include "experiments/interface_rules/CellFactors.h"

namespace chdr::twocolor {
    using Index = std::array<int, 3>;
    using Point = std::array<double, 3>;
    enum class Method {
        Harmonic,
        Projected,
        Symmetric
    };

    /// One periodic slab of scalar centers. Cell numbers include the setup halo.
    struct Slab {
        int first, nx, ny, nz, left, right;
        static constexpr int PAD = 4;
        int area() const { return ny * nz; }
        int begin() const { return PAD * area(); }
        int end() const { return (nx + PAD) * area(); }
        int size() const { return (nx + 2 * PAD) * area(); }
        Index shape() const { return {nx + 2 * PAD, ny, nz}; }
        Index start() const { return {first - PAD, 0, 0}; }
        bool black(int i) const {
            return (first + i / area() - PAD + i / nz % ny + i % nz) % 2 == 0;
        }

        /// Wrap the axes inside this rank. Neighbor ranks own the two x halos.
        int shift(int i, int axis, int sign) const {
            if (!axis)
                return i + sign * area();
            const int stride = axis == 1 ? nz : 1, n = axis == 1 ? ny : nz;
            const int next = i / stride % n + sign;
            return i + stride * (sign + (next < 0 ? n : next >= n ? -n : 0));
        }
        int face(int i, int d) const { return d < 3 ? 3 * i + d : 3 * shift(i, d - 3, -1) + d - 3; }

        /// Setup only. Exchange four planes. Do not replicate the global vector.
        void exchange(std::vector<double>& x, int components) const {
            int length = components * begin();
            double* a  = x.data() + components * begin();
            double* b  = x.data() + components * end();
            MPI_Sendrecv(a, length, MPI_DOUBLE, left, 23, b, length, MPI_DOUBLE, right, 23,
                         MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            MPI_Sendrecv(b - length, length, MPI_DOUBLE, right, 24, a - length, length, MPI_DOUBLE,
                         left, 24, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
    };

    inline double maximum(double local) {
        MPI_Allreduce(MPI_IN_PLACE, &local, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);
        return local;
    }

    /// Row expansion uses the same three rank-one actions as the device kernel.
    struct Rows {
        struct Entry {
            double direct = 0, inverse = 0;
        };
        using Row = std::map<int, Entry>;
        const Slab& box;
        const std::vector<CellFactors>& cells;
        Method method;

        double harmonic(int i, int j) const {
            const double a = cells[i].center, b = cells[box.shift(i, j, 1)].center;
            return a == b ? a : 2 * a * b / (a + b);
        }
        double base(int id) const {
            if (method == Method::Harmonic)
                return harmonic(id / 3, id % 3);
            const auto& f = cells[id / 3];
            return method == Method::Projected ? f.projected[id % 3] : f.base[id % 3];
        }
        bool active(int id) const {
            const int i = id / 3, other = box.shift(i, id % 3, 1);
            return method == Method::Symmetric && (cells[i].eigen != 1 || cells[other].eigen != 1);
        }

        void multiply(Row& values, bool black) const {
            Row delta;
            for (auto [id, value] : values) {
                const int i = id / 3, j = id % 3;
                const bool plus  = box.black(i) == black;
                const int center = plus ? i : box.shift(i, j, 1);
                const auto& f    = cells[center];
                if (f.eigen == 1)
                    continue;
                for (int d = 0; d < 6; ++d) {
                    const double p = f.direction[plus ? j : j + 3] * f.direction[d];
                    if (p == 0)
                        continue;
                    auto& e = delta[box.face(center, d)];
                    e.direct += value.direct * (f.eigen - 1) * p;
                    e.inverse += value.inverse * (1 / f.eigen - 1) * p;
                }
            }
            for (auto [id, value] : delta) {
                values[id].direct += value.direct;
                values[id].inverse += value.inverse;
            }
        }

        Row row(int id) const {
            if (method != Method::Symmetric)
                throw std::logic_error("Coupled rows require the symmetric law");
            Row values{{id, {1, 1}}};
            for (bool black : {true, false, true})
                multiply(values, black);
            for (auto& [col, e] : values) {
                const double factor = std::sqrt(base(id) * base(col));
                e.direct *= factor;
                e.inverse /= factor;
            }
            return values;
        }
    };

    /** @brief Dimensionless stiffness bounds relative to the vacuum Laplacian.
     * @details The scalar bound uses the absolute row sums of the perturbation
     * to the harmonic operator. The transverse bound uses positive test vectors
     * on \f$|M^{-1}|\,|L|\f$. No lower estimate of an eigenvalue is used
     * as a stability certificate [werner2007StableFdtdAnisotropic, Eq. (33)].
     */
    struct Certificate {
        const Rows rows;
        Point h, weight{};
        double kappa2 = 0, scalar = 1, transverse = 1, largestAlpha = 1;
        std::vector<double> chi;
        std::vector<int> active, start{0}, columns;
        std::vector<double> coefficients;
        explicit Certificate(Rows operators, Point spacing)
            : rows(operators)
            , h(spacing)
            , chi(rows.box.size()) {
            for (double t : h)
                kappa2 += 4 / (t * t);
            for (int j = 0; j < 3; ++j)
                weight[j] = 1 / (kappa2 * h[j] * h[j]);
        }

        /// The absolute values are taken after summing all signed product paths.
        double correction(int id) {
            const double b = rows.harmonic(id / 3, id % 3);
            if (!rows.active(id))
                return 2 * std::abs(rows.base(id) - b) / h[id % 3];
            const bool owned = id >= 3 * rows.box.begin();
            double result    = 0;
            for (auto [col, e] : rows.row(id)) {
                result += 2 * std::abs(e.direct - (id == col ? b : 0.)) / h[col % 3];
                if (owned) {
                    columns.push_back(col);
                    coefficients.push_back(std::abs(e.inverse));
                }
            }
            if (owned) {
                active.push_back(id);
                start.push_back(columns.size());
            }
            return result;
        }

        /// Each shared face contributes to the two incident scalar equations.
        void assemble(bool adjust) {
            const auto& box = rows.box;
            for (int i = box.begin() - box.area(); i < box.end(); ++i) {
                for (int j = 0; j < (i < box.begin() ? 1 : 3); ++j) {
                    double delta = correction(3 * i + j) / (h[j] * kappa2);
                    chi[i] += delta;
                    chi[box.shift(i, j, 1)] += delta;
                }
            }
            for (int i = box.begin(); i < box.end(); ++i) {
                const double e = rows.cells[i].center, d = e + chi[i];
                chi[i] = adjust ? std::max(e * e, d) : e * e;
                if (!std::isfinite(d) || !(e >= 1) || !std::isfinite(chi[i]))
                    throw std::runtime_error("Invalid dielectric mass");
                scalar       = std::max(scalar, d / chi[i]);
                largestAlpha = std::max(largestAlpha, chi[i] / (e * e));
            }
            scalar       = maximum(scalar);
            largestAlpha = maximum(largestAlpha);
            box.exchange(chi, 1);
        }

        /// Apply the absolute vacuum Laplacian before the sparse inverse rows.
        void laplacian(const std::vector<double>& x, std::vector<double>& y) const {
            const auto& box = rows.box;
            for (int i = box.begin(); i < box.end(); ++i) {
                for (int a = 0; a < 3; ++a) {
                    double result = 0.5 * x[3 * i + a];
                    for (int d = 0; d < 3; ++d)
                        result +=
                            weight[d]
                            * (x[3 * box.shift(i, d, 1) + a] + x[3 * box.shift(i, d, -1) + a]);
                    y[3 * i + a] = result;
                }
            }
            box.exchange(y, 3);
        }

        void boundTransverse() {
            const auto& box = rows.box;
            if (!maximum(active.empty() ? 0 : 1))
                return;
            std::vector<double> x(box.size() * 3, 1), y(x.size()), z(x.size());
            transverse = std::numeric_limits<double>::infinity();
            for (int pass = 0; pass < 32; ++pass) {
                laplacian(x, y);
                for (int i = 3 * box.begin(); i < 3 * box.end(); ++i)
                    z[i] = y[i] / rows.base(i);
                for (size_t j = 0; j < active.size(); ++j) {
                    double sum = 0;
                    for (int p = start[j]; p < start[j + 1]; ++p)
                        sum += coefficients[p] * y[columns[p]];
                    z[active[j]] = sum;
                }
                double ratio = 1;
                for (int i = 3 * box.begin(); i < 3 * box.end(); ++i) {
                    if (!(z[i] > 0 && std::isfinite(z[i])))
                        throw std::runtime_error("Invalid inverse material product");
                    ratio = std::max(ratio, z[i] / x[i]);
                    x[i]  = std::max(z[i], 1e-20);
                }
                transverse = std::min(transverse, maximum(ratio));
                if (transverse == 1)
                    break;
                box.exchange(x, 3);
            }
        }

        double limit() const { return 2 / std::sqrt(kappa2 * std::max(transverse, scalar)); }
    };
}  // namespace chdr::twocolor
