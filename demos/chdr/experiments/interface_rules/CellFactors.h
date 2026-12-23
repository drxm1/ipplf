/** @file CellFactors.h
 * @brief Coefficients of the symmetric two-color permittivity and of the projected diagonal.
 */
#pragma once

#include <cstddef>
#include <vector>

#include "experiments/interface_rules/CellGeometry.h"

namespace chdr::twocolor {
    /** @brief Prepared coefficients of one cell.
     * @details Color the cells by the parity of their global index sum. The permittivity operator
     * on the electric samples is \f$M=B^{1/2}SHSB^{1/2}\f$. B is diagonal. S acts on the six faces
     * of each black cell and H on those of each white cell. Every factor is
     * \f$I+(\lambda-1)vv^T\f$ with a unit vector v, its inverse has \f$1/\lambda\f$ instead of
     * \f$\lambda\f$. Both factors are positive definite, so M is symmetric positive definite and
     * its inverse \f$B^{-1/2}S^{-1}H^{-1}S^{-1}B^{-1/2}\f$ is as local as M.
     */
    struct CellFactors {
        /// Permittivity at the cell center.
        double center = 1;
        /// Diagonal B at the faces +x, +y, +z.
        std::array<double, 3> base{};
        /// Projected diagonal permittivity at the faces +x, +y, +z.
        std::array<double, 3> projected{};
        /// Unit vector v at the faces +x, +y, +z, -x, -y, -z, or zero.
        std::array<double, 6> direction{};
        /// Eigenvalue of S or H for this vector, one for an inactive cell.
        double eigen = 1;
        /// An interface plane was found inside the cell.
        bool cut = false;
        /// The cell contains a jump but no usable plane and is treated as uncut.
        bool flagged = false;
    };

    /** @brief The global mesh of cells.
     * @details first_m is the center of the cell with index zero. On an axis that is not periodic
     * the two outermost layers of cells count as uncut and the cells outside take the value of the
     * nearest cell inside, because the stability proof does not cover blocks at the rows of an open
     * boundary.
     */
    struct Grid {
        std::array<int, 3> shape_m{};
        Point spacing_m{}, first_m{};
        std::array<bool, 3> periodic_m{true, true, true};

        /// Index inside the box: wrapped on a periodic axis, else the nearest cell inside.
        int inside(int index, int d) const {
            const int n = shape_m[d];
            return periodic_m[d] ? (index % n + n) % n : std::clamp(index, 0, n - 1);
        }
        bool allowsCut(const std::array<int, 3>& cell) const {
            for (int d = 0; d < 3; ++d)
                if (!periodic_m[d] && (cell[d] < 2 || cell[d] >= shape_m[d] - 2))
                    return false;
            return true;
        }
        Point center(const std::array<int, 3>& cell) const {
            Point x;
            for (int d = 0; d < 3; ++d)
                x[d] = first_m[d] + inside(cell[d], d) * spacing_m[d];
            return x;
        }
        /// Black cells have an even index sum. A periodic axis needs an even number of cells.
        bool isBlack(const std::array<int, 3>& cell) const {
            int sum = 0;
            for (int d = 0; d < 3; ++d)
                sum += periodic_m[d] ? inside(cell[d], d) : cell[d];
            return sum % 2 == 0;
        }
    };

    /** @brief Harmonic mean of the two center values, with the operation order of HarmonicFace.
     * @details [eymard2000FiniteVolume, section 7.1, Example 7.1]
     */
    inline double harmonicMean(double a, double b) {
        return a == b ? a : 2 * a * b / (a + b);
    }

    /** @brief Coefficients of a block of cells from point values of the permittivity.
     * @details The cells of the block and two layers around it are read once. A black cell needs
     * the six neighbors, a white cell also the neighbors of its black neighbors. No other data
     * enter, so a rank prepares its ghost cells itself and obtains the bits of their owner.
     */
    template <class Query>
    class FactorBuilder {
    public:
        using Cell                  = std::array<int, 3>;
        static constexpr int Layers = 2;

        FactorBuilder(const Grid& grid, const Cell& start, const Cell& count, const Query& epsilon,
                      double coherence)
            : grid_m(grid)
            , start_m(start)
            , count_m(count) {
            std::size_t size = 1;
            for (int d = 0; d < 3; ++d)
                size *= extent(d);
            centers_m.resize(size);
            index_m.assign(size, Pure);
            readCells(epsilon, coherence);
        }

        /// Coefficients of every cell of the block in C order, the last axis fastest.
        std::vector<CellFactors> build() const {
            std::vector<CellFactors> result(std::size_t(count_m[0]) * count_m[1] * count_m[2]);
#pragma omp parallel for schedule(static)
            for (int i = 0; i < count_m[0]; ++i)
                for (int j = 0; j < count_m[1]; ++j)
                    for (int k = 0; k < count_m[2]; ++k)
                        result[(std::size_t(i) * count_m[1] + j) * count_m[2] + k] =
                            factors({start_m[0] + i, start_m[1] + j, start_m[2] + k});
            return result;
        }

    private:
        static constexpr int Pure = -1, Flagged = -2;

        /// Volume mean, area means and dimensionless ratios of one cell; faces +x, +y, +z, -x, -y,
        /// -z.
        struct Means {
            double volume_m;
            std::array<double, 6> area_m, ratio_m;
        };

        int extent(int d) const { return count_m[d] + 2 * Layers; }
        std::size_t place(const Cell& cell) const {
            std::size_t result = 0;
            for (int d = 0; d < 3; ++d)
                result = result * extent(d) + (cell[d] - start_m[d] + Layers);
            return result;
        }
        static Cell neighbor(Cell cell, int face) {
            cell[face % 3] += face < 3 ? 1 : -1;
            return cell;
        }
        static int opposite(int face) { return (face + 3) % 6; }
        const CutCell* cutCell(const Cell& cell) const {
            const int index = index_m[place(cell)];
            return index >= 0 ? &cuts_m[index] : nullptr;
        }

        /// Read all cells in parallel by planes, then number the cut cells in the order of the
        /// mesh.
        template <class Reader>
        void readCells(const Reader& epsilon, double coherence) {
            std::vector<std::vector<CutCell>> found(extent(0));
#pragma omp parallel for schedule(dynamic)
            for (int i = 0; i < extent(0); ++i)
                for (int j = 0; j < extent(1); ++j)
                    for (int k = 0; k < extent(2); ++k)
                        readCell({start_m[0] - Layers + i, start_m[1] - Layers + j,
                                  start_m[2] - Layers + k},
                                 epsilon, coherence, found[i]);
            const std::size_t plane = std::size_t(extent(1)) * extent(2);
            for (int i = 0; i < extent(0); ++i) {
                for (std::size_t p = i * plane; p < (i + 1) * plane; ++p)
                    if (index_m[p] >= 0)
                        index_m[p] += static_cast<int>(cuts_m.size());
                cuts_m.insert(cuts_m.end(), found[i].begin(), found[i].end());
            }
        }

        template <class Reader>
        void readCell(const Cell& cell, const Reader& epsilon, double coherence,
                      std::vector<CutCell>& found) {
            const Point x        = grid_m.center(cell);
            const std::size_t at = place(cell);
            centers_m[at]        = epsilon(x);
            if (!grid_m.allowsCut(cell))
                return;
            const auto reading = CellReader<Reader>(epsilon, x, grid_m.spacing_m, coherence).read();
            if (reading.kind_m == CellKind::Flagged)
                index_m[at] = Flagged;
            if (reading.kind_m != CellKind::Cut)
                return;
            index_m[at] = static_cast<int>(found.size());
            found.push_back(reading.cut_m);
        }

        /** @brief Means of the plane of one cell and the ratios of its electric primitive.
         * @details With the signed distance z of the center, the volume mean V and the area mean b
         * of a face with outward sign \f$\sigma\f$, the ratio is
         * \f$r=\sigma z(b/V-1)/(h_jn_j)\f$. For a plane it lies between zero and
         * \f$(1-\varepsilon_-/V)/2\f$ on the upper side, and between
         * \f$-(\varepsilon_+/V-1)/2\f$ and zero on the lower side. The clamp removes roundoff only.
         */
        Means means(const Cell& cell) const {
            Means result{centers_m[place(cell)], {}, {}};
            result.area_m.fill(result.volume_m);
            const CutCell* cut = cutCell(cell);
            if (!cut)
                return result;
            Point step;
            for (int d = 0; d < 3; ++d)
                step[d] = cut->normal_m[d] * grid_m.spacing_m[d];
            const double z = cut->distance_m, v = cut->mean(volumeAbove(z, step));
            const double least = z < 0 ? -0.5 * (cut->high_m / v - 1) : 0;
            const double most  = z > 0 ? 0.5 * (1 - cut->low_m / v) : 0;
            result.volume_m    = v;
            for (int f = 0; f < 6; ++f) {
                const double across = f < 3 ? step[f] : -step[f - 3];
                const double area =
                    cut->mean(areaAbove(z + 0.5 * across, step[(f + 1) % 3], step[(f + 2) % 3]));
                result.area_m[f]  = area;
                result.ratio_m[f] = std::abs(across) > 1e-14 * grid_m.spacing_m[f % 3]
                                        ? std::clamp(z * (area / v - 1) / across, least, most)
                                        : 0;
            }
            return result;
        }

        /** @brief Diagonal B at one face from the means of its two cells.
         * @details \f$B=(b_u/V_u+b_v/V_v)/(1/V_u+1/V_v)\f$, the harmonic mean if both cells are
         * uncut.
         */
        double base(const Cell& cell, int face, const Means& own, const Means& other) const {
            if (!cutCell(cell) && !cutCell(neighbor(cell, face)))
                return harmonicMean(own.volume_m, other.volume_m);
            return (own.area_m[face] * other.volume_m + other.area_m[opposite(face)] * own.volume_m)
                   / (own.volume_m + other.volume_m);
        }

        /// The normal displacement of a plane in scaled samples, and the ratio of the neighbors.
        struct Incidence {
            std::array<double, 6> flux_m{}, own_m{}, other_m{};
            double fluxProduct_m = 0, square_m = 0;
        };

        Incidence incidence(const Cell& cell, const CutCell& cut) const {
            Incidence result;
            const Means own = means(cell);
            for (int f = 0; f < 6; ++f) {
                const Means other = means(neighbor(cell, f));
                const double y    = cut.normal_m[f % 3] / std::sqrt(base(cell, f, own, other));
                const double a    = own.ratio_m[f] * y;
                result.flux_m[f]  = y;
                result.own_m[f]   = a;
                result.other_m[f] = other.ratio_m[opposite(f)];
                result.fluxProduct_m += a * y;
                result.square_m += a * a;
            }
            return result;
        }

        /** @brief The coefficient k of a black cell.
         * @details k is the root between zero and one of
         * \f$(1-k)(1-k\lambda)=k\nu\f$ with \f$\lambda=a^Ta/a^Ty\f$ and \f$\nu=a^Tx/a^Ty\f$. Then
         * \f$S x=x+(1-k)a\f$ and \f$S^{-1}y=y-ka\f$ hold for the scaled electric and displacement
         * samples x and y of a unit normal displacement.
         */
        static double blackCoefficient(const Incidence& in) {
            double product = 0;
            for (int f = 0; f < 6; ++f) {
                const double own = in.flux_m[f] != 0 ? in.own_m[f] / in.flux_m[f] : 0;
                product += in.own_m[f] * in.flux_m[f] * (1 - own - in.other_m[f]);
            }
            const double lambda = in.square_m / in.fluxProduct_m, nu = product / in.fluxProduct_m;
            const double t = 1 + lambda + nu;
            return 2 / (t + std::sqrt(t * t - 4 * lambda));
        }

        /// k of a cell that may be uncut or without a normal displacement, then zero.
        double coefficientOf(const Cell& cell) const {
            const CutCell* cut = cutCell(cell);
            if (!cut)
                return 0;
            const Incidence in = incidence(cell, *cut);
            return isActive(in) ? blackCoefficient(in) : 0;
        }

        static bool isActive(const Incidence& in) { return in.square_m > 1e-28; }

        /** @brief Eigenvalue of the white factor \f$H=I+qq^T/(q^T(Z-q))\f$.
         * @details \f$Z_f=(1-k_fr_f)y_f\f$ with the coefficient and the ratio of the black
         * neighbor.
         */
        double whiteEigenvalue(const Cell& cell, const Incidence& in) const {
            double product = 0;
            for (int f = 0; f < 6; ++f)
                if (in.own_m[f] != 0)
                    product += in.own_m[f] * in.flux_m[f]
                               * (1 - coefficientOf(neighbor(cell, f)) * in.other_m[f]);
            return product / (product - in.square_m);
        }

        CellFactors factors(const Cell& cell) const {
            CellFactors result;
            const CutCell* cut = cutCell(cell);
            result.center      = centers_m[place(cell)];
            result.cut         = cut != nullptr;
            result.flagged     = index_m[place(cell)] == Flagged;
            const Means own    = means(cell);
            for (int d = 0; d < 3; ++d) {
                result.base[d]      = base(cell, d, own, means(neighbor(cell, d)));
                result.projected[d] = projected(cell, d);
            }
            if (cut)
                setBlock(cell, *cut, result);
            return result;
        }

        void setBlock(const Cell& cell, const CutCell& cut, CellFactors& result) const {
            const Incidence in = incidence(cell, cut);
            if (!isActive(in))
                return;
            const double lambda = in.square_m / in.fluxProduct_m;
            result.eigen        = grid_m.isBlack(cell) ? 1 / (1 - blackCoefficient(in) * lambda)
                                                       : whiteEigenvalue(cell, in);
            for (int f = 0; f < 6; ++f)
                result.direction[f] = in.own_m[f] / std::sqrt(in.square_m);
        }

        /// Mean of the reciprocal permittivity on the half link from the center of a cell to a
        /// face.
        double inverseOnHalfLink(const Cell& cell, int face) const {
            const CutCell* cut = cutCell(cell);
            if (!cut)
                return 1 / centers_m[place(cell)];
            const double f = cut->halfLink_m[face];
            return f / cut->high_m + (1 - f) / cut->low_m;
        }

        /** @brief Projected diagonal at the positive face d.
         * @details \f$1/\varepsilon_d=n_d^2\langle1/\varepsilon\rangle_{link}
         * +(1-n_d^2)/\langle\varepsilon\rangle_{face}\f$ with the measured fractions. The direction
         * n is that of the summed vector areas of the interface in the two cells.
         */
        double projected(const Cell& cell, int d) const {
            const Cell next    = neighbor(cell, d);
            const CutCell *own = cutCell(cell), *other = cutCell(next);
            if (!own && !other)
                return harmonicMean(centers_m[place(cell)], centers_m[place(next)]);
            double face = 0, square = 0, component = 0;
            if (own)
                face += own->mean(own->face_m[d]);
            if (other)
                face += other->mean(other->face_m[d + 3]);
            if (own && other)
                face *= 0.5;
            for (int e = 0; e < 3; ++e) {
                const double g = (own ? own->area_m[e] : 0) + (other ? other->area_m[e] : 0);
                square += g * g;
                component = e == d ? g * g : component;
            }
            const double share = square > 0 ? component / square : 0;
            const double link = 0.5 * (inverseOnHalfLink(cell, d) + inverseOnHalfLink(next, d + 3));
            return 1 / (share * link + (1 - share) / face);
        }

        Grid grid_m;
        Cell start_m, count_m;
        std::vector<double> centers_m;
        std::vector<int> index_m;
        std::vector<CutCell> cuts_m;
    };

    /** @brief Coefficients of the cells start to start + count - 1 of the global mesh.
     * @details start may be negative and the block may exceed the mesh, for ghost cells. epsilon
     * maps a Point to the relative permittivity. Several threads call it at the same time.
     */
    template <class Query>
    std::vector<CellFactors> makeFactors(const Grid& grid, std::array<int, 3> start,
                                         std::array<int, 3> count, const Query& epsilon,
                                         double coherence = LeastCoherence) {
        return FactorBuilder<Query>(grid, start, count, epsilon, coherence).build();
    }

    /// The same for a periodic box around the origin, with the cell of index zero at -N h / 2.
    template <class Query>
    std::vector<CellFactors> makeFactors(std::array<int, 3> shape, std::array<double, 3> spacing,
                                         std::array<int, 3> start, std::array<int, 3> count,
                                         const Query& epsilon) {
        Grid grid{shape, spacing, {}, {true, true, true}};
        for (int d = 0; d < 3; ++d)
            grid.first_m[d] = -0.5 * shape[d] * spacing[d];
        return makeFactors(grid, start, count, epsilon);
    }
}  // namespace chdr::twocolor
