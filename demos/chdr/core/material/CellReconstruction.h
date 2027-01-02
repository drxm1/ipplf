/** @file CellReconstruction.h
 * @brief Measure the dielectric interface in one rectangular cell from permittivity samples.
 */
#pragma once

#include <cstdint>
#include <type_traits>

#include "core/material/InterfaceGeometry.h"
#include "core/material/MaterialOwner.h"

namespace chdr::material::reconstruction {
    enum class CellKind {
        Pure,    ///< No sampled edge retained a jump.
        Cut,     ///< The measured jumps admit one plane.
        Flagged  ///< Jumps were found, but the cell failed the test for a single interface.
    };

    /** @brief Measurements of the phase with higher permittivity, and its fitted plane.
     * @details Geometric data are valid only for a Cut cell. volume_m, face_m and halfLink_m are
     * the measured fractions of the cell, its faces and the segments from the center to the face
     * centers. The order is +x, +y, +z, -x, -y, -z. area_m is the vector area of the interface
     * per unit cell volume. normal_m points into the high phase. distance_m is positive if
     * the center lies on that side of the fitted plane. The measured fractions and the
     * fractions of the fitted plane can differ for a curved interface.
     */
    struct CellInterface {
        CellKind kind_m = CellKind::Pure;
        double low_m = 0, high_m = 0, volume_m = 0, distance_m = 0;
        Kokkos::Array<double, 3> normal_m{}, area_m{};
        Kokkos::Array<double, 6> face_m{}, halfLink_m{};

        /// Mean of the two estimated one-sided limits at the specified high-phase fraction.
        KOKKOS_INLINE_FUNCTION double mean(double fraction) const {
            return low_m + (high_m - low_m) * fraction;
        }
    };
    static_assert(std::is_trivially_copyable_v<CellInterface>);

    /** @brief Range of all probes, including those in a search that finds no jump.
     * @details An invalid value stops the local search. The caller checks validity across
     * ranks before forming any material coefficient.
     */
    struct SampleRange {
        double minimum_m = Kokkos::reduction_identity<double>::min();
        double maximum_m = Kokkos::reduction_identity<double>::max();
        bool valid_m     = true;

        KOKKOS_INLINE_FUNCTION void include(double value) {
            if (!(value > 0 && Kokkos::isfinite(value))) {
                valid_m = false;
                return;
            }
            minimum_m = Kokkos::min(minimum_m, value);
            maximum_m = Kokkos::max(maximum_m, value);
        }
    };

    /** @brief One subdivision for all cells, constructed on the host and passed by value.
     * @details The cell center (0), six face centers (1 to 6) and vertices (7 to 14) span
     * 24 tetrahedra with 50 distinct edges. Each tetrahedron joins the cell center to
     * a face center and two adjacent vertices of that face. The coordinates are relative
     * to the cell center and in units of the cell widths.
     */
    struct CellTopology {
        using Node        = std::uint8_t;
        using Tetrahedron = Kokkos::Array<Node, 4>;
        Kokkos::Array<Kokkos::Array<double, 3>, 15> nodes_m{};
        Kokkos::Array<Tetrahedron, 24> tetrahedra_m{};
        Kokkos::Array<Kokkos::Array<Node, 2>, 50> edges_m{};
        Kokkos::Array<Kokkos::Array<Node, 15>, 15> edgeNumber_m{};

        CellTopology() {
            for (int d = 0; d < 3; ++d) {
                nodes_m[1 + d][d] = 0.5;
                nodes_m[4 + d][d] = -0.5;
            }
            for (int v = 0; v < 8; ++v)
                for (int d = 0; d < 3; ++d)
                    nodes_m[7 + v][d] = (v & (4 >> d)) ? 0.5 : -0.5;
            makeTetrahedra();
            numberEdges();
        }

    private:
        /// Two vertices on a given face span an edge if just one of their coordinates differs.
        void makeTetrahedra() {
            int next = 0;
            for (int f = 0; f < 6; ++f) {
                const int bit = 4 >> (f % 3), side = f < 3 ? bit : 0;
                for (int i = 0; i < 8; ++i)
                    for (int j = i + 1; j < 8; ++j) {
                        const int change = i ^ j;
                        if ((i & bit) == side && (j & bit) == side
                            && (change == 1 || change == 2 || change == 4))
                            tetrahedra_m[next++] = {0, Node(1 + f), Node(7 + i), Node(7 + j)};
                    }
            }
        }

        /// Edge numbers start at one. The two endpoints occur in increasing node order.
        void numberEdges() {
            Node next = 0;
            for (const auto& t : tetrahedra_m)
                for (int i = 0; i < 4; ++i)
                    for (int j = i + 1; j < 4; ++j) {
                        const Node a = t[i], b = t[j];
                        if (edgeNumber_m[a][b] == 0) {
                            edges_m[next]      = {a, b};
                            edgeNumber_m[a][b] = edgeNumber_m[b][a] = ++next;
                        }
                    }
        }
    };

    namespace detail {
        /// Fixed numerical conventions. The inset excludes an interface on a cell face.
        inline constexpr double NODE_INSET        = 1e-6;
        inline constexpr double JUMP_TOLERANCE    = 1e-6;
        inline constexpr int EDGE_HALVINGS        = 40;
        inline constexpr double MINIMUM_COHERENCE = 0.5;

        KOKKOS_INLINE_FUNCTION bool differs(double a, double b) {
            return Kokkos::abs(a - b) > JUMP_TOLERANCE * Kokkos::min(a, b);
        }

        struct Jump {
            double position_m = 0.5, low_m = 0, high_m = 0;

            /// Only a jump that remains in the final bracket provides material limits.
            KOKKOS_INLINE_FUNCTION static Jump fromBracket(double left, double right, double a,
                                                           double b) {
                if (!differs(a, b))
                    return {};
                return {0.5 * (left + right), Kokkos::min(a, b), Kokkos::max(a, b)};
            }
        };

        /** @brief Crossings in edge order and estimates of the two material limits.
         * @details A phase change with no detected jump uses the midpoint of the edge.
         * Of all jumps the one with largest ratio of limits is the reference. Checking the
         * extreme values of each limit suffices to check the whole set of jumps.
         */
        struct Crossings {
            Kokkos::Array<double, 50> positions_m;
            Jump reference_m;
            double lowSum_m = 0, highSum_m = 0;
            SampleRange lows_m, highs_m;
            int count_m = 0;

            KOKKOS_INLINE_FUNCTION void add(const Jump& jump) {
                const double a = jump.low_m, b = jump.high_m;
                if (!count_m || b * reference_m.low_m > reference_m.high_m * a)
                    reference_m = jump;
                lows_m.include(a);
                highs_m.include(b);
                lowSum_m += a;
                highSum_m += b;
                ++count_m;
            }

            /// Limits farther than half the reference jump from their reference value
            /// indicate that the two-phase approximation is unreliable.
            KOKKOS_INLINE_FUNCTION bool compatible() const {
                const double a = reference_m.low_m, b = reference_m.high_m, half = 0.5 * (b - a);
                return a - lows_m.minimum_m <= half && lows_m.maximum_m - a <= half
                       && b - highs_m.minimum_m <= half && highs_m.maximum_m - b <= half;
            }

            KOKKOS_INLINE_FUNCTION double position(const CellTopology& topology, int a,
                                                   int b) const {
                const double t = positions_m[topology.edgeNumber_m[a][b] - 1];
                return a < b ? t : 1 - t;
            }
        };

        /** @brief Read the nodes and search the edges, with the stored value at node zero.
         * @details The inset applies to the probes only. The tetrahedra still fill the whole
         * cell. Hence offsets smaller than the inset need not be resolved.
         */
        template <PermittivityFunction Function>
        struct Probes {
            const CellTopology& topology_m;
            const Function& sample_m;
            const Position& center_m;
            const Position& spacing_m;
            SampleRange& range_m;
            Kokkos::Array<double, 15> values_m;

            KOKKOS_INLINE_FUNCTION Position point(int node) const {
                Position p;
                for (unsigned d = 0; d < 3; ++d)
                    p[d] =
                        center_m[d] + (1 - NODE_INSET) * topology_m.nodes_m[node][d] * spacing_m[d];
                return p;
            }

            /** @brief Bisect at the fixed mean of the original end values.
             * @details A continuous variation usually falls below the jump tolerance as
             * the bracket shrinks. A jump that does not straddle the mean can be missed.
             */
            KOKKOS_INLINE_FUNCTION Jump bisect(int i, int j) const {
                double a = values_m[i], b = values_m[j];
                if (!differs(a, b))
                    return {};
                const Position p = point(i), delta = point(j) - p;
                const double threshold = 0.5 * (a + b);
                const bool below       = a < threshold;
                double left = 0, right = 1;
                for (int step = 0; step < EDGE_HALVINGS && differs(a, b); ++step) {
                    const double t        = 0.5 * (left + right);
                    const Position middle = p + t * delta;
                    const double value    = sample_m(middle);
                    range_m.include(value);
                    if (!range_m.valid_m)
                        return {};
                    const bool first       = (value < threshold) == below;
                    (first ? left : right) = t;
                    (first ? a : b)        = value;
                }
                return Jump::fromBracket(left, right, a, b);
            }

            /// All edges can be skipped if the fifteen samples agree.
            KOKKOS_INLINE_FUNCTION bool varying(double centerValue) {
                values_m[0] = centerValue;
                range_m.include(centerValue);
                bool constant = true;
                for (int n = 1; n < 15 && range_m.valid_m; ++n) {
                    values_m[n] = sample_m(point(n));
                    range_m.include(values_m[n]);
                    constant = constant && values_m[n] == centerValue;
                }
                return range_m.valid_m && !constant;
            }

            /// A null output asks only whether a jump exists. A full search sets every position.
            KOKKOS_INLINE_FUNCTION bool search(double centerValue, Crossings* output) {
                if (!varying(centerValue))
                    return false;
                for (int e = 0; e < 50; ++e) {
                    const auto& edge = topology_m.edges_m[e];
                    const auto jump  = bisect(edge[0], edge[1]);
                    if (!range_m.valid_m)
                        return false;
                    if (output)
                        output->positions_m[e] = jump.position_m;
                    if (jump.high_m > jump.low_m) {
                        if (!output)
                            return true;
                        output->add(jump);
                    }
                }
                return output && output->count_m > 0;
            }
        };

        /** @brief The high phase in a tetrahedron and on its four triangles.
         * @details A single vertex of one phase cuts off a similar corner in barycentric
         * coordinates. The determinant, hence the volume fraction, is the product of
         * the three edge fractions from that vertex. On a triangle use the two in its plane.
         */
        struct PhaseCut {
            bool upper_m[4];
            double t_m[4][4];
            int count_m = 0;

            KOKKOS_INLINE_FUNCTION PhaseCut(const CellTopology& topology,
                                            const CellTopology::Tetrahedron& nodes,
                                            const Crossings& cuts,
                                            const Kokkos::Array<double, 15>& values,
                                            double threshold) {
                for (int i = 0; i < 4; ++i) {
                    upper_m[i] = values[nodes[i]] > threshold;
                    count_m += upper_m[i];
                    for (int j = 0; j < 4; ++j)
                        t_m[i][j] = i == j ? 1 : cuts.position(topology, nodes[i], nodes[j]);
                }
            }

            /// Use opposite = 4 for the whole tetrahedron, 0 to 3 for a triangle.
            KOKKOS_INLINE_FUNCTION double corner(int count, int opposite) const {
                const bool high = count == 1;
                int i           = 0;
                // Exactly one vertex belongs to the smaller group. If the first three do not,
                // the fourth does.
                while (i < 3 && (i == opposite || upper_m[i] != high))
                    ++i;
                double fraction = 1;
                for (int j = 0; j < 4; ++j)
                    if (j != opposite)
                        fraction *= t_m[i][j];
                return high ? fraction : 1 - fraction;
            }

            /** @brief Volume fraction for two vertices of each phase.
             * @details Each triangulation of the wedge gives three tetrahedra. Let a,b and
             * c,d be the fractions from the two high vertices towards the two low vertices.
             * The determinants in barycentric coordinates are \f$ab,ad(1-b),(1-a)cd\f$
             * for one diagonal of the cut and \f$ab,bc(1-a),(1-b)cd\f$ for the other.
             * For four noncoplanar crossings we take the mean to preserve the symmetry.
             */
            KOKKOS_INLINE_FUNCTION double wedge() const {
                int high[2], low[2], h = 0, l = 0;
                for (int i = 0; i < 4; ++i)
                    if (upper_m[i])
                        high[h++] = i;
                    else
                        low[l++] = i;
                const double a = t_m[high[0]][low[0]], b = t_m[high[0]][low[1]];
                const double c = t_m[high[1]][low[0]], d = t_m[high[1]][low[1]];
                const double first  = a * b + a * d * (1 - b) + (1 - a) * c * d;
                const double second = a * b + b * c * (1 - a) + (1 - b) * c * d;
                return 0.5 * (first + second);
            }

            KOKKOS_INLINE_FUNCTION double volume() const {
                if (count_m == 0 || count_m == 4)
                    return double(count_m == 4);
                return count_m == 2 ? wedge() : corner(count_m, 4);
            }

            KOKKOS_INLINE_FUNCTION double area(int opposite) const {
                const int count = count_m - upper_m[opposite];
                return count == 0 || count == 3 ? double(count == 3) : corner(count, opposite);
            }
        };

        /// Vector area of the triangle opposite vertex i, oriented out of the tetrahedron.
        KOKKOS_INLINE_FUNCTION Position outward(const Kokkos::Array<Position, 4>& p, int i) {
            const auto& a = p[(i + 1) % 4];
            const auto& b = p[(i + 2) % 4];
            const auto& c = p[(i + 3) % 4];
            Position area = 0.5 * ippl::cross(b - a, c - a);
            if (area.dot(a - p[i]) < 0)
                area *= -1;
            return area;
        }

        /** @brief Interface vector area in a tetrahedron, divided by the cell volume.
         * @details For a constant current density and a charge that does not change,
         * [fitzpatrick2014ClassicalElectromagnetism, Eq. (1.8), p. 8] gives
         * \f$\mathbf{j}\cdot\oint d\mathbf{S}=0\f$ for every constant \f$\mathbf{j}\f$.
         * Thus the outward vector areas of the high phase sum to zero. The sum on the
         * four outer triangles equals the interface area oriented into the high phase.
         */
        KOKKOS_INLINE_FUNCTION Position vectorArea(const PhaseCut& phase,
                                                   const CellTopology& topology,
                                                   const CellTopology::Tetrahedron& nodes,
                                                   const Position& spacing) {
            Position sum(0.);
            if (phase.count_m == 0 || phase.count_m == 4)
                return sum;
            Kokkos::Array<Position, 4> corners;
            for (int i = 0; i < 4; ++i)
                for (int d = 0; d < 3; ++d)
                    corners[i][d] = topology.nodes_m[nodes[i]][d] * spacing[d];
            const double volume = spacing[0] * spacing[1] * spacing[2];
            for (int i = 0; i < 4; ++i)
                sum += (phase.area(i) / volume) * outward(corners, i);
            return sum;
        }

        /// Each tetrahedron fills 1/24 of the box. Its outer triangle covers 1/4 of a cell face.
        KOKKOS_INLINE_FUNCTION double measure(CellInterface& cell, const CellTopology& topology,
                                              const Crossings& cuts, const Position& spacing,
                                              const Kokkos::Array<double, 15>& values,
                                              double threshold) {
            double sumOfLengths = 0;
            for (const auto& nodes : topology.tetrahedra_m) {
                const PhaseCut phase(topology, nodes, cuts, values, threshold);
                cell.volume_m += phase.volume() / 24;
                cell.face_m[nodes[1] - 1] += phase.area(0) / 4;
                const Position area = vectorArea(phase, topology, nodes, spacing);
                sumOfLengths += Kokkos::sqrt(area.dot(area));
                for (unsigned d = 0; d < 3; ++d)
                    cell.area_m[d] += area[d];
            }
            return sumOfLengths;
        }

        /// Measure the high fraction from the center to each cell-face center.
        KOKKOS_INLINE_FUNCTION void halfLinks(CellInterface& cell, const CellTopology& topology,
                                              const Crossings& cuts,
                                              const Kokkos::Array<double, 15>& values,
                                              double threshold) {
            const bool center = values[0] > threshold;
            for (int f = 0; f < 6; ++f) {
                const bool face    = values[f + 1] > threshold;
                const double t     = cuts.position(topology, 0, f + 1);
                cell.halfLink_m[f] = center == face ? double(center) : (center ? t : 1 - t);
            }
        }

        /** @brief Fit the plane to the vector area and the measured volume fraction.
         * @details The ratio of the resultant area to the sum of the lengths is one for
         * a plane, zero for two opposite sheets of equal area. The cutoff at one half is
         * a convention. It does not identify every edge or junction.
         */
        KOKKOS_INLINE_FUNCTION void fitPlane(CellInterface& cell, const Position& spacing,
                                             double sumOfLengths) {
            const Position area(cell.area_m[0], cell.area_m[1], cell.area_m[2]);
            const double length = Kokkos::sqrt(area.dot(area));
            if (!(cell.volume_m > 0 && cell.volume_m < 1 && sumOfLengths > 0
                  && length / sumOfLengths > MINIMUM_COHERENCE))
                return;
            DistanceSteps steps;
            for (unsigned d = 0; d < 3; ++d) {
                cell.normal_m[d] = area[d] / length;
                steps[d]         = cell.normal_m[d] * spacing[d];
            }
            cell.distance_m = distanceOfVolume(steps, cell.volume_m);
            cell.kind_m     = CellKind::Cut;
        }
    }  // namespace detail

    /** @brief Read one cell using only point values of the relative permittivity.
     * @param topology Subdivision common to all cells.
     * @param sample Device function at positions inside the cell.
     * @param center Position used by the material map.
     * @param storedValue Permittivity at the center, as stored by the owner.
     * @param spacing Physical widths along the coordinate axes.
     * @param[in,out] range Extrema and validity of all samples. Discard the result if invalid.
     * @details A cell with no sampled jump retains the center value. For a single resolved
     * interface the crossing limits estimate the material on each side. Incompatible limits
     * or an unreliable normal give a flagged cell, which also uses the center value.
     * A layer between all sampled points can go undetected.
     */
    template <PermittivityFunction Function>
    KOKKOS_INLINE_FUNCTION CellInterface readCell(const CellTopology& topology,
                                                  const Function& sample, const Position& center,
                                                  double storedValue, const Position& spacing,
                                                  SampleRange& range) {
        detail::Probes<Function> probes{topology, sample, center, spacing, range, {}};
        detail::Crossings cuts;
        CellInterface cell;
        if (!probes.search(storedValue, &cuts))
            return cell;
        cell.kind_m = CellKind::Flagged;
        if (!cuts.compatible())
            return cell;
        cell.low_m             = cuts.lowSum_m / cuts.count_m;
        cell.high_m            = cuts.highSum_m / cuts.count_m;
        const double threshold = 0.5 * (cell.low_m + cell.high_m);
        const double sum =
            detail::measure(cell, topology, cuts, spacing, probes.values_m, threshold);
        detail::halfLinks(cell, topology, cuts, probes.values_m, threshold);
        detail::fitPlane(cell, spacing, sum);
        return cell;
    }
}  // namespace chdr::material::reconstruction
