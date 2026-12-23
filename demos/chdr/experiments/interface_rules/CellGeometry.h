/** @file CellGeometry.h
 * @brief One interface plane per cut cell, from point values of the permittivity alone.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <optional>

namespace chdr::twocolor {
    using Point = std::array<double, 3>;

    /// Nodes move toward the cell center by this fraction, so an interface on a cell face cuts no
    /// cell.
    inline constexpr double NodeInset = 1e-6;
    /// Two values that differ by less than this fraction of the smaller one are not a jump.
    inline constexpr double JumpTolerance = 1e-6;
    /// Largest number of halvings of one edge.
    inline constexpr int MaxHalvings = 40;
    /// Least length of the summed area vectors over the sum of their lengths (a convention).
    inline constexpr double LeastCoherence = 0.5;

    inline double dot(const Point& a, const Point& b) {
        return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    }

    /** @brief The nodes, edges and tetrahedra of one cell.
     * @details Node 0 is the center. Nodes 1 to 6 are the centers of the faces +x, +y, +z, -x, -y,
     * -z. Nodes 7 to 14 are the vertices. A tetrahedron joins the cell center, one face center and
     * one edge of that face, so 24 tetrahedra fill the cell without a preferred axis.
     * Coordinates are in units of the cell widths, relative to the cell center.
     */
    struct Topology {
        std::array<Point, 15> nodes_m{};
        std::array<std::array<int, 4>, 24> tetrahedra_m{};
        std::array<int, 24> face_m{};
        std::array<std::array<int, 2>, 50> edges_m{};
        std::array<std::array<int, 15>, 15> edgeOf_m{};

        Topology() {
            for (int d = 0; d < 3; ++d) {
                nodes_m[1 + d][d] = 0.5;
                nodes_m[4 + d][d] = -0.5;
            }
            for (int c = 0; c < 8; ++c)
                nodes_m[7 + c] = {c & 4 ? 0.5 : -0.5, c & 2 ? 0.5 : -0.5, c & 1 ? 0.5 : -0.5};
            addTetrahedra();
            addEdges();
        }

        /// The one topology that all cells share.
        static const Topology& get() {
            static const Topology shared;
            return shared;
        }

    private:
        /// Two vertices of the face f that differ in one coordinate span one edge of that face.
        bool isFaceEdge(int f, int i, int j) const {
            const int d = f % 3, bit = 4 >> d, upper = f < 3 ? bit : 0;
            const int change = i ^ j;
            return (i & bit) == upper && (j & bit) == upper
                   && (change == 1 || change == 2 || change == 4);
        }

        void addTetrahedra() {
            int count = 0;
            for (int f = 0; f < 6; ++f)
                for (int i = 0; i < 8; ++i)
                    for (int j = i + 1; j < 8; ++j)
                        if (isFaceEdge(f, i, j)) {
                            tetrahedra_m[count] = {0, 1 + f, 7 + i, 7 + j};
                            face_m[count++]     = f;
                        }
        }

        void addEdges() {
            int count = 0;
            for (auto& row : edgeOf_m)
                row.fill(-1);
            for (const auto& t : tetrahedra_m)
                for (int i = 0; i < 4; ++i)
                    for (int j = i + 1; j < 4; ++j)
                        if (edgeOf_m[t[i]][t[j]] < 0) {
                            edges_m[count]       = {t[i], t[j]};
                            edgeOf_m[t[i]][t[j]] = edgeOf_m[t[j]][t[i]] = count++;
                        }
        }
    };

    /** @brief The jump of the permittivity on one edge.
     * @details position_m is the distance from the first node over the length of the edge.
     * first_m and second_m are the values on the two sides of the jump.
     */
    struct Crossing {
        double position_m = 0.5, first_m = 0, second_m = 0;
        bool jump_m = false;

        double low() const { return std::min(first_m, second_m); }
        double high() const { return std::max(first_m, second_m); }
    };

    inline bool differs(double a, double b) {
        return std::abs(a - b) > JumpTolerance * std::min(a, b);
    }

    /** @brief Locate the jump between two points by bisection.
     * @details The question at each midpoint is whether its value is closer to the value at the
     * first or at the second end. A smooth change between the two bracketing points goes to zero
     * with their distance, a jump keeps its height. The search therefore separates the two without
     * a threshold on the size of a jump. A jump smaller than the smooth change over the edge can be
     * missed. Such a jump is of order h, so the interface error that it causes is of order h^2.
     */
    template <class Query>
    Crossing bisect(const Query& epsilon, const Point& p, const Point& q, double a, double b) {
        double low = 0, high = 1;
        const double middle = 0.5 * (a + b);
        const bool below    = a < middle;
        for (int step = 0; step < MaxHalvings && differs(a, b); ++step) {
            const double t = 0.5 * (low + high);
            if (t == low || t == high)
                break;
            const double value   = epsilon(Point{p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]),
                                               p[2] + t * (q[2] - p[2])});
            const bool first     = (value < middle) == below;
            (first ? low : high) = t;
            (first ? a : b)      = value;
        }
        return {0.5 * (low + high), a, b, differs(a, b)};
    }

    /// The four phases (true = upper) and the crossing positions t[i][j] from node i of a
    /// tetrahedron.
    struct PhaseCut {
        std::array<bool, 4> upper_m{};
        std::array<std::array<double, 4>, 4> t_m{};
        int count() const { return std::count(upper_m.begin(), upper_m.end(), true); }
    };

    /** @brief Volume fraction of the region of nodes i and j if k and l are in the other phase.
     * @details In barycentric coordinates the wedge between the two nodes and the four crossings
     * splits into three tetrahedra, whose volumes are 4 x 4 determinants. Four crossings of a
     * curved interface are not coplanar. The mean over the two ways to split keeps the symmetry in
     * k and l.
     */
    inline double wedgeVolume(const PhaseCut& cut, int i, int j, int k, int l) {
        const double a = cut.t_m[i][k], b = cut.t_m[i][l], c = cut.t_m[j][k], d = cut.t_m[j][l];
        const double one = a * b + a * d * (1 - b) + (1 - a) * c * d;
        const double two = a * b + b * c * (1 - a) + (1 - b) * c * d;
        return 0.5 * (one + two);
    }

    /// Volume fraction of the upper phase in one tetrahedron.
    inline double upperVolume(const PhaseCut& cut) {
        const int count = cut.count();
        if (count == 0 || count == 4)
            return count / 4;
        if (count == 2) {
            const int i =
                std::find(cut.upper_m.begin(), cut.upper_m.end(), true) - cut.upper_m.begin();
            const int j = cut.upper_m[3] ? 3 : (cut.upper_m[2] ? 2 : 1);
            const int k = i > 0 ? 0 : (j > 1 ? 1 : 2);
            return wedgeVolume(cut, i, j, k, 6 - i - j - k);
        }
        const bool lonePhase = count == 1;
        const int i =
            std::find(cut.upper_m.begin(), cut.upper_m.end(), lonePhase) - cut.upper_m.begin();
        double lone = 1;
        for (int j = 0; j < 4; ++j)
            lone *= j == i ? 1 : cut.t_m[i][j];
        return lonePhase ? lone : 1 - lone;
    }

    /// Area fraction of the upper phase in the triangle opposite to the given node.
    inline double upperArea(const PhaseCut& cut, int opposite) {
        const int count = cut.count() - (cut.upper_m[opposite] ? 1 : 0);
        if (count == 0 || count == 3)
            return count / 3;
        const bool lonePhase = count == 1;
        int i                = 0;
        while (i == opposite || cut.upper_m[i] != lonePhase)
            ++i;
        double lone = 1;
        for (int j = 0; j < 4; ++j)
            lone *= j == i || j == opposite ? 1 : cut.t_m[i][j];
        return lonePhase ? lone : 1 - lone;
    }

    /// Vector area of the triangle opposite to one node of a tetrahedron, pointing outward.
    inline Point outwardArea(const std::array<Point, 4>& p, int opposite) {
        const Point &a = p[(opposite + 1) % 4], &b = p[(opposite + 2) % 4],
                    &c = p[(opposite + 3) % 4];
        Point u, v, w;
        for (int d = 0; d < 3; ++d) {
            u[d] = b[d] - a[d];
            v[d] = c[d] - a[d];
            w[d] = a[d] - p[opposite][d];
        }
        Point n{0.5 * (u[1] * v[2] - u[2] * v[1]), 0.5 * (u[2] * v[0] - u[0] * v[2]),
                0.5 * (u[0] * v[1] - u[1] * v[0])};
        if (dot(n, w) < 0)
            for (double& value : n)
                value = -value;
        return n;
    }

    /// Fraction above zero of an interval of the given width around the value s.
    inline double fractionAbove(double s, double width) {
        if (!(width > 0))
            return s > 0 ? 1 : (s < 0 ? 0 : 0.5);
        return std::clamp(0.5 + s / width, 0., 1.);
    }

    /** @brief Mean of f over an interval around s, exact if f is a cubic between the breaks.
     * @details Two Gauss points per piece. An interval of width zero returns f(s), so the limit of
     * a vanishing component of the normal needs no special formula and loses no digits.
     */
    template <std::size_t N, class Function>
    double intervalMean(double s, double width, std::array<double, N> breaks, const Function& f) {
        const double first = s - 0.5 * width, last = s + 0.5 * width;
        if (!(last > first))
            return f(s);
        std::sort(breaks.begin(), breaks.end());
        double sum = 0, left = first;
        for (std::size_t piece = 0; piece <= N; ++piece) {
            const double right = piece < N ? std::clamp(breaks[piece], first, last) : last;
            const double half = 0.5 * (right - left), center = 0.5 * (right + left);
            if (half > 0)
                sum += half * (f(center - half / std::sqrt(3.)) + f(center + half / std::sqrt(3.)));
            left = right;
        }
        return sum / (last - first);
    }

    /// Fraction of a rectangle above a line: s at its center, a and b the changes across its sides.
    inline double areaAbove(double s, double a, double b) {
        a = std::abs(a);
        b = std::abs(b);
        if (a < b)
            std::swap(a, b);
        return intervalMean(s, b, std::array{-0.5 * a, 0.5 * a}, [a](double value) {
            return fractionAbove(value, a);
        });
    }

    /** @brief Fraction of a box above a plane: s at its center, steps the changes across its sides.
     * @details The value of the signed distance over the box is a sum of three independent uniform
     * variables of the given widths. This is the volume of a plane section of a unit cube of
     * [lehmann2022PiecewiseLinearInterface, section 2], with the components of the normal
     * multiplied by the cell widths (deduction for a rectangular cell).
     */
    inline double volumeAbove(double s, Point steps) {
        for (double& value : steps)
            value = std::abs(value);
        std::sort(steps.begin(), steps.end());
        const auto [c, b, a] = steps;
        return intervalMean(
            s, c, std::array{-0.5 * (a + b), -0.5 * (a - b), 0.5 * (a - b), 0.5 * (a + b)},
            [a, b](double value) {
                return areaAbove(value, a, b);
            });
    }

    /// Signed distance of the cell center from the plane that puts the given fraction above it.
    inline double distanceOfVolume(const Point& steps, double fraction) {
        double high = 0.5 * (std::abs(steps[0]) + std::abs(steps[1]) + std::abs(steps[2])),
               low  = -high;
        for (int step = 0; step < 60; ++step) {
            const double middle                                  = 0.5 * (low + high);
            (volumeAbove(middle, steps) < fraction ? low : high) = middle;
        }
        return 0.5 * (low + high);
    }

    /** @brief The two phases of one cut cell.
     * @details low_m and high_m are the limits of the permittivity on the two sides. normal_m
     * points into the upper phase and distance_m is positive if the cell center lies in it. The
     * measured fractions of the upper phase refer to the cell, its six faces and the six half links
     * from the center to the face centers. area_m is the vector area of the interface in units of
     * the cell volume, that is the mean of the gradient of the indicator of the upper phase.
     */
    struct CutCell {
        double low_m = 0, high_m = 0, distance_m = 0, volume_m = 0, coherence_m = 0;
        Point normal_m{}, area_m{};
        std::array<double, 6> face_m{}, halfLink_m{};

        double mean(double fraction) const { return low_m + (high_m - low_m) * fraction; }
    };

    /// What the point values say about one cell.
    enum class CellKind {
        Pure,
        Cut,
        Flagged
    };

    struct CellReading {
        CellKind kind_m = CellKind::Pure;
        CutCell cut_m{};
    };

    /** @brief Read one cell from point values.
     * @details See the member functions for the steps. The result depends on the position of the
     * cell and on the permittivity only, so every rank obtains the same bits for the same cell.
     */
    template <class Query>
    class CellReader {
    public:
        CellReader(const Query& epsilon, const Point& center, const Point& spacing,
                   double coherence)
            : epsilon_m(epsilon)
            , spacing_m(spacing)
            , coherence_m(coherence) {
            for (int n = 0; n < 15; ++n) {
                for (int d = 0; d < 3; ++d)
                    points_m[n][d] =
                        center[d] + (1 - NodeInset) * topology_m.nodes_m[n][d] * spacing[d];
                values_m[n] = epsilon(points_m[n]);
            }
        }

        /// Most cells of a large mesh end at the first test.
        CellReading read() {
            if (std::equal(values_m.begin() + 1, values_m.end(), values_m.begin()) || !findJumps())
                return {};
            CellReading result{CellKind::Flagged, {}};
            CutCell& cut = result.cut_m;
            if (!setLimits(cut))
                return result;
            measure(cut);
            const double length = std::sqrt(dot(cut.area_m, cut.area_m));
            if (!(cut.volume_m > 0 && cut.volume_m < 1 && cut.coherence_m > coherence_m))
                return result;
            Point steps;
            for (int d = 0; d < 3; ++d) {
                cut.normal_m[d] = cut.area_m[d] / length;
                steps[d]        = cut.normal_m[d] * spacing_m[d];
            }
            cut.distance_m = distanceOfVolume(steps, cut.volume_m);
            result.kind_m  = CellKind::Cut;
            return result;
        }

    private:
        bool findJumps() {
            bool any = false;
            for (int e = 0; e < 50; ++e) {
                const auto [i, j] = topology_m.edges_m[e];
                if (!differs(values_m[i], values_m[j]))
                    continue;
                crossings_m[e] =
                    bisect(epsilon_m, points_m[i], points_m[j], values_m[i], values_m[j]);
                any = any || crossings_m[e].jump_m;
            }
            return any;
        }

        /// Means of the one-sided limits; false if one jump does not fit the largest one.
        bool setLimits(CutCell& cut) const {
            const Crossing* largest = nullptr;
            int count               = 0;
            for (const auto& c : crossings_m) {
                if (!c.jump_m)
                    continue;
                if (!largest || c.high() * largest->low() > largest->high() * c.low())
                    largest = &c;
                cut.low_m += c.low();
                cut.high_m += c.high();
                ++count;
            }
            cut.low_m /= count;
            cut.high_m /= count;
            const double allowed = 0.5 * (largest->high() - largest->low());
            return std::all_of(crossings_m.begin(), crossings_m.end(), [&](const Crossing& c) {
                return !c.jump_m
                       || (std::abs(c.low() - largest->low()) <= allowed
                           && std::abs(c.high() - largest->high()) <= allowed);
            });
        }

        PhaseCut phaseCut(const std::array<int, 4>& nodes, double threshold) const {
            PhaseCut cut;
            for (int i = 0; i < 4; ++i) {
                cut.upper_m[i] = values_m[nodes[i]] > threshold;
                for (int j = 0; j < 4; ++j)
                    if (i != j)
                        cut.t_m[i][j] = position(nodes[i], nodes[j]);
            }
            return cut;
        }

        double position(int from, int to) const {
            const int e    = topology_m.edgeOf_m[from][to];
            const double t = crossings_m[e].jump_m ? crossings_m[e].position_m : 0.5;
            return topology_m.edges_m[e][0] == from ? t : 1 - t;
        }

        /** @brief Volume, face and half-link fractions and the vector area of the interface.
         * @details The upper region of a tetrahedron has a closed surface. By the divergence
         * theorem the vector area of the interface in it is the sum of the outward vector areas of
         * the upper parts of its four triangles.
         */
        void measure(CutCell& cut) const {
            const double threshold = 0.5 * (cut.low_m + cut.high_m);
            double sumOfLengths    = 0;
            for (int t = 0; t < 24; ++t) {
                const auto& nodes    = topology_m.tetrahedra_m[t];
                const PhaseCut phase = phaseCut(nodes, threshold);
                const Point area     = interfaceArea(nodes, phase);
                cut.volume_m += upperVolume(phase) / 24;
                cut.face_m[topology_m.face_m[t]] += upperArea(phase, 0) / 4;
                sumOfLengths += std::sqrt(dot(area, area));
                for (int d = 0; d < 3; ++d)
                    cut.area_m[d] += area[d];
            }
            cut.coherence_m =
                sumOfLengths > 0 ? std::sqrt(dot(cut.area_m, cut.area_m)) / sumOfLengths : 0;
            for (int f = 0; f < 6; ++f)
                cut.halfLink_m[f] = halfLink(f, threshold);
        }

        Point interfaceArea(const std::array<int, 4>& nodes, const PhaseCut& phase) const {
            Point sum{};
            const int count = phase.count();
            if (count == 0 || count == 4)
                return sum;
            std::array<Point, 4> corners;
            for (int i = 0; i < 4; ++i)
                for (int d = 0; d < 3; ++d)
                    corners[i][d] = topology_m.nodes_m[nodes[i]][d] * spacing_m[d];
            const double cellVolume = spacing_m[0] * spacing_m[1] * spacing_m[2];
            for (int i = 0; i < 4; ++i) {
                const Point outward = outwardArea(corners, i);
                const double share  = upperArea(phase, i) / cellVolume;
                for (int d = 0; d < 3; ++d)
                    sum[d] += share * outward[d];
            }
            return sum;
        }

        double halfLink(int f, double threshold) const {
            const bool center = values_m[0] > threshold, face = values_m[1 + f] > threshold;
            if (center == face)
                return center ? 1 : 0;
            const double t = position(0, 1 + f);
            return center ? t : 1 - t;
        }

        const Topology& topology_m = Topology::get();
        const Query& epsilon_m;
        Point spacing_m;
        double coherence_m;
        std::array<Point, 15> points_m{};
        std::array<double, 15> values_m{};
        std::array<Crossing, 50> crossings_m{};
    };
}  // namespace chdr::twocolor
