/** @file Cases.h
 * @brief Physical inputs to the periodic comparison. Only this adapter knows a shape.
 */
#pragma once

#include <cmath>
#include <fstream>
#include <nlohmann/json.hpp>

#include "core/source/RigidChargeAlongZ.h"
#include "experiments/interface_rules/TwoColorUpdate.h"

namespace chdr::twocolor {
    using Json = nlohmann::json;

    /// Scalar function sampled at arbitrary physical points by makeFactors.
    struct Medium {
        std::string kind;
        Point center, axes, angles;
        std::vector<std::array<double, 2>> vertices;
        double eps, radius, outer, shell, edge, left, right, width, halfY;
        std::array<double, 2> half;
        explicit Medium(const Json& input) {
            const auto& b = input.at("body");
            kind          = b.at("kind");
            eps           = input.at("eps");
            center        = b.value("center", Point{});
            axes          = b.value("semi_axes", Point{});
            angles        = b.value("euler_zyx_degrees", Point{b.value("angle_degrees", 0.), 0, 0});
            for (auto& t : angles)
                t *= Kokkos::numbers::pi / 180;
            vertices = b.value("vertices", decltype(vertices){});
            half     = b.value("half_size", decltype(half){});
            radius   = b.value("radius", 0.);
            outer    = b.value("outer_radius", 0.);
            shell    = b.value("shell_eps", 1.);
            edge     = b.value("edge_eps", eps);
            left     = b.value("left", 0.);
            right    = b.value("right", 0.);
            width    = b.value("width", 0.);
            halfY    = b.value("half_y", 0.);
        }
        bool inside(Point p) const {
            for (size_t i = 0; i < vertices.size(); ++i) {
                auto a = vertices[i], b = vertices[(i + 1) % vertices.size()];
                if ((b[0] - a[0]) * (p[1] - a[1]) < (b[1] - a[1]) * (p[0] - a[0]))
                    return false;
            }
            return true;
        }
        /// Apply the inverse z, y, x rotations in that order.
        Point relative(Point p) const {
            for (int d = 0; d < 3; ++d)
                p[d] -= center[d];
            for (int d = 0; d < 3; ++d) {
                const int a = (3 - d) % 3, b = (a + 1) % 3;
                double u = p[a], v = p[b], c = std::cos(angles[d]), s = std::sin(angles[d]);
                p[a] = c * u + s * v;
                p[b] = c * v - s * u;
            }
            return p;
        }
        double operator()(Point p) const {
            if (kind == "vacuum")
                return 1;
            if (kind == "slab")
                return left < p[0] && p[0] < right ? eps : 1;
            if (kind == "prism_xz")
                return std::abs(p[1] - center[1]) < halfY && inside({p[0], p[2], 0}) ? eps : 1;
            if (kind == "prism")
                return inside(p) ? eps : 1;
            const double x = p[0] - center[0], y = p[1] - center[1], z = p[2] - center[2];
            const double r = x * x + y * y;
            if (kind == "bump")
                return 1 + (eps - 1) * std::exp(-r / (2 * width * width));
            if (kind == "sphere")
                return r + z * z < radius * radius ? eps : 1;
            if (kind == "cylinder" || kind == "graded_cylinder" || kind == "coated_cylinder") {
                if (r >= radius * radius)
                    return r < outer * outer ? shell : 1;
                return eps + (edge - eps) * r / (radius * radius);
            }
            const auto q = relative(p);
            if (kind == "box")
                return std::abs(q[0]) < half[0] && std::abs(q[1]) < half[1] ? eps : 1;
            if (kind != "ellipsoid")
                throw std::invalid_argument("Unknown test body");
            double norm = 0;
            for (int d = 0; d < 3; ++d)
                norm += q[d] * q[d] / (axes[d] * axes[d]);
            return norm < 1 ? eps : 1;
        }
    };

    /// Grid metadata for the physical positions in the run file.
    Grid gridOf(const Json& input) {
        Grid grid{input.at("shape").get<Index>()};
        auto lengths = input.at("box").get<Point>();
        for (int j = 0; j < 3; ++j) {
            if (grid.shape_m[j] < 4 || grid.shape_m[j] % 2)
                throw std::invalid_argument("Need even periodic counts of at least four");
            grid.spacing_m[j] = lengths[j] / grid.shape_m[j];
            grid.first_m[j]   = -0.5 * lengths[j];
        }
        return grid;
    }

    /// Use actual neighbors from the IPPL layout, including across the periodic seam.
    Slab localSlab(material::Layout& layout) {
        const auto& domain = layout.getLocalNDIndex();
        Slab box{domain[0].first(),
                 int(domain[0].length()),
                 int(domain[1].length()),
                 int(domain[2].length()),
                 -1,
                 -1};
        const int n         = layout.getDomain()[0].length();
        const auto& domains = layout.getHostLocalDomains();
        for (int rank = 0; rank < ippl::Comm->size(); ++rank) {
            if (domains[rank][0].length() < Slab::PAD)
                throw std::invalid_argument("Each x slab needs four planes for setup");
            if ((domains[rank][0].last() + 1) % n == box.first)
                box.left = rank;
            if ((box.first + box.nx) % n == domains[rank][0].first())
                box.right = rank;
        }
        if (box.left < 0 || box.right < 0)
            throw std::runtime_error("Invalid slab neighbors");
        return box;
    }

    /// Use the exact same center values for the unchanged O1-VS constructor.
    struct StockInput {
        Kokkos::View<double*> values;
        int first, nx, ny, nz, global;
        KOKKOS_INLINE_FUNCTION double operator()(Site cell, material::Position, bool& mark) const {
            // MaterialOwner verifies its one-cell halo against the original sampler.
            int x = cell[0] - first;
            if (x < -1)
                x += global;
            if (x > nx)
                x -= global;
            int id         = ((x + 1) * ny + cell[1]) * nz + cell[2];
            const double e = values(id);
            mark           = e > 1;
            return e;
        }
    };

    /** @brief One longitudinal Gaussian with periodic copies.
     * @details The transverse cell amounts are time independent. Apply the
     * existing RigidChargeAlongZ to the remaining one-dimensional integral.
     * Three images suffice for the prescribed box and lengths of the runs.
     * The closest omitted tail lies more than ten widths from every sample.
     * See E28Bunch.h and E25.typ, Eq. (E25-amounts).
     */
    struct LineAmount {
        double center, sigma, period;
        KOKKOS_INLINE_FUNCTION static double share(double lo, double hi, double width) {
            const double s = 1 / (Kokkos::sqrt(2.) * width);
            return 0.5 * (Kokkos::erf(hi * s) - Kokkos::erf(lo * s));
        }
        KOKKOS_INLINE_FUNCTION double operator()(double x0, double x1, double y0, double y1,
                                                 double z0, double z1) const {
            double sum          = 0;
            const double origin = center + period * Kokkos::round((z0 - center) / period);
            for (int n = -1; n <= 1; ++n) {
                double c = origin + n * period;
                sum += share(z0 - c, z1 - c, sigma);
            }
            return (x1 - x0) * (y1 - y0) * sum;
        }
    };

    /** @brief The rigid E28 charge and a stationary compensator in the periodic box.
     * @details Multiply the crossing amounts by the prescribed quintic ramp
     * at each current time. Accumulate the charge from the backward difference
     * of these currents, starting at zero. After the ramp the charge is a
     * translating Gaussian plus a stationary distribution left at the start.
     * This makes zero histories compatible with Gauss's law and continuity
     * [christlieb2024GaugeConserving, Lemma 3.3]. A vacuum run with the
     * same start measures the contribution of starting the current.
     */
    struct Bunch {
        struct Column {
            int i, j;
            double density;
        };
        Kokkos::View<Column*> columns;
        Kokkos::View<double**> line;
        LineAmount model;
        double speed, rampLength;
        int nz;

        Bunch(const Json& source, const Grid& grid, const Slab& slab)
            : line("Longitudinal amounts", slab.nz, 2)
            , nz(slab.nz) {
            auto center        = source.at("center").get<Point>();
            const double sigma = source.at("sigma_perp"), charge = source.at("charge");
            const auto h = grid.spacing_m;
            model        = {center[2], source.at("sigma_z"), nz * h[2]};
            speed        = source.at("beta");
            rampLength   = source.at("ramp_length");
            std::vector<Column> cells;
            for (int i = 0; i < slab.nx; ++i)
                for (int j = 0; j < slab.ny; ++j) {
                    const auto p  = grid.center({slab.first + i, j, 0});
                    double weight = charge;
                    for (int d = 0; d < 2; ++d) {
                        double x = p[d] - center[d];
                        weight *= LineAmount::share(x - h[d] / 2, x + h[d] / 2, sigma) / h[d];
                    }
                    if (weight != 0)
                        cells.push_back({i + 1, j + 1, weight});
                }
            columns = upload(cells);
        }

        void write(Solver& solver) const {
            source::requireAmountContract(solver.levelContract());
            auto geom = source::rigidChargeGeometry(solver);
            const source::RigidChargeAlongZ<LineAmount> amounts(model, speed, geom);
            auto data       = solver.sourceField().getView();
            auto values     = line;
            auto points     = columns;
            const double dt = solver.getDt(), t = dt * solver.completedSolves();
            const double u     = std::min(1., speed * t / rampLength);
            const double drive = u * u * u * (10 - 15 * u + 6 * u * u);
            const int n        = nz;
            Kokkos::parallel_for(
                "Rigid charge amounts", n, KOKKOS_LAMBDA(int k) {
                    double z     = (k - n / 2) * geom.spacing_m[2];
                    values(k, 1) = drive * amounts(0, 0, z + 0.5 * geom.spacing_m[2], t, 3);
                });
            Kokkos::parallel_for(
                "Moving bunch", points.extent(0) * n, KOKKOS_LAMBDA(int id) {
                    const Column point = points(id / n);
                    const int k        = id % n;
                    auto& j            = data(point.i, point.j, k + 1);
                    j[3]               = point.density * values(k, 1);
                    const double back  = point.density * values(k == 0 ? n - 1 : k - 1, 1);
                    j[0] -= dt * (j[3] - back) / geom.spacing_m[2];
                });
        }
    };

    /// A sheet, a curl on the native lattice, or a charge-conserving longitudinal drive.
    struct Drive {
        struct Entry {
            int i, j, k;
            double x, y, div;
        };
        Kokkos::View<Entry*> entries;
        std::unique_ptr<Bunch> bunch;
        double time, width;

        /** @brief Backward curl of an edge potential. Its backward divergence vanishes.
         * @details [ryu2016potentialfdtd, Appendix A]. The grid edge parallel to z
         * lies half a cell above its scalar index along both x and y.
         */
        static double stream(Point p, Point center, Point box, double sigma, bool flat) {
            double r = 0;
            for (int d = 0; d < (flat ? 2 : 3); ++d) {
                double t = std::remainder(p[d] - center[d], box[d]);
                r += t * t;
            }
            return std::exp(-0.5 * r / (sigma * sigma));
        }

        Drive(const Json& input, const Grid& grid, const Slab& slab) {
            const auto& s = input.at("source");
            if (s.at("kind") == "bunch") {
                bunch = std::make_unique<Bunch>(s, grid, slab);
                return;
            }
            time      = s.at("pulse_center");
            width     = s.at("pulse_width");
            bool loop = s.at("kind") == "loop", flat = s.value("extruded", false);
            bool charged            = s.at("kind") == "longitudinal";
            auto center             = s.value("center", Point{s.value("center_x", 0.), 0., 0.});
            double w                = loop ? s.at("width") : s.at("half_width");
            const double transverse = s.value("transverse_width", 0.);
            auto box = input.at("box").get<Point>(), h = grid.spacing_m;
            auto profile = [&](double x) {
                double u = (x - center[0]) / w;
                return std::abs(u) < 1 ? std::pow(std::cos(Kokkos::numbers::pi * u / 2), 4) : 0.;
            };
            std::vector<Entry> local;
            for (int i = 0; i < slab.nx; ++i)
                for (int j = 0; j < slab.ny; ++j)
                    for (int k = 0; k < slab.nz; ++k) {
                        Point p = grid.center({i + slab.first, j, k});
                        Entry e{i + 1, j + 1, k + 1, 0., 0., 0.};
                        if (loop) {
                            p[0] += h[0] / 2;
                            p[1] += h[1] / 2;
                            const auto psi = [&](Point q) {
                                return stream(q, center, box, w, flat);
                            };
                            auto a = p, b = p;
                            a[0] -= h[0];
                            b[1] -= h[1];
                            e.x = (psi(p) - psi(b)) / h[1];
                            e.y = (psi(a) - psi(p)) / h[0];
                        } else if (charged) {
                            // Localize the current so that its radiated field reaches the body.
                            Point q{center[0], p[1], p[2]};
                            double g =
                                transverse > 0 ? stream(q, center, box, transverse, false) : 1;
                            e.x   = g * profile(p[0] + h[0] / 2);
                            e.div = (e.x - g * profile(p[0] - h[0] / 2)) / h[0];
                        } else
                            e.y = profile(p[0]);
                        if (std::abs(e.x) + std::abs(e.y) + std::abs(e.div) > 1e-24)
                            local.push_back(e);
                    }
            entries = upload(local);
        }

        void write(Solver& solver) const {
            if (bunch)
                return bunch->write(solver);
            double dt = solver.getDt(), t = solver.completedSolves() * dt;
            double u = (t - time) / width, amplitude = -u * std::exp(-0.5 * u * u);
            auto data = solver.sourceField().getView();
            auto list = entries;
            Kokkos::parallel_for(
                "Physical current", list.extent(0), KOKKOS_LAMBDA(int n) {
                    auto e  = list(n);
                    auto& j = data(e.i, e.j, e.k);
                    j[1]    = amplitude * e.x;
                    j[2]    = amplitude * e.y;
                    j[0] -= dt * amplitude * e.div;
                });
        }
    };
}  // namespace chdr::twocolor
