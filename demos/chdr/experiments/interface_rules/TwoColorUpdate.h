/** @file TwoColorUpdate.h
 * @brief Experimental periodic O1-VS update for a symmetric permittivity.
 * @details Chew's Eqs. (16) to (18) [chew2014generalizedgauge] with the
 * staggered differences of [ryu2016potentialfdtd, Appendix A]. Only the
 * pair of linear material maps and the scalar mass change.
 */
#pragma once

#include "core/solver/BoxSetup.h"
#include "experiments/interface_rules/Certificate.h"

namespace chdr::twocolor {
    using Solver       = solver::ChdrSolver<solver::StandardSolverPeriodic>;
    using Products     = ::Field<ippl::Vector<double, 9>, 3>;
    using Coefficients = Kokkos::View<double****>;
    using Site         = material::CellIndex;
    using Potential    = AJFourFieldsType::view_type;

    /// Copy a local list to the execution space once during setup.
    template <class T>
    Kokkos::View<T*> upload(const std::vector<T>& data) {
        Kokkos::View<T*> buffer("Prepared entries", data.size());
        auto host = Kokkos::create_mirror_view(buffer);
        std::copy(data.begin(), data.end(), host.data());
        Kokkos::deep_copy(buffer, host);
        return buffer;
    }

    /** @brief Three simultaneous products on the six electric samples of a cell.
     * @details Start the forward products at B and the inverse at its reciprocal.
     * Store the scaled directions \f$p=\sqrt{B}v,\ q=B^{-1/2}v\f$. The update
     * to the identity is \f$(\lambda-1)pq^T\f$ in the forward direction and
     * \f$(1/\lambda-1)qp^T\f$ in the inverse direction. These similarity
     * transforms absorb the last diagonal multiplication into each factor.
     */
    struct Block {
        int index[6];
        double p[6], q[6], direct, inverse;

        KOKKOS_INLINE_FUNCTION void apply(ippl::Vector<double, 9>* data) const {
            double a = 0, g = 0, b = 0;
            for (int d = 0; d < 6; ++d) {
                const auto& u = data[index[d]];
                const int j   = d % 3;
                a += q[d] * u[j];
                g += q[d] * u[3 + j];
                b += p[d] * u[6 + j];
            }
            for (int d = 0; d < 6; ++d) {
                auto& u     = data[index[d]];
                const int j = d % 3;
                u[j] += direct * p[d] * a;
                u[3 + j] += direct * p[d] * g;
                u[6 + j] += inverse * q[d] * b;
            }
        }
    };

    /** @brief Neighbor coordinates for the material products and scalar mass.
     * @details Use the periodic index directly on an undistributed axis. On x
     * a split layout uses one IPPL ghost layer on either side at each pass.
     */
    struct Geometry {
        Site count;
        bool split;
        ippl::Vector<double, 3> h;

        KOKKOS_INLINE_FUNCTION Site move(Site a, int d, int sign) const {
            a[d] += sign;
            if (d != 0 || !split) {
                if (a[d] < 1)
                    a[d] += count[d];
                else if (a[d] > count[d])
                    a[d] -= count[d];
            }
            return a;
        }
        Site site(int i) const {
            return Site(i / (count[1] * count[2]) - Slab::PAD + 1, i / count[2] % count[1] + 1,
                        i % count[2] + 1);
        }
    };

    /** @brief One time level and the material action in the potential equations.
     * @details The three columns contain \f$MA, M G\phi\f$ and
     * \f$M^{-1}(LA-G\,{\rm div} A+J)\f$. Here G is the forward gradient.
     * The histories use the native IPPL potential halos including their corners.
     */
    struct Kernel {
        Geometry grid;
        Coefficients mass;
        Products::view_type work;
        Potential current, previous, source, next;
        double dt;

        KOKKOS_INLINE_FUNCTION double divergence(Site s) const {
            double sum = 0;
            for (int j = 0; j < 3; ++j) {
                Site m = s;
                --m[j];
                sum += (current(s[0], s[1], s[2])[j + 1] - current(m[0], m[1], m[2])[j + 1])
                       / grid.h[j];
            }
            return sum;
        }

        KOKKOS_INLINE_FUNCTION double bracket(Site s, int j, double div) const {
            const auto value = current(s[0], s[1], s[2])[j + 1];
            double sum       = source(s[0], s[1], s[2])[j + 1];
            for (int d = 0; d < 3; ++d) {
                Site p = s, m = s;
                ++p[d];
                --m[d];
                sum += (current(p[0], p[1], p[2])[j + 1] - 2 * value
                        + current(m[0], m[1], m[2])[j + 1])
                       / (grid.h[d] * grid.h[d]);
            }
            ++s[j];
            return sum - (divergence(s) - div) / grid.h[j];
        }

        KOKKOS_INLINE_FUNCTION void prepare(int i, int j, int k) const {
            Site s(i, j, k);
            const auto a = current(i, j, k);
            auto& u      = work(i, j, k);
            double div   = divergence(s);
            for (int d = 0; d < 3; ++d) {
                Site p = s;
                ++p[d];
                const double b = mass(i, j, k, d);
                u[d]           = b * a[d + 1];
                u[d + 3]       = b * (current(p[0], p[1], p[2])[0] - a[0]) / grid.h[d];
                u[d + 6]       = bracket(s, d, div) / b;
            }
        }

        KOKKOS_INLINE_FUNCTION double weighted(Site s, int channel) const {
            double sum = 0;
            for (int d = 0; d < 3; ++d) {
                const Site m = grid.move(s, d, -1);
                sum += (work(s[0], s[1], s[2])[channel + d] - work(m[0], m[1], m[2])[channel + d])
                       / grid.h[d];
            }
            return sum / mass(s[0], s[1], s[2], 3);
        }

        /// A diagonal material needs no intermediate exchange. Read the original
        /// one-cell potential halo and the corresponding prepared face values.
        KOKKOS_INLINE_FUNCTION double diagonalDiv(Site s) const {
            double sum = 0;
            for (int d = 0; d < 3; ++d) {
                const auto m = grid.move(s, d, -1);
                sum += (mass(s[0], s[1], s[2], d) * current(s[0], s[1], s[2])[d + 1]
                        - mass(m[0], m[1], m[2], d) * current(m[0], m[1], m[2])[d + 1])
                       / grid.h[d];
            }
            return sum / mass(s[0], s[1], s[2], 3);
        }

        KOKKOS_INLINE_FUNCTION void diagonal(int i, int j, int k) const {
            const Site s(i, j, k);
            const auto a = current(i, j, k), old = previous(i, j, k);
            auto& out      = next(i, j, k);
            const double g = diagonalDiv(s), div = divergence(s);
            double scalar = 0;
            for (int d = 0; d < 3; ++d) {
                auto m = grid.move(s, d, -1), p = grid.move(s, d, 1);
                const double b    = mass(i, j, k, d);
                const double plus = b * (current(p[0], p[1], p[2])[0] - a[0]) / grid.h[d];
                const double minus =
                    mass(m[0], m[1], m[2], d) * (a[0] - current(m[0], m[1], m[2])[0]) / grid.h[d];
                scalar += (plus - minus) / grid.h[d];
                const double grad = (diagonalDiv(p) - g) / grid.h[d];
                out[d + 1] = 2 * a[d + 1] - old[d + 1] + dt * dt * (bracket(s, d, div) / b + grad);
            }
            const double chi = mass(i, j, k, 3);
            out[0] = 2 * a[0] - old[0] + dt * dt * (scalar / chi + source(i, j, k)[0] / chi);
        }

        KOKKOS_INLINE_FUNCTION void advance(int i, int j, int k) const {
            const Site s(i, j, k);
            const auto now = current(i, j, k), old = previous(i, j, k);
            auto& out        = next(i, j, k);
            const double g   = weighted(s, 0);
            const double rho = source(i, j, k)[0] / mass(i, j, k, 3);
            out[0]           = 2 * now[0] - old[0] + dt * dt * (weighted(s, 3) + rho);
            for (int d = 0; d < 3; ++d) {
                const double gradient = (weighted(grid.move(s, d, 1), 0) - g) / grid.h[d];
                out[d + 1] =
                    2 * now[d + 1] - old[d + 1] + dt * dt * (work(i, j, k)[6 + d] + gradient);
            }
        }
    };

    /** @brief Exchange only the product components needed across an x partition.
     * @details For each crossing block the owner of the negative x sample sends
     * that triple. The opposite rank sends the other five. Both apply the same
     * block locally. The last exchange supplies the two backward divergences at
     * the lower boundary, and the forward sample of the weighted divergence at
     * the upper boundary. No communication is needed on y or z.
     */
    struct ProductHalo {
        struct Address {
            int cell, component;
        };
        using List   = Kokkos::View<Address*>;
        using Buffer = Kokkos::View<double*>;
        List from[2], to[2];
        Buffer send[2], receive[2];
        int neighbor[2]{};

        void set(int side, int rank, const std::vector<Address>& outgoing,
                 const std::vector<Address>& incoming) {
            neighbor[side] = rank;
            from[side]     = upload(outgoing);
            to[side]       = upload(incoming);
            send[side]     = Buffer("Outgoing face samples", outgoing.size());
            receive[side]  = Buffer("Incoming face samples", incoming.size());
        }

        void exchange(ippl::Vector<double, 9>* data) const {
            MPI_Request requests[2];
            int n = 0;
            for (int side = 0; side < 2; ++side) {
                auto values = send[side];
                auto slots  = from[side];
                if (!slots.extent(0))
                    continue;
                Kokkos::parallel_for(
                    "Pack product", slots.extent(0), KOKKOS_LAMBDA(int i) {
                        auto at   = slots(i);
                        values(i) = data[at.cell][at.component];
                    });
                Kokkos::fence();
                MPI_Isend(values.data(), values.size() * sizeof(double), MPI_BYTE, neighbor[side],
                          431 + side, MPI_COMM_WORLD, &requests[n++]);
            }
            for (int side = 0; side < 2; ++side) {
                auto values = receive[side];
                auto slots  = to[side];
                if (!slots.extent(0))
                    continue;
                MPI_Recv(values.data(), values.size() * sizeof(double), MPI_BYTE, neighbor[side],
                         432 - side, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
                Kokkos::parallel_for(
                    "Unpack product", slots.extent(0), KOKKOS_LAMBDA(int i) {
                        auto at                     = slots(i);
                        data[at.cell][at.component] = values(i);
                    });
            }
            if (n)
                MPI_Waitall(n, requests, MPI_STATUSES_IGNORE);
        }
    };

    /// Store only nonidentity factors. The rank containing the shared positive
    /// x face also needs the block centered on the first cell of its right neighbor.
    class TwoColorUpdate final : public solver::MaterialUpdate {
    public:
        TwoColorUpdate(AJFourFieldsType& prototype, const Certificate& test)
            : limit_m(test.limit())
            , grid_m{Site(test.rows.box.nx, test.rows.box.ny, test.rows.box.nz),
                     ippl::Comm->size() > 1, prototype.get_mesh().getMeshSpacing()} {
            if (test.rows.method == Method::Symmetric)
                work_m.initialize(prototype.get_mesh(), prototype.getLayout());
            local_m = test.rows.box;
            loadMass(test);
            if (test.rows.method == Method::Symmetric)
                loadBlocks(test.rows);
            coupled_m = maximum(blockCount()) > 0;
            if (grid_m.split && coupled_m) {
                loadDivergence(test.rows.box);
                loadHalo(test.rows, true, blackHalo_m);
                loadHalo(test.rows, false, whiteHalo_m);
            }
        }

        double maxStableTimeStep(const ippl::Vector<double, 3>&) const override { return limit_m; }

        void advance(solver::MaterialStepContext& context) override {
            auto kernel = Kernel{grid_m,
                                 mass_m,
                                 work_m.getView(),
                                 context.current().getView(),
                                 context.previous().getView(),
                                 context.source().getView(),
                                 context.next().getView(),
                                 context.dt()};
            auto policy = context.current().getFieldRangePolicy();
            if (!coupled_m) {
                Kokkos::parallel_for(
                    "Projected diagonal", policy,
                    KOKKOS_LAMBDA(int i, int j, int k) { kernel.diagonal(i, j, k); });
                context.finishStep();
                return;
            }
            Kokkos::parallel_for(
                "Three diagonal products", policy,
                KOKKOS_LAMBDA(int i, int j, int k) { kernel.prepare(i, j, k); });
            products();
            Kokkos::parallel_for(
                "Chew potentials", policy,
                KOKKOS_LAMBDA(int i, int j, int k) { kernel.advance(i, j, k); });
            context.finishStep();
        }

        /// Apply M to A and E after solve(), before loading the next source.
        /// This keeps charge and E at the same half step [christlieb2024GaugeConserving].
        void constraints(Solver& solver, Kokkos::View<double*> residuals) {
            if (!coupled_m && !diagnostics_m) {
                work_m.initialize(solver.A_n.get_mesh(), solver.A_n.getLayout());
                if (grid_m.split)
                    loadDivergence(local_m);
                diagnostics_m = true;
            }
            const auto a = solver.A_n.getView(), old = solver.A_nm1.getView();
            const auto e    = solver.electricField().getView();
            const auto jn   = solver.sourceField().getView();
            const auto w    = work_m.getView();
            const auto mass = mass_m;
            const double dt = solver.getDt();
            auto policy     = solver.A_n.getFieldRangePolicy();
            Kokkos::parallel_for(
                "A and E for diagnostics", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                    for (int d = 0; d < 3; ++d) {
                        w(i, j, k)[d]     = mass(i, j, k, d) * a(i, j, k)[d + 1];
                        w(i, j, k)[3 + d] = mass(i, j, k, d) * e(i, j, k)[d];
                        w(i, j, k)[6 + d] = 0;
                    }
                });
            products();
            const Kernel op{grid_m, mass, w, a, old, jn, {}, dt};
            Kokkos::parallel_for(
                "Gauge and Gauss defects", policy, KOKKOS_LAMBDA(int i, int j, int k) {
                    const Site s(i, j, k);
                    double chi = mass(i, j, k, 3);
                    double g   = chi * op.weighted(s, 0);
                    double r   = g + chi * (a(i, j, k)[0] - old(i, j, k)[0]) / dt;
                    double rho = jn(i, j, k)[0], div = chi * op.weighted(s, 3);
                    Kokkos::atomic_max(&residuals(0), Kokkos::abs(r));
                    Kokkos::atomic_max(&residuals(1), Kokkos::abs(div - rho));
                    Kokkos::atomic_max(&residuals(2), Kokkos::abs(g));
                    Kokkos::atomic_max(&residuals(3), Kokkos::abs(rho));
                });
        }

        size_t blockCount() const { return black_m.extent(0) + white_m.extent(0); }

    private:
        double limit_m;
        Geometry grid_m;
        Coefficients mass_m;
        Products work_m;
        Kokkos::View<Block*> black_m, white_m;
        ProductHalo blackHalo_m, whiteHalo_m, divergenceHalo_m;
        bool coupled_m = false, diagnostics_m = false;
        Slab local_m{};

        void loadHalo(const Rows& rows, bool black, ProductHalo& halo) {
            const auto& box = rows.box;
            for (int side = 0; side < 2; ++side) {
                std::vector<ProductHalo::Address> out, in;
                const int first = side ? box.end() : box.begin();
                for (int i = first; i < first + box.area(); ++i) {
                    const auto& cell = rows.cells[i];
                    if (box.black(i) != black || cell.eigen == 1 || cell.direction[3] == 0)
                        continue;
                    const Block b = block(rows, i);
                    for (int d = 0; d < 6; ++d)
                        for (int c = 0; c < 3; ++c)
                            ((d == 3) == bool(side) ? out : in)
                                .push_back({b.index[d], 3 * c + d % 3});
                }
                halo.set(side, side ? box.right : box.left, out, in);
            }
        }

        void loadDivergence(const Slab& box) {
            auto w = work_m.getView();
            for (int side = 0; side < 2; ++side) {
                std::vector<ProductHalo::Address> out, in;
                for (int j = 1; j <= box.ny; ++j)
                    for (int k = 1; k <= box.nz; ++k) {
                        int yz    = j * w.stride(1) + k * w.stride(2);
                        int i     = yz + (side ? box.nx : 1) * w.stride(0);
                        int ghost = yz + (side ? box.nx + 1 : 0) * w.stride(0);
                        for (int d = 0; d < 3; ++d) {
                            if (!side || d < 2)
                                out.push_back({i, side ? 3 * d : d});
                            if (side || d < 2)
                                in.push_back({ghost, side ? d : 3 * d});
                        }
                    }
                divergenceHalo_m.set(side, side ? box.right : box.left, out, in);
            }
        }

        void loadMass(const Certificate& test) {
            const auto& box = test.rows.box;
            mass_m          = Coefficients("B and chi", box.nx + 2, box.ny + 2, box.nz + 2, 4);
            auto host       = Kokkos::create_mirror_view(mass_m);
            for (int i = box.begin() - box.area(); i < box.end() + box.area(); ++i) {
                const auto s = grid_m.site(i);
                for (int j = 0; j < 3; ++j)
                    host(s[0], s[1], s[2], j) = test.rows.base(3 * i + j);
                host(s[0], s[1], s[2], 3) = test.chi[i];
            }
            Kokkos::deep_copy(mass_m, host);
        }

        Block block(const Rows& rows, int i) const {
            const auto& f     = rows.cells[i];
            const Site center = grid_m.site(i);
            const auto w      = work_m.getView();
            Block result{};
            result.direct  = f.eigen - 1;
            result.inverse = 1 / f.eigen - 1;
            for (int d = 0; d < 6; ++d) {
                const auto s    = d < 3 ? center : grid_m.move(center, d - 3, -1);
                const double b  = std::sqrt(rows.base(rows.box.face(i, d)));
                result.p[d]     = b * f.direction[d];
                result.q[d]     = f.direction[d] / b;
                result.index[d] = s[0] * w.stride(0) + s[1] * w.stride(1) + s[2] * w.stride(2);
            }
            return result;
        }

        void loadBlocks(const Rows& rows) {
            std::vector<Block> black, white;
            const auto& box = rows.box;
            for (int i = box.begin(); i < box.end() + (grid_m.split ? box.area() : 0); ++i)
                if (rows.cells[i].eigen != 1)
                    (box.black(i) ? black : white).push_back(block(rows, i));
            black_m = upload(black);
            white_m = upload(white);
        }

    public:
        /// Every color is disjoint, including when a block straddles two ranks.
        void pass(Kokkos::View<Block*> blocks, const ProductHalo& halo) {
            auto data = work_m.getView().data();
            if (grid_m.split)
                halo.exchange(data);
            Kokkos::parallel_for(
                "Six electric samples", blocks.extent(0),
                KOKKOS_LAMBDA(int k) { blocks(k).apply(data); });
        }

        void products() {
            if (coupled_m) {
                pass(black_m, blackHalo_m);
                pass(white_m, whiteHalo_m);
                pass(black_m, blackHalo_m);
            }
            if (grid_m.split)
                divergenceHalo_m.exchange(work_m.getView().data());
        }
    };
}  // namespace chdr::twocolor
