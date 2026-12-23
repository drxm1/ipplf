/** @file Receivers.h
 * @brief Local electric receiver contributions and a check of all final fields.
 */
#pragma once
#include "experiments/interface_rules/Cases.h"

namespace chdr::twocolor {
    struct Sample {
        int i, j, k;
        double weight;
    };

    /** @brief Smooth average at the native electric samples.
     * @details Accumulate partial sums in a fixed order on the device.
     * One scalar per receiver is reduced at setup for the normalization.
     * The rank files are added only after the program has exited.
     */
    struct Receiver {
        std::string name;
        int component;
        Kokkos::View<Sample*> list;
        Kokkos::View<double**> partial;
        static constexpr int LANES = 256;

        Receiver(const Json& record, const Grid& grid, const Slab& slab, int steps) {
            name               = record.at("name");
            component          = record.at("component").get<std::string>().at(1) - 'x';
            auto center        = record.at("center").get<Point>();
            const double sigma = record.at("width");
            if (!(sigma > 0 && component >= 0 && component < 3))
                throw std::invalid_argument("Invalid Gaussian detector");
            std::vector<double> w[3];
            for (int d = 0; d < 3; ++d)
                for (int i = 0; i < grid.shape_m[d]; ++i) {
                    const double h = grid.spacing_m[d];
                    double r       = grid.first_m[d] + (i + 0.5 * (d == component)) * h - center[d];
                    r              = std::remainder(r, grid.shape_m[d] * h) / sigma;
                    w[d].push_back(std::exp(-0.5 * r * r));
                }
            double total = 0;
            std::vector<Sample> samples;
            for (int i = 0; i < slab.nx; ++i)
                for (int j = 0; j < slab.ny; ++j) {
                    double xy = w[0][i + slab.first] * w[1][j];
                    if (xy < 1e-22)
                        continue;
                    for (int k = 0; k < slab.nz; ++k) {
                        double a = xy * w[2][k];
                        if (a < 1e-22)
                            continue;
                        total += a;
                        samples.push_back({i + 1, j + 1, k + 1, a});
                    }
                }
            MPI_Allreduce(MPI_IN_PLACE, &total, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
            if (!(total > 0))
                throw std::invalid_argument("Unresolved detector");
            for (auto& p : samples)
                p.weight /= total;
            list    = upload(samples);
            partial = Kokkos::View<double**>("Local receiver sums", LANES, steps);
        }

        void record(EMFieldsType& field, int step) const {
            auto e       = field.getView();
            auto samples = list;
            auto sums    = partial;
            const int d  = component;
            Kokkos::parallel_for(
                "Local detector", LANES, KOKKOS_LAMBDA(int lane) {
                    double sum = 0;
                    for (int q = lane; q < int(samples.extent(0)); q += LANES) {
                        auto p = samples(q);
                        sum += e(p.i, p.j, p.k)[d] * p.weight;
                    }
                    sums(lane, step) = sum;
                });
        }

        void save(Json& result) const {
            auto sums = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), partial);
            std::vector<double> trace(sums.extent(1));
            for (size_t t = 0; t < trace.size(); ++t) {
                for (int j = 0; j < LANES; ++j)
                    trace[t] += sums(j, t);
                if (!std::isfinite(trace[t]))
                    throw std::runtime_error("Nonfinite electric signal");
            }
            result["traces"][name] = trace;
        }
    };

    /// Sum per-sample hashes of the raw bits with their global component indices.
    template <int N, class FieldType>
    std::uint64_t fingerprint(FieldType& field, const Slab& slab) {
        auto v            = field.getView();
        std::uint64_t sum = 0;
        Kokkos::parallel_reduce(
            "Final field check", field.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, std::uint64_t& s) {
                std::uint64_t index = ((i - 1 + slab.first) * slab.ny + j - 1) * slab.nz + k - 1;
                for (int d = 0; d < N; ++d) {
                    auto bits = Kokkos::bit_cast<std::uint64_t>(v(i, j, k)[d]);
                    s += material::detail::hash(bits ^ material::detail::hash(N * index + d));
                }
            },
            sum);
        return sum;
    }
}  // namespace chdr::twocolor
