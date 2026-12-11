/** @file E24Slice.h
 * @brief The slice of E24.typ, section "Additional output for a video": three energy
 * densities on the cell layer \f$j_0 = N_y/2\f$ at every frame.
 * @details For each cell \f$\mathbf i = (i, j_0, k)\f$ of the layer the densities are
 * \f$u_{\mathbf i} = \frac12\sum_c(E_c^2 + B_c^2)\f$ with every component at its own place
 * (Eq. (E24-slice-density)), for the numerical field, for its difference from the steady state
 * of the mesh and for its difference from the continuum field. Each rank computes its owned
 * part of the layer, MPI sums the parts on rank zero, and rank zero appends the frame to
 * slice.bin in the order [frame][density][k][i], little-endian.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <bit>
#include <fstream>
#include <mpi.h>
#include <string>
#include <vector>

#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Output.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Start.h"

namespace chdr::experiments::e24 {
    static_assert(std::endian::native == std::endian::little,
                  "slice.bin is written as little-endian doubles");

    /// The three densities of a frame and the density of the continuum field.
    struct SliceDensities {
        Kokkos::View<double***> densities_m;  // (density, k, i)
        Kokkos::View<double**> reference_m;   // (k, i)
    };

    namespace sliceDetail {
        /** @brief Add one component of the layer to the densities.
         * @details The terms are \f$\frac12F^2\f$, \f$\frac12(F-F^\mathrm M)^2\f$,
         * \f$\frac12(F-F^\mathrm{ref})^2\f$, and \f$\frac12(F^\mathrm{ref})^2\f$ for the peak.
         */
        template <class MeshSamples, class ContinuumSamples>
        void addComponent(SliceDensities& slice, EMFieldsType& field, unsigned component,
                          int layerView, MeshSamples mesh, ContinuumSamples continuum) {
            const auto view = field.getView();
            const int g     = field.getNghost();
            auto d          = slice.densities_m;
            auto r          = slice.reference_m;
            const int nk = d.extent(1), ni = d.extent(2);
            Kokkos::parallel_for(
                "E24 slice densities", Kokkos::MDRangePolicy<Kokkos::Rank<2>>({0, 0}, {nk, ni}),
                KOKKOS_LAMBDA(int k, int i) {
                    const double value = view(i + g, layerView, k + g)[component];
                    const double m = mesh(i, 0, k), c = continuum(i, 0, k);
                    d(0, k, i) += 0.5 * value * value;
                    d(1, k, i) += 0.5 * (value - m) * (value - m);
                    d(2, k, i) += 0.5 * (value - c) * (value - c);
                    r(k, i) += 0.5 * c * c;
                });
        }

        /// Zero samples, for \f$B_z\f$, which is zero in both sums.
        struct Zero {
            KOKKOS_INLINE_FUNCTION double operator()(int, int, int) const { return 0.0; }
        };

        /// The largest density of the continuum field on the layer, over all ranks.
        inline double largest(const Kokkos::View<double**>& reference, Solver& solver) {
            double peak  = 0.0;
            const int ni = reference.extent(1);
            Kokkos::parallel_reduce(
                "E24 slice peak", reference.extent(0) * ni,
                KOKKOS_LAMBDA(int n, double& partial) {
                    partial = Kokkos::max(partial, reference(n / ni, n % ni));
                },
                Kokkos::Max<double>(peak));
            MPI_Allreduce(MPI_IN_PLACE, &peak, 1, MPI_DOUBLE, MPI_MAX, solver.A_n.getLayout().comm);
            return peak;
        }
    }  // namespace sliceDetail

    /** @brief Compute the frames and write slice.bin and slice_frames.csv.
     * @details All ranks call sample() at the same steps. A failure of rank zero to write is
     * broadcast before any rank continues.
     */
    class Slice {
    public:
        Slice(Solver& solver, const PlaneWaveSolution& meshState,
              const PlaneWaveSolution& continuum, const std::string& directory)
            : meshState_m(meshState)
            , continuum_m(continuum)
            , communicator_m(solver.A_n.getLayout().comm) {
            const auto domain = solver.A_n.getLayout().getDomain();
            layer_m           = static_cast<int>(domain[1].length()) / 2;
            cells_m = {static_cast<int>(domain[0].length()), static_cast<int>(domain[2].length())};
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    data_m.exceptions(std::ios::failbit | std::ios::badbit);
                    data_m.open(std::filesystem::path(directory) / "slice.bin", std::ios::binary);
                    e18e19::outputDetail::openCsv(frames_m, directory, "slice_frames.csv",
                                                  "frame,step,time");
                },
                "E24");
        }

        int layer() const { return layer_m; }
        int frameCount() const { return frameCount_m; }
        double peakReferenceDensity() const { return peak_m; }

        /// The frame of the current state.
        void sample(Solver& solver) {
            auto slice = densities(solver);
            if (frameCount_m == 0)
                peak_m = sliceDetail::largest(slice.reference_m, solver);
            const auto frame     = gather(slice, solver);
            const long long step = solver.completedSolves();
            const double time    = solver.labelTime(Quantity::Electric, step);
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    data_m.write(reinterpret_cast<const char*>(frame.data()),
                                 frame.size() * sizeof(double));
                    frames_m << frameCount_m << ',' << step << ',' << time << '\n';
                },
                "E24");
            ++frameCount_m;
        }

        /// Close both files on rank zero.
        void finish() {
            e18e19::outputDetail::onRoot(
                communicator_m,
                [&] {
                    data_m.close();
                    frames_m.close();
                },
                "E24");
        }

    private:
        /// The densities of the owned part of the layer.
        SliceDensities densities(Solver& solver) {
            const auto owned = ownedBox(solver.A_n);
            IndexBox box     = owned;
            box.first_m[1]   = layer_m;
            box.count_m[1]   = 1;
            SliceDensities slice{
                Kokkos::View<double***>("E24 slice", 3, owned.count_m[2], owned.count_m[0]),
                Kokkos::View<double**>("E24 slice reference", owned.count_m[2], owned.count_m[0])};
            const int layerView = layer_m - owned.first_m[1] + solver.A_n.getNghost();
            for (auto quantity : FIELD_QUANTITIES) {
                const auto [place, component] = samplePlace(quantity);
                auto& field                   = fieldOf(solver, place);
                const double time             = solver.labelTime(place, solver.completedSolves());
                sliceDetail::addComponent(
                    slice, field, component, layerView,
                    sampleBox(field, box, meshState_m, quantity, solver.levelContract(), time),
                    sampleBox(field, box, continuum_m, quantity, solver.levelContract(), time));
            }
            sliceDetail::addComponent(slice, solver.magneticField(), 2, layerView,
                                      sliceDetail::Zero{}, sliceDetail::Zero{});
            Kokkos::fence();
            return slice;
        }

        /// The whole frame on rank zero, in the order [density][k][i].
        std::vector<double> gather(const SliceDensities& slice, Solver& solver) const {
            const auto host =
                Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, slice.densities_m);
            const int firstZ        = ownedBox(solver.A_n).first_m[2];
            const std::size_t plane = static_cast<std::size_t>(cells_m[0]) * cells_m[1];
            std::vector<double> local(3 * plane, 0.0), frame(3 * plane, 0.0);
            for (std::size_t d = 0; d < 3; ++d)
                for (std::size_t k = 0; k < host.extent(1); ++k)
                    for (std::size_t i = 0; i < host.extent(2); ++i)
                        local[d * plane + (firstZ + k) * cells_m[0] + i] = host(d, k, i);
            MPI_Reduce(local.data(), frame.data(), local.size(), MPI_DOUBLE, MPI_SUM, 0,
                       communicator_m);
            return frame;
        }

        PlaneWaveSolution meshState_m, continuum_m;
        MPI_Comm communicator_m;
        std::ofstream data_m, frames_m;
        int layer_m = 0, frameCount_m = 0;
        std::array<int, 2> cells_m{};  // N_x and N_z
        double peak_m = 0.0;
    };
}  // namespace chdr::experiments::e24
