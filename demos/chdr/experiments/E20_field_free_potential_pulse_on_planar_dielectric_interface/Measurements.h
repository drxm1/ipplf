/** @file Measurements.h
 * @brief Owned-cell reductions for the three measurements of E20.typ.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <Kokkos_MathematicalFunctions.hpp>
#include <array>
#include <cstdint>
#include <mpi.h>
#include <stdexcept>

#include "core/material/MaterialOwner.h"
#include "core/solver/operators/StaggeredOperators.h"
#include "experiments/E16E17_normal_incidence_on_planar_dielectric_interface/E16E17Measurements.h"
#include "experiments/E20_field_free_potential_pulse_on_planar_dielectric_interface/Setup.h"

namespace chdr::experiments::e20 {
    namespace measurementDetail {
        /** @brief Select the stored scalar potential at the reconstructed electric-field time.
         * @details Matching the two LevelContract labels selects the previous scalar slot
         * for R2. This is the temporal placement used by staggeredDetail::electricAt,
         * derived from [christlieb2024GaugeConserving, section 3.1,
         * proof of Theorem 3.5, p. 8]. A convention without a matching scalar slot fails
         * before the reduction, so the denominator cannot silently acquire another time.
         */
        inline AJFourFieldsType::view_type::const_type reconstructionPotential(Solver& state) {
            const double fieldTime = state.labelTime(Quantity::Electric, 0);
            if (state.labelTime(Quantity::Phi, 0) == fieldTime)
                return state.A_n.getView();
            if (state.labelTime(Quantity::Phi, -1) == fieldTime)
                return state.A_nm1.getView();
            throw std::invalid_argument("E20 electric field has no matching scalar history slot");
        }
    }  // namespace measurementDetail

    /** @brief Measure the two squared sums and magnetic maximum of E20.meas01.
     * @return Electric squared sum, longitudinal scalar-gradient squared sum,
     * and largest absolute R2 magnetic component, in that order.
     * @details The gradient uses the scalar slot selected by LevelContract and the same
     * adjacent-sample operator as electricAt. Its orientation follows the electric
     * component's position relative to the scalar sample
     * [ryu2016potentialfdtd, Appendix A, Eqs. (19)-(22)]. All three electric components
     * enter the first sum. Every magnetic component is a sample at its own edge position.
     * Only owned cells enter the reductions, including the cells adjoining the material
     * face. Kokkos reduces on the field execution space, then MPI combines the scalar
     * sums and maximum over every rank.
     * @pre The fields have been reconstructed and the potential halos are synchronized.
     */
    inline std::array<double, 3> measureFieldCancellation(Solver& state) {
        const auto electric  = state.electricField().getView();
        const auto magnetic  = state.magneticField().getView();
        const auto potential = measurementDetail::reconstructionPotential(state);
        const double hz      = state.A_n.get_mesh().getMeshSpacing()[2];
        const auto contract  = state.levelContract();
        const bool forward   = contract.positionOffset(Quantity::Electric, 2)[2]
                             > contract.positionOffset(Quantity::Phi, 0)[2];
        std::array<double, 2> sums{};
        double maximum          = 0;
        std::uint64_t nonfinite = 0;
        Kokkos::parallel_reduce(
            "E20 field cancellation", state.A_n.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& electricSquare, double& gradientSquare,
                          double& largest, std::uint64_t& invalid) {
                const double gradient = solver::staggeredDifference(
                    solver::Component{potential, 0u}, i, j, k, 2, hz, forward);
                if (Kokkos::isfinite(gradient))
                    gradientSquare += gradient * gradient;
                else
                    ++invalid;
                for (unsigned component = 0; component < 3; ++component) {
                    const double e = electric(i, j, k)[component];
                    const double b = magnetic(i, j, k)[component];
                    if (!Kokkos::isfinite(e) || !Kokkos::isfinite(b)) {
                        ++invalid;
                        continue;
                    }
                    electricSquare += e * e;
                    largest = Kokkos::max(largest, Kokkos::abs(b));
                }
            },
            sums[0], sums[1], Kokkos::Max<double>(maximum), nonfinite);
        MPI_Allreduce(MPI_IN_PLACE, &maximum, 1, MPI_DOUBLE, MPI_MAX, state.A_n.getLayout().comm);
        sums = e16e17::measurementDetail::globalSums(sums, nonfinite, state.A_n.getLayout().comm);
        return {sums[0], sums[1], maximum};
    }

    /** @brief Measure the current-slot scalar sums on both sides in E20.meas02.
     * @details E20.typ specifies the weight as the square of the cell permittivity.
     * The material owner supplies that cell value, including next to the dielectric
     * interface. Side membership follows the storing cell center, as in E16.typ.
     * The current scalar slot and its LevelContract time also supply E20.meas03.
     * Every owned scalar sample contributes once and MPI combines both sums.
     */
    inline std::array<double, 2> measureSidePhiWeightedSums(Solver& state,
                                                            const material::MaterialOwner& material,
                                                            double interfaceZ) {
        const auto potential = state.A_n.getView();
        const auto epsilon   = material.epsilon();
        const double hz      = state.A_n.get_mesh().getMeshSpacing()[2];
        const double originZ = state.A_n.get_mesh().getOrigin()[2];
        const int firstZ     = state.A_n.getLayout().getLocalNDIndex()[2].first();
        const int ghost      = state.A_n.getNghost();
        std::array<double, 2> sums{};
        std::uint64_t nonfinite = 0;
        Kokkos::parallel_reduce(
            "E20 weighted scalar sums", state.A_n.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& side1, double& side2,
                          std::uint64_t& invalid) {
                const double phi          = potential(i, j, k)[0];
                const double permittivity = epsilon(i, j, k);
                if (!Kokkos::isfinite(phi) || !Kokkos::isfinite(permittivity)) {
                    ++invalid;
                    return;
                }
                const double weighted = permittivity * permittivity * phi * phi;
                const double centerZ  = originZ + (k + firstZ - ghost + 0.5) * hz;
                if (centerZ < interfaceZ)
                    side1 += weighted;
                else
                    side2 += weighted;
            },
            sums[0], sums[1], nonfinite);
        return e16e17::measurementDetail::globalSums(sums, nonfinite, state.A_n.getLayout().comm);
    }

    /** @brief Measure current scalar error and reference sums for E20.meas03.
     * @return Error side 1, reference side 1, error side 2, reference side 2.
     * @details The exact scalar potential is sampled at the current scalar slot's
     * LevelContract position and time. Comparing samples at matching coordinates follows
     * [salari2000CodeVerificationMms, section 4.1]. E20.typ restricts each sum to the
     * storing cells on one side. A zero reference sum on the initially empty side is
     * saved directly. The analysis forms ratios only where its denominator is nonzero.
     * All sums use owned samples and are reduced over the complete MPI communicator.
     */
    inline std::array<double, 4> measureSidePhiErrorSums(Solver& state, const Reference& reference,
                                                         long long completedSteps) {
        const auto potential = state.A_n.getView();
        const double hz      = state.A_n.get_mesh().getMeshSpacing()[2];
        const double originZ = state.A_n.get_mesh().getOrigin()[2];
        const int firstZ     = state.A_n.getLayout().getLocalNDIndex()[2].first();
        const int ghost      = state.A_n.getNghost();
        const double offsetZ = state.levelContract().positionOffset(Quantity::Phi, 0)[2];
        const double time    = state.labelTime(Quantity::Phi, completedSteps);
        std::array<double, 4> sums{};
        std::uint64_t nonfinite = 0;
        Kokkos::parallel_reduce(
            "E20 scalar errors", state.A_n.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& error1, double& reference1, double& error2,
                          double& reference2, std::uint64_t& invalid) {
                const double centerZ    = originZ + (k + firstZ - ghost + 0.5) * hz;
                const double exact      = reference.phi(centerZ + offsetZ * hz, time);
                const double value      = potential(i, j, k)[0];
                const double difference = value - exact;
                if (!Kokkos::isfinite(value) || !Kokkos::isfinite(exact)
                    || !Kokkos::isfinite(difference)) {
                    ++invalid;
                    return;
                }
                if (centerZ < reference.zf_m) {
                    error1 += difference * difference;
                    reference1 += exact * exact;
                } else {
                    error2 += difference * difference;
                    reference2 += exact * exact;
                }
            },
            sums[0], sums[1], sums[2], sums[3], nonfinite);
        return e16e17::measurementDetail::globalSums(sums, nonfinite, state.A_n.getLayout().comm);
    }
}  // namespace chdr::experiments::e20
