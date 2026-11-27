/** @file E21Measurements.h
 * @brief Compare the R2 fields of the two boxes and measure the remaining field energy.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <Kokkos_MathematicalFunctions.hpp>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "opt-in/diagnostics/AlignedFieldEnergy.h"

namespace chdr::experiments::e21 {
    /// One value for each storing cell in the positive central z layer of the small box.
    using DifferenceMap = Kokkos::View<double**, EMFieldsType::view_type::device_type>;

    /// Energies of E21.meas01 and E21.meas03, with the reference density for E21.meas02.
    struct ComparisonMeasurement {
        std::array<double, 2> difference_m{}, small_m{}, reference_m{};
        double peakReferenceDensity_m = 0;
    };

    namespace measurementDetail {
        /// Use the positive-face permittivities cached by the O1VS update, as in E19.meas02.
        inline Kokkos::Array<material::ScalarFieldConstView, 3> permittivities(
            const material::MaterialOwner& owner) {
            return {owner.derive(material::HarmonicFace<0>{}),
                    owner.derive(material::HarmonicFace<1>{}),
                    owner.derive(material::HarmonicFace<2>{})};
        }

        /// A common index offset requires one rank and equal spacing along every axis.
        inline void checkComparisonGeometry(EMFieldsType& small, EMFieldsType& reference,
                                            int marginCells, const DifferenceMap& map) {
            int ranks = 0;
            MPI_Comm_size(small.getLayout().comm, &ranks);
            if (ranks != 1 || marginCells < 0)
                throw std::invalid_argument(
                    "E21 comparison requires one MPI rank and a valid margin");
            const auto cells          = small.getLayout().getDomain();
            const auto referenceCells = reference.getLayout().getDomain();
            for (unsigned axis = 0; axis < 3; ++axis)
                if (referenceCells[axis].length() != cells[axis].length() + 2 * marginCells
                    || small.get_mesh().getMeshSpacing()[axis]
                           != reference.get_mesh().getMeshSpacing()[axis])
                    throw std::invalid_argument("E21 boxes have incompatible cells or spacing");
            if (map.extent(0) != cells[0].length() || map.extent(1) != cells[1].length()
                || cells[2].length() % 2 != 0)
                throw std::invalid_argument("E21 difference map has an incompatible cell layer");
        }

        /// Check the reduced sums as well as the input samples, so overflow is reported.
        template <std::size_t Count>
        void checkFinite(const std::array<double, Count>& sums, std::uint64_t invalid) {
            for (double value : sums)
                if (!std::isfinite(value))
                    ++invalid;
            if (invalid)
                throw std::runtime_error("E21 measurement contains nonfinite field data");
        }

        /// Convert sums of component squares to energies with the common cell-volume weight.
        inline ComparisonMeasurement comparisonResult(std::array<double, 6> sums, double peak,
                                                      double volume, std::uint64_t invalid) {
            checkFinite(sums, invalid + !std::isfinite(peak));
            for (double& value : sums)
                value *= 0.5 * volume;
            return {{sums[0], sums[1]}, {sums[2], sums[3]}, {sums[4], sums[5]}, 0.5 * peak};
        }
    }  // namespace measurementDetail

    /// Allocate a zero map on the field device, indexed by the owned small-box cell indices.
    inline DifferenceMap makeDifferenceMap(EMFieldsType& electric) {
        const auto cells = electric.getLayout().getDomain();
        return DifferenceMap("E21 maximum difference density", cells[0].length(),
                             cells[1].length());
    }

    /** @brief Measure the differences and both field energies over the small-box cells.
     * @details E21.meas01 and E21.meas02 apply the component energy of E19.meas02
     * to the fields and their differences. The density uses
     * [ellingson2020ElectromagneticsVol2, Eqs. (3.20), (3.22)] as in alignedFieldEnergy.
     * Each component retains its own harmonic-face permittivity and belongs to its
     * storing cell. Side 1 contains cells whose center has x below interfaceX.
     * The reference index is the small-box index plus marginCells in every axis.
     * Both fields must have the same LevelContract and step index, with R2 reconstruction.
     * The caller enables the map only for steps 1 through comparison_steps.
     * The central layer has index Nz/2, hence physical center z=h/2 in this symmetric box.
     * Only owned cells enter the execution-space reduction. No full field copy is made.
     */
    inline ComparisonMeasurement measureComparison(
        EMFieldsType& electric, EMFieldsType& magnetic, EMFieldsType& referenceElectric,
        EMFieldsType& referenceMagnetic, const material::MaterialOwner& owner, int marginCells,
        double interfaceX, const DifferenceMap& maximumDensity, bool updateMap) {
        measurementDetail::checkComparisonGeometry(electric, referenceElectric, marginCells,
                                                   maximumDensity);
        const auto e = electric.getView(), b = magnetic.getView();
        const auto referenceE  = referenceElectric.getView(),
                   referenceB  = referenceMagnetic.getView();
        const auto epsilon     = measurementDetail::permittivities(owner);
        const auto h           = electric.get_mesh().getMeshSpacing();
        const double originX   = electric.get_mesh().getOrigin()[0];
        const int ghost        = electric.getNghost(),
                  shift        = marginCells + referenceElectric.getNghost() - ghost;
        const int centralLayer = ghost + electric.getLayout().getDomain()[2].length() / 2;
        std::array<double, 6> sums{};
        double peak           = 0;
        std::uint64_t invalid = 0;
        Kokkos::parallel_reduce(
            "E21 compared field energies", electric.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& difference1, double& difference2,
                          double& small1, double& small2, double& reference1, double& reference2,
                          double& maximum, std::uint64_t& nonfinite) {
                const auto smallE = e(i, j, k), smallB = b(i, j, k);
                const auto largeE = referenceE(i + shift, j + shift, k + shift);
                const auto largeB = referenceB(i + shift, j + shift, k + shift);
                double difference = 0, small = 0, reference = 0;
                for (unsigned c = 0; c < 3; ++c) {
                    const double permittivity = epsilon[c](i, j, k);
                    difference += diagnostics::alignedEnergyDetail::componentSquares(
                        smallE[c] - largeE[c], smallB[c] - largeB[c], permittivity);
                    small += diagnostics::alignedEnergyDetail::componentSquares(
                        smallE[c], smallB[c], permittivity);
                    reference += diagnostics::alignedEnergyDetail::componentSquares(
                        largeE[c], largeB[c], permittivity);
                }
                if (!Kokkos::isfinite(difference) || !Kokkos::isfinite(small)
                    || !Kokkos::isfinite(reference)) {
                    ++nonfinite;
                    return;
                }
                if (originX + (i - ghost + 0.5) * h[0] < interfaceX) {
                    difference1 += difference;
                    small1 += small;
                    reference1 += reference;
                } else {
                    difference2 += difference;
                    small2 += small;
                    reference2 += reference;
                }
                maximum = Kokkos::fmax(maximum, reference);
                if (updateMap && k == centralLayer)
                    maximumDensity(i - ghost, j - ghost) =
                        Kokkos::fmax(maximumDensity(i - ghost, j - ghost), 0.5 * difference);
            },
            sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], Kokkos::Max<double>(peak),
            invalid);
        return measurementDetail::comparisonResult(sums, peak, h[0] * h[1] * h[2], invalid);
    }

    /** @brief Measure E21.meas03 after the reference box has been released.
     * @details The component quadrature and storing-cell side sets are identical to
     * measureComparison. The caller supplies reconstructed R2 fields of one step.
     * This reduction reads only the two fields and the cached coefficient views.
     */
    inline std::array<double, 2> measureRemaining(EMFieldsType& electric, EMFieldsType& magnetic,
                                                  const material::MaterialOwner& owner,
                                                  double interfaceX) {
        const auto e = electric.getView(), b = magnetic.getView();
        const auto epsilon   = measurementDetail::permittivities(owner);
        const auto h         = electric.get_mesh().getMeshSpacing();
        const double originX = electric.get_mesh().getOrigin()[0];
        const int ghost      = electric.getNghost();
        std::array<double, 2> sums{};
        std::uint64_t invalid = 0;
        Kokkos::parallel_reduce(
            "E21 remaining field energy", electric.getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& side1, double& side2,
                          std::uint64_t& nonfinite) {
                const auto electricValue = e(i, j, k), magneticValue = b(i, j, k);
                double sum = 0;
                for (unsigned c = 0; c < 3; ++c)
                    sum += diagnostics::alignedEnergyDetail::componentSquares(
                        electricValue[c], magneticValue[c], epsilon[c](i, j, k));
                if (!Kokkos::isfinite(sum))
                    ++nonfinite;
                else if (originX + (i - ghost + 0.5) * h[0] < interfaceX)
                    side1 += sum;
                else
                    side2 += sum;
            },
            sums[0], sums[1], invalid);
        measurementDetail::checkFinite(sums, invalid);
        for (double& energy : sums)
            energy *= 0.5 * h[0] * h[1] * h[2];
        return sums;
    }

    /** @brief Detect the first nonzero potential in the reference boundary layers.
     * @details E21.typ defines n_b using exact zero in the three outermost owned
     * cell layers at any open face. Both histories and all four components are read.
     * A six-layer index visits the lower and upper three layers of each axis.
     * Overlap at edges and corners only changes the count, whose nonzero status is used.
     * The fields must occupy the complete box on one rank, as required by E21.
     */
    inline bool boundaryPotentialsNonzero(AJFourFieldsType& current, AJFourFieldsType& previous) {
        const auto now = current.getView(), before = previous.getView();
        const auto domain = current.getLayout().getDomain();
        const Kokkos::Array<int, 3> cells{int(domain[0].length()), int(domain[1].length()),
                                          int(domain[2].length())};
        const int ghost = current.getNghost();
        using Policy =
            Kokkos::MDRangePolicy<AJFourFieldsType::view_type::execution_space, Kokkos::Rank<3>>;
        std::uint64_t total = 0;
        for (unsigned axis = 0; axis < 3; ++axis) {
            std::uint64_t nonzero = 0, invalid = 0;
            Kokkos::parallel_reduce(
                "E21 reference boundary potentials",
                Policy({0, 0, 0}, {6, cells[(axis + 1) % 3], cells[(axis + 2) % 3]}),
                KOKKOS_LAMBDA(int layer, int transverse1, int transverse2, std::uint64_t& count,
                              std::uint64_t& nonfinite) {
                    Kokkos::Array<int, 3> index{};
                    index[axis] = ghost + (layer < 3 ? layer : cells[axis] - 1 - (layer - 3));
                    index[(axis + 1) % 3] = ghost + transverse1;
                    index[(axis + 2) % 3] = ghost + transverse2;
                    const auto a          = now(index[0], index[1], index[2]);
                    const auto b          = before(index[0], index[1], index[2]);
                    for (unsigned component = 0; component < 4; ++component) {
                        count += a[component] != 0 || b[component] != 0;
                        nonfinite +=
                            !Kokkos::isfinite(a[component]) || !Kokkos::isfinite(b[component]);
                    }
                },
                nonzero, invalid);
            measurementDetail::checkFinite(std::array<double, 0>{}, invalid);
            total += nonzero;
        }
        return total != 0;
    }
}  // namespace chdr::experiments::e21
