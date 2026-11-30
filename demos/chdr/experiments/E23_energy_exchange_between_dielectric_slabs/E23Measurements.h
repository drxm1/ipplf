/** @file E23Measurements.h
 * @brief Measure both mode coefficients and regional field energies of E23.
 */
#pragma once

#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>

#include "experiments/E22_guided_modes_of_dielectric_slab/E22Measurements.h"
#include "experiments/E23_energy_exchange_between_dielectric_slabs/E23Mode.h"

namespace chdr::experiments::e23 {
    namespace measurementDetail {
        using Solver      = e22::measurementDetail::Solver;
        using Field       = e22::measurementDetail::Field;
        using Complex     = e22::measurementDetail::Complex;
        using Basis       = e22::measurementDetail::Basis;
        using RegionTable = Kokkos::View<double* [3][2], e22::measurementDetail::Device>;
        using EnergySums  = std::array<double, 6>;

        /** @brief Restrict the existing E15 projection to the scalar field of E23.meas01.
         * @details Both polarizations use component y. The reference basis contains
         * all three field components for the energy sums, while this adapter selects
         * only E_y for TE or B_y for TM. The signed normalization is already in the basis.
         */
        struct ScalarBasis {
            Basis basis_m;

            KOKKOS_INLINE_FUNCTION Complex operator()(int i, int j, int k, unsigned d) const {
                return d == 1 ? basis_m(i, j, k, d) : Complex{};
            }
        };

        /// Recognize the same native interface coordinates as the E22 reference sampler.
        constexpr double PositionTolerance =
            8 * std::numeric_limits<double>::epsilon() * e22::BoxLength;

        /** @brief Weight a native component sample in the positive half of the periodic box.
         * @details E23.meas02 assigns half weight to both dividing planes. The two
         * representations of the periodic seam, at either end of the centered box,
         * receive the same weight. All positions are supplied by LevelContract.
         */
        inline double positiveWeight(double z) {
            if (std::abs(z) <= PositionTolerance
                || std::abs(std::abs(z) - e22::BoxLength / 2) <= PositionTolerance)
                return 0.5;
            return z > 0 ? 1.0 : 0.0;
        }

        /// Apply the two half-weight interface planes of the receiving slab in E23.meas02.
        inline double receivingSlabWeight(double z, double gap) {
            const double upper = -gap / 2;
            const double lower = upper - e22::SlabThickness;
            if (std::abs(z - lower) <= PositionTolerance
                || std::abs(z - upper) <= PositionTolerance)
                return 0.5;
            return lower < z && z < upper ? 1.0 : 0.0;
        }

        /** @brief Cache both regional weights at each native component height.
         * @details E23.meas02 places each energy contribution by its own component
         * position. Electric and magnetic fields therefore receive separate tables.
         * The first weight selects the positive half and the second the receiving slab.
         * The geometry and these positions remain fixed throughout the run.
         */
        inline RegionTable makeRegionWeights(Field& field, LevelContract contract,
                                             Quantity quantity, double gap) {
            const auto local    = field.getLayout().getLocalNDIndex();
            const double origin = field.get_mesh().getOrigin()[2];
            const double h      = field.get_mesh().getMeshSpacing()[2];
            RegionTable weights("E23 regional energy weights", local[2].length());
            auto host = Kokkos::create_mirror_view(weights);
            for (std::size_t k = 0; k < local[2].length(); ++k)
                for (unsigned d = 0; d < 3; ++d) {
                    const double z =
                        origin
                        + (local[2].first() + k + 0.5 + contract.positionOffset(quantity, d)[2]) * h
                        - e22::BoxLength / 2;
                    host(k, d, 0) = positiveWeight(z);
                    host(k, d, 1) = receivingSlabWeight(z, gap);
                }
            Kokkos::deep_copy(weights, host);
            return weights;
        }

        /// Use each root's own temporal phase at the field time supplied by LevelContract.
        inline Kokkos::Array<Complex, 2> temporalPhases(const Pair& pair, double time) {
            const double even = -pair.even_m.omega_m * time;
            const double odd  = -pair.odd_m.omega_m * time;
            return {Complex(std::cos(even), std::sin(even)), Complex(std::cos(odd), std::sin(odd))};
        }

        /** @brief Sum the numerical and continuum energy contributions of one field.
         * @details The six sums are ordered as numerical/reference pairs for the whole
         * box, positive half and receiving slab. The reference is the real sum of both
         * signed modes at the same native component position and time as the numerical
         * field. All three components enter, including components whose reference is zero.
         * E23.meas02 uses E22's sampled energy density
         * [ellingson2020ElectromagneticsVol2, Section 3.1, Eqs. (3.20), (3.22)].
         * The caller adds E and B, reduces over MPI, and applies half the cell volume.
         */
        template <class Weight>
        EnergySums localEnergySums(Field& field, Basis even, Basis odd, RegionTable regions,
                                   Weight weight, Kokkos::Array<Complex, 2> phases,
                                   std::uint64_t& nonfinite) {
            const auto view = field.getView();
            const int ghost = field.getNghost();
            EnergySums sums{};
            Kokkos::parallel_reduce(
                "E23 native regional energies", field.getFieldRangePolicy(),
                KOKKOS_LAMBDA(int i, int j, int k, double& numericalTotal, double& referenceTotal,
                              double& numericalPositive, double& referencePositive,
                              double& numericalSlab, double& referenceSlab,
                              std::uint64_t& invalid) {
                    for (unsigned d = 0; d < 3; ++d) {
                        const double value = view(i, j, k)[d];
                        const double reference =
                            (phases[0] * even(i, j, k, d) + phases[1] * odd(i, j, k, d)).real();
                        const double coefficient = weight(i, j, k, d);
                        if (!Kokkos::isfinite(value) || !Kokkos::isfinite(reference)
                            || !Kokkos::isfinite(coefficient)) {
                            ++invalid;
                            continue;
                        }
                        const double numericalEnergy = coefficient * value * value;
                        const double referenceEnergy = coefficient * reference * reference;
                        numericalTotal += numericalEnergy;
                        referenceTotal += referenceEnergy;
                        numericalPositive += regions(k - ghost, d, 0) * numericalEnergy;
                        referencePositive += regions(k - ghost, d, 0) * referenceEnergy;
                        numericalSlab += regions(k - ghost, d, 1) * numericalEnergy;
                        referenceSlab += regions(k - ghost, d, 1) * referenceEnergy;
                    }
                },
                sums[0], sums[1], sums[2], sums[3], sums[4], sums[5], nonfinite);
            return sums;
        }
    }  // namespace measurementDetail

    /** @brief Retain the two native mode bases and the regional weights throughout E23.
     * @details sample() is collective. The simulation manager supplies reconstructed
     * R2 fields before every callback, including step zero. This class records the raw
     * projections and energy sums. A zero projection remains a measured zero, so the
     * analysis can report an undefined phase fit while the run continues.
     */
    class Measurements {
        using Solver      = measurementDetail::Solver;
        using Basis       = measurementDetail::Basis;
        using RegionTable = measurementDetail::RegionTable;
        using EnergySums  = measurementDetail::EnergySums;

    public:
        Measurements(Solver& solver, const material::MaterialOwner& owner, const Pair& pair)
            : solver_m(solver)
            , pair_m(pair)
            , electricEven_m(e22::measurementDetail::makeBasis(
                  solver.electricField(), solver.levelContract(), Quantity::Electric, pair.even_m))
            , electricOdd_m(e22::measurementDetail::makeBasis(
                  solver.electricField(), solver.levelContract(), Quantity::Electric, pair.odd_m))
            , magneticEven_m(e22::measurementDetail::makeBasis(
                  solver.magneticField(), solver.levelContract(), Quantity::Magnetic, pair.even_m))
            , magneticOdd_m(e22::measurementDetail::makeBasis(
                  solver.magneticField(), solver.levelContract(), Quantity::Magnetic, pair.odd_m))
            , electricRegions_m(measurementDetail::makeRegionWeights(
                  solver.electricField(), solver.levelContract(), Quantity::Electric,
                  pair.even_m.gap_m))
            , magneticRegions_m(measurementDetail::makeRegionWeights(
                  solver.magneticField(), solver.levelContract(), Quantity::Magnetic,
                  pair.even_m.gap_m))
            , permittivity_m{e18e19::measurementDetail::energyPermittivity(owner, true)} {}

        /// Write E23.meas01--03 at the completed step's R2 field time, without reducing ratios.
        nlohmann::json sample(long long step) {
            const auto coefficients = modeCoefficients(step);
            const auto energy       = regionalEnergies(step);
            return {{"step", step},
                    {"time", solver_m.labelTime(Quantity::Electric, step)},
                    {"c_even_re", coefficients[0].real()},
                    {"c_even_im", coefficients[0].imag()},
                    {"c_odd_re", coefficients[1].real()},
                    {"c_odd_im", coefficients[1].imag()},
                    {"U", energy[0]},
                    {"U_reference", energy[1]},
                    {"U_positive", energy[2]},
                    {"U_positive_reference", energy[3]},
                    {"U_receiving_slab", energy[4]},
                    {"U_receiving_slab_reference", energy[5]}};
        }

    private:
        /// Restore each root's continuum phase after its independent scalar projection.
        std::array<std::complex<double>, 2> modeCoefficients(long long step) {
            const bool tm       = pair_m.even_m.tm_m;
            auto& field         = tm ? solver_m.magneticField() : solver_m.electricField();
            const auto even     = tm ? magneticEven_m : electricEven_m;
            const auto odd      = tm ? magneticOdd_m : electricOdd_m;
            const auto quantity = tm ? Quantity::Magnetic : Quantity::Electric;
            const double time   = solver_m.labelTime(quantity, step);
            return {e22::measurementDetail::restoreTime(
                        e15::fit(field, measurementDetail::ScalarBasis{even}),
                        pair_m.even_m.omega_m, time),
                    e22::measurementDetail::restoreTime(
                        e15::fit(field, measurementDetail::ScalarBasis{odd}), pair_m.odd_m.omega_m,
                        time)};
        }

        /// Combine all owned E and B contributions before applying the common cell volume.
        EnergySums regionalEnergies(long long step) {
            std::uint64_t invalidElectric = 0, invalidMagnetic = 0;
            auto electric = measurementDetail::localEnergySums(
                solver_m.electricField(), electricEven_m, electricOdd_m, electricRegions_m,
                permittivity_m,
                measurementDetail::temporalPhases(pair_m,
                                                  solver_m.labelTime(Quantity::Electric, step)),
                invalidElectric);
            const auto magnetic = measurementDetail::localEnergySums(
                solver_m.magneticField(), magneticEven_m, magneticOdd_m, magneticRegions_m,
                e15::UnitWeight{},
                measurementDetail::temporalPhases(pair_m,
                                                  solver_m.labelTime(Quantity::Magnetic, step)),
                invalidMagnetic);
            for (std::size_t index = 0; index < electric.size(); ++index)
                electric[index] += magnetic[index];
            electric = e18e19::measurementDetail::globalSums(
                electric, invalidElectric + invalidMagnetic,
                solver_m.electricField().getLayout().comm, "E23");
            const auto h = solver_m.electricField().get_mesh().getMeshSpacing();
            for (double& value : electric)
                value *= 0.5 * h[0] * h[1] * h[2];
            return electric;
        }

        Solver& solver_m;
        Pair pair_m;
        Basis electricEven_m, electricOdd_m, magneticEven_m, magneticOdd_m;
        RegionTable electricRegions_m, magneticRegions_m;
        e22::measurementDetail::Permittivity permittivity_m;
    };
}  // namespace chdr::experiments::e23
