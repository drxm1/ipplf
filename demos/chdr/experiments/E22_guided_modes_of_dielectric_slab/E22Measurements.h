/** @file E22Measurements.h
 * @brief Mode coefficients, mean profile and sampled field energies of E22.
 */
#pragma once

#include <complex>
#include <filesystem>
#include <type_traits>
#include <vector>

#include "experiments/E15_homogeneous_long_run_stability/E15Measurements.h"
#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Measurements.h"
#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Output.h"
#include "experiments/E22_guided_modes_of_dielectric_slab/E22Mode.h"

namespace chdr::experiments::e22 {
    namespace measurementDetail {
        using Solver  = e15::Solver;
        using Field   = std::remove_reference_t<decltype(std::declval<Solver&>().electricField())>;
        using Complex = Kokkos::complex<double>;
        using Device  = typename Field::view_type::device_type;
        using Table   = Kokkos::View<Complex* [3], Device>;

        /** @brief Cache the spatial complex reference at each native component position.
         * @details E22.meas01 separates the common factor \f$e^{-i\omega t}\f$.
         * Its restoration in the coefficient leaves the fitted real field unchanged.
         * Two one-dimensional tables retain the dependence on x and z, since the
         * reference has no y dependence. The tables reside in the field memory space.
         */
        struct Basis {
            Table phases_m, amplitudes_m;
            int ghost_m;

            KOKKOS_INLINE_FUNCTION Complex operator()(int i, int, int k, unsigned d) const {
                return phases_m(i - ghost_m, d) * amplitudes_m(k - ghost_m, d);
            }
        };

        /// Obtain every native position from the constructed LevelContract and mesh.
        inline Table makePhases(Field& field, LevelContract contract, Quantity quantity) {
            const auto local    = field.getLayout().getLocalNDIndex();
            const double origin = field.get_mesh().getOrigin()[0];
            const double h      = field.get_mesh().getMeshSpacing()[0];
            Table phases("E22 spatial phases", local[0].length());
            auto host = Kokkos::create_mirror_view(phases);
            for (std::size_t i = 0; i < local[0].length(); ++i)
                for (unsigned d = 0; d < 3; ++d) {
                    const double x =
                        origin
                        + (local[0].first() + i + 0.5 + contract.positionOffset(quantity, d)[0])
                              * h;
                    host(i, d) = Complex(std::cos(KX * x), std::sin(KX * x));
                }
            Kokkos::deep_copy(phases, host);
            return phases;
        }

        /// Sample each component's z amplitude once, including the prescribed interface mean.
        template <class Reference>
        inline Table makeAmplitudes(Field& field, LevelContract contract, Quantity quantity,
                                    const Reference& mode) {
            const auto local    = field.getLayout().getLocalNDIndex();
            const double origin = field.get_mesh().getOrigin()[2];
            const double h      = field.get_mesh().getMeshSpacing()[2];
            Table amplitudes("E22 spatial amplitudes", local[2].length());
            auto host = Kokkos::create_mirror_view(amplitudes);
            for (std::size_t k = 0; k < local[2].length(); ++k)
                for (unsigned d = 0; d < 3; ++d) {
                    const double z =
                        origin
                        + (local[2].first() + k + 0.5 + contract.positionOffset(quantity, d)[2])
                              * h;
                    host(k, d) =
                        mode.fieldAmplitude(quantity == Quantity::Electric, z - BoxLength / 2, d);
                }
            Kokkos::deep_copy(amplitudes, host);
            return amplitudes;
        }

        /// Construct the separable reference used by the existing E15 projection and residual.
        template <class Reference>
        inline Basis makeBasis(Field& field, LevelContract contract, Quantity quantity,
                               const Reference& mode) {
            return {makePhases(field, contract, quantity),
                    makeAmplitudes(field, contract, quantity, mode), field.getNghost()};
        }

        /// Apply the same component permittivities as the O1VS update and E19.meas02.
        struct Permittivity {
            Kokkos::Array<material::ScalarFieldConstView, 3> values_m;

            KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k, unsigned d) const {
                return values_m[d](i, j, k);
            }
        };

        /** @brief Return twice the squared real-reference norm over the periodic x mesh.
         * @details For the complete period of E22, the sum of the squared real part
         * of each harmonic equals half its squared complex norm at every time.
         * This follows by summing the double-frequency term of E22.meas01 over x.
         * Permittivity depends only on z, so the identity also holds for E22.meas03.
         */
        template <class Weight>
        double referenceNorm(Field& field, Basis basis, Weight weight) {
            double sum = 0;
            Kokkos::parallel_reduce(
                "E22 reference norm", field.getFieldRangePolicy(),
                KOKKOS_LAMBDA(int i, int j, int k, double& norm) {
                    for (unsigned d = 0; d < 3; ++d)
                        norm += weight(i, j, k, d) * Kokkos::norm(basis(i, j, k, d));
                },
                sum);
            MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_DOUBLE, MPI_SUM, field.getLayout().comm);
            return sum;
        }

        /// Reject a failed fit collectively after the E15 reduction has combined all ranks.
        inline void checkCoefficient(Complex coefficient) {
            if (!std::isfinite(coefficient.real()) || !std::isfinite(coefficient.imag())
                || Kokkos::norm(coefficient) == 0)
                throw std::runtime_error("E22 mode coefficient is zero or nonfinite");
        }

        /// Restore the continuum temporal phase at the time supplied by LevelContract.
        inline std::complex<double> restoreTime(Complex coefficient, double omega, double time) {
            return std::complex<double>(coefficient.real(), coefficient.imag())
                   * std::polar(1.0, omega * time);
        }
    }  // namespace measurementDetail

    /** @brief Retain one spatial basis and one accumulated profile through an E22 run.
     * @details The caller selects observations and profile samples by step index.
     * Every call is collective on the field communicator. The numerical fields must
     * already have been reconstructed at the solver's R2 time for that step.
     */
    class Measurements {
        using Solver  = measurementDetail::Solver;
        using Field   = measurementDetail::Field;
        using Complex = measurementDetail::Complex;
        using Basis   = measurementDetail::Basis;
        using LayerTable =
            Kokkos::View<double* [2], Kokkos::LayoutRight, measurementDetail::Device>;

    public:
        Measurements(Solver& solver, const material::MaterialOwner& owner, const Mode& mode,
                     int cells)
            : solver_m(solver)
            , owner_m(owner)
            , mode_m(mode)
            , cells_m(cells)
            , electricBasis_m(measurementDetail::makeBasis(
                  solver.electricField(), solver.levelContract(), Quantity::Electric, mode))
            , magneticBasis_m(measurementDetail::makeBasis(
                  solver.magneticField(), solver.levelContract(), Quantity::Magnetic, mode))
            , permittivity_m{e18e19::measurementDetail::energyPermittivity(owner, true)}
            , layers_m("E22 layer Fourier sums", profileField().getLayout().getDomain()[2].length())
            , hostLayers_m(Kokkos::create_mirror_view(layers_m))
            , mean_m(layers_m.extent(0)) {
            referenceSquares_m =
                0.5
                * (measurementDetail::referenceNorm(solver.electricField(), electricBasis_m,
                                                    permittivity_m)
                   + measurementDetail::referenceNorm(solver.magneticField(), magneticBasis_m,
                                                      e15::UnitWeight{}));
        }

        /// Measure only the selected field between observations, and retain no profile history.
        nlohmann::json sample(long long step, bool observe, bool averageProfile) {
            if (!observe && !averageProfile)
                return {};
            Complex electric{}, magnetic{};
            if (observe || !mode_m.tm_m)
                electric = e15::fit(solver_m.electricField(), electricBasis_m);
            if (observe || mode_m.tm_m)
                magnetic = e15::fit(solver_m.magneticField(), magneticBasis_m);
            if (averageProfile)
                accumulateProfile(mode_m.tm_m ? magnetic : electric);
            if (!observe)
                return {};
            measurementDetail::checkCoefficient(electric);
            measurementDetail::checkCoefficient(magnetic);
            return observation(step, electric, magnetic);
        }

        /// Number of contributions accumulated into each layer mean.
        int profileSamples() const { return profileCount_m; }

        /// Publish the mean once, after all prescribed profile samples have been accumulated.
        void writeProfile(const std::filesystem::path& path) {
            e18e19::outputDetail::onRoot(
                communicator(),
                [&] {
                    if (profileCount_m == 0)
                        throw std::runtime_error("E22 profile has no samples");
                    std::ofstream file;
                    e18e19::outputDetail::openCsv(file, path.parent_path().string(),
                                                  path.filename().string().c_str(),
                                                  "k,z,mean_re,mean_im,reference");
                    for (std::size_t k = 0; k < mean_m.size(); ++k) {
                        const double z   = profileHeight(static_cast<int>(k));
                        const auto value = mean_m[k] / static_cast<double>(profileCount_m);
                        file << k << ',' << z << ',' << value.real() << ',' << value.imag() << ','
                             << mode_m.profile(z) << '\n';
                    }
                    file.close();
                },
                "E22");
        }

    private:
        /// Select the scalar field whose profile is f in E22.meas02.
        Field& profileField() {
            return mode_m.tm_m ? solver_m.magneticField() : solver_m.electricField();
        }

        MPI_Comm communicator() { return solver_m.electricField().getLayout().comm; }

        /// Report the component position relative to the slab center.
        double profileHeight(int k) {
            const auto quantity = mode_m.tm_m ? Quantity::Magnetic : Quantity::Electric;
            const auto point    = e18e19::outputDetail::position(
                profileField(), solver_m.levelContract(), quantity, 1, k);
            return point[2] - BoxLength / 2;
        }

        /** @brief Sum each owned part of a layer before the MPI reduction.
         * @details E22.meas02 uses every owned x,y sample once, including layouts
         * where a layer is shared by several ranks. One execution-space thread sums
         * one local layer. Its phase is the cached native phase of component y.
         * Only the two real columns of layer sums move to host memory.
         */
        void sumLayers() {
            auto& field       = profileField();
            const auto local  = field.getLayout().getLocalNDIndex();
            const auto view   = field.getView();
            const auto phases = mode_m.tm_m ? magneticBasis_m.phases_m : electricBasis_m.phases_m;
            const auto layers = layers_m;
            const int ghost = field.getNghost(), countX = local[0].length();
            const int countY = local[1].length(), firstZ = local[2].first();
            Kokkos::deep_copy(layers_m, 0.0);
            Kokkos::parallel_for(
                "E22 layer Fourier sums",
                Kokkos::RangePolicy<typename Field::view_type::execution_space>(0,
                                                                                local[2].length()),
                KOKKOS_LAMBDA(int k) {
                    double real = 0, imaginary = 0;
                    for (int i = 0; i < countX; ++i)
                        for (int j = 0; j < countY; ++j) {
                            const double value = view(i + ghost, j + ghost, k + ghost)[1];
                            real += value * phases(i, 1).real();
                            imaginary -= value * phases(i, 1).imag();
                        }
                    layers(firstZ + k, 0) = real;
                    layers(firstZ + k, 1) = imaginary;
                });
            Kokkos::deep_copy(hostLayers_m, layers_m);
            MPI_Allreduce(MPI_IN_PLACE, hostLayers_m.data(), 2 * mean_m.size(), MPI_DOUBLE, MPI_SUM,
                          communicator());
        }

        /** @brief Accumulate a_k divided by the spatial coefficient with equal weights.
         * @details In E22.meas02, the common factor exp(i omega t) cancels between
         * a_k exp(i omega t) and c_F. The spatial coefficient from E15::fit therefore
         * gives the specified b_k without a large phase argument in the long runs.
         */
        void accumulateProfile(Complex coefficient) {
            measurementDetail::checkCoefficient(coefficient);
            sumLayers();
            const std::complex<double> fitted(coefficient.real(), coefficient.imag());
            const double factor =
                2.0 / (cells_m * profileField().getLayout().getDomain()[1].length());
            for (std::size_t k = 0; k < mean_m.size(); ++k) {
                const auto value =
                    factor * std::complex<double>(hostLayers_m(k, 0), hostLayers_m(k, 1)) / fitted;
                if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
                    throw std::runtime_error("E22 layer profile contains nonfinite field data");
                mean_m[k] += value;
            }
            ++profileCount_m;
        }

        /// Use the sampled component permittivities for both the residual and reference energy.
        double residual(Complex electric, Complex magnetic) {
            double squares =
                e15::residualSquares(solver_m.electricField(), electricBasis_m, electric,
                                     permittivity_m)
                + e15::residualSquares(solver_m.magneticField(), magneticBasis_m, magnetic);
            MPI_Allreduce(MPI_IN_PLACE, &squares, 1, MPI_DOUBLE, MPI_SUM, communicator());
            const double result = std::sqrt(squares / referenceSquares_m);
            if (!std::isfinite(result))
                throw std::runtime_error("E22 residual is nonfinite");
            return result;
        }

        /** @brief Combine the two side sums of E19.meas02 for the total energy of E22.meas03.
         * @details Both polarizations use the update's three harmonic component
         * permittivities. For this slab the x and y coefficients equal the cell value.
         * The sampled electric and magnetic energy density is defined from
         * [ellingson2020ElectromagneticsVol2, Section 3.1, Eqs. (3.20), (3.22)].
         */
        double energy() {
            const auto sides =
                e18e19::measureSideEnergy(solver_m.electricField(), solver_m.magneticField(),
                                          owner_m, true, BoxLength / 2, "E22");
            return sides[0] + sides[1];
        }

        /// Save both independent fits at their LevelContract times and the specified energy norm.
        nlohmann::json observation(long long step, Complex electric, Complex magnetic) {
            const double time = solver_m.labelTime(Quantity::Electric, step);
            const auto electricTimed =
                measurementDetail::restoreTime(electric, mode_m.omega_m, time);
            const auto magneticTimed = measurementDetail::restoreTime(
                magnetic, mode_m.omega_m, solver_m.labelTime(Quantity::Magnetic, step));
            const auto h                 = solver_m.electricField().get_mesh().getMeshSpacing();
            const double referenceEnergy = 0.5 * h[0] * h[1] * h[2] * referenceSquares_m;
            return {{"step", step},
                    {"time", time},
                    {"c_E_re", electricTimed.real()},
                    {"c_E_im", electricTimed.imag()},
                    {"c_B_re", magneticTimed.real()},
                    {"c_B_im", magneticTimed.imag()},
                    {"U", energy()},
                    {"U_reference", referenceEnergy},
                    {"r", residual(electric, magnetic)}};
        }

        Solver& solver_m;
        const material::MaterialOwner& owner_m;
        Mode mode_m;
        int cells_m;
        Basis electricBasis_m, magneticBasis_m;
        measurementDetail::Permittivity permittivity_m;
        LayerTable layers_m;
        decltype(Kokkos::create_mirror_view(std::declval<LayerTable>())) hostLayers_m;
        std::vector<std::complex<double>> mean_m;
        int profileCount_m        = 0;
        double referenceSquares_m = 0;
    };
}  // namespace chdr::experiments::e22
