/** @file E24PlaneModes.h
 * @brief E24.meas02 of E24.typ: the coefficients of \f$E_x\f$, \f$B_y\f$ and \f$E_z\f$ on the
 * plane x = 0 for each frequency line and each \f$k_y\f$, and the coefficient of the mean of
 * \f$E_z\f$ over the cross section.
 * @details For a component F on its layer of samples, after the solve n,
 * \f[
 *   a_F^n(n_y, m) = \frac{1}{N_yN_z}\sum_{j,k} F_{jk}^{n-1/2}
 *   e^{-i(k_yy_j^F + k_z(z_k^F - \beta t_{n-1/2}))},
 *   \qquad c_F^n = a_F^n / a_F^{\mathrm{ref}},
 * \f]
 * with \f$k_y = 2\pi n_y/L_y\f$ and \f$k_z = 2\pi m/L_z\f$ (E24.typ, Eq. (E24-plane-coefficient)).
 * The sum over j runs on the device for every owned k. The sum over k with the phase of the
 * time runs on the host, and MPI sums the parts of the ranks. The mean of \f$E_z\f$ over each
 * cross section is a sum over the whole owned volume (Eq. (E24-sheet-coefficient)).
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <mpi.h>
#include <stdexcept>
#include <string>
#include <vector>

#include "experiments/E24_rigid_bunch_in_vacuum/E24Start.h"

namespace chdr::experiments::e24 {
    using Complex = std::complex<double>;

    /// \f$n_y = 0, 1, 2\f$.
    inline constexpr int PLANE_WAVENUMBERS = 3;
    /// \f$m = 1, \ldots, 12\f$.
    inline constexpr int PLANE_LINES = 12;

    /// A component of E24.meas02 with its name in plane_modes.csv.
    struct PlaneComponent {
        const char* name_m;
        SeriesQuantity quantity_m;
    };
    inline constexpr std::array<PlaneComponent, 3> PLANE_COMPONENTS{
        {{"Ex", SeriesQuantity::ElectricX},
         {"By", SeriesQuantity::MagneticY},
         {"Ez", SeriesQuantity::ElectricZ}}};

    /// One coefficient of the list: component, \f$n_y\f$ and m.
    struct PlaneLine {
        std::string component_m;
        int ny_m, m_m;
    };

    /// The order of the coefficients: Ex, By, Ez with \f$n_y\f$ and then m, then Ez_mean.
    inline std::vector<PlaneLine> planeLines() {
        std::vector<PlaneLine> lines;
        for (const auto& component : PLANE_COMPONENTS)
            for (int ny = 0; ny < PLANE_WAVENUMBERS; ++ny)
                for (int m = 1; m <= PLANE_LINES; ++m)
                    lines.push_back({component.name_m, ny, m});
        for (int m = 1; m <= PLANE_LINES; ++m)
            lines.push_back({"Ez_mean", 0, m});
        return lines;
    }

    static_assert(BOX_LOWER[0] == -0.5 * BOX_LENGTH[0], "E24.meas02 needs x = 0 at the center");

    /** @brief The cell index i of the layer of samples of a component next to x = 0.
     * @details The smallest i whose sample has \f$x \ge 0\f$, from the offset of the
     * LevelContract. E24.typ requires the layer on x = 0 for \f$E_x\f$ and \f$B_y\f$ and at
     * \f$x = h/2\f$ for \f$E_z\f$. The index is computed in units of cells, which are exact.
     * @throws std::invalid_argument If the layer is elsewhere.
     */
    inline int planeIndex(const LevelContract& contract, SeriesQuantity quantity, int cellsX) {
        const auto [place, component] = samplePlace(quantity);
        const double offset           = contract.positionOffset(place, component)[0];
        const int i                   = static_cast<int>(std::ceil(0.5 * cellsX - 0.5 - offset));
        const double cellsFromPlane   = i + 0.5 + offset - 0.5 * cellsX;
        if (cellsFromPlane != (quantity == SeriesQuantity::ElectricZ ? 0.5 : 0.0))
            throw std::invalid_argument("The layer of E24.meas02 is not at the place of E24.typ");
        return i;
    }

    namespace planeDetail {
        /** @brief Numerical samples of one component in a box, with indices from the box.
         * @details The box starts at the first owned index along y and z, and shiftX_m
         * cells after the first owned index along x.
         */
        struct FieldBox {
            EMFieldsType::view_type view_m;
            int ghost_m;
            unsigned component_m;
            int shiftX_m;
            KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
                return view_m(i + shiftX_m + ghost_m, j + ghost_m, k + ghost_m)[component_m];
            }
        };

        /// Cosine and sine of \f$k_yy_j\f$ at \f$(n_y, j)\f$ on the device.
        inline std::array<Kokkos::View<double**>, 2> yTables(const std::vector<double>& y) {
            std::array<Kokkos::View<double**>, 2> tables{
                Kokkos::View<double**>("E24 cos k_y y", PLANE_WAVENUMBERS, y.size()),
                Kokkos::View<double**>("E24 sin k_y y", PLANE_WAVENUMBERS, y.size())};
            const LatticeSpectrum spectrum;
            for (unsigned part = 0; part < 2; ++part) {
                auto host = Kokkos::create_mirror_view(tables[part]);
                for (int ny = 0; ny < PLANE_WAVENUMBERS; ++ny)
                    for (std::size_t j = 0; j < y.size(); ++j) {
                        const double phase = spectrum.waveNumber(1, ny) * y[j];
                        host(ny, j)        = part == 0 ? std::cos(phase) : std::sin(phase);
                    }
                Kokkos::deep_copy(tables[part], host);
            }
            return tables;
        }

        /// \f$\sum_j F_{0jk}e^{-ik_yy_j}\f$ at \f$(n_y, k)\f$ of a box with one index along x.
        template <class Samples>
        std::vector<std::vector<Complex>> lineSums(
            const Samples& samples, const std::array<Kokkos::View<double**>, 2>& tables,
            int countZ) {
            const auto cosine = tables[0], sine = tables[1];
            const int countY = cosine.extent(1);
            Kokkos::View<double***> sums("E24 line sums", PLANE_WAVENUMBERS, countZ, 2);
            Kokkos::parallel_for(
                "E24 line sums", countZ, KOKKOS_LAMBDA(int k) {
                    for (int ny = 0; ny < PLANE_WAVENUMBERS; ++ny) {
                        double re = 0.0, im = 0.0;
                        for (int j = 0; j < countY; ++j) {
                            re += samples(0, j, k) * cosine(ny, j);
                            im -= samples(0, j, k) * sine(ny, j);
                        }
                        sums(ny, k, 0) = re;
                        sums(ny, k, 1) = im;
                    }
                });
            const auto host = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace{}, sums);
            std::vector<std::vector<Complex>> result(PLANE_WAVENUMBERS,
                                                     std::vector<Complex>(countZ));
            for (int ny = 0; ny < PLANE_WAVENUMBERS; ++ny)
                for (int k = 0; k < countZ; ++k)
                    result[ny][k] = {host(ny, k, 0), host(ny, k, 1)};
            return result;
        }

        /** @brief Sums over the cross sections of a box, one value per index k.
         * @details An array reduction: each row (i, j) adds its values along k, which are
         * contiguous in the field.
         */
        template <class Samples>
        struct CrossSectionSums {
            using value_type = double[];
            using size_type  = unsigned;
            const unsigned value_count;
            Samples samples_m;
            int countY_m;
            KOKKOS_INLINE_FUNCTION void operator()(int row, value_type sums) const {
                const int i = row / countY_m, j = row % countY_m;
                for (unsigned k = 0; k < value_count; ++k)
                    sums[k] += samples_m(i, j, k);
            }
            KOKKOS_INLINE_FUNCTION void init(value_type sums) const {
                for (unsigned k = 0; k < value_count; ++k)
                    sums[k] = 0.0;
            }
            KOKKOS_INLINE_FUNCTION void join(value_type target, const value_type source) const {
                for (unsigned k = 0; k < value_count; ++k)
                    target[k] += source[k];
            }
        };

        /// The mean over each cross section of a box, as complex numbers for the sum over k.
        template <class Samples>
        std::vector<Complex> crossSectionMeans(const Samples& samples, const IndexBox& box) {
            Kokkos::View<double*, Kokkos::HostSpace> sums("E24 cross-section sums", box.count_m[2]);
            const CrossSectionSums<Samples> functor{static_cast<unsigned>(box.count_m[2]), samples,
                                                    box.count_m[1]};
            Kokkos::parallel_reduce("E24 cross-section sums", box.count_m[0] * box.count_m[1],
                                    functor, sums);
            const double count = static_cast<double>(box.count_m[0]) * box.count_m[1];
            std::vector<Complex> means;
            for (int k = 0; k < box.count_m[2]; ++k)
                means.emplace_back(sums(k) / count);
            return means;
        }

        /// \f$\frac{1}{N}\sum_k v_k e^{-ik_zZ_k}\f$ for \f$m = 1, \ldots, 12\f$.
        inline std::vector<Complex> lineCoefficients(const std::vector<Complex>& values,
                                                     const std::vector<double>& z, double count) {
            const LatticeSpectrum spectrum;
            std::vector<Complex> result(PLANE_LINES);
            for (int m = 1; m <= PLANE_LINES; ++m)
                for (std::size_t k = 0; k < z.size(); ++k)
                    result[m - 1] +=
                        values[k] * std::polar(1.0 / count, -spectrum.waveNumber(2, m) * z[k]);
            return result;
        }

        /// Sum complex values over the ranks.
        inline void sumOverRanks(std::vector<Complex>& values, MPI_Comm communicator) {
            std::vector<double> flat;
            for (const auto& value : values) {
                flat.push_back(value.real());
                flat.push_back(value.imag());
            }
            MPI_Allreduce(MPI_IN_PLACE, flat.data(), flat.size(), MPI_DOUBLE, MPI_SUM,
                          communicator);
            for (std::size_t n = 0; n < values.size(); ++n)
                values[n] = {flat[2 * n], flat[2 * n + 1]};
        }
    }  // namespace planeDetail

    /** @brief E24.meas02 after every solve: \f$c_F^n\f$ of every line, its mean and spread.
     * @details The reference coefficients are the same sums over the continuum field at the
     * time of step 0. They do not change in time: the sums over j and k of a term
     * \f$e^{i(k'_yy + k'_zz)}\f$ against \f$e^{-i(k_yy + k_zz)}\f$ vanish unless
     * \f$m'_y \equiv m_y \pmod{N_y}\f$ and \f$m'_z \equiv m_z \pmod{N_z}\f$, and only an aliased
     * term with \f$m'_z \ne m_z\f$ keeps a phase of the time (deduction). The same holds for
     * the mean over x and y with \f$N_x\f$ and \f$N_y\f$. The constructor refuses a mesh on
     * which an aliased term exists. The history of \f$c_F^n\f$ is kept for the spread
     * \f$s_F = \max_n\lvert c_F^n - \bar c_F\rvert\f$ (Eq. (E24-plane-errors)).
     */
    class PlaneModes {
    public:
        PlaneModes(Solver& solver, const PlaneWaveSolution& continuum)
            : cells_m(cellsOf(solver)) {
            requireWholeCrossSections(solver);
            requireAliasFree();
            for (std::size_t c = 0; c < PLANE_COMPONENTS.size(); ++c) {
                const auto quantity = PLANE_COMPONENTS[c].quantity_m;
                const auto box      = layerBox(solver, quantity);

                const auto y = sampleCoordinates(solver.levelContract(), quantity, 0.0, box,
                                                 spacingOf(solver.A_n));
                yTables_m[c] = planeDetail::yTables(y[1]);
            }
            reference_m = coefficients(
                solver, [&](SeriesQuantity quantity, const IndexBox& box, double time) {
                    return sampleBox(solver.A_n, box, continuum, quantity, solver.levelContract(),
                                     time);
                });
            for (const auto& value : reference_m)
                if (!(std::abs(value) > 0.0) || !std::isfinite(std::abs(value)))
                    throw std::runtime_error("An E24 reference coefficient is zero");
        }

        /// \f$c_F^n\f$ of every line after the current solve; the history keeps it.
        const std::vector<Complex>& sample(Solver& solver) {
            current_m =
                coefficients(solver, [&](SeriesQuantity quantity, const IndexBox& box, double) {
                    return fieldBox(solver, quantity, box);
                });
            for (std::size_t line = 0; line < current_m.size(); ++line) {
                current_m[line] /= reference_m[line];
                history_m.push_back(current_m[line]);
            }
            return current_m;
        }

        std::size_t lineCount() const { return reference_m.size(); }
        double referenceAbs(std::size_t line) const { return std::abs(reference_m[line]); }

        /// \f$\bar c_F\f$ over every sample since the start.
        Complex mean(std::size_t line) const {
            Complex sum = 0.0;
            for (std::size_t n = line; n < history_m.size(); n += lineCount())
                sum += history_m[n];
            const std::size_t samples = history_m.size() / lineCount();
            return sum / static_cast<double>(samples);
        }

        /// \f$s_F = \max_n\lvert c_F^n - \bar c_F\rvert\f$.
        double spread(std::size_t line) const {
            const Complex average = mean(line);
            double largest        = 0.0;
            for (std::size_t n = line; n < history_m.size(); n += lineCount())
                largest = std::max(largest, std::abs(history_m[n] - average));
            return largest;
        }

    private:
        /// Global cell counts.
        static std::array<int, 3> cellsOf(Solver& solver) {
            const auto domain = solver.A_n.getLayout().getDomain();
            return {static_cast<int>(domain[0].length()), static_cast<int>(domain[1].length()),
                    static_cast<int>(domain[2].length())};
        }

        /// Every rank must own whole cross sections, as the decomposition along z gives.
        void requireWholeCrossSections(Solver& solver) const {
            const auto box = ownedBox(solver.A_n);
            if (box.count_m[0] != cells_m[0] || box.count_m[1] != cells_m[1])
                throw std::invalid_argument("E24.meas02 needs the decomposition along z");
        }

        /// See the class documentation.
        void requireAliasFree() const {
            const TermIndex M = LatticeSpectrum{}.largest();
            if (M[2] + PLANE_LINES >= cells_m[2] || M[1] + PLANE_WAVENUMBERS - 1 >= cells_m[1]
                || M[0] >= cells_m[0])
                throw std::invalid_argument("The E24 reference coefficients would be aliased");
        }

        /// The numerical samples of one component on a box of the owned cross sections.
        planeDetail::FieldBox fieldBox(Solver& solver, SeriesQuantity quantity,
                                       const IndexBox& box) const {
            const auto [place, component] = samplePlace(quantity);
            auto& field                   = fieldOf(solver, place);
            return {field.getView(), field.getNghost(), component,
                    box.first_m[0] - ownedBox(field).first_m[0]};
        }

        /** @brief The coefficients of every line, before the division by the reference.
         * @param samplesOf Returns a device functor of the box indices (i, j, k) for a
         * quantity, a box and a time.
         */
        template <class SamplesOf>
        std::vector<Complex> coefficients(Solver& solver, SamplesOf samplesOf) const {
            std::vector<Complex> result;
            for (std::size_t c = 0; c < PLANE_COMPONENTS.size(); ++c)
                appendLayer(result, solver, c, samplesOf);
            appendSheet(result, solver, samplesOf);
            planeDetail::sumOverRanks(result, solver.A_n.getLayout().comm);
            return result;
        }

        /// The owned part of the layer of samples of a component.
        IndexBox layerBox(Solver& solver, SeriesQuantity quantity) const {
            auto box       = ownedBox(solver.A_n);
            box.first_m[0] = planeIndex(solver.levelContract(), quantity, cells_m[0]);
            box.count_m[0] = 1;
            return box;
        }

        /// \f$a_F(n_y, m)\f$ of the component c from the owned part of its layer.
        template <class SamplesOf>
        void appendLayer(std::vector<Complex>& result, Solver& solver, std::size_t c,
                         SamplesOf samplesOf) const {
            const auto quantity = PLANE_COMPONENTS[c].quantity_m;
            const auto box      = layerBox(solver, quantity);
            const double time =
                solver.labelTime(samplePlace(quantity).first, solver.completedSolves());
            const auto z = sampleCoordinates(solver.levelContract(), quantity, time, box,
                                             spacingOf(solver.A_n))[2];
            const auto sums =
                planeDetail::lineSums(samplesOf(quantity, box, time), yTables_m[c], box.count_m[2]);
            const double count = static_cast<double>(cells_m[1]) * cells_m[2];
            for (int ny = 0; ny < PLANE_WAVENUMBERS; ++ny) {
                const auto lines = planeDetail::lineCoefficients(sums[ny], z, count);
                result.insert(result.end(), lines.begin(), lines.end());
            }
        }

        /// \f$a_S(m)\f$ of the mean of \f$E_z\f$ over the owned cross sections.
        template <class SamplesOf>
        void appendSheet(std::vector<Complex>& result, Solver& solver, SamplesOf samplesOf) const {
            const auto box    = ownedBox(solver.A_n);
            const auto ez     = SeriesQuantity::ElectricZ;
            const double time = solver.labelTime(samplePlace(ez).first, solver.completedSolves());
            const auto means  = planeDetail::crossSectionMeans(samplesOf(ez, box, time), box);
            const auto z =
                sampleCoordinates(solver.levelContract(), ez, time, box, spacingOf(solver.A_n))[2];
            const auto lines = planeDetail::lineCoefficients(means, z, cells_m[2]);
            result.insert(result.end(), lines.begin(), lines.end());
        }

        std::array<int, 3> cells_m;
        /// Cosine and sine of \f$k_yy_j\f$ on the layer of each component; they do not change.
        std::array<std::array<Kokkos::View<double**>, 2>, PLANE_COMPONENTS.size()> yTables_m;
        std::vector<Complex> reference_m, current_m, history_m;
    };
}  // namespace chdr::experiments::e24
