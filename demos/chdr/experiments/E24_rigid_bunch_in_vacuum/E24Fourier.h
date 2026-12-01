/** @file E24Fourier.h
 * @brief The sums of plane waves of E24.typ: the continuum reference and the steady state of
 * the mesh, evaluated at the sample places one axis after the other.
 * @details Every term of the density, Eq. (E24-reference-density), has the phase
 * \f$\psi_{\mathbf k} = k_x(x-a) + k_y y + k_z(z-\beta t)\f$ (Eq. (E24-phase)). Its coefficient
 * depends on \f$\lvert k_x\rvert, \lvert k_y\rvert, \lvert k_z\rvert\f$ only, and every factor
 * that a field adds is either even in one wave number or odd and imaginary. The sum over the
 * signs of one wave number therefore gives
 * \f$\sum_{m\in\mathbb Z} f(k)e^{ikX} = \sum_{m\ge0} w_m f(k)\cos(kX)\f$ for an even f and
 * \f$\sum_{m\in\mathbb Z} i\,o(k)e^{ikX} = -\sum_{m\ge0} w_m o(k)\sin(kX)\f$ for an odd o, with
 * \f$w_0 = 1\f$ and \f$w_m = 2\f$ otherwise (deduction, pairs of conjugate terms). A FoldedSeries
 * holds the real coefficients of the terms with \f$m_x, m_y, m_z \ge 0\f$ and the basis
 * (cosine or sine) of each axis. sampleSeries() sums over \f$m_x\f$, then over \f$m_y\f$, and the
 * caller sums over \f$m_z\f$ at each sample. A sample gets exactly its own place, also for the
 * terms above the largest wave number of the mesh (E24.typ, "Start in the steady state").
 * Lengths are in millimeters and \f$c_\mathrm{vac} = 1\f$.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include "core/base/LevelContract.h"
#include "experiments/E24_rigid_bunch_in_vacuum/E24Bunch.h"

namespace chdr::experiments::e24 {
    /// The sums take every term with \f$\exp(-\frac12\sum_d k_d^2\sigma_d^2) \ge 10^{-20}\f$.
    inline constexpr double SERIES_CUTOFF = 1e-20;

    /// The quantities that E24 evaluates as sums. \f$B_z\f$ is zero in both sums.
    enum class SeriesQuantity {
        ScalarPotential,
        VectorPotentialZ,
        ElectricX,
        ElectricY,
        ElectricZ,
        MagneticX,
        MagneticY
    };

    /// The five field components of the sums, in the order of the components of E and B.
    inline constexpr std::array<SeriesQuantity, 5> FIELD_QUANTITIES{
        SeriesQuantity::ElectricX, SeriesQuantity::ElectricY, SeriesQuantity::ElectricZ,
        SeriesQuantity::MagneticX, SeriesQuantity::MagneticY};

    /// The source of a case: amounts (E24, E24-C) or point values (E24-P).
    enum class SourceKind {
        Amounts,
        PointValues
    };

    /// Integers \f$(m_x, m_y, m_z)\f$ of one term, all nonnegative in the folded sums.
    using TermIndex = std::array<int, 3>;

    /// \f$\sin(u)/u\f$, one at \f$u = 0\f$.
    inline double sinc(double u) {
        return u == 0.0 ? 1.0 : std::sin(u) / u;
    }

    /** @brief The terms of the density of the lattice with its background.
     * @details \f$\mathbf k = 2\pi(m_x/L_x, m_y/L_y, m_z/L_z)\f$ and
     * \f$\hat\rho_{\mathbf k} = Q/(L_xL_yL_z)\exp(-\frac12\sum_d k_d^2\sigma_d^2)\f$ for
     * \f$\mathbf k \ne 0\f$ (E24.typ, Eq. (E24-reference-density)). The background removes
     * \f$\mathbf k = 0\f$. largest() gives the largest integer along each axis whose term passes
     * the cutoff alone.
     */
    class LatticeSpectrum {
    public:
        LatticeSpectrum() {
            const double reach = std::sqrt(-2.0 * std::log(SERIES_CUTOFF));
            for (unsigned d = 0; d < 3; ++d)
                largest_m[d] = static_cast<int>(std::floor(reach / (SIGMA[d] * waveNumber(d, 1))));
        }

        const TermIndex& largest() const { return largest_m; }
        double waveNumber(unsigned d, int m) const {
            return 2.0 * Kokkos::numbers::pi * m / BOX_LENGTH[d];
        }
        std::array<double, 3> waveVector(const TermIndex& m) const {
            return {waveNumber(0, m[0]), waveNumber(1, m[1]), waveNumber(2, m[2])};
        }

        /// The Gaussian factor \f$\exp(-\frac12\sum_d k_d^2\sigma_d^2)\f$.
        double gaussian(const TermIndex& m) const {
            double exponent = 0.0;
            for (unsigned d = 0; d < 3; ++d)
                exponent += std::pow(waveNumber(d, m[d]) * SIGMA[d], 2);
            return std::exp(-0.5 * exponent);
        }

        /// Whether the sums contain the term: not zero and above the cutoff.
        bool included(const TermIndex& m) const {
            return (m[0] != 0 || m[1] != 0 || m[2] != 0) && gaussian(m) >= SERIES_CUTOFF;
        }

        /// \f$\hat\rho_{\mathbf k}\f$.
        double density(const TermIndex& m) const {
            const double volume = BOX_LENGTH[0] * BOX_LENGTH[1] * BOX_LENGTH[2];
            return CHARGE / volume * gaussian(m);
        }

        /// \f$k_x^2 + k_y^2 + k_z^2/\gamma^2\f$ (E24.typ, Eq. (E24-reference-potentials)).
        double continuumDenominator(const TermIndex& m) const {
            const auto k = waveVector(m);
            return k[0] * k[0] + k[1] * k[1] + k[2] * k[2] / (GAMMA * GAMMA);
        }

    private:
        TermIndex largest_m{};
    };

    /** @brief The symbols of the differences of one level, E24.typ, Eq. (E24-mesh-symbols).
     * @details \f$K_d = (2/h_d)\sin(k_dh_d/2)\f$, \f$\Omega = (2/h_t)\sin(\beta k_zh_t/2)\f$.
     * The mean of the two vector potentials in the magnetic field, Eq. (E24-field-formula),
     * multiplies a term by \f$\cos(\beta k_zh_t/2)\f$ (deduction).
     */
    struct MeshSymbols {
        std::array<double, 3> spacing_m;
        double timeStep_m, beta_m;

        double spatial(unsigned d, double k) const {
            return 2.0 / spacing_m[d] * std::sin(0.5 * k * spacing_m[d]);
        }
        double temporal(double kz) const {
            return 2.0 / timeStep_m * std::sin(0.5 * beta_m * kz * timeStep_m);
        }
        double halfStepCosine(double kz) const { return std::cos(0.5 * beta_m * kz * timeStep_m); }

        /// \f$D_{\mathbf k} = K_x^2 + K_y^2 + K_z^2 - \Omega^2\f$.
        double denominator(const std::array<double, 3>& k) const {
            double sum = 0.0;
            for (unsigned d = 0; d < 3; ++d)
                sum += std::pow(spatial(d, k[d]), 2);
            return sum - std::pow(temporal(k[2]), 2);
        }

        /** @brief \f$\hat\rho^s\f$ and \f$\hat J^s\f$ of the source, Eq. (E24-source-coefficients).
         * @details The factors sinc are the means of \f$e^{i\psi}\f$ over a cell, and over a
         * cell face and one step.
         */
        std::array<double, 2> source(SourceKind kind, const std::array<double, 3>& k,
                                     double density) const {
            if (kind == SourceKind::PointValues)
                return {density, beta_m * density};
            const double across = sinc(0.5 * k[0] * spacing_m[0]) * sinc(0.5 * k[1] * spacing_m[1]);
            return {density * across * sinc(0.5 * k[2] * spacing_m[2]),
                    beta_m * density * across * sinc(0.5 * beta_m * k[2] * timeStep_m)};
        }
    };

    /** @brief The potentials and the derivative symbols of one term.
     * @details derivative_m are \f$K_d\f$ on the mesh and \f$k_d\f$ in the continuum,
     * timeDerivative_m is \f$\Omega\f$ or \f$\beta k_z\f$, average_m the factor of the mean of
     * the two vector potentials. electricZ_m is the factor of \f$E_z\f$: \f$K_z\hat\phi - \Omega
     * \hat A_z\f$ on the mesh, and \f$k_z\hat\phi/\gamma^2\f$ in the continuum, where the two
     * terms cancel up to \f$\gamma^{-2}\f$ (Eq. (E24-reference-fields)).
     */
    struct TermSymbols {
        std::array<double, 3> derivative_m;
        double timeDerivative_m, average_m, scalar_m, vectorZ_m, electricZ_m;
    };

    /** @brief The continuum reference or the steady state of the mesh for one source.
     * @details Continuum: \f$\hat\phi = \hat\rho/(k_x^2+k_y^2+k_z^2/\gamma^2)\f$,
     * \f$\hat A_z = \beta\hat\phi\f$ (Eq. (E24-reference-potentials)). Mesh:
     * \f$\hat\phi = \hat\rho^s/D\f$, \f$\hat A_z = \hat J^s/D\f$ (Eq. (E24-mesh-state)).
     */
    class PlaneWaveSolution {
    public:
        static PlaneWaveSolution continuum() { return PlaneWaveSolution(std::nullopt, {}); }
        static PlaneWaveSolution meshState(const MeshSymbols& mesh, SourceKind source) {
            return PlaneWaveSolution(mesh, source);
        }

        TermSymbols symbols(const LatticeSpectrum& spectrum, const TermIndex& m) const {
            const auto k        = spectrum.waveVector(m);
            const double weight = (m[0] ? 2.0 : 1.0) * (m[1] ? 2.0 : 1.0) * (m[2] ? 2.0 : 1.0);
            const double rho    = weight * spectrum.density(m);
            if (!mesh_m) {
                const double phi = rho / spectrum.continuumDenominator(m);
                return {k, beta() * k[2], 1.0, phi, beta() * phi, k[2] * phi / (GAMMA * GAMMA)};
            }
            const auto& mesh       = *mesh_m;
            const auto [rhoS, jzS] = mesh.source(source_m, k, rho);
            const double phi = rhoS / mesh.denominator(k), vector = jzS / mesh.denominator(k);
            const double omega = mesh.temporal(k[2]), kz = mesh.spatial(2, k[2]);
            return {{mesh.spatial(0, k[0]), mesh.spatial(1, k[1]), kz},
                    omega,
                    mesh.halfStepCosine(k[2]),
                    phi,
                    vector,
                    kz * phi - omega * vector};
        }

    private:
        PlaneWaveSolution(std::optional<MeshSymbols> mesh, SourceKind source)
            : mesh_m(mesh)
            , source_m(source) {}

        std::optional<MeshSymbols> mesh_m;
        SourceKind source_m;
    };

    /** @brief The real coefficients of one quantity and the basis of each axis.
     * @details coefficient_m holds the term \f$(m_x, m_y, m_z)\f$ at
     * \f$(m_x(M_y+1) + m_y)(M_z+1) + m_z\f$, with \f$M_d\f$ from largest_m. The weights
     * \f$w_m\f$ and the signs of the folding are in the coefficients. sine_m is true for an
     * axis whose factor is odd.
     */
    struct FoldedSeries {
        TermIndex largest_m;
        std::vector<double> coefficient_m;
        std::array<bool, 3> sine_m;
    };

    /** @brief The folded coefficient of one quantity for one term.
     * @details With the symbols of PlaneWaveSolution the amplitudes are
     * \f$\hat E_x = -iK_x\hat\phi\f$, \f$\hat E_y = -iK_y\hat\phi\f$,
     * \f$\hat E_z = -i(K_z\hat\phi - \Omega\hat A_z)\f$, \f$\hat B_x = iK_y c\hat A_z\f$ and
     * \f$\hat B_y = -iK_x c\hat A_z\f$ (E24.typ, Eqs. (E24-field-formula), (E24-sheet-field)
     * and (E24-reference-fields), with \f$c = \cos(\beta k_zh_t/2)\f$ on the mesh and 1 in the
     * continuum). One odd factor \f$-io\f$ folds to \f$+o\sin\f$ and \f$+io\f$ to \f$-o\sin\f$.
     */
    inline double foldedCoefficient(SeriesQuantity quantity, const TermSymbols& s) {
        switch (quantity) {
            case SeriesQuantity::ScalarPotential:
                return s.scalar_m;
            case SeriesQuantity::VectorPotentialZ:
                return s.vectorZ_m;
            case SeriesQuantity::ElectricX:
                return s.derivative_m[0] * s.scalar_m;
            case SeriesQuantity::ElectricY:
                return s.derivative_m[1] * s.scalar_m;
            case SeriesQuantity::ElectricZ:
                return s.electricZ_m;
            case SeriesQuantity::MagneticX:
                return -s.derivative_m[1] * s.average_m * s.vectorZ_m;
            case SeriesQuantity::MagneticY:
                return s.derivative_m[0] * s.average_m * s.vectorZ_m;
        }
        throw std::invalid_argument("Unknown E24 series quantity");
    }

    /// The axes along which a quantity has a sine: the axis of its odd factor.
    inline std::array<bool, 3> sineAxes(SeriesQuantity quantity) {
        const bool x =
            quantity == SeriesQuantity::ElectricX || quantity == SeriesQuantity::MagneticY;
        const bool y =
            quantity == SeriesQuantity::ElectricY || quantity == SeriesQuantity::MagneticX;
        return {x, y, quantity == SeriesQuantity::ElectricZ};
    }

    /// Fold the sum of one quantity of a solution over every included term.
    inline FoldedSeries foldSeries(const LatticeSpectrum& spectrum,
                                   const PlaneWaveSolution& solution, SeriesQuantity quantity) {
        const auto& M = spectrum.largest();
        FoldedSeries series{M, std::vector<double>((M[0] + 1) * (M[1] + 1) * (M[2] + 1), 0.0),
                            sineAxes(quantity)};
        std::size_t index = 0;
        for (int mx = 0; mx <= M[0]; ++mx)
            for (int my = 0; my <= M[1]; ++my)
                for (int mz = 0; mz <= M[2]; ++mz, ++index)
                    if (spectrum.included({mx, my, mz}))
                        series.coefficient_m[index] =
                            foldedCoefficient(quantity, solution.symbols(spectrum, {mx, my, mz}));
        return series;
    }

    /// The term with the smallest \f$\lvert D_{\mathbf k}\rvert/(k_x^2+k_y^2+k_z^2/\gamma^2)\f$.
    struct SmallestDenominator {
        double ratio_m;
        TermIndex mode_m;
    };

    /** @brief Find the term that the start section of E24.typ names.
     * @details The ratio is signed. Of several terms with the same magnitude the first in the
     * order of \f$m_x\f$, then \f$m_y\f$, then \f$m_z\f$ wins.
     * @throws std::domain_error If a term has \f$D_{\mathbf k} = 0\f$: the steady state of the
     * mesh then does not exist.
     */
    inline SmallestDenominator smallestDenominator(const LatticeSpectrum& spectrum,
                                                   const MeshSymbols& mesh) {
        SmallestDenominator result{std::numeric_limits<double>::infinity(), {0, 0, 0}};
        const auto& M = spectrum.largest();
        for (int mx = 0; mx <= M[0]; ++mx)
            for (int my = 0; my <= M[1]; ++my)
                for (int mz = 0; mz <= M[2]; ++mz) {
                    const TermIndex m{mx, my, mz};
                    if (!spectrum.included(m))
                        continue;
                    const double ratio =
                        mesh.denominator(spectrum.waveVector(m)) / spectrum.continuumDenominator(m);
                    if (ratio == 0.0 || !std::isfinite(ratio))
                        throw std::domain_error("A term of E24 has no steady state on the mesh");
                    if (std::abs(ratio) < std::abs(result.ratio_m))
                        result = {ratio, m};
                }
        return result;
    }

    /// A box of global cell indices: first index and number of indices along each axis.
    struct IndexBox {
        std::array<int, 3> first_m, count_m;
    };

    /// The place in the cell and the time of the samples of one quantity.
    inline std::pair<Quantity, unsigned> samplePlace(SeriesQuantity quantity) {
        switch (quantity) {
            case SeriesQuantity::ScalarPotential:
                return {Quantity::Phi, 0};
            case SeriesQuantity::VectorPotentialZ:
                return {Quantity::VectorPotential, 2};
            case SeriesQuantity::ElectricX:
                return {Quantity::Electric, 0};
            case SeriesQuantity::ElectricY:
                return {Quantity::Electric, 1};
            case SeriesQuantity::ElectricZ:
                return {Quantity::Electric, 2};
            case SeriesQuantity::MagneticX:
                return {Quantity::Magnetic, 0};
            case SeriesQuantity::MagneticY:
                return {Quantity::Magnetic, 1};
        }
        throw std::invalid_argument("Unknown E24 series quantity");
    }

    /** @brief The coordinates \f$x-a\f$, \f$y\f$ and \f$z-\beta t\f$ of the samples in a box.
     * @details The place of a sample is the cell center plus the offset that the LevelContract
     * gives for the quantity, in physical coordinates (BOX_LOWER is the lower corner of the
     * cell (0, 0, 0)). \f$\beta t\f$ is reduced by whole periods as in the source; every
     * \f$k_z\f$ is a multiple of \f$2\pi/L_z\f$, so the phase does not change.
     */
    inline std::array<std::vector<double>, 3> sampleCoordinates(const LevelContract& contract,
                                                                SeriesQuantity quantity,
                                                                double time, const IndexBox& box,
                                                                const std::array<double, 3>& h) {
        const auto [place, component] = samplePlace(quantity);
        const auto offset             = contract.positionOffset(place, component);
        const std::array<double, 3> origin{AXIS_X, 0.0, reducedShift(beta(), time, BOX_LENGTH[2])};
        std::array<std::vector<double>, 3> coordinates;
        for (unsigned d = 0; d < 3; ++d)
            for (int n = 0; n < box.count_m[d]; ++n)
                coordinates[d].push_back(
                    BOX_LOWER[d] + (box.first_m[d] + n + 0.5 + offset[d]) * h[d] - origin[d]);
        return coordinates;
    }

    /** @brief The sum of one quantity after the sums over \f$m_x\f$ and \f$m_y\f$.
     * @details partial_m holds \f$T(m_z, j, i)\f$ and zBasis_m the cosine or sine of
     * \f$k_z(z_k-\beta t)\f$ at \f$(m_z, k)\f$. The call operator sums over \f$m_z\f$ and returns
     * the quantity at the sample (i, j, k), counted from the first index of the box.
     */
    struct SampledSeries {
        Kokkos::View<double***> partial_m;
        Kokkos::View<double**> zBasis_m;

        KOKKOS_INLINE_FUNCTION double operator()(int i, int j, int k) const {
            double sum = 0.0;
            for (int m = 0; m < static_cast<int>(partial_m.extent(0)); ++m)
                sum += partial_m(m, j, i) * zBasis_m(m, k);
            return sum;
        }
    };

    namespace fourierDetail {
        /// Cosine or sine of \f$k_mX_n\f$ at (m, n) on the device.
        inline Kokkos::View<double**> basis(const std::vector<double>& coordinates, int largest,
                                            double waveSpacing, bool sine) {
            Kokkos::View<double**> table("E24 basis", largest + 1, coordinates.size());
            auto host = Kokkos::create_mirror_view(table);
            for (int m = 0; m <= largest; ++m)
                for (std::size_t n = 0; n < coordinates.size(); ++n) {
                    const double phase = m * waveSpacing * coordinates[n];
                    host(m, n)         = sine ? std::sin(phase) : std::cos(phase);
                }
            Kokkos::deep_copy(table, host);
            return table;
        }

        /// The folded coefficients on the device at \f$(m_x, m_y, m_z)\f$.
        inline Kokkos::View<double***> coefficients(const FoldedSeries& series) {
            const auto& M = series.largest_m;
            Kokkos::View<double***> view("E24 coefficients", M[0] + 1, M[1] + 1, M[2] + 1);
            auto host         = Kokkos::create_mirror_view(view);
            std::size_t index = 0;
            for (int mx = 0; mx <= M[0]; ++mx)
                for (int my = 0; my <= M[1]; ++my)
                    for (int mz = 0; mz <= M[2]; ++mz)
                        host(mx, my, mz) = series.coefficient_m[index++];
            Kokkos::deep_copy(view, host);
            return view;
        }

        /// \f$T_1(m_y, m_z, i) = \sum_{m_x} c(m_x, m_y, m_z) X(m_x, i)\f$.
        inline Kokkos::View<double***> sumAlongX(Kokkos::View<double***> c,
                                                 Kokkos::View<double**> x) {
            const int ny = c.extent(1), nz = c.extent(2), ni = x.extent(1);
            Kokkos::View<double***> result("E24 sum over m_x", ny, nz, ni);
            Kokkos::parallel_for(
                "E24 sum over m_x", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {ny, nz, ni}),
                KOKKOS_LAMBDA(int my, int mz, int i) {
                    double sum = 0.0;
                    for (int mx = 0; mx < static_cast<int>(c.extent(0)); ++mx)
                        sum += c(mx, my, mz) * x(mx, i);
                    result(my, mz, i) = sum;
                });
            return result;
        }

        /// \f$T(m_z, j, i) = \sum_{m_y} T_1(m_y, m_z, i) Y(m_y, j)\f$.
        inline Kokkos::View<double***> sumAlongY(Kokkos::View<double***> t1,
                                                 Kokkos::View<double**> y) {
            const int nz = t1.extent(1), nj = y.extent(1), ni = t1.extent(2);
            Kokkos::View<double***> result("E24 sum over m_y", nz, nj, ni);
            Kokkos::parallel_for(
                "E24 sum over m_y", Kokkos::MDRangePolicy<Kokkos::Rank<3>>({0, 0, 0}, {nz, nj, ni}),
                KOKKOS_LAMBDA(int mz, int j, int i) {
                    double sum = 0.0;
                    for (int my = 0; my < static_cast<int>(t1.extent(0)); ++my)
                        sum += t1(my, mz, i) * y(my, j);
                    result(mz, j, i) = sum;
                });
            return result;
        }
    }  // namespace fourierDetail

    /** @brief Sum a folded series over \f$m_x\f$ and \f$m_y\f$ at the given coordinates.
     * @details The cost is \f$(M_y+1)(M_z+1)n_x(M_x+1) + (M_z+1)n_yn_x(M_y+1)\f$ products,
     * and the caller adds \f$M_z+1\f$ products per sample. The kernels run on the default
     * execution space; only the tables and the coefficients are copied from the host.
     */
    inline SampledSeries sampleSeries(const FoldedSeries& series,
                                      const std::array<std::vector<double>, 3>& coordinates) {
        const LatticeSpectrum spectrum;
        std::array<Kokkos::View<double**>, 3> tables;
        for (unsigned d = 0; d < 3; ++d)
            tables[d] = fourierDetail::basis(coordinates[d], series.largest_m[d],
                                             spectrum.waveNumber(d, 1), series.sine_m[d]);
        const auto alongX =
            fourierDetail::sumAlongX(fourierDetail::coefficients(series), tables[0]);
        const auto alongY = fourierDetail::sumAlongY(alongX, tables[1]);
        Kokkos::fence();
        return {alongY, tables[2]};
    }
}  // namespace chdr::experiments::e24
