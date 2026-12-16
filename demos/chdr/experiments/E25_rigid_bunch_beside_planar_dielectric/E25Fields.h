/** @file E25Fields.h
 * @brief E25.meas04 to E25.meas06 of E25.typ: the gated fields at the probe in the dielectric,
 * on the profile along x and on the profiles along y, and their files probe.csv, profile_x.csv,
 * profiles_y.bin and profiles_y_samples.csv.
 * @details A FourierProbe with the periodic Hann window of the gate transforms the fields of
 * each set of cells. Divided by PASSAGE_DIVISOR, a gated transform is the amplitude of one
 * passage (E25.typ, Eq. (E25-passage)). An electric amplitude is written in V s/m, a magnetic
 * one as \f$\tilde H = \tilde B/\mu_0\f$ in A s/m. E25.meas07 needs no output of its own: its
 * fit reads the amplitudes of profiles_y.bin. For the comparison of \f$\varepsilon_x E_x\f$ on
 * the interface (E25.meas05), run.json holds \f$\varepsilon_x\f$ of the sample of \f$E_x\f$
 * there. The cell indices follow E25Setup.h. A place is
 * written in the coordinates of E25.typ, in millimeters: the mesh coordinate plus the lower
 * corner \f$(a - D, -Y, -L_z/2)\f$ of the cell (0, 0, 0).
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <array>
#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mpi.h>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/base/LevelContract.h"
#include "core/input/UnitSystem.h"
#include "core/material/MaterialOwner.h"
#include "core/material/O1VSCoefficients.h"
#include "experiments/E18E19_oblique_incidence_on_planar_dielectric_interface/E18E19Output.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Energy.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Gates.h"
#include "experiments/E25_rigid_bunch_beside_planar_dielectric/E25Setup.h"
#include "opt-in/diagnostics/FourierProbe.h"

namespace chdr::experiments::e25 {
    static_assert(std::endian::native == std::endian::little,
                  "profiles_y.bin holds little-endian doubles, written in the native byte order");

    /// Depth of the lower x-face of the probe below the interface, in millimeters (E25.meas04).
    inline constexpr double PROBE_DEPTH = 1.0;
    /// Depth below the interface at which the profile along x starts, in millimeters
    /// (E25.meas05).
    inline constexpr double PROFILE_DEPTH = 20.0;
    /// The profile along x ends this many \f$\sigma_\perp\f$ below the track (E25.meas05).
    inline constexpr double PROFILE_CLEARANCE_IN_WIDTHS = 4.0;
    /// The profile q = 1, ..., PROFILE_COUNT along y has its lower x-faces at the depth
    /// \f$(3q - 1)\f$ mm, with the spacing PROFILE_SPACING in millimeters (E25.meas06).
    inline constexpr int PROFILE_COUNT          = 13;
    inline constexpr double PROFILE_SPACING     = 3.0;
    inline constexpr const char* PROBE_COLUMNS  = "gate,gap_mm,m,component,x_mm,y_mm,z_mm,re,im";
    inline constexpr const char* SAMPLE_COLUMNS = "q,component,j,x_mm,y_mm,z_mm";

    /** @brief The cells of E25.meas04 to E25.meas06 for the gap of a main run.
     * @details corner_m is the place of the mesh origin in the coordinates of E25.typ. probe_m
     * is the cell \f$(i, j_0, k_0)\f$ with the lower corner \f$(-1, 0, 0)\f$ mm, profileX_m
     * the cells \f$(i, j_0, k_0)\f$ with centers \f$-20 \le x_i \le a - 4\sigma_\perp\f$ mm, and
     * profilesY_m[q - 1] the cells \f$(i_q, j, k_0)\f$ of the profile q along y.
     */
    struct FieldPlaces {
        double gap_m;
        std::array<double, 3> corner_m;
        diagnostics::ProbeBox probe_m, profileX_m;
        std::array<diagnostics::ProbeBox, PROFILE_COUNT> profilesY_m;
    };

    /** @brief The first and the last cell index whose centers lie between the mesh coordinates
     * `lower` and `upper`, with p cells per millimeter.
     * @details The center of the cell i lies at \f$(i + 1/2)/p\f$. The tolerance of
     * \f$10^{-9}\f$ cells keeps a center that lies on a bound.
     */
    inline std::array<int, 2> cellsWithCenters(double lower, double upper, int level) {
        return {static_cast<int>(std::ceil(lower * level - 0.5 - 1e-9)),
                static_cast<int>(std::floor(upper * level - 0.5 + 1e-9))};
    }

    /// The cells of the profiles q = 1, ..., PROFILE_COUNT along y, at the index q - 1.
    using ProfileBoxes = std::array<diagnostics::ProbeBox, PROFILE_COUNT>;

    /** @brief The profiles along y below the interface at the mesh coordinate `interface`.
     * @details A profile holds every cell row except the outermost row at each Mur face along
     * y, whose potentials the Mur update sets. These two rows lie outside the window along y of
     * E25.meas06.
     */
    inline ProfileBoxes profilesAlongY(const BoxSize& box, double interface, int level,
                                       int layerZ) {
        ProfileBoxes profiles;
        const int lastRow = cellCount(2.0 * box.halfY_m, level) - 2;
        for (int q = 1; q <= PROFILE_COUNT; ++q) {
            const int i     = cellCount(interface - (PROFILE_SPACING * q - 1.0), level);
            profiles[q - 1] = {{i, 1, layerZ}, {i, lastRow, layerZ}};
        }
        return profiles;
    }

    /** @brief The cells of the field measurements of a main run.
     * @details \f$j_0\f$ is the cell layer \f$0 < y < h_y\f$ and \f$k_0\f$ the cell layer
     * \f$0 < z < h_z\f$, at the mesh coordinates \f$Y\f$ and \f$L_z/2\f$.
     * @throws std::bad_optional_access For a control run, which has no gap.
     */
    inline FieldPlaces fieldPlaces(const RunPlan& plan) {
        const auto& box        = plan.case_m.box_m;
        const double gap       = plan.gap_m.value();
        const int p            = plan.level_m;
        const double interface = interfaceMeshX(box, gap);
        const int j0 = cellCount(box.halfY_m, p), k0 = cellCount(0.5 * LENGTH_Z, 2.0 * p);
        const int probe    = cellCount(interface - PROBE_DEPTH, p);
        const auto profile = cellsWithCenters(
            interface - PROFILE_DEPTH,
            box.dielectric_m - PROFILE_CLEARANCE_IN_WIDTHS * plan.bunch_m.sigmaPerp_m, p);
        return {gap,
                {gap - box.dielectric_m, -box.halfY_m, -0.5 * LENGTH_Z},
                {{probe, j0, k0}, {probe, j0, k0}},
                {{profile[0], j0, k0}, {profile[1], j0, k0}},
                profilesAlongY(box, interface, p, k0)};
    }

    /// True if the box is not empty and does not reach the outermost cell layer of an axis with
    /// Mur faces (x and y).
    inline bool insideOpenFaces(const diagnostics::ProbeBox& box, const std::array<int, 3>& cells) {
        bool inside = true;
        for (unsigned d = 0; d < 3; ++d) {
            const int margin = d < 2 ? 1 : 0;
            inside &= box.first_m[d] >= margin && box.first_m[d] <= box.last_m[d]
                      && box.last_m[d] <= cells[d] - 1 - margin;
        }
        return inside;
    }

    /** @brief Refuse field places that are empty or that reach the outermost cell layers along x
     * or y.
     * @details FourierProbe refuses such a box only when the gate opens, after the waiting
     * time. This check runs before the start.
     * @throws std::invalid_argument If the places do not fit.
     */
    inline void requireFieldPlaces(const FieldPlaces& places, const std::array<int, 3>& cells) {
        bool inside =
            insideOpenFaces(places.probe_m, cells) && insideOpenFaces(places.profileX_m, cells);
        for (const auto& profile : places.profilesY_m)
            inside &= insideOpenFaces(profile, cells);
        if (!inside)
            throw std::invalid_argument("The E25 field probes do not fit into the box");
    }

    /** @brief The cell of the profile along x whose sample of \f$E_x\f$ lies on the interface
     * x = 0 (E25.meas05).
     * @details The sample of \f$E_x\f$ of the cell i lies at the mesh coordinate
     * \f$(i + 1/2 + \delta)/p\f$ along x, with the offset \f$\delta\f$ of the LevelContract.
     * The interface lies at the mesh coordinate \f$-c_x\f$, with the lower corner \f$c\f$ of
     * the mesh in the coordinates of E25.typ.
     * @throws std::logic_error If no cell of the profile has its sample of \f$E_x\f$ there.
     */
    inline std::array<int, 3> interfaceSampleCell(const FieldPlaces& places,
                                                  const LevelContract& contract, int level) {
        const double offset = contract.positionOffset(Quantity::Electric, 0)[0];
        const double place  = -places.corner_m[0] * level - 0.5 - offset;
        const int i         = static_cast<int>(std::lround(place));
        const auto& profile = places.profileX_m;
        if (!(std::abs(place - i) <= 1e-9) || i < profile.first_m[0] || i > profile.last_m[0])
            throw std::logic_error("No E_x sample of the E25 profile along x is on the interface");
        return {i, profile.first_m[1], profile.first_m[2]};
    }

    /** @brief The relative permittivity \f$\varepsilon_x\f$ of O1VS at the sample of \f$E_x\f$
     * of a cell, as the solver uses it (E25.meas05).
     * @details O1VSOperator pairs \f$A_x\f$ of the cell i, and with it \f$E_x\f$, with the
     * coefficient HarmonicFace<0> at the index i: the harmonic mean of the permittivities of
     * the cells i and i + 1 [eymard2000FiniteVolume, section 7.1, Example 7.1, p. 22].
     * MaterialOwner keeps one field of this coefficient, which the solver reads, so the value
     * here is the value of the update. The rank that owns the cell copies it from the device,
     * and one MPI sum gives it to every rank. Every rank must call this function with the same
     * cell.
     * @throws std::runtime_error If not exactly one rank owns the cell.
     */
    inline double facePermittivityX(const material::MaterialOwner& owner,
                                    const std::array<int, 3>& cell) {
        const auto coefficient = owner.derive(material::HarmonicFace<0>{});
        const auto local       = owner.layout().getLocalNDIndex();
        std::array<double, 2> found{0.0, 0.0};
        bool owned = true;
        int index[3];
        for (unsigned d = 0; d < 3; ++d) {
            const int ghost = (int(coefficient.extent(d)) - int(local[d].length())) / 2;
            owned &= cell[d] >= local[d].first() && cell[d] <= local[d].last();
            index[d] = cell[d] - local[d].first() + ghost;
        }
        if (owned) {
            Kokkos::deep_copy(found[0], Kokkos::subview(coefficient, index[0], index[1], index[2]));
            found[1] = 1.0;
        }
        MPI_Allreduce(MPI_IN_PLACE, found.data(), 2, MPI_DOUBLE, MPI_SUM, owner.layout().comm);
        if (found[1] != 1.0)
            throw std::runtime_error("Not exactly one rank owns the cell of the E25 epsilon_x");
        return found[0];
    }

    /// E25.meas04: \f$E_x\f$, \f$E_y\f$, \f$E_z\f$, \f$B_x\f$, \f$B_y\f$ and \f$B_z\f$.
    inline std::vector<diagnostics::ProbeChannel> probeChannels() {
        return {{Quantity::Electric, 0}, {Quantity::Electric, 1}, {Quantity::Electric, 2},
                {Quantity::Magnetic, 0}, {Quantity::Magnetic, 1}, {Quantity::Magnetic, 2}};
    }

    /// E25.meas05: \f$E_x\f$, \f$E_z\f$ and \f$B_y\f$, the components at \f$y = h_y/2\f$.
    inline std::vector<diagnostics::ProbeChannel> profileXChannels() {
        return {{Quantity::Electric, 0}, {Quantity::Electric, 2}, {Quantity::Magnetic, 1}};
    }

    /// E25.meas06: \f$E_y\f$, \f$E_z\f$, \f$B_y\f$ and \f$B_z\f$, the components along
    /// \f$\mathbf e_\mathrm{tr}\f$.
    inline std::vector<diagnostics::ProbeChannel> profileYChannels() {
        return {{Quantity::Electric, 1},
                {Quantity::Electric, 2},
                {Quantity::Magnetic, 1},
                {Quantity::Magnetic, 2}};
    }

    /// Refuse a channel that is not a Cartesian component of \f$\mathbf E\f$ or \f$\mathbf B\f$.
    inline void requireFieldChannel(const diagnostics::ProbeChannel& channel) {
        if ((channel.quantity_m != Quantity::Electric && channel.quantity_m != Quantity::Magnetic)
            || channel.component_m > 2)
            throw std::invalid_argument("The E25 field files hold components of E and B only");
    }

    /// The name of a channel in the files: Ex, Ey, Ez, Hx, Hy or Hz.
    inline std::string componentName(const diagnostics::ProbeChannel& channel) {
        requireFieldChannel(channel);
        const char field = channel.quantity_m == Quantity::Electric ? 'E' : 'H';
        return {field, "xyz"[channel.component_m]};
    }

    /** @brief The factor from the gated transform of a channel to the amplitude of one passage
     * in SI units: V s/m for \f$\tilde E\f$, A s/m for \f$\tilde H = \tilde B/\mu_0\f$.
     * @details A transform has the unit of the field times a time. UnitSystem converts both, and
     * \f$1/\mu_0 = \varepsilon_0c_\mathrm{vac}^2\f$ [mohr2025Codata2022, Table XXXIII,
     * p. 025002-45], with the constants of UnitSystem.
     * @pre The units are SI, as requireScales() demands of every E25 input.
     */
    inline double amplitudeFactor(const diagnostics::ProbeChannel& channel,
                                  const input::UnitSystem& units) {
        requireFieldChannel(channel);
        const double c          = input::UnitSystem::SPEED_OF_LIGHT_SI;
        const double inverseMu0 = input::UnitSystem::VACUUM_PERMITTIVITY_SI * c * c;
        const double field      = channel.quantity_m == Quantity::Electric
                                      ? units.electricFactor()
                                      : units.magneticFactor() * inverseMu0;
        return field * units.timeFactor() / PASSAGE_DIVISOR;
    }

    /// The place of a sample of a record in the coordinates of E25.typ, in millimeters.
    inline std::array<double, 3> samplePlace(const diagnostics::ProbeRecord& record,
                                             std::size_t cell, std::size_t channel,
                                             const std::array<double, 3>& corner) {
        const auto& mesh = record.coordinates_m.at(cell * record.channels_m.size() + channel);
        return {mesh[0] + corner[0], mesh[1] + corner[1], mesh[2] + corner[2]};
    }

    /** @brief The amplitude of one passage of a sample of a record, with its factor.
     * @throws std::runtime_error If the amplitude is not finite.
     */
    inline std::complex<double> amplitude(const diagnostics::ProbeRecord& record, std::size_t cell,
                                          std::size_t channel, std::size_t f, double factor) {
        const auto value = factor * record.value(cell, channel, f);
        if (!std::isfinite(value.real()) || !std::isfinite(value.imag()))
            throw std::runtime_error("An E25 field amplitude is not finite");
        return value;
    }

    /** @brief The rows of a record in the columns of probe.csv, for each frequency, channel and
     * cell, with the cells in the order of the record.
     * @details The frequency index f of the record is m - 1.
     */
    inline void writeRows(std::ofstream& file, int gate, const FieldPlaces& places,
                          const diagnostics::ProbeRecord& record, const input::UnitSystem& units) {
        for (std::size_t f = 0; f < record.frequencies_m.size(); ++f)
            for (std::size_t c = 0; c < record.channels_m.size(); ++c) {
                const auto& channel = record.channels_m[c].channel_m;
                const double factor = amplitudeFactor(channel, units);
                for (std::size_t cell = 0; cell < record.indices_m.size(); ++cell) {
                    const auto place = samplePlace(record, cell, c, places.corner_m);
                    const auto value = amplitude(record, cell, c, f, factor);
                    file << gate << ',' << places.gap_m << ',' << f + 1 << ','
                         << componentName(channel) << ',' << place[0] << ',' << place[1] << ','
                         << place[2] << ',' << value.real() << ',' << value.imag() << '\n';
                }
            }
    }

    /// The amplitudes of one profile along y in the order [m][component][j][re, im] of
    /// profiles_y.bin.
    inline std::vector<double> profileBlock(const diagnostics::ProbeRecord& record,
                                            const input::UnitSystem& units) {
        std::vector<double> block;
        for (std::size_t f = 0; f < record.frequencies_m.size(); ++f)
            for (std::size_t c = 0; c < record.channels_m.size(); ++c) {
                const double factor = amplitudeFactor(record.channels_m[c].channel_m, units);
                for (std::size_t cell = 0; cell < record.indices_m.size(); ++cell) {
                    const auto value = amplitude(record, cell, c, f, factor);
                    block.push_back(value.real());
                    block.push_back(value.imag());
                }
            }
        return block;
    }

    /// The rows of the profile q in profiles_y_samples.csv, in the order [component][j] of
    /// profiles_y.bin, with the cell index j along y.
    inline void writeSamples(std::ofstream& file, int q, const diagnostics::ProbeRecord& record,
                             const std::array<double, 3>& corner) {
        for (std::size_t c = 0; c < record.channels_m.size(); ++c)
            for (std::size_t cell = 0; cell < record.indices_m.size(); ++cell) {
                const auto place = samplePlace(record, cell, c, corner);
                file << q << ',' << componentName(record.channels_m[c].channel_m) << ','
                     << record.indices_m[cell][1] << ',' << place[0] << ',' << place[1] << ','
                     << place[2] << '\n';
            }
    }

    /** @brief The probes of E25.meas04 to E25.meas06 during one gate.
     * @details One probe for the probe cell, one for the profile along x and one for each
     * profile along y, all with the periodic Hann window of the gate. Construct them at the
     * first solve of the gate.
     */
    class FieldProbes {
    public:
        FieldProbes(Solver& solver, const FieldPlaces& places, const Gate& gate, int stepsPerPass)
            : solver_m(solver)
            , gate_m(gate)
            , frequencies_m(measuredFrequencies(stepsPerPass))
            , probe_m(makeProbe(places.probe_m, probeChannels()))
            , profileX_m(makeProbe(places.profileX_m, profileXChannels())) {
            for (const auto& profile : places.profilesY_m)
                profilesY_m.push_back(makeProbe(profile, profileYChannels()));
        }

        /// Add the fields of the current solve to every transform.
        void sample() {
            probe_m->sample();
            profileX_m->sample();
            for (auto& profile : profilesY_m)
                profile->sample();
        }

        const Probe& probe() const { return *probe_m; }
        const Probe& profileX() const { return *profileX_m; }
        /// The profile q = 1, ..., PROFILE_COUNT along y.
        const Probe& profileY(int q) const { return *profilesY_m.at(q - 1); }

    private:
        /// A probe of the gate on the cells of the box, with the periodic Hann window.
        std::unique_ptr<Probe> makeProbe(const diagnostics::ProbeBox& box,
                                         std::vector<diagnostics::ProbeChannel> channels) const {
            return std::make_unique<Probe>(solver_m, box, std::move(channels), frequencies_m,
                                           gate_m.firstSolve_m, gate_m.solves_m,
                                           diagnostics::ProbeWindow::Hann);
        }

        Solver& solver_m;
        Gate gate_m;
        std::vector<double> frequencies_m;
        std::unique_ptr<Probe> probe_m, profileX_m;
        std::vector<std::unique_ptr<Probe>> profilesY_m;
    };

    /** @brief The files of E25.meas04 to E25.meas06 of a main run.
     * @details Rank zero opens and writes every file. All ranks call every function in the same
     * order, and a failure of rank zero throws on every rank (e18e19::outputDetail::onRoot()).
     * The probes of a gate are gathered one after the other, so rank zero holds one record at a
     * time. profiles_y.bin receives the block [gap][q][m][component][j][re, im] of each gate in
     * the order of the gates, with one gap. profiles_y_samples.csv is written at the first
     * gate, because the places do not change.
     */
    class FieldFiles {
    public:
        FieldFiles(const std::string& directory, const FieldPlaces& places,
                   const input::UnitSystem& units, MPI_Comm communicator)
            : places_m(places)
            , units_m(units)
            , communicator_m(communicator) {
            onRoot([&] {
                e18e19::outputDetail::openCsv(probe_m, directory, "probe.csv", PROBE_COLUMNS);
                e18e19::outputDetail::openCsv(profileX_m, directory, "profile_x.csv",
                                              PROBE_COLUMNS);
                e18e19::outputDetail::openCsv(samples_m, directory, "profiles_y_samples.csv",
                                              SAMPLE_COLUMNS);
                profilesY_m.exceptions(std::ios::failbit | std::ios::badbit);
                profilesY_m.open(std::filesystem::path(directory) / "profiles_y.bin",
                                 std::ios::binary);
            });
        }

        const FieldPlaces& places() const { return places_m; }

        /// Gather the probes of one gate and write their amplitudes. Collective.
        void write(int gate, const FieldProbes& probes) {
            const auto probe = probes.probe().gather();
            onRoot([&] {
                writeRows(probe_m, gate, places_m, probe, units_m);
            });
            const auto profileX = probes.profileX().gather();
            onRoot([&] {
                writeRows(profileX_m, gate, places_m, profileX, units_m);
            });
            for (int q = 1; q <= PROFILE_COUNT; ++q)
                writeProfile(q, probes.profileY(q).gather());
            samplesWritten_m = true;
            onRoot([&] {
                probe_m.flush();
                profileX_m.flush();
                profilesY_m.flush();
                samples_m.flush();
            });
        }

        /// Close every file on rank zero.
        void finish() {
            onRoot([&] {
                probe_m.close();
                profileX_m.close();
                profilesY_m.close();
                samples_m.close();
            });
        }

    private:
        template <class Action>
        void onRoot(Action action) {
            e18e19::outputDetail::onRoot(communicator_m, action, "E25");
        }

        /// The block of the profile q, and at the first gate its sample places.
        void writeProfile(int q, const diagnostics::ProbeRecord& record) {
            onRoot([&] {
                if (!samplesWritten_m)
                    writeSamples(samples_m, q, record, places_m.corner_m);
                const auto block = profileBlock(record, units_m);
                profilesY_m.write(reinterpret_cast<const char*>(block.data()),
                                  static_cast<std::streamsize>(block.size() * sizeof(double)));
            });
        }

        FieldPlaces places_m;
        input::UnitSystem units_m;
        MPI_Comm communicator_m;
        std::ofstream probe_m, profileX_m, profilesY_m, samples_m;
        bool samplesWritten_m = false;
    };
}  // namespace chdr::experiments::e25
