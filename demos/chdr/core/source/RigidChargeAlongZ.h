/** @file RigidChargeAlongZ.h
 * @brief Charge and current density of a charge distribution that keeps its shape and moves with
 * a constant velocity along z, written as cell and face amounts that satisfy the discrete
 * continuity equation of the solver up to rounding.
 */
#pragma once

#include <Kokkos_Core.hpp>

#include <cmath>
#include <concepts>
#include <stdexcept>

#include "core/base/LevelContract.h"
#include "core/solver/BoxSetup.h"
#include "core/solver/ChdrSolver.h"

namespace chdr::source {
    /** @brief The charge of a rigid charge distribution in one box of comoving coordinates.
     * @details A distribution that keeps its shape and moves with the velocity \f$\beta\f$ along
     * z has the density \f$\rho(x,y,z,t) = \rho_0(x,y,\zeta)\f$ with the comoving coordinate
     * \f$\zeta = z - \beta t\f$. A model returns the charge
     * \f[
     *   Q(x_a,x_b,y_a,y_b,\zeta_a,\zeta_b)
     *   = \int_{x_a}^{x_b}\int_{y_a}^{y_b}\int_{\zeta_a}^{\zeta_b}\rho_0\,
     *     \mathrm{d}\zeta\,\mathrm{d}y\,\mathrm{d}x .
     * \f]
     * Q must be additive along \f$\zeta\f$, \f$Q(\ldots,a,b) + Q(\ldots,b,c) = Q(\ldots,a,c)\f$,
     * as every integral of a density is. Then \f$Q(\ldots,b,a) = -Q(\ldots,a,b)\f$.
     * In a box that is periodic along z with the length \f$L_z\f$, Q must also be periodic,
     * \f$Q(\ldots,a+L_z,b+L_z) = Q(\ldots,a,b)\f$, because the source on the mesh is periodic.
     * The model has no time argument: a distribution that changes its shape cannot be written
     * as such a model. The model is copied into device kernels and must not refer to host memory.
     */
    template <class Model>
    concept RigidChargeModel =
        std::copy_constructible<Model> && requires(const Model& model, double coordinate) {
            {
                model(coordinate, coordinate, coordinate, coordinate, coordinate, coordinate)
            } -> std::same_as<double>;
        };

    /// Mesh widths, time step and z period that a RigidChargeAlongZ copies from the solver.
    struct RigidChargeGeometry {
        Kokkos::Array<double, 3> spacing_m;
        double timeStep_m;
        /// Length of the box along z if z is periodic, otherwise zero.
        double periodZ_m;
    };

    /** @brief Source of a rigid charge for ChDRSimulationManager::setSourceSampler().
     * @details writeSource() calls this sampler at the place and the time of each source
     * component, which the LevelContract gives. For the charge density at the center of the
     * cell \f$\mathbf i\f$ and the time \f$t\f$, and for \f$J_z\f$ on the face at \f$z_f\f$
     * and the time \f$t_k\f$, it returns
     * \f[
     *   \rho_{\mathbf i} = \frac{Q(\ldots, z_{\mathbf i} - h_z/2 - \beta t,\;
     *                              z_{\mathbf i} + h_z/2 - \beta t)}{h_x h_y h_z},
     *   \qquad
     *   J_z = \frac{Q(\ldots, z_f - \beta t_{k+1/2},\; z_f - \beta t_{k-1/2})}{h_x h_y h_t},
     * \f]
     * with the x and y extent of the cell in place of the dots. \f$J_x\f$ and \f$J_y\f$ are
     * zero. The first value is the charge of the cell, the second the charge that crosses the
     * face from \f$t_{k-1/2}\f$ to \f$t_{k+1/2}\f$. For every additive Q the change of the
     * charge of a cell over this interval equals the charge that crosses its two faces normal
     * to z, term by term. This is the integral form of the continuity equation
     * [fitzpatrick2014ClassicalElectromagnetism, Eq. (1.8)] for one cell (deduction), so the
     * continuity residual of the staggered update is zero up to rounding. That residual drives
     * the discrete gauge residual [christlieb2024GaugeConserving, Lemma 3.3, Eq. (38)].
     *
     * Two measures keep the rounding error independent of the run length. The interval of a
     * face uses the times \f$(k \mp 1/2)h_t\f$, computed as LevelContract::labelTime computes
     * the times of the two charge samples, so a cell and its faces use the same numbers. On a
     * periodic z axis, \f$\beta t\f$ is reduced by whole periods before it is subtracted from z,
     * so the arguments of Q stay of the size of the box. Construct the sampler with
     * makeRigidChargeAlongZ(), which checks the solver.
     * @tparam Model A RigidChargeModel.
     */
    template <RigidChargeModel Model>
    class RigidChargeAlongZ {
    public:
        /// Prefer makeRigidChargeAlongZ(), which takes the geometry from a checked solver.
        RigidChargeAlongZ(Model model, double beta, RigidChargeGeometry geometry)
            : model_m(model)
            , beta_m(beta)
            , geometry_m(geometry) {}

        /// Charge density for component 0, \f$J_z\f$ for component 3, zero otherwise.
        KOKKOS_INLINE_FUNCTION double operator()(double x, double y, double z, double t,
                                                 unsigned component) const {
            const double area = geometry_m.spacing_m[0] * geometry_m.spacing_m[1];
            if (component == 0)
                return cellCharge(x, y, z, t) / (area * geometry_m.spacing_m[2]);
            if (component == 3)
                return faceCharge(x, y, z, t) / (area * geometry_m.timeStep_m);
            return 0.0;
        }

    private:
        /// Number of whole z periods to remove from \f$\beta t\f$; zero on an open z axis.
        KOKKOS_INLINE_FUNCTION double periodsAt(double time) const {
            return geometry_m.periodZ_m > 0.0 ? Kokkos::round(beta_m * time / geometry_m.periodZ_m)
                                              : 0.0;
        }

        /// \f$\beta t\f$ minus the given number of z periods.
        KOKKOS_INLINE_FUNCTION double shift(double time, double periods) const {
            return beta_m * time - periods * geometry_m.periodZ_m;
        }

        /// Charge of the cell column at (x, y) between two comoving coordinates.
        KOKKOS_INLINE_FUNCTION double columnCharge(double x, double y, double low,
                                                   double high) const {
            const auto& h = geometry_m.spacing_m;
            return model_m(x - 0.5 * h[0], x + 0.5 * h[0], y - 0.5 * h[1], y + 0.5 * h[1], low,
                           high);
        }

        /// Charge of the cell with the center (x, y, z) at the time t.
        KOKKOS_INLINE_FUNCTION double cellCharge(double x, double y, double z, double t) const {
            const double moved = shift(t, periodsAt(t)), half = 0.5 * geometry_m.spacing_m[2];
            return columnCharge(x, y, z - half - moved, z + half - moved);
        }

        /// Charge that crosses the face at (x, y, z) between the charge times next to t.
        KOKKOS_INLINE_FUNCTION double faceCharge(double x, double y, double z, double t) const {
            const double step = geometry_m.timeStep_m, index = Kokkos::round(t / step);
            const double periods = periodsAt(t);
            const double before = (index - 0.5) * step, after = (index + 0.5) * step;
            return columnCharge(x, y, z - shift(after, periods), z - shift(before, periods));
        }

        Model model_m;
        double beta_m;
        RigidChargeGeometry geometry_m;
    };

    namespace detail {
        /// The smallest RigidChargeModel. It exists only for the concept checks below.
        struct NoCharge {
            KOKKOS_INLINE_FUNCTION double operator()(double, double, double, double, double,
                                                     double) const {
                return 0.0;
            }
        };
    }  // namespace detail
    static_assert(RigidChargeModel<detail::NoCharge>);
    // The call operator of RigidChargeAlongZ does not depend on the model type, so one
    // instantiation shows that every RigidChargeAlongZ is a sampler for writeSource().
    static_assert(solver::FieldComponentSampler<RigidChargeAlongZ<detail::NoCharge>>);

    /** @brief Refuse a contract whose source places or times differ from those of the amounts.
     * @details The amounts need the charge density at the cell centers and \f$J_z\f$ on the
     * faces normal to z, both for the offsets that writeSamples() uses (Phi, VectorPotential)
     * and for the quantities themselves (Charge, Current). For one source index the charge
     * sample must lie half a step after the current sample, and the continuity equation must
     * pair the current with the charge samples of its own and of the previous index (gauge
     * weight one). Then the interval of a face lies exactly between two charge samples.
     * @throws std::invalid_argument If a place or a time differs.
     */
    inline void requireAmountContract(const LevelContract& contract) {
        const auto atCenter = [&](Quantity quantity) {
            const auto offset = contract.positionOffset(quantity, 0);
            return offset[0] == 0.0 && offset[1] == 0.0 && offset[2] == 0.0;
        };
        const auto onZFace = [&](Quantity quantity) {
            const auto offset = contract.positionOffset(quantity, 2);
            return offset[0] == 0.0 && offset[1] == 0.0 && offset[2] == 0.5;
        };
        if (!atCenter(Quantity::Phi) || !atCenter(Quantity::Charge)
            || !onZFace(Quantity::VectorPotential) || !onZFace(Quantity::Current))
            throw std::invalid_argument(
                "RigidChargeAlongZ needs the charge density at the cell centers and J_z on the "
                "cell faces normal to z");
        if (contract.halfStepLabel(Quantity::Charge).count() != 1
            || contract.halfStepLabel(Quantity::Current).count() != 0
            || contract.gaugeWeight() != 1.0)
            throw std::invalid_argument(
                "RigidChargeAlongZ needs each current sample midway between the two charge "
                "samples that the continuity equation pairs with it");
    }

    /** @brief Copy the mesh widths, the time step and the z period of the source field.
     * @tparam PotentialSolverBase The base solver type of the ChdrSolver.
     */
    template <class PotentialSolverBase>
    RigidChargeGeometry rigidChargeGeometry(solver::ChdrSolver<PotentialSolverBase>& solver) {
        const auto& source  = solver.sourceField();
        const auto h        = source.get_mesh().getMeshSpacing();
        const auto& layout  = source.getLayout();
        const double length = layout.getDomain()[2].length() * h[2];
        return {{h[0], h[1], h[2]}, solver.getDt(), layout.isPeriodic(2) ? length : 0.0};
    }

    /** @brief Construct the source of a rigid charge after checking the solver.
     * @tparam PotentialSolverBase The base solver type of the ChdrSolver.
     * @tparam Model A RigidChargeModel.
     * @param solver The solver that consumes the source. Its histories must be loaded, so
     * that its time step is final.
     * @param model The charge of the distribution in boxes of comoving coordinates.
     * @param beta The velocity along z in units of the vacuum speed of light, \f$|\beta| < 1\f$.
     * @throws std::invalid_argument If the contract of the solver differs from the amounts
     * (requireAmountContract), if its time step is not yet final, or if \f$|\beta| \ge 1\f$.
     * @details Cells of a Mur layer do not use the source, so a charge that reaches such a
     * layer does not satisfy the continuity equation there; this is not checked.
     */
    template <class PotentialSolverBase, RigidChargeModel Model>
    RigidChargeAlongZ<Model> makeRigidChargeAlongZ(solver::ChdrSolver<PotentialSolverBase>& solver,
                                                   Model model, double beta) {
        requireAmountContract(solver.levelContract());
        if (!solver.timeStepLocked())
            throw std::invalid_argument(
                "RigidChargeAlongZ needs a final time step: load the histories first");
        if (!std::isfinite(beta) || std::abs(beta) >= 1.0)
            throw std::invalid_argument("RigidChargeAlongZ needs a finite velocity |beta| < 1");
        return RigidChargeAlongZ<Model>(model, beta, rigidChargeGeometry(solver));
    }
}  // namespace chdr::source
