/** @file ChDRSimulationManager.h
 * @brief Shared field-simulation setup and IPPL manager lifecycle for experiment drivers.
 */
#pragma once

#include <functional>
#include <memory>
#include <stdexcept>
#include <utility>

#include "Manager/BaseManager.h"
#include "core/material/Smoothing.h"
#include "core/simulation/SimulationConfig.h"
#include "core/solver/BoxSetup.h"

namespace chdr::simulation {
    /** @brief Construct and advance a configured field problem and invoke experiment observers.
     * @tparam FieldSolver ChDR solver type, including any experiment-specific boundary hook.
     * @details The experiment supplies box and solver settings, a material map, initial
     * potential samples and observations. This manager owns their mesh, fields, material
     * and solver. Construction prepares storage; load() supplies initial histories.
     * BaseManager::run advances without an initial observation; advance(steps, observer)
     * additionally observes the starting state and temporarily installs that observer.
     * BaseManager::run calls pre_step(), advance() and post_step() for every step. An optional
     * source from setSourceSampler() is written in pre_step(), so every solve consumes the
     * charge and current density of its own step. Without a source the source field stays zero.
     * All ranks supply identical settings and enter collective observations together.
     * The object cannot move because its fields and solver refer to its mesh and layout.
     */
    template <class FieldSolver = solver::ChdrSolver<solver::StandardSolverPeriodic>>
    class ChDRSimulationManager : public ippl::BaseManager {
    public:
        using Solver = FieldSolver;
        /// Host callback; captured resources must remain alive whenever it is invoked.
        using Observer = std::function<void(long long, Solver&, const material::MaterialOwner&)>;

        /** @brief Allocate the problem and select its timestep before loading initial histories.
         * @tparam Sampler Material sampler satisfying material::PermittivitySampler.
         * @details Validate local extents collectively after repartitioning and before allocation.
         * Material and field storage share one mesh and layout. The solver constructor
         * binds these fields and selects its update; initialize() clears the potential histories
         * and solve count. The explicit safety factor then sets the step used by load().
         * @tparam Treatment Smoothing treatment of the cells that a dielectric interface cuts,
         * a constant of the program. Without the argument it is Disabled. The sampler meets
         * material::PermittivitySamplerFor for this treatment, as the MaterialOwner requires.
         * The safety factor of the settings then refers to the bound of the smoothed law.
         */
        template <class Sampler,
                  material::SmoothingTreatment Treatment = material::SmoothingTreatment::Disabled>
            requires material::PermittivitySamplerFor<Sampler, Treatment>
        ChDRSimulationManager(ChdrCartesianGridSettings box, Sampler samplePermittivity,
                              ChdrSolverSettings settings              = {},
                              material::Smoothing<Treatment> smoothing = {})
            : fields_m(solver::makeBoxFieldContainer(box.cells_m, box.lengths(), box.splitAxis_m,
                                                     box.periodic_m)) {
            applyPartitionSeam(box);
            checkLocalDomain(fields_m.getFL());
            initializeFieldStorage(fields_m);
            owner_m = std::make_unique<material::MaterialOwner>(
                fields_m.getMesh(), fields_m.getFL(), samplePermittivity, smoothing);
            solver_m = makeSolver(settings);
            solver_m->initialize();
            configureTimeStep(settings);
        }

        ChDRSimulationManager(const ChDRSimulationManager&)            = delete;
        ChDRSimulationManager& operator=(const ChDRSimulationManager&) = delete;
        ChDRSimulationManager(ChDRSimulationManager&&)                 = delete;
        ChDRSimulationManager& operator=(ChDRSimulationManager&&)      = delete;

        /** @brief Sample the initial potential histories, prepare halos and reconstruct fields.
         * @details The device-callable sampler follows solver::loadHistory. Observations are
         * separate so the caller can create writers and probes after the fields are initialized.
         */
        template <solver::FieldComponentSampler InitialFourPotentialASampler>
        void load(InitialFourPotentialASampler sampleFourPotentialA) {
            solver::loadHistory(*solver_m, sampleFourPotentialA);
            solver_m->evaluateInitialFields();
        }

        /** @brief Write the charge and current density of this source before every solve.
         * @tparam SourceSampler Device-copyable solver::FieldComponentSampler: charge density
         * for component zero, Cartesian current density for components 1 through SpatialDim.
         * @param sample The source, copied into the manager; it must not refer to host memory.
         * @details pre_step() calls solver::writeSource with the source index completedSolves(),
         * which is the index k of the next solve. The LevelContract gives the times and places
         * of the samples; for R2 the solve k uses the charge density at \f$t_{k+1/2}\f$ and the
         * current density at \f$t_k\f$ (core/base/docs/timePlacementConventionsR1R2.typ).
         * A second call replaces the source. The source written last stays in the source field.
         * advance(steps, observer) observes step zero before the first pre_step(), so the source
         * field has not been written yet during that initial observation.
         *
         * Whether the sources are sampled just at the points or an integral/average for the cells
         * is taken is up to the SourceSampler.
         */
        template <solver::FieldComponentSampler SourceSampler>
        void setSourceSampler(SourceSampler sample) {
            sourceWriter_m = [sample](Solver& solver) {
                solver::writeSource(solver, sample, solver.completedSolves());
            };
        }

        /// Write the source of the next solve, if setSourceSampler() has given one.
        void pre_step() override {
            if (sourceWriter_m)
                sourceWriter_m(*solver_m);
        }

        /// Advance the configured field solver by one timestep.
        void advance() override { solver_m->solve(); }

        /// Observe the fields reconstructed by the completed solve.
        void post_step() override { observeCurrentState(); }

        /// Install a persistent observer for inherited run(); an empty function disables
        /// observation.
        void setObserver(Observer observer) { observer_m = std::move(observer); }

        /// Observe the current state without advancing or changing the completed-solve count.
        void observeCurrentState() {
            if (observer_m)
                observer_m(solver_m->completedSolves(), *solver_m, *owner_m);
        }

        /** @brief Observe the starting state, then advance and observe exactly steps solves.
         * @details Restore the previous observer on return or exception, so caller-local captures
         * need only remain alive during this synchronous call. Restoration affects the callback,
         * not numerical state. Step labels continue across consecutive calls.
         */
        void advance(int steps, Observer sample) {
            if (steps < 0)
                throw std::invalid_argument("The number of simulation steps must be nonnegative");
            auto previous = std::exchange(observer_m, std::move(sample));
            try {
                observeCurrentState();
                ippl::BaseManager::run(steps);
            } catch (...) {
                observer_m = std::move(previous);
                throw;
            }
            observer_m = std::move(previous);
        }

        /// Access the solver for experiment-specific fields, sources and diagnostics.
        Solver& solver() { return *solver_m; }
        /** @brief Access the manager-owned fields for existing measurements and writers.
         * @details The returned reference does not transfer ownership. Its mesh, layout and
         * storage must not be moved or rebound while the solver or an observer refers to them.
         */
        ChDRFieldContainer& fields() { return fields_m; }
        /// Access the immutable material distribution and its cached coefficient fields.
        material::MaterialOwner& material() { return *owner_m; }

    private:
        /** @brief Select an explicit reference step or the configured stability fraction.
         * @details The explicit path uses the same interval as ChdrSolver::setSafetyFactor,
         * but avoids a divide/multiply round trip when preserving an existing exact step.
         * The bound and the Standard/NonStandard endpoint policy belong to ChdrSolver:
         * ChdrSolver::admitsTimeStep() decides. Selection precedes history initialization.
         */
        void configureTimeStep(const ChdrSolverSettings& settings) {
            if (!settings.timeStep_m) {
                solver_m->setSafetyFactor(settings.safetyFactor_m);
                return;
            }
            if (!solver_m->admitsTimeStep(*settings.timeStep_m))
                throw std::invalid_argument("Explicit time step is outside the solver's interval");
            solver_m->setTimeStepUnchecked(*settings.timeStep_m);
        }

        /** @brief Optionally place an explicit boundary between two MPI ranks before allocation.
         * @details MPI_Comm_size queries the field layout's communicator. The chosen axis is
         * already validated by makeBoxFieldContainer. All field allocations subsequently use
         * this same partition, including the material distribution.
         */
        void applyPartitionSeam(const ChdrCartesianGridSettings& box) {
            if (!box.seam_m)
                return;
            int size = 1;
            MPI_Comm_size(fields_m.getFL().comm, &size);
            const auto axis = box.splitAxis_m;
            if (size != 2 || box.seam_m < 1 || box.seam_m >= box.cells_m[axis])
                throw std::invalid_argument(
                    "A seam requires two ranks and an interior cell boundary");
            auto left = fields_m.getFL().getDomain(), right = left;
            left[axis]  = ippl::Index(0, box.seam_m - 1);
            right[axis] = ippl::Index(box.seam_m, box.cells_m[axis] - 1);
            fields_m.getFL().updateLayout({left, right});
        }

        /// Construct the solver with the selected material formulation.
        /// If formulation_m is empty, use the vacuum update,
        /// requiring uniform unit permittivity.
        std::unique_ptr<Solver> makeSolver(const ChdrSolverSettings& settings) {
            if (settings.formulation_m)
                return std::make_unique<Solver>(
                    fields_m.getJ(), fields_m.getE(), fields_m.getB(), settings.reconstruction_m,
                    settings.spatial_m, *owner_m, *settings.formulation_m, settings.murSpeed_m);
            if (!owner_m->statistics().homogeneous() || owner_m->homogeneousValue() != 1.0)
                throw std::invalid_argument("The vacuum update requires uniform unit permittivity");
            return std::make_unique<Solver>(fields_m.getJ(), fields_m.getE(), fields_m.getB(),
                                            settings.reconstruction_m, settings.spatial_m,
                                            settings.murSpeed_m);
        }

        ChDRFieldContainer fields_m;
        std::unique_ptr<material::MaterialOwner> owner_m;
        std::unique_ptr<Solver> solver_m;
        Observer observer_m;

        /// Writes the source of the next solve into the solver's source field during pre_step().
        /// Empty if none.
        std::function<void(Solver&)> sourceWriter_m;
    };
}  // namespace chdr::simulation
