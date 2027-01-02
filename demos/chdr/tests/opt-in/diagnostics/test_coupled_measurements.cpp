/** @file test_coupled_measurements.cpp
 * @brief The residuals and the energies for a coupled permittivity matrix M against values
 * that the test forms without the product \f$MF\f$ of the measurement.
 * @details The laws come from CoupledProblem and have no solver: the grid of
 * OwnerTestSupport.h with 12 x 14 x 16 cells of the widths (1/8, 1/4, 1/2), and the maps of
 * InterfaceMaps.h. A displacement \f$\mathcal D\f$ is a random field on the cell faces with
 * values in every allocated cell. The potential or the electric field of a test is
 * \f$M^{-1}\mathcal D\f$, formed with MaterialProduct::Inverse. Then \f$MF=\mathcal D\f$,
 * and the divergence of \f$MF\f$ in a residual or in an energy is the divergence of
 * \f$\mathcal D\f$, which a kernel of the test forms without M. The O1-VS operators of the
 * laws with factors read a stored gauge coefficient that differs from
 * \f$\alpha\varepsilon^2\f$ by a factor that changes from cell to cell. The operators of the
 * law without a factor form the uniform coefficient with \f$\alpha=1.25\f$.
 * - Residuals: the residual of Gauss's law for \f$E=M^{-1}\mathcal D\f$ and the charge
 *   \f$\rho=D^-\mathcal D\f$, and the gauge residual for \f$A=M^{-1}\mathcal D\f$ and
 *   \f$\phi^{n+1/2}=\phi^{n-1/2}-h_tD^-\mathcal D/\chi\f$, vanish to 1e-12 of their largest
 *   scale. A value that is added to the charge of one cell is the largest residual, with a
 *   negative sign. The scale of each residual equals its definition.
 * - EnergyParts: the vacuum part and the dielectric part of both invariants of
 *   energyDetail::coupledSums() and the two sums of magnitudes equal the sums that the test
 *   forms from the definition of the regions, to 1e-12 of the magnitude sums.
 * - AlignedEnergy: alignedEnergyDetail::coupledSum() against the inner products of the test,
 *   for fields that are not zero in the ghosts.
 * - DiagonalLawInOpenBox: for a matrix without a factor on a map that differs from one at the
 *   open boundary, with potentials that are not zero in the ghosts beyond it, the product of
 *   potentialProduct() is \f$B_da_d\f$ in every allocated cell, and the six sums equal those
 *   of energyDetail::Reduction, which includes the boundary cells. The gauge residual of every
 *   owned cell equals the pointwise formula of a diagonal law, and
 *   solver::staggeredDivergence() of the product equals its definition with its sign.
 * - SmoothedDiagonalInBothReductions: for the projected face permittivity of the treatment
 *   Diagonal with the ellipsoid in a periodic box, a law without a factor, the six sums of
 *   energyDetail::coupledSums() equal those of energyDetail::Reduction. Beside the cut cells
 *   this face permittivity differs from one on single cell faces. The test counts the edges
 *   whose region one of the four cell faces at the edge alone decides, and requires at least
 *   one.
 * Bodies with factors: the tilted slab, the ellipsoid and the shifted slab in a periodic box,
 * and the tilted slab in a box with an open z axis. The first three tests run with each body
 * and each split axis. On two ranks with the split axis x the shifted slab lies in the upper
 * rank, and the lower rank calls every measurement without a factor.
 *
 * CTest entries: chdr.diagnostics.coupled-measurements.serial and
 * chdr.diagnostics.coupled-measurements.mpi2.
 */
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <utility>

#include "core/material/O1VSCoefficients.h"
#include "core/material/Smoothing.h"
#include "core/solver/formulation/O1VSOperator.h"
#include "core/solver/operators/StaggeredOperators.h"
#include "opt-in/diagnostics/AlignedFieldEnergy.h"
#include "opt-in/diagnostics/CoupledProduct.h"
#include "opt-in/diagnostics/CoupledResiduals.h"
#include "opt-in/diagnostics/FieldEnergy.h"
#include "tests/core/material/CoupledProblem.h"

namespace {
    using namespace chdr;
    using namespace chdr::material;
    using namespace chdr::material::test;
    using namespace chdr::diagnostics;
    using monitorDetail::Expression;
    using solver::O1VSOperator;
    using Level        = AJFourFieldsType;
    using LevelView    = Level::view_type;
    using ConstLevel   = LevelView::const_type;
    using FaceView     = EMFieldsType::view_type;
    using ConstFaces   = FaceView::const_type;
    using Periodic     = std::array<bool, 3>;
    using FacePointer  = std::unique_ptr<EMFieldsType>;
    using LevelPointer = std::unique_ptr<Level>;

    /// The time step and the gauge parameter of every test.
    constexpr double DT = 0.05, ALPHA = 1.25;

    /// Print a measured value on the first rank; `ctest -V` shows it.
    void report(const char* name, double value) {
        if (ippl::Comm->rank() == 0)
            std::cout << name << '=' << value << '\n';
    }

    /// Every allocated cell of a level. A field on the cell faces of the same layout has the
    /// same allocation. The range is written out here, so that no test depends on the range
    /// of a function that it tests.
    Kokkos::MDRangePolicy<Kokkos::Rank<3>> allCells(const Level& level) {
        const auto view = level.getView();
        return {{0, 0, 0}, {int(view.extent(0)), int(view.extent(1)), int(view.extent(2))}};
    }

    /** @brief \f$\chi^{-1}=f/(\alpha\varepsilon^2)\f$ with a factor f between 1/2 and 1 that
     * changes from cell to cell.
     * @details A rule for MaterialOwner::evaluate(). The gauge coefficient is larger than
     * \f$\alpha\varepsilon^2\f$ in every cell, as a coefficient that is raised for stability.
     * A measurement that forms \f$\alpha\varepsilon^2\f$ in the place of the coefficient of
     * its operator differs by the factor.
     */
    struct VariedInverseChi {
        static constexpr int ForwardAxis = -1;
        detail::Coordinates coordinates_m;
        KOKKOS_INLINE_FUNCTION double operator()(ScalarFieldConstView epsilon, int i, int j,
                                                 int k) const {
            const auto bits = detail::hash(coordinates_m.id(coordinates_m.global(i, j, k)) + 77);
            const double f  = 0.5 + double(bits % 1009) / 2018;
            return f / (ALPHA * epsilon(i, j, k) * epsilon(i, j, k));
        }
    };
    static_assert(material::CoefficientRule<VariedInverseChi>);

    /// Values between -1/2 and 1/2 from the global index, the component and a seed.
    struct RandomLevel {
        LevelView level_m;
        detail::Coordinates coordinates_m;
        int seed_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            const CellIndex g = coordinates_m.global(i, j, k);
            for (unsigned c = 0; c < 4; ++c) {
                const auto bits =
                    detail::hash((g[0] + 2) * 104729ULL + (g[1] + 2) * 257ULL + (g[2] + 2) * 7919ULL
                                 + c * 65537ULL + seed_m * 99991ULL);
                level_m(i, j, k)[c] = double(bits % 10007) / 10007 - 0.5;
            }
        }
    };

    /// The vector components of a level as a field on the cell faces.
    struct VectorPart {
        ConstLevel level_m;
        FaceView faces_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            for (unsigned d = 0; d < 3; ++d)
                faces_m(i, j, k)[d] = level_m(i, j, k)[d + 1];
        }
    };

    /// Write a field on the cell faces into the vector components of a level, divided by the
    /// diagonal B if divide_m is set.
    struct IntoVectorPart {
        ConstFaces faces_m;
        LevelView level_m;
        CoupledAction::Faces base_m;
        bool divide_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            for (unsigned d = 0; d < 3; ++d)
                level_m(i, j, k)[d + 1] =
                    divide_m ? faces_m(i, j, k)[d] / base_m[d](i, j, k) : faces_m(i, j, k)[d];
        }
    };

    /// The gauge coefficient of the operators of a law: the stored field of VariedInverseChi,
    /// or the uniform \f$\alpha\varepsilon^2\f$ that the operator forms itself.
    enum class Gauge {
        Stored,
        Uniform
    };

    /// One mesh with its coupled permittivity matrix, its gauge coefficient, and the fields
    /// of a test on it.
    struct Law {
        const MaterialOwner& owner_m;
        CoupledAction action_m;
        std::unique_ptr<ScalarField> inverseChi_m;

        Law(const MaterialOwner& owner, CoupledAction action, Gauge gauge = Gauge::Stored)
            : owner_m(owner)
            , action_m(std::move(action))
            , inverseChi_m(gauge == Gauge::Stored ? owner.evaluate(VariedInverseChi{coordinates()})
                                                  : nullptr) {}

        FacePointer faces() const {
            return std::make_unique<EMFieldsType>(owner_m.mesh(), owner_m.layout());
        }
        detail::Coordinates coordinates() const {
            return detail::coordinates(owner_m.mesh(), owner_m.layout());
        }
        /// The O1-VS operator of a potential level, with the gauge coefficient of this law.
        O1VSOperator evolved(const Level& level) const {
            O1VSOperator result(level, owner_m, ALPHA);
            if (inverseChi_m)
                result.readInverseChiFrom(inverseChi_m->getView());
            return result;
        }
        /// A level with random values in every allocated cell. The ghosts of other ranks and
        /// of periodic images are valid, and the ghosts beyond an open boundary are not zero.
        LevelPointer level(int seed) const {
            auto level = std::make_unique<Level>(owner_m.mesh(), owner_m.layout());
            Kokkos::parallel_for("Random level", allCells(*level),
                                 RandomLevel{level->getView(), coordinates(), seed});
            level->fillHalo();
            return level;
        }
        /// A level of zeros, for a parameter that gives the mesh and the layout alone.
        LevelPointer zeros() const {
            auto level = std::make_unique<Level>(owner_m.mesh(), owner_m.layout());
            *level     = 0.0;
            return level;
        }
        /// The vector components of a level as a field on the cell faces, in every allocated
        /// cell. The caller keeps the level alive until the next fence or reduction.
        FacePointer vectorPart(const Level& level) const {
            auto result = faces();
            Kokkos::parallel_for("Vector part", allCells(level),
                                 VectorPart{level.getView(), result->getView()});
            return result;
        }
        /// \f$MF\f$ of a field on the cell faces, in the owned cells.
        FacePointer product(const EMFieldsType& field) const {
            auto result = faces();
            Kokkos::deep_copy(result->getView(), field.getView());
            action_m.apply(MaterialProduct::Permittivity, *result);
            return result;
        }
        /** @brief Replace the vector components \f$\mathcal D\f$ of a level by
         * \f$M^{-1}\mathcal D\f$ and return \f$\mathcal D\f$ with its ghosts.
         * @details No factor acts on a cell face beyond an open boundary, so
         * \f$M^{-1}\mathcal D=\mathcal D/B\f$ there. The first kernel writes this quotient into
         * every allocated cell. The inverse product then replaces the owned values, and the
         * exchange the ghosts of other ranks and of periodic images.
         */
        FacePointer intoPotential(Level& level) const {
            auto displacement = vectorPart(level), inverse = faces();
            const auto all = allCells(level);
            Kokkos::parallel_for(
                "Quotient by the diagonal", all,
                IntoVectorPart{displacement->getView(), level.getView(), action_m.base(), true});
            Kokkos::deep_copy(inverse->getView(), displacement->getView());
            action_m.apply(MaterialProduct::Inverse, *inverse);
            Kokkos::parallel_for(
                "Inverse product", level.getFieldRangePolicy(),
                IntoVectorPart{inverse->getView(), level.getView(), action_m.base(), false});
            level.fillHalo();
            // The field of the inverse product is released on return.
            Kokkos::fence();
            return displacement;
        }
    };

    /// The backward divergence of a field on the cell faces in one owned cell, without M.
    KOKKOS_INLINE_FUNCTION double divergenceAt(const ConstFaces& f, const Position& h, int i, int j,
                                               int k) {
        return (f(i, j, k)[0] - f(i - 1, j, k)[0]) / h[0]
               + (f(i, j, k)[1] - f(i, j - 1, k)[1]) / h[1]
               + (f(i, j, k)[2] - f(i, j, k - 1)[2]) / h[2];
    }

    /// Whether a cell is the first one of an open axis. The product of a field in the cell
    /// face below it is not formed by CoupledAction::apply().
    KOKKOS_INLINE_FUNCTION bool firstOfOpenAxis(const detail::Coordinates& coordinates, int i,
                                                int j, int k) {
        const CellIndex g = coordinates.global(i, j, k);
        bool first        = false;
        for (unsigned d = 0; d < 3; ++d)
            first = first || (!coordinates.periodic_m[d] && g[d] == coordinates.lower_m[d]);
        return first;
    }

    /// The charge \f$\rho=D^-\mathcal D\f$ in the component 0 of a level, with added_m more in
    /// the cell cell_m.
    struct ChargeOfDisplacement {
        ConstFaces displacement_m;
        LevelView charge_m;
        detail::Coordinates coordinates_m;
        CellIndex cell_m;
        double added_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            const CellIndex g    = coordinates_m.global(i, j, k);
            const bool marked    = g[0] == cell_m[0] && g[1] == cell_m[1] && g[2] == cell_m[2];
            charge_m(i, j, k)[0] = divergenceAt(displacement_m, coordinates_m.spacing_m, i, j, k)
                                   + (marked ? added_m : 0);
        }
    };

    /// \f$\phi^{n+1/2}=\phi^{n-1/2}-h_tD^-\mathcal D/\chi\f$ in the component 0 of the level
    /// that law_m reads, so that the gauge residual vanishes for \f$MA^n=\mathcal D\f$.
    struct ScalarOfGauge {
        ConstFaces displacement_m;
        LevelView now_m;
        ConstLevel before_m;
        O1VSOperator law_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            now_m(i, j, k)[0] =
                before_m(i, j, k)[0]
                - DT * divergenceAt(displacement_m, law_m.spacing_m, i, j, k) / law_m.chi(i, j, k);
        }
    };

    /// A device functor that gives a residual with its scale for an owned cell.
    template <class T>
    concept ResidualFormula = requires(const T& formula, int i) {
        { formula(i, i, i) } -> std::convertible_to<Expression>;
    };

    /// A residual formula outside the first cells of the open axes, and zero with a zero scale
    /// in these cells.
    template <ResidualFormula Formula>
    struct ValidCells {
        Formula formula_m;
        detail::Coordinates coordinates_m;
        KOKKOS_INLINE_FUNCTION Expression operator()(int i, int j, int k) const {
            return firstOfOpenAxis(coordinates_m, i, j, k) ? Expression{} : formula_m(i, j, k);
        }
    };
    static_assert(ResidualFormula<CoupledGaugeFormula>);
    static_assert(ResidualFormula<CoupledGaussFormula>);
    static_assert(ResidualFormula<ValidCells<CoupledGaussFormula>>);

    /// The sum of the magnitudes of the six components of a product that the backward
    /// divergence of one cell reads, each divided by its mesh spacing.
    KOKKOS_INLINE_FUNCTION double divergenceScale(const ConstFaces& p, const Position& h, int i,
                                                  int j, int k) {
        return (Kokkos::abs(p(i, j, k)[0]) + Kokkos::abs(p(i - 1, j, k)[0])) / h[0]
               + (Kokkos::abs(p(i, j, k)[1]) + Kokkos::abs(p(i, j - 1, k)[1])) / h[1]
               + (Kokkos::abs(p(i, j, k)[2]) + Kokkos::abs(p(i, j, k - 1)[2])) / h[2];
    }

    /// A device reducer that gives the largest value and the sum of the squares of the scale
    /// of a residual by its definition.
    template <class T>
    concept ScaleDefinition =
        requires(const T& definition, int i, double& value) { definition(i, i, i, value, value); };

    /// The scale of the residual of Gauss's law: divergenceScale() of the product and the
    /// magnitude of the charge, outside the first cells of the open axes.
    struct GaussScale {
        ConstFaces product_m;
        ConstLevel charge_m;
        detail::Coordinates coordinates_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, double& largest,
                                               double& squares) const {
            if (firstOfOpenAxis(coordinates_m, i, j, k))
                return;
            const double scale = divergenceScale(product_m, coordinates_m.spacing_m, i, j, k)
                                 + Kokkos::abs(charge_m(i, j, k)[0]);
            largest = Kokkos::max(largest, scale);
            squares += scale * scale;
        }
    };
    static_assert(ScaleDefinition<GaussScale>);

    /// The scale of the gauge residual: divergenceScale() of the product and the magnitudes
    /// of the two scalar potentials, each times \f$\chi/h_t\f$.
    struct GaugeScale {
        CoupledGaugeFormula formula_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, double& largest,
                                               double& squares) const {
            const auto& evolved = formula_m.evolved_m;
            const double scale  = divergenceScale(formula_m.product_m, evolved.spacing_m, i, j, k)
                                 + (Kokkos::abs(evolved.potential_m(i, j, k)[0])
                                    + Kokkos::abs(formula_m.before_m(i, j, k)[0]))
                                       * evolved.chi(i, j, k) * formula_m.inverseStep_m;
            largest = Kokkos::max(largest, scale);
            squares += scale * scale;
        }
    };
    static_assert(ScaleDefinition<GaugeScale>);

    /// The fields of the residual of Gauss's law for \f$E=M^{-1}\mathcal D\f$: the product
    /// \f$ME\f$ of CoupledAction::apply(), and the charge \f$D^-\mathcal D\f$ with `added` more
    /// in the cell (6, 7, 8).
    struct GaussFields {
        LevelPointer charge_m;
        FacePointer product_m;
        GaussFields(const Law& law, double added)
            : charge_m(law.level(0)) {
            auto electric           = law.level(7);
            const auto displacement = law.intoPotential(*electric);
            auto field              = law.faces();
            Kokkos::parallel_for("Electric field", field->getFieldRangePolicy(),
                                 VectorPart{electric->getView(), field->getView()});
            product_m = law.product(*field);
            Kokkos::parallel_for(
                "Charge", charge_m->getFieldRangePolicy(),
                ChargeOfDisplacement{displacement->getView(), charge_m->getView(),
                                     law.coordinates(), CellIndex(6, 7, 8), added});
            // The displacement and the two fields of E are released on return.
            Kokkos::fence();
        }
    };

    /// The formula of the residual of Gauss's law outside the first cells of the open axes.
    ValidCells<CoupledGaussFormula> gaussFormula(const Law& law, const GaussFields& fields) {
        const auto coordinates = law.coordinates();
        return {{fields.product_m->getView(), fields.charge_m->getView(), coordinates.spacing_m},
                coordinates};
    }

    /// The smallest signed value of the residual of Gauss's law over the cells of
    /// gaussFormula(), on all ranks.
    double smallestGaussValue(const Law& law, const GaussFields& fields) {
        const auto formula = gaussFormula(law, fields);
        double smallest    = 0;
        Kokkos::parallel_reduce(
            "Smallest residual of Gauss's law", fields.charge_m->getFieldRangePolicy(),
            KOKKOS_LAMBDA(int i, int j, int k, double& value) {
                value = Kokkos::min(value, formula(i, j, k).value_m);
            },
            Kokkos::Min<double>(smallest));
        MPI_Allreduce(MPI_IN_PLACE, &smallest, 1, MPI_DOUBLE, MPI_MIN, law.owner_m.layout().comm);
        return smallest;
    }

    /// Compare the largest scale and the norm of the scale of the metrics of a residual with
    /// the definition of its scale, over the owned cells of a level.
    template <ScaleDefinition Definition>
    void expectScaleByDefinition(const Level& cells, const Definition& definition,
                                 const ResidualMetrics& metrics) {
        const auto comm = cells.getLayout().comm;
        double largest = 0, squares = 0;
        Kokkos::parallel_reduce("Scale by its definition", cells.getFieldRangePolicy(), definition,
                                Kokkos::Max<double>(largest), Kokkos::Sum<double>(squares));
        MPI_Allreduce(MPI_IN_PLACE, &largest, 1, MPI_DOUBLE, MPI_MAX, comm);
        MPI_Allreduce(MPI_IN_PLACE, &squares, 1, MPI_DOUBLE, MPI_SUM, comm);
        EXPECT_NEAR(metrics.maxScale_m, largest, 1e-13 * largest);
        EXPECT_NEAR(metrics.scaleL2_m, std::sqrt(squares), 1e-13 * std::sqrt(squares));
    }

    /// The fields of the gauge residual for \f$A^n=M^{-1}\mathcal D\f$ and the scalar
    /// potential of ScalarOfGauge: the two levels and the product \f$MA^n\f$ of
    /// potentialProduct().
    struct GaugeFields {
        LevelPointer now_m, before_m;
        FacePointer product_m;
        explicit GaugeFields(const Law& law)
            : now_m(law.level(11))
            , before_m(law.level(13))
            , product_m(law.faces()) {
            const auto displacement = law.intoPotential(*now_m);
            Kokkos::parallel_for("Scalar potential of the gauge", now_m->getFieldRangePolicy(),
                                 ScalarOfGauge{displacement->getView(), now_m->getView(),
                                               before_m->getView(), law.evolved(*now_m)});
            potentialProduct(law.action_m, now_m->getView(), *product_m);
            // The displacement is released on return.
            Kokkos::fence();
        }
        CoupledGaugeFormula formula(const Law& law) const {
            return {law.evolved(*now_m), product_m->getView(), before_m->getView(), 1 / DT};
        }
    };

    /// The residual of Gauss's law vanishes without an added charge, has the scale of its
    /// definition, and returns an added charge with a negative sign.
    void expectVanishingGauss(const Law& law) {
        const GaussFields balanced(law, 0), charged(law, 0.375);
        const auto gauss = reduceResidual(*balanced.charge_m, gaussFormula(law, balanced));
        expectScaleByDefinition(*balanced.charge_m,
                                GaussScale{balanced.product_m->getView(),
                                           balanced.charge_m->getView(), law.coordinates()},
                                gauss);
        EXPECT_GT(gauss.maxScale_m, 1);
        EXPECT_LE(gauss.global_m, 1e-12);
        EXPECT_NEAR(reduceResidual(*charged.charge_m, gaussFormula(law, charged)).maxAbs_m, 0.375,
                    1e-12);
        EXPECT_NEAR(smallestGaussValue(law, charged), -0.375, 1e-12);
        report("gauss_residual_over_scale", gauss.global_m);
    }

    /// The gauge residual vanishes and has the scale of its definition.
    void expectVanishingGauge(const Law& law) {
        const GaugeFields fields(law);
        const auto gauge = reduceResidual(*fields.now_m, fields.formula(law));
        expectScaleByDefinition(*fields.now_m, GaugeScale{fields.formula(law)}, gauge);
        EXPECT_GT(gauge.maxScale_m, 1);
        EXPECT_LE(gauge.global_m, 1e-12);
        report("gauge_residual_over_scale", gauge.global_m);
    }

    /// \f$v=(a-b)/h_t\f$ of the vector components of two levels, in one cell.
    struct Velocity {
        ConstLevel now_m, before_m;
        FaceView velocity_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            for (unsigned d = 0; d < 3; ++d)
                velocity_m(i, j, k)[d] = (now_m(i, j, k)[d + 1] - before_m(i, j, k)[d + 1]) / DT;
        }
    };

    /// The forward gradient of the scalar component of a level, in one owned cell.
    struct GradientOfScalar {
        ConstLevel level_m;
        FaceView gradient_m;
        Position spacing_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            const double here   = level_m(i, j, k)[0];
            gradient_m(i, j, k) = {(level_m(i + 1, j, k)[0] - here) / spacing_m[0],
                                   (level_m(i, j + 1, k)[0] - here) / spacing_m[1],
                                   (level_m(i, j, k + 1)[0] - here) / spacing_m[2]};
        }
    };

    /** @brief Two potential levels and the fields from which the test forms both invariants.
     * @details The vector components of the two levels are \f$M^{-1}\mathcal D\f$ of two
     * displacements, which ofNow_m and ofBefore_m hold. So \f$g\f$ of a level is the divergence
     * of its displacement. The products \f$Mv\f$ of the velocity and \f$MD^+\phi'\f$ of the
     * gradient of the earlier scalar potential come from CoupledAction::apply().
     */
    struct EnergyFields {
        LevelPointer now_m, before_m;
        FacePointer ofNow_m, ofBefore_m, velocity_m, gradient_m, earlier_m, ofVelocity_m,
            ofEarlier_m;
        explicit EnergyFields(const Law& law)
            : now_m(law.level(3))
            , before_m(law.level(5))
            , ofNow_m(law.intoPotential(*now_m))
            , ofBefore_m(law.intoPotential(*before_m))
            , velocity_m(law.faces())
            , gradient_m(law.faces())
            , earlier_m(law.faces()) {
            const auto cells = now_m->getFieldRangePolicy();
            const auto h     = law.coordinates().spacing_m;
            const auto a = now_m->getView(), b = before_m->getView();
            Kokkos::parallel_for("Velocity", cells, Velocity{a, b, velocity_m->getView()});
            Kokkos::parallel_for("Gradient", cells, GradientOfScalar{a, gradient_m->getView(), h});
            Kokkos::parallel_for("Earlier gradient", cells,
                                 GradientOfScalar{b, earlier_m->getView(), h});
            ofVelocity_m = law.product(*velocity_m);
            ofEarlier_m  = law.product(*earlier_m);
        }
    };

    /** @brief The parts of both invariants and their sums of magnitudes from their definition.
     * @details A cell term counts as dielectric if the permittivity at the cell center differs
     * from one, a face term if the diagonal B differs from one at the cell face, and an edge
     * term if B differs from one at one of the four cell faces that contain the edge. The
     * edge of the component d of the forward curl lies at the positive ends of the two other
     * axes of the cell. The six results are the slots 0 to 5 of energyDetail::Sums: the
     * vacuum part and the dielectric part of the vector invariant, the two parts of the scalar
     * invariant, and for each invariant the sum of the magnitudes of its terms.
     */
    struct PartsByRegion {
        O1VSOperator current_m, previous_m;
        CoupledAction::Faces base_m;
        ConstFaces ofNow_m, ofBefore_m, velocity_m, ofVelocity_m, gradient_m, ofEarlier_m;
        /// Add one term to its part, and its magnitude to the sum of its invariant.
        KOKKOS_INLINE_FUNCTION static void add(double* parts, unsigned slot, double term) {
            parts[slot] += term;
            parts[slot < 2 ? 4 : 5] += Kokkos::abs(term);
        }
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, double& vacuumVector,
                                               double& dielectricVector, double& vacuumScalar,
                                               double& dielectricScalar, double& vectorMagnitude,
                                               double& scalarMagnitude) const {
            const auto a = current_m.potential_m, b = previous_m.potential_m;
            const auto& h       = current_m.spacing_m;
            const auto ca       = solver::staggeredCurl(a, i, j, k, h, 1),
                       cb       = solver::staggeredCurl(b, i, j, k, h, 1);
            const double chi    = current_m.chi(i, j, k);
            const double rate   = (a(i, j, k)[0] - b(i, j, k)[0]) / DT;
            const unsigned cell = current_m.epsilon_m(i, j, k) != 1;
            double parts[6]     = {0, 0, 0, 0, 0, 0};
            add(parts, cell,
                divergenceAt(ofNow_m, h, i, j, k) * divergenceAt(ofBefore_m, h, i, j, k) / chi);
            add(parts, 2 + cell, chi * rate * rate);
            for (unsigned d = 0; d < 3; ++d) {
                const unsigned e = (d + 1) % 3, f = (d + 2) % 3;
                CellIndex upperF(i, j, k), upperE(i, j, k);
                ++upperF[f];
                ++upperE[e];
                const unsigned face = base_m[d](i, j, k) != 1;
                const unsigned edge = base_m[e](i, j, k) != 1 || base_m[f](i, j, k) != 1
                                      || base_m[e](upperF[0], upperF[1], upperF[2]) != 1
                                      || base_m[f](upperE[0], upperE[1], upperE[2]) != 1;
                add(parts, face, velocity_m(i, j, k)[d] * ofVelocity_m(i, j, k)[d]);
                add(parts, edge, ca[d] * cb[d]);
                add(parts, 2 + face, gradient_m(i, j, k)[d] * ofEarlier_m(i, j, k)[d]);
            }
            vacuumVector += parts[0];
            dielectricVector += parts[1];
            vacuumScalar += parts[2];
            dielectricScalar += parts[3];
            vectorMagnitude += parts[4];
            scalarMagnitude += parts[5];
        }
    };

    /// The six sums of PartsByRegion over all ranks.
    std::array<double, 6> partsByRegion(const Law& law, const EnergyFields& f,
                                        const O1VSOperator& current, const O1VSOperator& previous) {
        std::array<double, 6> parts{};
        Kokkos::parallel_reduce("Parts by region", f.now_m->getFieldRangePolicy(),
                                PartsByRegion{current, previous, law.action_m.base(),
                                              f.ofNow_m->getView(), f.ofBefore_m->getView(),
                                              f.velocity_m->getView(), f.ofVelocity_m->getView(),
                                              f.gradient_m->getView(), f.ofEarlier_m->getView()},
                                Kokkos::Sum<double>(parts[0]), Kokkos::Sum<double>(parts[1]),
                                Kokkos::Sum<double>(parts[2]), Kokkos::Sum<double>(parts[3]),
                                Kokkos::Sum<double>(parts[4]), Kokkos::Sum<double>(parts[5]));
        MPI_Allreduce(MPI_IN_PLACE, parts.data(), 6, MPI_DOUBLE, MPI_SUM,
                      law.owner_m.layout().comm);
        return parts;
    }

    /// The six sums of coupledSums() against PartsByRegion, each to 1e-12 of the sum of
    /// magnitudes of its invariant. Every region has a part. The level that gives the mesh
    /// and the layout holds zeros, because coupledSums() reads no value of it.
    void expectEnergyParts(const Law& law) {
        const EnergyFields f(law);
        const auto current = law.evolved(*f.now_m), previous = law.evolved(*f.before_m);
        const auto meshOnly = law.zeros();
        const auto sums = energyDetail::coupledSums(current, previous, law.action_m, *meshOnly, DT);
        const auto parts = partsByRegion(law, f, current, previous);
        double worst     = 0;
        for (unsigned slot = 0; slot < 6; ++slot) {
            const double magnitude = parts[slot < 2 || slot == 4 ? 4 : 5];
            EXPECT_NE(parts[slot], 0) << "slot " << slot;
            EXPECT_NEAR(sums.value(slot), parts[slot], 1e-12 * magnitude) << "slot " << slot;
            worst = std::max(worst, std::abs(sums.value(slot) - parts[slot]) / magnitude);
        }
        report("energy_part_difference_over_magnitude", worst);
    }

    /// The bodies with factors: three in a periodic box, one in a box with an open z axis.
    struct Case {
        Body body_m;
        Periodic periodic_m;
    };
    constexpr Case CASES[] = {{Body::TiltedSlab, {true, true, true}},
                              {Body::Ellipsoid, {true, true, true}},
                              {Body::ShiftedSlab, {true, true, true}},
                              {Body::TiltedSlab, {true, true, false}}};

    /// Whether this rank has a factor of the law, of an owned cell or of a cell in its upper
    /// ghost layers.
    bool hasFactor(const CoupledAction& action) {
        return action.black().extent(0) + action.white().extent(0) > 0;
    }

    TEST(CoupledMeasurements, Residuals) {
        for (unsigned split = 0; split < 3; ++split)
            for (const auto& c : CASES) {
                const CoupledProblem problem(split, {c.body_m}, c.periodic_m);
                const auto& action = problem.law_m.action_m;
                ASSERT_FALSE(action.empty());
                // The lower rank calls every measurement of this law without a factor.
                if (c.body_m == Body::ShiftedSlab && split == 0 && ippl::Comm->size() == 2) {
                    EXPECT_EQ(hasFactor(action), ippl::Comm->rank() == 1);
                }
                const Law law{problem.owner_m, action};
                expectVanishingGauss(law);
                expectVanishingGauge(law);
            }
    }

    TEST(CoupledMeasurements, EnergyParts) {
        for (unsigned split = 0; split < 3; ++split)
            for (const auto& c : CASES) {
                const CoupledProblem problem(split, {c.body_m}, c.periodic_m);
                expectEnergyParts({problem.owner_m, problem.law_m.action_m});
            }
    }

    /// coupledSum() against the inner products of the test. The two fields have values in
    /// every allocated cell, and the ghosts are no part of the sum.
    void expectAlignedEnergy(const CoupledProblem& problem) {
        const Law law{problem.owner_m, problem.law_m.action_m};
        const auto first = law.level(17), second = law.level(19);
        const auto electric = law.vectorPart(*first), magnetic = law.vectorPart(*second);
        const double expected =
            problem.inner(*electric, *law.product(*electric)) + problem.inner(*magnetic, *magnetic);
        const double measured = alignedEnergyDetail::coupledSum(law.action_m, *electric, *magnetic);
        EXPECT_GT(expected, 0);
        EXPECT_NEAR(measured, expected, 1e-12 * expected);
        report("aligned_energy_relative_difference", std::abs(measured - expected) / expected);
    }

    TEST(CoupledMeasurements, AlignedEnergy) {
        for (unsigned split = 0; split < 3; ++split)
            for (const auto& c : CASES)
                expectAlignedEnergy(CoupledProblem(split, {c.body_m}, c.periodic_m));
    }

    /// Whether a product differs in its bits from \f$B_da_d\f$ of the vector components of a
    /// level, counted over the components of one allocated cell.
    struct DiagonalProductMismatch {
        ConstFaces product_m;
        ConstLevel level_m;
        CoupledAction::Faces base_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, long& mismatches) const {
            for (unsigned d = 0; d < 3; ++d)
                mismatches += product_m(i, j, k)[d] != base_m[d](i, j, k) * level_m(i, j, k)[d + 1];
        }
    };

    /// potentialProduct() of a matrix without a factor is \f$B_da_d\f$ in every allocated
    /// cell, also in the upper and lower ghosts beyond an open boundary.
    void expectDiagonalProduct(const Law& law, const Level& now) {
        auto product = law.faces();
        potentialProduct(law.action_m, now.getView(), *product);
        long mismatches = 0;
        Kokkos::parallel_reduce(
            "Product in every allocated cell", allCells(now),
            DiagonalProductMismatch{product->getView(), now.getView(), law.action_m.base()},
            mismatches);
        MPI_Allreduce(MPI_IN_PLACE, &mismatches, 1, MPI_LONG, MPI_SUM, law.owner_m.layout().comm);
        EXPECT_EQ(mismatches, 0);
    }

    /// The six sums of coupledSums() against those of energyDetail::Reduction, each to 1e-12 of
    /// the magnitude sum of its invariant.
    void expectSumsOfReduction(const Law& law, const Level& now, const Level& before) {
        const auto current = law.evolved(now), previous = law.evolved(before);
        const auto meshOnly = law.zeros();
        const auto coupled =
            energyDetail::coupledSums(current, previous, law.action_m, *meshOnly, DT);
        energyDetail::Sums local;
        Kokkos::parallel_reduce("Reduction of a diagonal law", now.getFieldRangePolicy(),
                                energyDetail::Reduction{current, previous, DT}, local);
        const auto present = energyDetail::combine(local, law.owner_m.layout().comm);
        double worst       = 0;
        for (unsigned slot = 0; slot < 6; ++slot) {
            const double magnitude = present.value(slot < 2 || slot == 4 ? 4 : 5);
            EXPECT_NEAR(coupled.value(slot), present.value(slot), 1e-12 * magnitude)
                << "slot " << slot;
            worst =
                std::max(worst, std::abs(coupled.value(slot) - present.value(slot)) / magnitude);
        }
        report("diagonal_sum_difference_over_magnitude", worst);
    }

    /// The gauge residual of a diagonal law in one owned cell, with the pointwise product
    /// \f$B_dA_d\f$, minus the value of the coupled formula; the divergence g of the pointwise
    /// product minus solver::staggeredDivergence() of the stored product, which has the sign
    /// of g; the scale of the coupled formula.
    struct PointwiseGaugeDifference {
        CoupledGaugeFormula coupled_m;
        CoupledAction::Faces base_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, double& difference,
                                               double& scale) const {
            const auto& a = coupled_m.evolved_m.potential_m;
            const auto& h = coupled_m.evolved_m.spacing_m;
            const auto& b = base_m;
            const double g =
                (b[0](i, j, k) * a(i, j, k)[1] - b[0](i - 1, j, k) * a(i - 1, j, k)[1]) / h[0]
                + (b[1](i, j, k) * a(i, j, k)[2] - b[1](i, j - 1, k) * a(i, j - 1, k)[2]) / h[1]
                + (b[2](i, j, k) * a(i, j, k)[3] - b[2](i, j, k - 1) * a(i, j, k - 1)[3]) / h[2];
            const double pointwise = g
                                     + coupled_m.evolved_m.chi(i, j, k)
                                           * (a(i, j, k)[0] - coupled_m.before_m(i, j, k)[0])
                                           * coupled_m.inverseStep_m;
            const auto value    = coupled_m(i, j, k);
            const double stored = solver::staggeredDivergence(coupled_m.product_m, i, j, k, h);
            difference          = Kokkos::max(difference, Kokkos::abs(pointwise - value.value_m));
            difference          = Kokkos::max(difference, Kokkos::abs(g - stored));
            scale               = Kokkos::max(scale, value.scale_m);
        }
    };

    /// The gauge residual of the coupled formula and the divergence of the stored product
    /// against PointwiseGaugeDifference in every owned cell, to 1e-13 of the largest scale.
    void expectPointwiseGauge(const Law& law, const Level& now, const Level& before) {
        const auto comm    = law.owner_m.layout().comm;
        const auto evolved = law.evolved(now);
        auto product       = law.faces();
        potentialProduct(law.action_m, now.getView(), *product);
        double difference = 0, scale = 0;
        Kokkos::parallel_reduce(
            "Pointwise gauge residual", now.getFieldRangePolicy(),
            PointwiseGaugeDifference{{evolved, product->getView(), before.getView(), 1 / DT},
                                     law.action_m.base()},
            Kokkos::Max<double>(difference), Kokkos::Max<double>(scale));
        MPI_Allreduce(MPI_IN_PLACE, &difference, 1, MPI_DOUBLE, MPI_MAX, comm);
        MPI_Allreduce(MPI_IN_PLACE, &scale, 1, MPI_DOUBLE, MPI_MAX, comm);
        EXPECT_GT(scale, 1);
        EXPECT_LE(difference, 1e-13 * scale);
        report("pointwise_gauge_difference_over_scale", difference / scale);
    }

    TEST(CoupledMeasurements, DiagonalLawInOpenBox) {
        for (unsigned split = 0; split < 3; ++split) {
            auto grid = makeGrid(split, false);
            const MaterialOwner owner(grid.getMesh(), grid.getFL(), IndexMap{2});
            const Law law{owner, CoupledAction{facePermittivity(owner), {}, {}, {}, true},
                          Gauge::Uniform};
            const auto now = law.level(3), before = law.level(5);
            expectDiagonalProduct(law, *now);
            expectSumsOfReduction(law, *now, *before);
            expectPointwiseGauge(law, *now, *before);
        }
    }

    /// One for every edge of an owned cell whose region the fourth cell face alone decides:
    /// the three other cell faces that contain the edge have the value one. The four cell
    /// faces are written out here, without the function that the reductions call.
    struct EdgeOfTheFourthFace {
        CoupledAction::Faces face_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, long& count) const {
            for (unsigned d = 0; d < 3; ++d) {
                const unsigned e = (d + 1) % 3, f = (d + 2) % 3;
                CellIndex alongF(i, j, k), alongE(i, j, k);
                ++alongF[f];
                ++alongE[e];
                const bool three = face_m[e](i, j, k) != 1 || face_m[f](i, j, k) != 1
                                   || face_m[e](alongF[0], alongF[1], alongF[2]) != 1;
                count += !three && face_m[f](alongE[0], alongE[1], alongE[2]) != 1;
            }
        }
    };

    /// Number of the edges of EdgeOfTheFourthFace over all ranks.
    long edgesOfTheFourthFace(const Law& law, const Level& level) {
        long count = 0;
        Kokkos::parallel_reduce("Edges of the fourth cell face", level.getFieldRangePolicy(),
                                EdgeOfTheFourthFace{law.action_m.base()}, count);
        MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_LONG, MPI_SUM, law.owner_m.layout().comm);
        return count;
    }

    TEST(CoupledMeasurements, SmoothedDiagonalInBothReductions) {
        auto grid = makeGrid(0, true);
        const MaterialOwner owner(grid.getMesh(), grid.getFL(), InterfaceMap{Body::Ellipsoid},
                                  Smoothing<SmoothingTreatment::Diagonal>{});
        const Law law{owner, CoupledAction{facePermittivity(owner), {}, {}, {}, true},
                      Gauge::Uniform};
        const auto now = law.level(3), before = law.level(5);
        const long edges = edgesOfTheFourthFace(law, *now);
        EXPECT_GT(edges, 0);
        report("edges_of_the_fourth_cell_face", double(edges));
        expectSumsOfReduction(law, *now, *before);
    }
}  // namespace
