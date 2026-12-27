/** @file test_coupled_action.cpp
 * @brief Check the products with the coupled permittivity matrix M and with its inverse.
 * @details The grid of OwnerTestSupport.h with 12 x 14 x 16 cells of the widths (1/8, 1/4, 1/2),
 * and the maps of InterfaceMaps.h. The fields F and G have random components from the global
 * index.
 * - PlaneMeans: the means and ratios of one cell and the diagonal B at one cell face, against
 *   plain fractions.
 * - LargePermittivity: the diagonal B of two permittivities near 1e154, and the refusal of an
 *   infinite B.
 * - AbsoluteRow: rows of the magnitude of one inverse factor, against plain fractions.
 * - AlignedSlab: no cell has a factor, the diagonal B has the bits of the harmonic face
 *   permittivity, and every product is the one with B alone.
 * - CenteredPlane: a cell with a plane through its center has no factor, and B at its cell face
 *   differs from the harmonic mean.
 * - TiltedPlane: the two maps that define the law, for a constant tangential electric field and
 *   for a constant normal displacement, with M and with \f$M^{-1}\f$.
 * - InverseAndSymmetry: \f$M^{-1}MF=F\f$ to 1e-12, \f$G^TMF=F^TMG\f$ to 1e-12 of
 *   \f$F^TMF\f$, and \f$F^TMF>0\f$. AbsoluteInverse multiplies \f$\lvert F\rvert\f$
 *   by the magnitudes of the single factors. The result is at least
 *   \f$\lvert M^{-1}F\rvert\f$ in every component. The matrix \f$\lvert M^{-1}\rvert\f$ itself is
 *   not evaluated.
 * - EverySplit: the bits of the backward differences of all products, which read the ghosts, do
 *   not depend on the split axis, for open, periodic and mixed grids. On two ranks each split has
 *   other cells beside the rank seam.
 * - ActiveFaces: the list has each owned cell face of a cell with a factor once and no other.
 * - InactiveFaces: the factors neither read nor change a cell face outside this list.
 * - OddPeriodicAxis, InvalidInterface: the setup refuses an odd number of cells on a periodic
 *   axis, and an invalid interface that only one rank sees.
 *
 * CTest entries: chdr.material.CoupledAction.serial and chdr.material.CoupledAction.mpi2.
 */
#include <gtest/gtest.h>
#include <limits>
#include <set>

#include "tests/core/material/CoupledProblem.h"

namespace chdr::material::test {
    namespace {
        using reconstruction::CellInterface;
        using reconstruction::CellKind;
        using View     = EMFieldsType::view_type;
        using Periodic = std::array<bool, 3>;

        /// Replace every component by its magnitude.
        struct Magnitude {
            View field_m;
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
                for (unsigned d = 0; d < 3; ++d)
                    field_m(i, j, k)[d] = Kokkos::abs(field_m(i, j, k)[d]);
            }
        };

        /** @brief Largest value of |a| - b, or of |a - b| if difference_m is set.
         * @details The cells closer than margin_m to the boundary of the domain do not count. A
         * value that is not finite gives infinity, because a maximum would lose a NaN.
         */
        struct LargestExcess {
            View a_m, b_m;
            bool difference_m;
            detail::Coordinates coordinates_m;
            int margin_m;
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, double& largest) const {
                constexpr double infinity = Kokkos::Experimental::infinity_v<double>;
                const CellIndex g         = coordinates_m.global(i, j, k);
                for (unsigned d = 0; d < 3; ++d)
                    if (g[d] < margin_m || g[d] >= coordinates_m.count_m[d] - margin_m)
                        return;
                for (unsigned d = 0; d < 3; ++d) {
                    const double a = a_m(i, j, k)[d], b = b_m(i, j, k)[d];
                    const double excess = difference_m ? Kokkos::abs(a - b) : Kokkos::abs(a) - b;
                    largest = Kokkos::max(largest, Kokkos::isfinite(excess) ? excess : infinity);
                }
            }
        };

        /// Sum of a hash of the global index and the bits of the backward difference of each owned
        /// component along its own axis. It reads the lower ghosts, as a divergence does.
        struct Checksum {
            View field_m;
            detail::Coordinates coordinates_m;
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, std::uint64_t& sum) const {
                const auto id = coordinates_m.id(coordinates_m.global(i, j, k));
                for (unsigned d = 0; d < 3; ++d) {
                    const double difference =
                        field_m(i, j, k)[d] - field_m(i - (d == 0), j - (d == 1), k - (d == 2))[d];
                    sum += detail::hash(detail::hash(3 * id + d)
                                        ^ Kokkos::bit_cast<std::uint64_t>(difference));
                }
            }
        };

        double largest(const CoupledProblem& problem, const EMFieldsType& a, const EMFieldsType& b,
                       bool difference, int margin = 0) {
            double value = 0;
            Kokkos::parallel_reduce(
                "Largest excess", a.getFieldRangePolicy(),
                LargestExcess{a.getView(), b.getView(), difference, problem.coordinates_m, margin},
                Kokkos::Max<double>(value));
            MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_DOUBLE, MPI_MAX,
                          problem.owner_m.layout().comm);
            return value;
        }

        /// Checksum of one product of a random field over all ranks.
        std::uint64_t checksum(const CoupledProblem& problem, MaterialProduct product) {
            auto field = problem.random(1);
            problem.law_m.action_m.apply(product, *field);
            std::uint64_t sum = 0;
            Kokkos::parallel_reduce("Checksum", field->getFieldRangePolicy(),
                                    Checksum{field->getView(), problem.coordinates_m}, sum);
            MPI_Allreduce(MPI_IN_PLACE, &sum, 1, MPI_UINT64_T, MPI_SUM,
                          problem.owner_m.layout().comm);
            return sum;
        }

        /** @brief One of the two pairs E and D that M maps exactly at the plane of TiltedPlane.
         * @details The unit normal \f$\mathbf n=-(1,0.3,0.1)/\sqrt{1.1}\f$ points into the body.
         * Tangential: \f$\mathbf E=(0.4,-1,-1)\f$ is constant and \f$D_f=B_fE_f\f$. Normal:
         * \f$\mathbf D=\mathbf n\f$ is constant, and E is the difference quotient of \f$z/V\f$
         * over the cell face, with the distance z of the cell center from the plane and the mean
         * permittivity V of the cell (file comment of PlaneFactors.h).
         */
        struct PlaneFields {
            detail::FactorInput input_m;
            View electric_m, displacement_m;
            bool normal_m;

            KOKKOS_INLINE_FUNCTION double potential(CellIndex c) const {
                const Position p =
                    input_m.coordinates_m.centre(input_m.coordinates_m.global(c[0], c[1], c[2]));
                const double z = 0.01 - (p[0] - 0.25) - 0.3 * (p[1] - 2.75) - 0.1 * (p[2] - 6);
                return z / Kokkos::sqrt(1.1) / input_m.means(c).volume_m;
            }
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
                const double normal[3] = {-1, -0.3, -0.1}, tangential[3] = {0.4, -1, -1};
                const CellIndex own(i, j, k);
                for (unsigned d = 0; d < 3; ++d) {
                    const CellIndex next       = detail::FactorInput::neighbor(own, d);
                    electric_m(i, j, k)[d]     = normal_m ? (potential(next) - potential(own))
                                                            / input_m.coordinates_m.spacing_m[d]
                                                          : tangential[d];
                    displacement_m(i, j, k)[d] = normal_m
                                                     ? normal[d] / Kokkos::sqrt(1.1)
                                                     : input_m.base_m[d](i, j, k) * tangential[d];
                }
            }
        };

        constexpr std::array CutBodies{Body::ShiftedSlab, Body::TiltedSlab, Body::Ellipsoid};
        constexpr std::array Products{MaterialProduct::Permittivity, MaterialProduct::Inverse,
                                      MaterialProduct::AbsoluteInverse};

        /// A cut cell with the permittivities 1 and 4 and a given plane.
        CellInterface cutCell(const Kokkos::Array<double, 3>& normal, double distance) {
            return {CellKind::Cut, 1, 4, 0.5, distance, normal, {}, {}, {}};
        }

        /** @brief The means of cutCell() for a given plane, against plain fractions.
         * @details The first plane has the normal \f$(4,-2,1)/\sqrt{21}\f$ in a cell of the widths
         * (1/4, 1/2, 1). It cuts off the corner (+x, -y, +z) at 3/4 of each edge. The corner
         * fills 9/128 of the cell and 9/32 of three cell faces, so \f$V=\frac{155}{128}\f$ and
         * \f$b=\frac{59}{32}\f$ or 1. The other two planes are normal to y, 1/5 of the cell width
         * above and below the center. There the component of the normal along z is zero, and the
         * one along x is zero or below the cutoff NEGLIGIBLE.
         */
        struct PlaneCase {
            Kokkos::Array<double, 3> normal_m;
            double distance_m, volume_m;
            std::array<double, 6> face_m, ratio_m;

            PlaneMeans means() const {
                const CellInterface cell = cutCell(normal_m, distance_m);
                return planeMeans({1, &cell}, {0.25, 0.5, 1});
            }
        };
        const double ROOT = std::sqrt(21.);
        const std::array<PlaneCase, 3> PLANES{
            {{{4 / ROOT, -2 / ROOT, 1 / ROOT},
              -0.75 / ROOT,
              155. / 128,
              {59. / 32, 1, 59. / 32, 1, 59. / 32, 1},
              {-243. / 620, -81. / 620, -243. / 620, -81. / 620, -243. / 620, -81. / 620}},
             {{0, 1, 0}, -0.1, 1.9, {1.9, 4, 1.9, 1.9, 1, 1.9}, {0, -21. / 95, 0, 0, -9. / 95, 0}},
             {{1e-15, 1, 0},
              0.1,
              3.1,
              {3.1, 4, 3.1, 3.1, 1, 3.1},
              {0, 9. / 155, 0, 0, 21. / 155, 0}}}};

        TEST(MaterialCoupledAction, PlaneMeans) {
            for (const auto& plane : PLANES) {
                const PlaneMeans means = plane.means();
                EXPECT_NEAR(means.volume_m, plane.volume_m, 1e-14);
                for (unsigned f = 0; f < 6; ++f) {
                    EXPECT_NEAR(means.face_m[f], plane.face_m[f], 1e-14);
                    EXPECT_NEAR(means.ratio_m[f], plane.ratio_m[f], 1e-14);
                }
            }
            // Beside the corner lies an uncut cell of the permittivity 4, above it along x and
            // below it along y.
            const PlaneMeans corner = PLANES[0].means(),
                             uncut  = planeMeans({4, nullptr}, {1, 1, 1});
            EXPECT_NEAR(coupledBase(0, corner, uncut), 68. / 29, 1e-14);
            EXPECT_NEAR(coupledBase(1, uncut, corner), 68. / 29, 1e-14);
        }

        /// The diagonal B of two permittivities near 1e154, and the refusal of an infinite B. The
        /// sum of two products of these permittivities overflows.
        TEST(MaterialCoupledAction, LargePermittivity) {
            const Position h(1, 1, 1);
            const PlaneMeans lower = planeMeans({1e154, nullptr}, h),
                             upper = planeMeans({1.1e154, nullptr}, h);
            EXPECT_NEAR(coupledBase(0, lower, upper) / 1e154, 22. / 21, 1e-14);
            const PlaneMeans means = PLANES[0].means();
            Kokkos::Array<double, 6> base{1, 1, 1, 1, 1, 1};
            EXPECT_TRUE(FactorVectors(PLANES[0].normal_m, means, base).finite());
            base[4] = std::numeric_limits<double>::infinity();
            EXPECT_FALSE(FactorVectors(PLANES[0].normal_m, means, base).finite());
        }

        /** @brief The factor with the eigenvalue 2 on \f$(1,-1)/\sqrt2\f$ of two cell faces, B = 1.
         * @details The inverse factor is \f$I-\frac12vv^T\f$ with the entries 3/4 and 1/4.
         */
        TEST(MaterialCoupledAction, AbsoluteRow) {
            const double root = std::sqrt(0.5);
            const Kokkos::Array<double, 6> v{root, -root, 0, 0, 0, 0}, sample{1, 3, 5, 0, 0, 0};
            const auto row = [&](unsigned f) {
                return FactorPass::absoluteRow(sample, f, -0.5 * v[f], v);
            };
            EXPECT_DOUBLE_EQ(row(0), 1.5);
            EXPECT_DOUBLE_EQ(row(1), 2.5);
            EXPECT_DOUBLE_EQ(row(2), 5);
        }

        /// Multiply or divide a field by the diagonal B.
        struct ScaledFaces {
            View field_m;
            Kokkos::Array<ScalarFieldConstView, 3> base_m;
            bool divide_m;
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
                for (unsigned d = 0; d < 3; ++d) {
                    const double f = field_m(i, j, k)[d], b = base_m[d](i, j, k);
                    field_m(i, j, k)[d] = divide_m ? f / b : f * b;
                }
            }
        };

        /// Every product without a factor equals the one with the diagonal B alone.
        void expectDiagonal(const CoupledProblem& problem) {
            const auto& action = problem.law_m.action_m;
            EXPECT_TRUE(action.empty());
            for (auto product : Products) {
                auto result = problem.random(1), expected = problem.random(1);
                action.apply(product, *result);
                Kokkos::parallel_for("Scaled faces", expected->getFieldRangePolicy(),
                                     ScaledFaces{expected->getView(), action.base(),
                                                 product != MaterialProduct::Permittivity});
                EXPECT_EQ(largest(problem, *result, *expected, true), 0);
            }
        }

        TEST(MaterialCoupledAction, AlignedSlab) {
            for (unsigned split = 0; split < 3; ++split) {
                const CoupledProblem problem(split, {Body::AlignedSlab, split});
                expectDiagonal(problem);
                const auto harmonic = facePermittivity(problem.owner_m);
                const auto first    = problem.owner_m.layout().getLocalNDIndex().first();
                for (unsigned axis = 0; axis < 3; ++axis) {
                    const auto host =
                        Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), harmonic[axis]);
                    const auto expected = [&](CellIndex g) {
                        return host(g[0] - first[0] + 1, g[1] - first[1] + 1, g[2] - first[2] + 1);
                    };
                    EXPECT_EQ(mismatches(problem.law_m.base_m[axis]->getView(),
                                         problem.owner_m.layout(), expected),
                              0U);
                }
            }
        }

        /// Compare the products with M and with its inverse with one exact pair of PlaneFields.
        void expectExactPair(const CoupledProblem& problem, bool normal) {
            const auto& action = problem.law_m.action_m;
            const detail::FactorInput input{
                {problem.owner_m.epsilon(), problem.cells_m.index_m, problem.cells_m.cells_m},
                action.base(),
                problem.coordinates_m};
            auto electric = problem.zero(), displacement = problem.zero();
            Kokkos::parallel_for(
                "Exact fields of a plane", electric->getFieldRangePolicy(),
                PlaneFields{input, electric->getView(), displacement->getView(), normal});
            auto product = problem.zero(), inverse = problem.zero();
            Kokkos::deep_copy(product->getView(), electric->getView());
            Kokkos::deep_copy(inverse->getView(), displacement->getView());
            action.apply(MaterialProduct::Permittivity, *product);
            action.apply(MaterialProduct::Inverse, *inverse);
            EXPECT_LT(largest(problem, *product, *displacement, true, 4), 2e-6);
            EXPECT_LT(largest(problem, *inverse, *electric, true, 4), 2e-6);
        }

        /** @brief Both exact pairs, with M and with its inverse.
         * @details The periodic images of the plane do not meet at the boundary of the domain. The
         * factors of the two outermost layers and the products in two more layers depend on this,
         * so the comparison omits four layers. The reconstruction samples at \f$1-10^{-6}\f$ of the
         * distance from a cell center, so its plane has an offset of up to \f$10^{-6}\f$ cell
         * widths, which enters the difference quotient of \f$z/V\f$.
         */
        TEST(MaterialCoupledAction, TiltedPlane) {
            for (unsigned split = 0; split < 3; ++split) {
                const CoupledProblem problem(split, {Body::TiltedPlane});
                expectExactPair(problem, false);
                expectExactPair(problem, true);
            }
        }

        /// The product AbsoluteInverse of |F| is at least the magnitude of the inverse product of
        /// F.
        void expectMajorant(const CoupledProblem& problem) {
            auto inverse = problem.random(1), bound = problem.random(1);
            Kokkos::parallel_for("Magnitude", bound->getFieldRangePolicy(),
                                 Magnitude{bound->getView()});
            problem.law_m.action_m.apply(MaterialProduct::Inverse, *inverse);
            problem.law_m.action_m.apply(MaterialProduct::AbsoluteInverse, *bound);
            EXPECT_LT(largest(problem, *inverse, *bound, false), 1e-14);
        }

        TEST(MaterialCoupledAction, InverseAndSymmetry) {
            for (Body body : CutBodies) {
                const CoupledProblem problem(0, {body});
                const auto& action = problem.law_m.action_m;
                EXPECT_FALSE(action.empty());
                const auto f = problem.random(1), g = problem.random(2);
                auto mf = problem.random(1), mg = problem.random(2);
                action.apply(MaterialProduct::Permittivity, *mf);
                action.apply(MaterialProduct::Permittivity, *mg);
                const double energy = problem.inner(*f, *mf);
                EXPECT_GT(energy, 0);
                EXPECT_NEAR(problem.inner(*g, *mf), problem.inner(*f, *mg), 1e-12 * energy);
                action.apply(MaterialProduct::Inverse, *mf);
                EXPECT_LT(largest(problem, *mf, *f, true), 1e-12);
                expectMajorant(problem);
            }
        }

        TEST(MaterialCoupledAction, EverySplit) {
            for (Body body :
                 {Body::AlignedSlab, Body::ShiftedSlab, Body::TiltedSlab, Body::Ellipsoid})
                for (const Periodic periodic :
                     {Periodic{false, false, false}, {true, true, true}, {true, false, true}})
                    for (auto product : Products) {
                        const auto first = checksum(CoupledProblem(0, {body}, periodic), product);
                        EXPECT_EQ(checksum(CoupledProblem(1, {body}, periodic), product), first);
                        EXPECT_EQ(checksum(CoupledProblem(2, {body}, periodic), product), first);
                    }
        }

        TEST(MaterialCoupledAction, OddPeriodicAxis) {
            const InterfaceMap map{Body::Ellipsoid};
            for (unsigned odd = 0; odd < 3; ++odd) {
                Periodic periodic{true, true, true};
                CellIndex cells = Cells;
                --cells[odd];
                EXPECT_THROW(CoupledProblem(0, map, periodic, cells), std::invalid_argument);
                periodic[odd] = false;
                EXPECT_NO_THROW(CoupledProblem(0, map, periodic, cells));
            }
        }

        /// Allocation index and axis of a cell face, as a key of a set.
        using FaceKey = std::array<int, 4>;
        FaceKey faceKey(const FaceIndex& face) {
            return {face.i_m, face.j_m, face.k_m, face.axis_m};
        }

        template <class Data, class... Properties>
        auto onHost(const Kokkos::View<Data, Properties...>& view) {
            return Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), view);
        }

        /// The owned cell faces of the blocks of both colors.
        std::set<FaceKey> ownedBlockFaces(const CoupledProblem& problem) {
            const auto& action = problem.law_m.action_m;
            const auto local   = problem.owner_m.layout().getLocalNDIndex();
            std::set<FaceKey> faces;
            for (const auto& blocks : {onHost(action.black()), onHost(action.white())})
                for (std::size_t n = 0; n < blocks.extent(0); ++n)
                    for (unsigned f = 0; f < 6; ++f) {
                        const FaceKey key = faceKey(blocks(n).face(f));
                        bool owned        = true;
                        for (unsigned d = 0; d < 3; ++d)
                            owned = owned && key[d] > 0 && key[d] <= int(local[d].length());
                        if (owned)
                            faces.insert(key);
                    }
            return faces;
        }

        TEST(MaterialCoupledAction, ActiveFaces) {
            for (Body body : CutBodies)
                for (unsigned split = 0; split < 3; ++split) {
                    const CoupledProblem problem(split, {body});
                    const auto faces = onHost(problem.law_m.action_m.activeFaces());
                    std::set<FaceKey> listed;
                    for (std::size_t n = 0; n < faces.extent(0); ++n)
                        listed.insert(faceKey(faces(n)));
                    EXPECT_EQ(listed.size(), faces.extent(0));
                    EXPECT_EQ(listed, ownedBlockFaces(problem));
                }
        }

        /// Copy the listed cell faces from one field to another.
        struct CopyFaces {
            Kokkos::View<const FaceIndex*> faces_m;
            View from_m, to_m;
            KOKKOS_INLINE_FUNCTION void operator()(int n) const {
                faceComponent(to_m, faces_m(n)) = faceComponent(from_m, faces_m(n));
            }
        };

        /** @brief Compare the factors on a complete field with those on its active cell faces
         * alone.
         * @details partial_m had NaN at every other cell face and in every ghost. At every owned
         * cell face that is not active it must still have NaN, and complete_m must have the bits of
         * input_m. At an active cell face both results have the same bits. The first number counts
         * violations and the second one the owned components of partial_m without NaN.
         */
        struct PartialDefect {
            View input_m, complete_m, partial_m;
            KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k, long& wrong,
                                                   long& number) const {
                for (unsigned d = 0; d < 3; ++d) {
                    const double partial  = partial_m(i, j, k)[d];
                    const bool inactive   = Kokkos::isnan(partial);
                    const double expected = inactive ? input_m(i, j, k)[d] : partial;
                    wrong += Kokkos::bit_cast<std::uint64_t>(complete_m(i, j, k)[d])
                             != Kokkos::bit_cast<std::uint64_t>(expected);
                    number += !inactive;
                }
            }
        };

        /// One product is enough: all three read and write the same cell faces of the same blocks.
        TEST(MaterialCoupledAction, InactiveFaces) {
            for (Body body : CutBodies) {
                const CoupledProblem problem(0, {body}, {false, false, false});
                const auto& action = problem.law_m.action_m;
                const auto& faces  = action.activeFaces();
                const auto input   = problem.random(1);
                auto complete = problem.random(1), partial = problem.zero();
                Kokkos::deep_copy(partial->getView(),
                                  View::value_type(std::numeric_limits<double>::quiet_NaN()));
                Kokkos::parallel_for("Active faces", int(faces.extent(0)),
                                     CopyFaces{faces, input->getView(), partial->getView()});
                action.applyFactors(MaterialProduct::Permittivity, *complete);
                action.applyFactors(MaterialProduct::Permittivity, *partial);
                long wrong = 0, number = 0;
                Kokkos::parallel_reduce(
                    "Partial defect", input->getFieldRangePolicy(),
                    PartialDefect{input->getView(), complete->getView(), partial->getView()}, wrong,
                    number);
                EXPECT_EQ(wrong, 0);
                EXPECT_EQ(number, long(faces.extent(0)));
            }
        }

        /** @brief Interfaces with one given cut cell in the lowest rank and no other one.
         * @details The cell and its neighbors lie inside this rank, so a second rank does not see
         * it.
         */
        reconstruction::Reconstruction oneInterface(const CoupledProblem& problem,
                                                    const CellIndex& global,
                                                    const CellInterface& cell) {
            const auto index = problem.cells_m.index_m;
            const auto first = problem.coordinates_m.global(0, 0, 0);
            Kokkos::deep_copy(index, int(reconstruction::PURE));
            if (ippl::Comm->rank() == 0)
                Kokkos::deep_copy(Kokkos::subview(index, global[0] - first[0], global[1] - first[1],
                                                  global[2] - first[2]),
                                  0);
            const Kokkos::View<CellInterface*> cells("One interface", 1);
            Kokkos::deep_copy(cells, cell);
            return {index, cells, 1, 0, {}};
        }

        /** @brief A plane normal to y through the center of one cell, for a cell of each color.
         * @details The cell has no factor. At its upper y cell face it has b = 4 and V = 5/2, and
         * the cell above has the permittivity 1. So
         * \f$B=(\frac85+1)/(\frac25+1)=\frac{13}{7}\f$, and the harmonic mean is 1.
         */
        TEST(MaterialCoupledAction, CenteredPlane) {
            for (int color = 0; color < 2; ++color) {
                const CoupledProblem problem(0, {Body::AlignedSlab});
                const CellIndex global(2, 4, 4 + color);
                const auto cells     = oneInterface(problem, global, cutCell({0, 1, 0}, 0));
                const CoupledLaw law = coupledLaw(problem.owner_m, cells);
                EXPECT_TRUE(law.action_m.empty());
                if (ippl::Comm->rank() != 0)
                    continue;
                const auto base  = onHost(law.action_m.base()[1]);
                const auto first = problem.coordinates_m.global(0, 0, 0);
                EXPECT_NEAR(base(global[0] - first[0], global[1] - first[1], global[2] - first[2]),
                            13. / 7, 1e-14);
            }
        }

        /// Every rank refuses an invalid normal in one cell of one rank, for a cell of each color.
        TEST(MaterialCoupledAction, InvalidInterface) {
            const double invalid = std::numeric_limits<double>::quiet_NaN();
            for (int color = 0; color < 2; ++color) {
                const CoupledProblem problem(0, {Body::AlignedSlab});
                const auto cells =
                    oneInterface(problem, {2, 4, 4 + color}, cutCell({invalid, 0, 0}, 0.01));
                EXPECT_THROW(coupledLaw(problem.owner_m, cells), std::runtime_error);
            }
            EXPECT_TRUE(detail::validEigenvalue(2));
            for (const double value :
                 {0., -1., 1e-310, std::numeric_limits<double>::infinity(), invalid})
                EXPECT_FALSE(detail::validEigenvalue(value));
        }
    }  // namespace
}  // namespace chdr::material::test
