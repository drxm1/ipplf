/** @file CoupledAction.h
 * @brief Products with the coupled permittivity matrix M, its inverse, and a majorant of the
 * inverse.
 */
#pragma once
#include <cstdint>

#include "core/material/MaterialOwner.h"

namespace chdr::material {
    /// Three components per cell, component d at the positive cell face normal to axis d. This is
    /// the type EMFieldsType of the solver, named here without its field container.
    using FaceField = ippl::Field<ippl::Vector<double, 3>, 3, Mesh, Mesh::DefaultCentering>;

    /** @brief The product that CoupledAction forms.
     * @details Permittivity is \f$MF\f$, Inverse is \f$M^{-1}F\f$. AbsoluteInverse replaces every
     * entry of each factor of \f$M^{-1}\f$ by its magnitude. For \f$F\ge0\f$ the result is at least
     * \f$\lvert M^{-1}\rvert F\f$ in every component.
     */
    enum class MaterialProduct {
        Permittivity,
        Inverse,
        AbsoluteInverse
    };

    /// One positive cell face: the allocation index of its cell and its normal axis.
    struct FaceIndex {
        int i_m, j_m, k_m, axis_m;
    };

    /** @brief The rank-one factor of one cell on its six cell faces, in scaled form.
     * @details With the unit vector v and the eigenvalue \f$\lambda\f$ of the factor and the
     * diagonal B, \f$p=B^{1/2}v\f$ and \f$q=B^{-1/2}v\f$. The factor is
     * \f$I+(\lambda-1)pq^T\f$ for the permittivity and \f$I+(1/\lambda-1)qp^T\f$ for the inverse.
     */
    struct CoupledBlock {
        int i_m, j_m, k_m;
        double forward_m, inverse_m;
        Kokkos::Array<double, 6> p_m, q_m;

        /// The cell face f of this block, in the order +x, +y, +z, -x, -y, -z.
        KOKKOS_INLINE_FUNCTION FaceIndex face(unsigned f) const {
            const int back = f < 3 ? 0 : 1, axis = f % 3;
            return {i_m - (axis == 0 ? back : 0), j_m - (axis == 1 ? back : 0),
                    k_m - (axis == 2 ? back : 0), axis};
        }
    };

    /// Read and write the component of a field at one cell face.
    KOKKOS_INLINE_FUNCTION double& faceComponent(const FaceField::view_type& field,
                                                 const FaceIndex& face) {
        return field(face.i_m, face.j_m, face.k_m)[face.axis_m];
    }

    /** @brief Apply the factors of all cells of one color in place.
     * @details The six cell faces of two cells of one color are different, so the blocks of one
     * pass never write the same component. A block also writes its ghost faces. Their values are
     * replaced by the next exchange.
     */
    struct FactorPass {
        MaterialProduct product_m;
        FaceField::view_type field_m;
        Kokkos::View<const CoupledBlock*> blocks_m;

        KOKKOS_INLINE_FUNCTION void operator()(int n) const {
            const auto& block  = blocks_m(n);
            const bool forward = product_m == MaterialProduct::Permittivity;
            const auto &left   = forward ? block.p_m : block.q_m,
                       &right  = forward ? block.q_m : block.p_m;
            const double scale = forward ? block.forward_m : block.inverse_m;
            Kokkos::Array<double, 6> sample;
            double sum = 0;
            for (unsigned f = 0; f < 6; ++f) {
                sample[f] = faceComponent(field_m, block.face(f));
                sum += right[f] * sample[f];
            }
            for (unsigned f = 0; f < 6; ++f)
                faceComponent(field_m, block.face(f)) =
                    product_m == MaterialProduct::AbsoluteInverse
                        ? absoluteRow(sample, f, scale * left[f], right)
                        : sample[f] + scale * left[f] * sum;
        }
        /// One row of \f$\lvert I+cqp^T\rvert F\f$, with cq of this row in `scaled`.
        KOKKOS_INLINE_FUNCTION static double absoluteRow(const Kokkos::Array<double, 6>& sample,
                                                         unsigned row, double scaled,
                                                         const Kokkos::Array<double, 6>& right) {
            double sum = 0;
            for (unsigned g = 0; g < 6; ++g)
                sum += Kokkos::abs((g == row) + scaled * right[g]) * sample[g];
            return sum;
        }
    };

    /// The first step of every product: \f$BF\f$, or \f$B^{-1}F\f$ as a division.
    KOKKOS_INLINE_FUNCTION double scaledByBase(MaterialProduct product, double value, double base) {
        return product == MaterialProduct::Permittivity ? value * base : value / base;
    }

    /// Apply scaledByBase() to the three components of an owned cell.
    struct DiagonalPass {
        MaterialProduct product_m;
        FaceField::view_type field_m;
        Kokkos::Array<ScalarFieldConstView, 3> base_m;
        KOKKOS_INLINE_FUNCTION void operator()(int i, int j, int k) const {
            for (unsigned d = 0; d < 3; ++d)
                field_m(i, j, k)[d] =
                    scaledByBase(product_m, field_m(i, j, k)[d], base_m[d](i, j, k));
        }
    };

    /** @brief Products with \f$M=B^{1/2}SHSB^{1/2}\f$ as a value of reference-counted views.
     * @details S holds the factors of the black cells and H those of the white cells. A cell is
     * black if the sum of its global indices is even. Every cell face lies between a black and a
     * white cell, so the factors of one color act on different cell faces. The value has no
     * storage that a product changes, and copies share their views and keep them alive.
     *
     * A product takes a field on the mesh and layout of the MaterialOwner of this law, with one
     * ghost layer. The last kernel can still run when a product returns. So the caller keeps the
     * action, the field, the mesh and the layout alive until the next fence. Every product is
     * collective, also on a rank without a factor. Its exchanges fill the ghosts of other ranks and
     * of periodic images. The ghosts beyond an open boundary keep the values of the input, and no
     * factor reads them, because no cell beside an open boundary is cut (leaveOpenMarginUncut()).
     */
    class CoupledAction {
    public:
        using Blocks = Kokkos::View<const CoupledBlock*>;
        using Faces  = Kokkos::Array<ScalarFieldConstView, 3>;

        CoupledAction(const Faces& base, const Blocks& black, const Blocks& white,
                      const Kokkos::View<const FaceIndex*>& active, bool empty)
            : base_m(base)
            , black_m(black)
            , white_m(white)
            , active_m(active)
            , empty_m(empty) {}

        /// Whether no cell of any rank has a factor. Then \f$M=B\f$.
        bool empty() const { return empty_m; }
        /// The owned cell faces of all cells with a factor, each once, in the order of the mesh.
        const Kokkos::View<const FaceIndex*>& activeFaces() const { return active_m; }
        /// The diagonal B on the cell faces.
        const Faces& base() const { return base_m; }
        /// The factors of S on this rank: those of its owned black cells and of the black cells in
        /// its upper ghost layers. Each one acts on at least one owned cell face.
        const Blocks& black() const { return black_m; }
        /// The factors of H on this rank, as black() for the white cells.
        const Blocks& white() const { return white_m; }

        /// Bytes of the factors and active cell faces on this rank. MaterialOwner counts B.
        std::uint64_t factorBytes() const {
            return (black_m.span() + white_m.span()) * sizeof(CoupledBlock)
                   + active_m.span() * sizeof(FaceIndex);
        }

        /** @brief Replace \f$BF\f$ by \f$MF\f$, or \f$B^{-1}F\f$ by \f$M^{-1}F\f$.
         * @details Three passes, black, white, black, each after a halo exchange. A cell face
         * without a factor keeps its bits. The ghosts are stale afterwards.
         */
        void applyFactors(MaterialProduct product, FaceField& field) const {
            for (const auto& blocks : {black_m, white_m, black_m}) {
                field.fillHalo();
                Kokkos::parallel_for("Coupled permittivity factors", int(blocks.extent(0)),
                                     FactorPass{product, field.getView(), blocks});
            }
        }
        /// Replace F by its product on all owned cell faces and exchange the halo.
        void apply(MaterialProduct product, FaceField& field) const {
            Kokkos::parallel_for("Diagonal of the coupled permittivity",
                                 field.getFieldRangePolicy(),
                                 DiagonalPass{product, field.getView(), base_m});
            if (!empty_m)
                applyFactors(product, field);
            field.fillHalo();
        }

    private:
        Faces base_m;
        Blocks black_m, white_m;
        Kokkos::View<const FaceIndex*> active_m;
        bool empty_m;
    };
}  // namespace chdr::material
