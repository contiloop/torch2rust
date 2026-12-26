// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { linalg
    ShapeFunctions {
        addmm_out: linear_algebra::addmm_shape,
        addmv_out: linear_algebra::addmv_shape,
        baddbmm_out: linear_algebra::baddbmm_shape,
        bmm_out: linear_algebra::bmm_shape,
        mm_out: linear_algebra::mm_shape,
    }
    CompositeImplicitAutogradKernels {
        einsum: linear::einsum,
        ger: linear_algebra::outer,
        ger_out: linear_algebra::outer_out,
        linear: linear::linear,
        matmul: linear_algebra::matmul,
        matmul_out: linear_algebra::matmul_out,
        outer: linear_algebra::outer,
        outer_out: linear_algebra::outer_out,
    }
    CompositeExplicitAutogradKernels {
        dot_out: linear_algebra::dot_out,
        linear_out: linear::linear_out,
        mv: linear_algebra::mv,
        mv_out: linear_algebra::mv_out,
    }
    MetaKernels {
        dot: |self_, tensor| linear_algebra::dot(self_, tensor, |_, _, _| Ok(())),
    }
}
