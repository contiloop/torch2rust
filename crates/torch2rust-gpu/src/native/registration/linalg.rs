// SPDX-License-Identifier: BSD-3-Clause

#[path = "../LinearAlgebra.rs"]
mod linear_algebra;

kernel_family! { linalg
    GpuKernels {
        linear_backward: aten::linear::linear_backward,
        dot: |self_, tensor| aten::linear_algebra::dot(self_, tensor, reduce_ops::dot_kernel),
        addmm_out: |self_, mat1, mat2, beta, alpha, out| {
            linear_algebra::multiply(Some((self_, beta)), mat1, mat2, alpha, out)
        },
        addmv_out: |self_, mat, vec, beta, alpha, out| {
            linear_algebra::multiply(Some((self_, beta)), mat, vec, alpha, out)
        },
        baddbmm_out: |self_, batch1, batch2, beta, alpha, out| {
            linear_algebra::multiply(Some((self_, beta)), batch1, batch2, alpha, out)
        },
        bmm_out: |self_, mat2, out| {
            linear_algebra::multiply(None, self_, mat2, Scalar::Long(1), out)
        },
        mm_out: |self_, mat2, out| {
            linear_algebra::multiply(None, self_, mat2, Scalar::Long(1), out)
        },
        addmm_dtype: |self_, mat1, mat2, out_dtype, beta, alpha| {
            linear_algebra::multiply_as(Some((self_, beta)), mat1, mat2, out_dtype, alpha, None)
        },
        addmm_dtype_out: |self_, mat1, mat2, out_dtype, beta, alpha, out| {
            let old = Some((self_, beta));
            linear_algebra::multiply_as(old, mat1, mat2, out_dtype, alpha, Some(out))
        },
        baddbmm_dtype: |self_, batch1, batch2, out_dtype, beta, alpha| {
            linear_algebra::multiply_as(Some((self_, beta)), batch1, batch2, out_dtype, alpha, None)
        },
        baddbmm_dtype_out: |self_, batch1, batch2, out_dtype, beta, alpha, out| {
            let old = Some((self_, beta));
            linear_algebra::multiply_as(old, batch1, batch2, out_dtype, alpha, Some(out))
        },
        bmm_dtype: |self_, mat2, out_dtype| {
            linear_algebra::multiply_as(None, self_, mat2, out_dtype, Scalar::Long(1), None)
        },
        bmm_dtype_out: |self_, mat2, out_dtype, out| {
            linear_algebra::multiply_as(None, self_, mat2, out_dtype, Scalar::Long(1), Some(out))
        },
        mm_dtype: |self_, mat2, out_dtype| {
            linear_algebra::multiply_as(None, self_, mat2, out_dtype, Scalar::Long(1), None)
        },
        mm_dtype_out: |self_, mat2, out_dtype, out| {
            linear_algebra::multiply_as(None, self_, mat2, out_dtype, Scalar::Long(1), Some(out))
        },
    }
}
