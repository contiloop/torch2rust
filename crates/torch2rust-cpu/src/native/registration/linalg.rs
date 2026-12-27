// SPDX-License-Identifier: BSD-3-Clause

torch2rust_aten::linalg_family! {
    CpuKernels<
        crate::native::batch_linear_algebra_kernel::Lapack,
        crate::native::cpu::distance_ops_kernel::Distances
    > {
        // Products.
        mm_out: mm_out_cpu,
        addmm_out: addmm_out_cpu,
        bmm_out: bmm_out_cpu,
        baddbmm_out: baddbmm_out_cpu,
        addmv_out: addmv_out_cpu,
        dot: |a, b| linear_algebra::dot(a, b, dot_kernel),
        vdot: |a, b| linear_algebra::vdot(a, b, dot_kernel),
        _addmm_activation_out: |self_, a, b, beta, alpha, use_gelu, out| {
            addmm_out_cpu(self_, a, b, beta, alpha, out)?;
            linear_algebra::activate(out, use_gelu)
        },
    }
}
