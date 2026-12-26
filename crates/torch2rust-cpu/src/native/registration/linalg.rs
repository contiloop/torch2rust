// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { linalg
    CpuKernels {
        // Products.
        mm_out: mm_out_cpu,
        addmm_out: addmm_out_cpu,
        bmm_out: bmm_out_cpu,
        baddbmm_out: baddbmm_out_cpu,
        addmv_out: addmv_out_cpu,
        dot: |a, b| linear_algebra::dot(a, b, dot_kernel),

    }
}
