// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { linalg
    CpuKernels {
        addmm_out: |self_, a, b, beta, alpha, out| matmul(Some((self_, beta)), a, b, alpha, out),
        addmv_out: |self_, a, b, beta, alpha, out| matmul(Some((self_, beta)), a, b, alpha, out),
        baddbmm_out: |self_, a, b, beta, alpha, out| matmul(Some((self_, beta)), a, b, alpha, out),
        bmm_out: |a, b, out| matmul(None, a, b, Scalar::Long(1), out),
        dot: |self_, tensor| {
            linear_algebra::dot(self_, tensor, |a, b, out| {
                let products = read(a)?.into_iter().zip(read(b)?).map(|(a, b)| mul(a, b));
                write(out, &[products.fold(Scalar::Long(0), add)])
            })
        },
        mm_out: |a, b, out| matmul(None, a, b, Scalar::Long(1), out),
    }
}
