// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { core
    GpuKernels {
        _local_scalar_dense: copy::local_scalar_dense,
    }
}
