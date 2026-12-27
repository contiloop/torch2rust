// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { optim
    CpuKernels {
        // The reference backend leaves fused optimizers unimplemented.
        _fused_adagrad_: CpuKernels::incomplete()._fused_adagrad_,
        _fused_adagrad__tensor_lr: CpuKernels::incomplete()._fused_adagrad__tensor_lr,
        _fused_sgd_: CpuKernels::incomplete()._fused_sgd_,
        _fused_sgd__tensor_lr: CpuKernels::incomplete()._fused_sgd__tensor_lr,
        _fused_adam_: CpuKernels::incomplete()._fused_adam_,
        _fused_adam__tensor_lr: CpuKernels::incomplete()._fused_adam__tensor_lr,
        _fused_adamw_: CpuKernels::incomplete()._fused_adamw_,
        _fused_adamw__tensor_lr: CpuKernels::incomplete()._fused_adamw__tensor_lr,
    }
}
