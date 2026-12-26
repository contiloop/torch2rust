// SPDX-License-Identifier: BSD-3-Clause

#[path = "../FusedOptimizerOps.rs"]
mod fused_optimizer_ops;

kernel_family! { optim
    GpuKernels {
        _fused_adam_: fused_adam::_fused_adam_::<Fused>,
        _fused_adam__tensor_lr: fused_adam::_fused_adam__tensor_lr::<Fused>,
        _fused_adamw_: fused_adam::_fused_adamw_::<Fused>,
        _fused_adamw__tensor_lr: fused_adam::_fused_adamw__tensor_lr::<Fused>,
        _fused_sgd_: fused_sgd::_fused_sgd_::<Fused>,
        _fused_sgd__tensor_lr: fused_sgd::_fused_sgd__tensor_lr::<Fused>,
    }
}
