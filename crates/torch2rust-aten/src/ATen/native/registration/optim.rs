// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { optim
    ShapeFunctions {
    }
    CompositeImplicitAutogradKernels {
    }
    CompositeExplicitAutogradKernels {
    }
    MetaKernels {
        _fused_adam_: fused_adam::_fused_adam_::<NoKernels>,
        _fused_adam__tensor_lr: fused_adam::_fused_adam__tensor_lr::<NoKernels>,
        _fused_adamw_: fused_adam::_fused_adamw_::<NoKernels>,
        _fused_adamw__tensor_lr: fused_adam::_fused_adamw__tensor_lr::<NoKernels>,
        _fused_sgd_: fused_sgd::_fused_sgd_::<NoKernels>,
        _fused_sgd__tensor_lr: fused_sgd::_fused_sgd__tensor_lr::<NoKernels>,
    }
}
