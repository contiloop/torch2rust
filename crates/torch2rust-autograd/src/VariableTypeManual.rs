// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/VariableTypeManual.cpp (missing: _fw_primal, _make_dual, resize_as_, forward gradients, allCPUTypes, allCUDATypes)

//! The kernels of autograd that are written by hand.

use crate::function::{Node, NodeBase};
use crate::functions::tensor::CopyBackwards;
use crate::functions::utils::is_differentiable_type;
use crate::generated::{ManualADInplaceOrViewKernels, ManualAutogradKernels};
use crate::variable::{detach_in_place, view_info};
use crate::variable_type_utils::*;
use std::sync::Arc;
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::dispatch_key_set::{
    AFTER_AD_INPLACE_OR_VIEW_KEYSET, AFTER_AUTOGRAD_KEYSET, AUTOGRAD_DISPATCH_KEYSET,
    AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW,
};
use torch2rust_c10::local_dispatch_key_set::ExcludeDispatchKeyGuard;
use torch2rust_c10::{DispatchKeySet, MemoryFormat, Result, torch_check};

pub(crate) const AUTOGRAD: ManualAutogradKernels = ManualAutogradKernels {
    copy_: autograd::copy_,
    detach: autograd::detach,
    detach_: autograd::detach_,
    resize_: autograd::resize_,
};

pub(crate) const AD_INPLACE_OR_VIEW: ManualADInplaceOrViewKernels = ManualADInplaceOrViewKernels {
    copy_: inplace_or_view::copy_,
    detach: inplace_or_view::detach,
    resize_: inplace_or_view::resize_,
};

mod autograd {
    use super::*;

    pub fn copy_(
        keys: DispatchKeySet,
        self_: &Tensor,
        src: &Tensor,
        non_blocking: bool,
    ) -> Result<Tensor> {
        let any_requires_grad = compute_requires_grad([Some(self_), Some(src)])
            && is_differentiable_type(self_.dtype());
        check_inplace(self_, any_requires_grad)?;
        let grad_fn = if any_requires_grad {
            let base = NodeBase::new(collect_next_edges([Some(self_), Some(src)])?);
            Some(CopyBackwards { base, src_options: src.options() })
        } else {
            None
        };
        {
            let _guard = ExcludeDispatchKeyGuard::new(AUTOGRAD_DISPATCH_KEYSET);
            ops::copy_::redispatch(keys & AFTER_AUTOGRAD_KEYSET, self_, src, non_blocking)?;
        }
        if let Some(grad_fn) = grad_fn {
            let grad_fn: Arc<dyn Node> = Arc::new(grad_fn);
            rebase_history([Some(self_)], &grad_fn)?;
        }
        Ok(self_.shallow_clone())
    }

    pub fn resize_(
        keys: DispatchKeySet,
        self_: &Tensor,
        size: &[i64],
        memory_format: Option<MemoryFormat>,
    ) -> Result<Tensor> {
        torch_check!(!self_.requires_grad(), "cannot resize variables that require grad");
        let _guard = ExcludeDispatchKeyGuard::new(AUTOGRAD_DISPATCH_KEYSET);
        ops::resize_::redispatch(keys & AFTER_AUTOGRAD_KEYSET, self_, size, memory_format)
    }

    pub fn detach(keys: DispatchKeySet, self_: &Tensor) -> Result<Tensor> {
        let _guard = ExcludeDispatchKeyGuard::new(AUTOGRAD_DISPATCH_KEYSET);
        ops::detach::redispatch(keys & AFTER_AUTOGRAD_KEYSET, self_)
    }

    pub fn detach_(_keys: DispatchKeySet, self_: &Tensor) -> Result<Tensor> {
        torch_check!(
            view_info(self_).is_none(),
            "Can't detach views in-place. Use detach() instead."
        );
        detach_in_place(self_)?;
        Ok(self_.shallow_clone())
    }
}

mod inplace_or_view {
    use super::*;

    pub fn copy_(
        keys: DispatchKeySet,
        self_: &Tensor,
        src: &Tensor,
        non_blocking: bool,
    ) -> Result<Tensor> {
        {
            let _guard =
                ExcludeDispatchKeyGuard::new(AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW);
            let keys = keys & AFTER_AD_INPLACE_OR_VIEW_KEYSET;
            ops::copy_::redispatch(keys, self_, src, non_blocking)?;
        }
        increment_version(self_)?;
        Ok(self_.shallow_clone())
    }

    pub fn resize_(
        keys: DispatchKeySet,
        self_: &Tensor,
        size: &[i64],
        memory_format: Option<MemoryFormat>,
    ) -> Result<Tensor> {
        let original_size = self_.sizes();
        {
            let _guard =
                ExcludeDispatchKeyGuard::new(AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW);
            let keys = keys & AFTER_AD_INPLACE_OR_VIEW_KEYSET;
            ops::resize_::redispatch(keys, self_, size, memory_format)?;
        }
        if *original_size != *size {
            increment_version(self_)?;
        }
        Ok(self_.shallow_clone())
    }

    /// The kernel below has given the result the version of `self_`, and it is no view that autograd
    /// follows.
    pub fn detach(keys: DispatchKeySet, self_: &Tensor) -> Result<Tensor> {
        let _guard = ExcludeDispatchKeyGuard::new(AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW);
        ops::detach::redispatch(keys & AFTER_AD_INPLACE_OR_VIEW_KEYSET, self_)
    }
}
