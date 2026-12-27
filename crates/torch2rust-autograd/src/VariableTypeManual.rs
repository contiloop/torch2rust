// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/VariableTypeManual.cpp (missing: _fw_primal, _make_dual, allCPUTypes, allCUDATypes)

//! The kernels of autograd that are written by hand.

use crate::forward_ad;
use crate::function::{Node, NodeBase};
use crate::functions::tensor::CopyBackwards;
use crate::functions::utils::is_differentiable_type;
use crate::functions_manual::infinitely_differentiable_attention_backward;
use crate::generated::{ManualADInplaceOrViewKernels, ManualAutogradKernels};
use crate::variable::{detach_in_place, view_info};
use crate::variable_type_utils::*;
use std::sync::Arc;
use torch2rust_aten::{KernelFunction, Tensor, ops};
use torch2rust_c10::dispatch_key_set::{
    AFTER_AD_INPLACE_OR_VIEW_KEYSET, AFTER_AUTOGRAD_KEYSET, AUTOGRAD_DISPATCH_KEYSET,
    AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW,
};
use torch2rust_c10::local_dispatch_key_set::ExcludeDispatchKeyGuard;
use torch2rust_c10::{DispatchKey, DispatchKeySet, MemoryFormat, Result, torch_check};

pub(crate) const AUTOGRAD: ManualAutogradKernels = ManualAutogradKernels {
    copy_: autograd::copy_,
    detach: autograd::detach,
    detach_: autograd::detach_,
    resize_: autograd::resize_,
    resize_as_: autograd::resize_as_,
};

pub(crate) const AD_INPLACE_OR_VIEW: ManualADInplaceOrViewKernels = ManualADInplaceOrViewKernels {
    copy_: inplace_or_view::copy_,
    detach: inplace_or_view::detach,
    resize_: inplace_or_view::resize_,
    resize_as_: inplace_or_view::resize_as_,
};

/// Registers what the original does not write by hand. It replaces the generated kernels.
pub(crate) fn register_more() {
    // The CPU override of native_channel_shuffle has no derivative. Other
    // devices differentiate the view, permutation and contiguous copy.
    ops::native_channel_shuffle::OP.register(
        DispatchKey::AutogradCPU,
        KernelFunction::Keyed(autograd::native_channel_shuffle),
    );
    crate::decompositions_for_jvp::register();
    crate::functions_manual::foreach::register();
    ops::_scaled_dot_product_efficient_attention_backward::OP.register(
        DispatchKey::Autograd,
        KernelFunction::Keyed(autograd::_scaled_dot_product_efficient_attention_backward),
    );
}

mod autograd {
    use super::*;

    pub fn native_channel_shuffle(
        keys: DispatchKeySet,
        input: &Tensor,
        groups: i64,
    ) -> Result<Tensor> {
        if forward_ad::any([Some(input)]) {
            forward_ad::unsupported("aten::native_channel_shuffle")?;
        }
        let output = {
            let _guard = ExcludeDispatchKeyGuard::new(AUTOGRAD_DISPATCH_KEYSET);
            ops::native_channel_shuffle::redispatch(keys & AFTER_AUTOGRAD_KEYSET, input, groups)?
        };
        if compute_requires_grad([Some(input)]) {
            let base = NodeBase::new(collect_next_edges([Some(input)])?);
            let node: Arc<dyn Node> = Arc::new(crate::functions::basic_ops::NotImplemented::new(
                base,
                "native_channel_shuffle",
            ));
            crate::set_history([Some(&output)], &node)?;
        }
        Ok(output)
    }

    /// The operator has no formula. In the original it only runs on CUDA, where a second derivative of
    /// attention is an error. Here all GPUs use it, and on `mps` the second derivative exists.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn _scaled_dot_product_efficient_attention_backward(
        keys: DispatchKeySet,
        grad_out: &Tensor,
        query: &Tensor,
        key: &Tensor,
        value: &Tensor,
        attn_bias: &Tensor,
        out: &Tensor,
        logsumexp: &Tensor,
        philox_seed: &Tensor,
        philox_offset: &Tensor,
        dropout_p: f64,
        grad_input_mask: [bool; 4],
        is_causal: bool,
        scale: Option<f64>,
    ) -> Result<(Option<Tensor>, Option<Tensor>, Option<Tensor>, Option<Tensor>)> {
        let inputs = [grad_out, query, key, value, attn_bias];
        if compute_requires_grad(inputs.map(Some)) {
            return infinitely_differentiable_attention_backward(
                grad_out,
                query,
                key,
                value,
                attn_bias,
                grad_input_mask,
                is_causal,
                scale,
            );
        }
        let _guard = ExcludeDispatchKeyGuard::new(AUTOGRAD_DISPATCH_KEYSET);
        ops::_scaled_dot_product_efficient_attention_backward::redispatch(
            keys & AFTER_AUTOGRAD_KEYSET,
            grad_out,
            query,
            key,
            value,
            attn_bias,
            out,
            logsumexp,
            philox_seed,
            philox_offset,
            dropout_p,
            grad_input_mask,
            is_causal,
            scale,
        )
    }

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
        if forward_ad::any([Some(self_), Some(src)]) && is_differentiable_type(self_.dtype()) {
            let _guard = forward_ad::disable();
            let t = match forward_ad::get(src)? {
                Some(t) => t.try_expand_as(self_)?.try_clone()?,
                None => ops::zeros_like::call(self_, None, None, None, None, None)?,
            };
            forward_ad::set(self_, t, true)?;
        }
        Ok(self_.shallow_clone())
    }

    pub fn resize_as_(
        keys: DispatchKeySet,
        input: &Tensor,
        template: &Tensor,
        format: Option<MemoryFormat>,
    ) -> Result<Tensor> {
        let format = format.map(|m| {
            if m == MemoryFormat::Preserve { template.suggest_memory_format() } else { m }
        });
        resize_(keys, input, &template.sizes(), format)
    }

    pub fn resize_(
        keys: DispatchKeySet,
        self_: &Tensor,
        size: &[i64],
        memory_format: Option<MemoryFormat>,
    ) -> Result<Tensor> {
        torch_check!(
            !forward_ad::any([Some(self_)]),
            "cannot resize variables that has a forward grad"
        );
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
        forward_ad::clear(self_);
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

    pub fn resize_as_(
        keys: DispatchKeySet,
        input: &Tensor,
        template: &Tensor,
        format: Option<MemoryFormat>,
    ) -> Result<Tensor> {
        let format = format.map(|m| {
            if m == MemoryFormat::Preserve { template.suggest_memory_format() } else { m }
        });
        resize_(keys, input, &template.sizes(), format)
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
