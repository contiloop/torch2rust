// SPDX-License-Identifier: BSD-3-Clause

//! # Modules
//!
//! A module is a layer, a loss, or a list of others. Like a tensor, it is a handle: a t2r_sequential_new()
//! shares the modules that it gets, and the program still frees its own handles, before or after the
//! sequence.
//!
//! ```c
//! t2r_module* layers[3] = {NULL};
//! t2r_module* model = NULL;
//! t2r_linear_new(784, 128, 1, NULL, NULL, &layers[0]);
//! t2r_relu_new(0, &layers[1]);
//! t2r_linear_new(128, 10, 1, NULL, NULL, &layers[2]);
//! t2r_sequential_new(NULL, layers, 3, &model);
//! for (int i = 0; i < 3; ++i) t2r_module_free(layers[i]);
//! ```
//!
//! A model that computes something else than its layers one after the other is a function of the program that
//! calls t2r_module_forward() of each. t2r_module_dict_new() then gives the layers names and makes them one
//! module, for the functions below.

use crate::error::{freeing, returning, t2r_status};
use crate::get;
use crate::give::{Handle, free};
use crate::tensor::{t2r_tensor, target};
use crate::types::{t2r_bool, t2r_device, t2r_dtype, t2r_memory_format};
use std::ffi::c_char;
use std::sync::Arc;
use torch2rust::nn::{
    Forward, Layer, LoadStateDictOpts, Module, MultiheadAttention, Parameter, StateDictOpts,
    TransformerEncoder, TransformerEncoderLayer, ZeroGradOpts,
};
use torch2rust::{Dict, IValue, Result, Tensor};
use torch2rust_c10::{Error, torch_check_value, torch_error};

/// A part of a neural network (torch.nn.Module).
pub struct t2r_module {
    /// What all modules can do.
    module: Arc<dyn Module>,
    kind: Kind,
}

/// What the module computes.
#[derive(Clone)]
pub enum Kind {
    /// One tensor from another.
    Layer(Arc<dyn Layer>),
    /// A tensor from an output and a target.
    Loss(Arc<dyn Loss>),
    Attention(Arc<MultiheadAttention>),
    /// Nothing, because it only holds others.
    Container,
}

pub trait Loss: Module + for<'a> Forward<(&'a Tensor, &'a Tensor), Output = Tensor> {}

impl<M: Module + for<'a> Forward<(&'a Tensor, &'a Tensor), Output = Tensor>> Loss for M {}

impl Handle for t2r_module {}

impl t2r_module {
    pub fn layer(module: impl Layer) -> t2r_module {
        let module = Arc::new(module);
        t2r_module { module: module.clone(), kind: Kind::Layer(module) }
    }

    pub fn loss(module: impl Loss) -> t2r_module {
        let module = Arc::new(module);
        t2r_module { module: module.clone(), kind: Kind::Loss(module) }
    }

    pub fn attention(module: MultiheadAttention) -> t2r_module {
        let module = Arc::new(module);
        t2r_module { module: module.clone(), kind: Kind::Attention(module) }
    }

    pub fn container(module: impl Module) -> t2r_module {
        t2r_module { module: Arc::new(module), kind: Kind::Container }
    }

    pub fn as_arc(&self) -> &Arc<dyn Module> {
        &self.module
    }

    fn is_no(&self, what: &str) -> Error {
        torch_error!(Type, "{} is no {what}", self.module.module_name())
    }

    /// The module as something that turns one tensor into another.
    pub fn as_layer(&self) -> Result<&Arc<dyn Layer>> {
        match &self.kind {
            Kind::Layer(layer) => Ok(layer),
            Kind::Loss(_) => Err(self.is_no("layer; t2r_loss_forward() takes its two inputs")),
            Kind::Attention(_) => {
                Err(self.is_no("layer; t2r_multihead_attention_forward() takes its three inputs"))
            }
            Kind::Container => Err(self.is_no("layer; it only holds other modules")),
        }
    }

    pub fn as_loss(&self) -> Result<&Arc<dyn Loss>> {
        match &self.kind {
            Kind::Loss(loss) => Ok(loss),
            _ => Err(self.is_no("loss")),
        }
    }

    pub fn as_attention(&self) -> Result<&MultiheadAttention> {
        match &self.kind {
            Kind::Attention(attention) => Ok(attention),
            _ => Err(self.is_no("MultiheadAttention")),
        }
    }

    pub fn as_encoder(&self) -> Result<&TransformerEncoder> {
        let encoder = self.module.as_module().downcast_ref();
        encoder.ok_or_else(|| self.is_no("TransformerEncoder"))
    }

    pub fn as_encoder_layer(&self) -> Result<&TransformerEncoderLayer> {
        let layer = self.module.as_module().downcast_ref();
        layer.ok_or_else(|| self.is_no("TransformerEncoderLayer"))
    }
}

/// Frees the handle. The module stays as long as another module holds it, and its parameters as long as an
/// optimizer or the program does.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_module_free(module: *mut t2r_module) {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    freeing(|| unsafe { free(module) });
}

/// Computes the output of a layer or a sequence of them for an input. The losses and
/// t2r_multihead_attention_new() have functions of their own, because they take several inputs.
///
/// Free `result` with t2r_tensor_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_module_forward(
    module: *mut t2r_module,
    input: *const t2r_tensor,
    result: *mut *mut t2r_tensor,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning(result, || {
            let layer = get::required(module, "module")?.as_layer()?;
            layer.try_forward(get::tensor(input, "input")?)
        })
    }
}

/// Switches between training, in which a module begins, and evaluation (t2r_module_eval()). That changes what
/// dropouts and batch norms compute.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_module_train(module: *mut t2r_module, mode: t2r_bool) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            get::required(module, "module")?.module.train(mode != 0);
            Ok(())
        })
    }
}

/// The same as t2r_module_train() with 0.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_module_eval(module: *mut t2r_module) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe { t2r_module_train(module, 0) }
}

/// The parameters of the module and all modules in it, for an optimizer. The tensors are the parameters
/// themselves and no copies.
///
/// Free `result` with t2r_tensor_list_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_module_parameters(
    module: *const t2r_module,
    result: *mut *mut *mut t2r_tensor,
    result_len: *mut usize,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((result, result_len), || {
            let parameters = get::required(module, "module")?.module.parameters();
            Ok(parameters.into_iter().map(Tensor::from).collect::<Vec<Tensor>>())
        })
    }
}

/// The parameters with their names, such as "0.weight". Both lists have `result_len` items.
///
/// Free `names` with t2r_string_list_free() and `result` with t2r_tensor_list_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_module_named_parameters(
    module: *const t2r_module,
    names: *mut *mut *const c_char,
    result: *mut *mut *mut t2r_tensor,
    result_len: *mut usize,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((names, result, result_len), || {
            let parameters = get::required(module, "module")?.module.named_parameters();
            let tensor = |(name, parameter): (String, Parameter)| (name, Tensor::from(parameter));
            Ok(parameters.into_iter().map(tensor).collect::<Vec<_>>())
        })
    }
}

/// Removes the gradients of all parameters, or fills them with zeros if `set_to_none` is false.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_module_zero_grad(
    module: *mut t2r_module,
    set_to_none: t2r_bool,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            let opts = ZeroGradOpts { set_to_none: set_to_none != 0 };
            get::required(module, "module")?.module.try_zero_grad_opts(opts)
        })
    }
}

/// Whether the parameters get gradients. False freezes the module.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_module_requires_grad_(
    module: *mut t2r_module,
    requires_grad: t2r_bool,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            get::required(module, "module")?.module.try_requires_grad_(requires_grad != 0)
        })
    }
}

/// Moves the module to a device, converts its floating point numbers to a type, or both. The arguments are
/// those of t2r_to(). The parameters stay the same objects, so an optimizer that was made before stays valid.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_module_to(
    module: *mut t2r_module,
    device: *const t2r_device,
    dtype: *const t2r_dtype,
    non_blocking: t2r_bool,
    memory_format: *const t2r_memory_format,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            let (target, opts) = target(device, dtype, non_blocking, memory_format)?;
            get::required(module, "module")?.module.try_to_opts(target, opts)
        })
    }
}

/// The parameters and the other state of the module, such as the averages of a batch norm, by the names that
/// PyTorch has. The tensors share their memory with the module. t2r_safetensors_save_file() writes them to a
/// file.
///
/// Free `names` with t2r_string_list_free() and `result` with t2r_tensor_list_free().
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_module_state_dict(
    module: *const t2r_module,
    names: *mut *mut *const c_char,
    result: *mut *mut *mut t2r_tensor,
    result_len: *mut usize,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((names, result, result_len), || {
            let module = &get::required(module, "module")?.module;
            named_tensors(module.try_state_dict_opts(StateDictOpts::default())?)
        })
    }
}

/// The entries of a dictionary that has only tensors.
pub fn named_tensors(dict: Dict) -> Result<Vec<(String, Tensor)>> {
    let entry = |(name, value): (&torch2rust::DictKey, &IValue)| {
        Ok((name.try_to_str()?.to_owned(), value.try_to_tensor()?.shallow_clone()))
    };
    dict.iter().map(entry).collect()
}

/// A dictionary from the names and tensors that a program passes.
///
/// # Safety
///
/// As in [`crate::get`].
pub unsafe fn dict(
    names: *const *const c_char,
    tensors: *const *mut t2r_tensor,
    len: usize,
) -> Result<Dict> {
    // SAFETY: the promise is the same.
    let (names, tensors) =
        unsafe { (get::texts(names, len, "names")?, get::tensors(tensors, len, "tensors")?) };
    let mut dict = Dict::new();
    for (name, tensor) in names.into_iter().zip(tensors) {
        torch_check_value!(dict.insert(name, tensor).is_none(), "the name \"{name}\" comes twice");
    }
    Ok(dict)
}

/// Copies tensors into the parameters and the other state with the same names. With `strict`, the names must
/// be exactly those of the module. The message of the error lists all that do not fit.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn t2r_module_load_state_dict(
    module: *mut t2r_module,
    names: *const *const c_char,
    tensors: *const *mut t2r_tensor,
    len: usize,
    strict: t2r_bool,
) -> t2r_status {
    // SAFETY: the caller keeps the rules at the beginning of the header.
    unsafe {
        returning((), || {
            let module = &get::required(module, "module")?.module;
            let opts = LoadStateDictOpts { strict: strict != 0 };
            module.try_load_state_dict_opts(&dict(names, tensors, len)?, opts).map(drop)
        })
    }
}
