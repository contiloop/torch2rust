// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced torchgen/api/dispatcher.py
//   replaced torchgen/api/native.py
//   replaced torchgen/api/translate.py
//   replaced torchgen/api/types/__init__.py
//   replaced torchgen/api/types/signatures.py
//   replaced torchgen/api/types/types.py
//   replaced torchgen/api/types/types_base.py
//   replaced torchgen/local.py

//! The types of values in the generated code, and how Rust spells them in each place.

use crate::torchgen::model::{Argument, BaseTy, FunctionSchema, Return, Type};
use crate::{Result, bail};
use std::fmt;

/// The type of a value in an operator or a formula. `SymInt` is an ordinary integer here.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Ty {
    Tensor,
    Scalar,
    Int,
    Float,
    Bool,
    Complex,
    Str,
    ScalarType,
    Layout,
    Device,
    MemoryFormat,
    Generator,
    /// The name of a dimension. No operator with one has a kernel.
    Dimname,
    TensorOptions,
    TensorGeometry,
    /// What is needed to make a tensor of zeros like the one that was seen.
    TypeAndSize,
    /// Something without a counterpart in torch2rust, such as `Storage`.
    Unsupported(String),
    Optional(Box<Ty>),
    List(Box<Ty>),
    /// `bool[3]`.
    Array(Box<Ty>, usize),
    Tuple(Vec<Ty>),
}

impl Ty {
    pub fn optional(self) -> Ty {
        Ty::Optional(Box::new(self))
    }

    pub fn list(self) -> Ty {
        Ty::List(Box::new(self))
    }

    pub fn from_schema(ty: &Type) -> Ty {
        match ty {
            Type::Base(base) => match base {
                BaseTy::Tensor => Ty::Tensor,
                BaseTy::Scalar => Ty::Scalar,
                BaseTy::Int | BaseTy::SymInt | BaseTy::DeviceIndex => Ty::Int,
                BaseTy::Float => Ty::Float,
                BaseTy::Bool | BaseTy::SymBool => Ty::Bool,
                BaseTy::Str => Ty::Str,
                BaseTy::ScalarType => Ty::ScalarType,
                BaseTy::Layout => Ty::Layout,
                BaseTy::Device => Ty::Device,
                BaseTy::MemoryFormat => Ty::MemoryFormat,
                BaseTy::Generator => Ty::Generator,
                BaseTy::Dimname => Ty::Dimname,
                BaseTy::DimVector => Ty::Int.list(),
                BaseTy::QScheme | BaseTy::Storage | BaseTy::Stream | BaseTy::GraphModule => {
                    Ty::Unsupported(base.name().to_owned())
                }
            },
            Type::Optional(elem) => Ty::from_schema(elem).optional(),
            Type::CustomClass(name) => Ty::Unsupported(name.clone()),
            Type::List(elem, Some(size)) if **elem == Type::Base(BaseTy::Bool) => {
                Ty::Array(Box::new(Ty::Bool), *size)
            }
            Type::List(elem, _) => Ty::from_schema(elem).list(),
        }
    }

    pub fn is_tensor_like(&self) -> bool {
        match self {
            Ty::Tensor => true,
            Ty::Optional(elem) | Ty::List(elem) => elem.is_tensor_like(),
            _ => false,
        }
    }

    pub fn contains(&self, part: &Ty) -> bool {
        self == part
            || match self {
                Ty::Optional(elem) | Ty::List(elem) | Ty::Array(elem, _) => elem.contains(part),
                Ty::Tuple(items) => items.iter().any(|item| item.contains(part)),
                _ => false,
            }
    }

    /// How a function takes the value.
    pub fn parameter(&self) -> Result<String> {
        self.borrowed(false)
    }

    /// How a structure with the lifetime `'a` holds the value.
    pub fn field(&self) -> Result<String> {
        self.borrowed(true)
    }

    fn borrowed(&self, with_lifetime: bool) -> Result<String> {
        let reference = if with_lifetime { "&'a " } else { "&" };
        Ok(match self {
            Ty::Tensor | Ty::Generator | Ty::TensorGeometry | Ty::TypeAndSize => {
                format!("{reference}{}", self.owned()?)
            }
            Ty::Str | Ty::Dimname => format!("{reference}str"),
            Ty::Optional(elem) => format!("Option<{}>", elem.borrowed(with_lifetime)?),
            Ty::List(elem) => match &**elem {
                Ty::Dimname => format!("{reference}[{}]", elem.borrowed(with_lifetime)?),
                elem => format!("{reference}[{}]", elem.owned()?),
            },
            other => other.owned()?,
        })
    }

    /// How a function returns the value and a structure keeps it.
    pub fn owned(&self) -> Result<String> {
        Ok(match self {
            Ty::Tensor => "Tensor".to_owned(),
            Ty::Scalar => "Scalar".to_owned(),
            Ty::Int => "i64".to_owned(),
            Ty::Float => "f64".to_owned(),
            Ty::Bool => "bool".to_owned(),
            Ty::Complex => "Complex<f64>".to_owned(),
            Ty::Str | Ty::Dimname => "String".to_owned(),
            Ty::ScalarType => "ScalarType".to_owned(),
            Ty::Layout => "Layout".to_owned(),
            Ty::Device => "Device".to_owned(),
            Ty::MemoryFormat => "MemoryFormat".to_owned(),
            Ty::Generator => "Generator".to_owned(),
            Ty::TensorOptions => "TensorOptions".to_owned(),
            Ty::TensorGeometry => "TensorGeometry".to_owned(),
            Ty::TypeAndSize => "TypeAndSize".to_owned(),
            Ty::Unsupported(name) => bail!("{name} has no counterpart in Rust"),
            Ty::Optional(elem) => format!("Option<{}>", elem.owned()?),
            Ty::List(elem) if **elem == Ty::Int => "DimVector".to_owned(),
            Ty::List(elem) => format!("Vec<{}>", elem.owned()?),
            Ty::Array(elem, size) => format!("[{}; {size}]", elem.owned()?),
            Ty::Tuple(items) => {
                let items = items.iter().map(Ty::owned).collect::<Result<Vec<_>>>()?;
                format!("({})", items.join(", "))
            }
        })
    }
}

/// Prints the type like a schema, for messages.
impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Ty::Optional(elem) => write!(f, "{elem}?"),
            Ty::List(elem) => write!(f, "{elem}[]"),
            Ty::Array(elem, size) => write!(f, "{elem}[{size}]"),
            Ty::Tuple(items) => {
                let items: Vec<String> = items.iter().map(Ty::to_string).collect();
                write!(f, "({})", items.join(", "))
            }
            Ty::Unsupported(name) => f.write_str(name),
            other => write!(f, "{other:?}"),
        }
    }
}

/// The type of the arguments of an operator, by name.
pub fn arguments(func: &FunctionSchema) -> Vec<(&Argument, Ty)> {
    func.schema_order_arguments().map(|a| (a, Ty::from_schema(&a.type_))).collect()
}

/// Whether the caller says which results it wants, as in `bool[3] output_mask`. The others are
/// undefined tensors in the original and `None` here.
pub fn has_output_mask(func: &FunctionSchema) -> bool {
    func.returns.len() > 1
        && arguments(func)
            .iter()
            .any(|(_, ty)| matches!(ty, Ty::Array(_, size) if *size == func.returns.len()))
}

pub fn return_type(func: &FunctionSchema) -> Ty {
    // Native MHA returns an undefined second tensor for need_weights=False
    // and for empty inputs. Only the weights can be absent.
    if func.name.name.to_string() == "_native_multi_head_attention" {
        return Ty::Tuple(vec![Ty::Tensor, Ty::Tensor.optional()]);
    }
    // RNN cell backward schemas also return undefined gradients for absent
    // biases and, for LSTM, when neither output has an incoming gradient.
    let name = func.name.name.to_string();
    // Inference does not allocate an LSTM training workspace.
    if name == "mkldnn_rnn_layer" {
        return Ty::Tuple(vec![Ty::Tensor, Ty::Tensor, Ty::Tensor, Ty::Tensor.optional()]);
    }
    let is_masked = has_output_mask(func)
        // CUDA batch norm uses three boolean flags for four results.
        || name == "batch_norm_backward_reduce"
        || name == "mkldnn_rnn_layer_backward"
        || (name.starts_with("_thnn_")
            && (name.ends_with("_cell_backward") || name.ends_with("_cell_backward_impl")));
    let ty = |r: &Return| {
        let ty = Ty::from_schema(&r.type_);
        if is_masked && ty == Ty::Tensor { ty.optional() } else { ty }
    };
    match func.returns.as_slice() {
        [only] => ty(only),
        returns => Ty::Tuple(returns.iter().map(ty).collect()),
    }
}
