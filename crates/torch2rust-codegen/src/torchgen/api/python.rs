// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torchgen/api/python.py (missing: returns of the type hints, dispatch_lambda_args, arg_parser_unpack_method, whose place the types of Rust take)

//! How a function looks in Python: the text from which the parser of arguments learns its parameters,
//! and the line in a file with type hints.

use crate::torchgen::api::cpp;
use crate::torchgen::model::{Argument, BaseTy, FunctionSchema, NativeFunction, Return, Type};
use crate::{Result, bail, ensure};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonArgument {
    pub name: String,
    pub type_: Type,
    /// As the parser reads it, such as `None`, `1` or `{0,1}`.
    pub default: Option<String>,
    /// The names of the arguments of the operator that this one stands for: several for the `out` of an
    /// operator with several results.
    pub outputs: Vec<String>,
}

impl PythonArgument {
    fn new(argument: &Argument) -> PythonArgument {
        let default = argument.default.as_deref();
        PythonArgument {
            name: argument.name.clone(),
            type_: argument.type_.clone(),
            default: default.map(|default| python_default(default, &argument.type_)),
            outputs: Vec::new(),
        }
    }

    fn option(name: &str, type_: BaseTy, default: &str) -> PythonArgument {
        PythonArgument {
            name: name.to_owned(),
            type_: Type::Optional(Box::new(Type::Base(type_))),
            default: Some(default.to_owned()),
            outputs: Vec::new(),
        }
    }

    /// `PythonOutArgument.from_outputs`.
    fn from_outputs(outputs: &[Argument]) -> Result<Option<PythonArgument>> {
        let [first, rest @ ..] = outputs else { return Ok(None) };
        ensure!(
            rest.is_empty() || outputs.iter().all(|a| a.type_.is_tensor_like()),
            "the outputs {outputs:?} are not supported"
        );
        let (name, type_) = match rest {
            [] => (first.name.clone(), first.type_.clone()),
            _ => ("out".to_owned(), Type::List(Box::new(Type::TENSOR), Some(outputs.len()))),
        };
        Ok(Some(PythonArgument {
            name,
            type_,
            default: Some("None".to_owned()),
            outputs: outputs.iter().map(|a| a.name.clone()).collect(),
        }))
    }

    /// `Tensor input`, for the parser of arguments.
    fn argument_str(&self, method: bool) -> Result<String> {
        let type_ = argument_type_str(&self.type_)?;
        let is_input = self.name == "self" && type_ == "Tensor" && !method;
        let name = if is_input { "input" } else { &self.name };
        Ok(match &self.default {
            Some(default) => format!("{type_} {name}={default}"),
            None => format!("{type_} {name}"),
        })
    }
}

/// The default of an argument as the original writes it: `default_expr` of `cpp.py`, `pythonify_default`
/// of `gen.py` and the replacements of `argument_str`, one after the other.
fn python_default(default: &str, type_: &Type) -> String {
    match type_ {
        Type::Optional(_) if default == "None" => return "None".to_owned(),
        Type::Optional(elem) => return python_default(default, elem),
        Type::Base(BaseTy::Str) => {
            if let Some(text) = default.strip_prefix('\'').and_then(|text| text.strip_suffix('\''))
            {
                return double_quoted(text);
            }
        }
        Type::List(..) => {
            if let Some(items) = default.strip_prefix('[').and_then(|text| text.strip_suffix(']')) {
                return if items.is_empty() { "None".into() } else { format!("{{{items}}}") };
            }
        }
        _ => {}
    }
    match default {
        "Mean" => "at::Reduction::Mean".to_owned(),
        "contiguous_format" => "c10::MemoryFormat::Contiguous".to_owned(),
        "long" => "at::kLong".to_owned(),
        other => other.to_owned(),
    }
}

/// The inside of a string in single quotes, in double quotes.
fn double_quoted(text: &str) -> String {
    let mut result = String::from("\"");
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        match (c, c == '\\') {
            ('"', _) => result.push_str("\\\""),
            (_, false) => result.push(c),
            (_, true) => match chars.next() {
                Some('\'') => result.push('\''),
                next => {
                    result.push('\\');
                    result.extend(next);
                }
            },
        }
    }
    result + "\""
}

/// How the parser of arguments writes a type.
fn argument_type_str(type_: &Type) -> Result<String> {
    let sized = |name: &str, size: &Option<usize>| match size {
        Some(size) => format!("{name}[{size}]"),
        None => name.to_owned(),
    };
    Ok(match type_ {
        Type::Base(base) => match base {
            BaseTy::Int => "int64_t".to_owned(),
            BaseTy::Float => "double".to_owned(),
            BaseTy::Str => "c10::string_view".to_owned(),
            other => other.name().to_owned(),
        },
        Type::Optional(elem) => format!("{}?", argument_type_str(elem)?),
        Type::List(elem, size) => match &**elem {
            Type::Base(BaseTy::Bool) => match size {
                Some(size) => format!("::std::array<bool,{size}>"),
                None => bail!("a list of bool must have a size"),
            },
            Type::Base(BaseTy::Int) => sized("IntArrayRef", size),
            Type::Base(BaseTy::SymInt) => sized("SymIntArrayRef", size),
            Type::Base(BaseTy::Tensor) => sized("TensorList", size),
            Type::Base(BaseTy::Scalar) => sized("ScalarList", size),
            Type::Base(BaseTy::Dimname) => sized("DimnameList", size),
            Type::Optional(inner) if **inner == Type::TENSOR => {
                "c10::List<::std::optional<Tensor>>".to_owned()
            }
            elem => format!("ArrayRef<{}>", argument_type_str(elem)?),
        },
        Type::CustomClass(name) => bail!("{name} has no counterpart in Python"),
    })
}

/// Of a signature that PyTorch still accepts but no longer recommends (`deprecated.yaml`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Deprecated {
    /// The values for the arguments of the operator in their order: names of arguments of the signature,
    /// or constants.
    pub call_args: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PythonSignature {
    pub name: String,
    /// The positional arguments, without `self` for a method.
    pub input_args: Vec<PythonArgument>,
    pub input_kwargs: Vec<PythonArgument>,
    pub output_args: Option<PythonArgument>,
    /// `dtype`, `layout`, `device`, `pin_memory` and `requires_grad` of a function that makes a tensor.
    pub tensor_options_args: Vec<PythonArgument>,
    pub returns: Vec<Return>,
    pub method: bool,
    pub deprecated: Option<Deprecated>,
}

impl PythonSignature {
    pub fn arguments(&self, skip_outputs: bool) -> Vec<&PythonArgument> {
        self.input_args
            .iter()
            .chain(&self.input_kwargs)
            .chain(self.output_args.iter().filter(|_| !skip_outputs))
            .chain(&self.tensor_options_args)
            .collect()
    }

    /// The place of `out` among the arguments.
    pub fn output_idx(&self) -> usize {
        self.input_args.len() + self.input_kwargs.len()
    }

    /// The signature for the parser, such as `add(Tensor input, Tensor other, *, Scalar alpha=1)`.
    pub fn signature_str(&self, skip_outputs: bool) -> Result<String> {
        let mut formals = self
            .arguments(skip_outputs)
            .into_iter()
            .map(|a| a.argument_str(self.method))
            .collect::<Result<Vec<_>>>()?;
        if formals.len() > self.input_args.len() {
            formals.insert(self.input_args.len(), "*".to_owned());
        }
        let suffix = if self.deprecated.is_some() { "|deprecated" } else { "" };
        Ok(format!("{}({}){suffix}", self.name, formals.join(", ")))
    }
}

pub fn has_tensor_options(f: &NativeFunction) -> bool {
    f.func.arguments.tensor_options.is_some()
}

pub fn signature(f: &NativeFunction, method: bool) -> Result<PythonSignature> {
    signature_from_schema(&f.func, f.category_override.as_deref(), method)
}

pub fn signature_from_schema(
    func: &FunctionSchema,
    category_override: Option<&str>,
    method: bool,
) -> Result<PythonSignature> {
    let arguments = &func.arguments;
    let convert = |list: Vec<&Argument>| list.into_iter().map(PythonArgument::new).collect();
    let input_args = arguments
        .pre_self_positional
        .iter()
        .chain(arguments.self_arg.iter().filter(|_| !method))
        .chain(&arguments.post_self_positional)
        .collect();
    // Skips the options of tensors.
    let input_kwargs = arguments
        .pre_tensor_options_kwarg_only
        .iter()
        .chain(&arguments.post_tensor_options_kwarg_only)
        .collect();

    // What makes a tensor gets the same options, whether the schema has all of them or not.
    let has_tensor_input_arg = arguments.flat_non_out().any(|a| a.type_.is_tensor_like());
    let has_tensor_return = func.returns.iter().any(|r| r.type_.is_tensor_like());
    let name = cpp::name(func);
    let is_factory_function =
        category_override == Some("factory") || (has_tensor_return && !has_tensor_input_arg);
    let is_like_or_new_function = matches!(category_override, Some("new" | "like"))
        || name.starts_with("new_")
        || name.ends_with("_like");
    let is_dummy_function = category_override == Some("dummy");
    let has_options = (is_factory_function || is_like_or_new_function) && !is_dummy_function;
    let tensor_options_args = if has_options {
        vec![
            PythonArgument::option("dtype", BaseTy::ScalarType, "None"),
            PythonArgument::option("layout", BaseTy::Layout, "None"),
            PythonArgument::option("device", BaseTy::Device, "None"),
            PythonArgument::option("pin_memory", BaseTy::Bool, "False"),
            PythonArgument::option("requires_grad", BaseTy::Bool, "False"),
        ]
    } else {
        Vec::new()
    };
    Ok(PythonSignature {
        name: func.name.name.to_string(),
        input_args: convert(input_args),
        input_kwargs: convert(input_kwargs),
        output_args: PythonArgument::from_outputs(&arguments.out)?,
        tensor_options_args,
        returns: func.returns.clone(),
        method,
        deprecated: None,
    })
}

/// The names of the results, if they have any. Python then returns them as a named tuple.
pub fn structseq_fieldnames(returns: &[Return]) -> Result<Vec<&str>> {
    let names: Vec<&str> = returns.iter().filter_map(|r| r.name.as_deref()).collect();
    if returns.len() <= 1 || names.is_empty() {
        return Ok(Vec::new());
    }
    ensure!(names.len() == returns.len(), "a named tuple with a result without a name");
    Ok(names)
}
