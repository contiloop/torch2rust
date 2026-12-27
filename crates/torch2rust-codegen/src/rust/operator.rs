// SPDX-License-Identifier: BSD-3-Clause

//! An operator as the parts of the generator that write Rust see it.

use crate::rust::defaults;
use crate::rust::naming::{takes_dimname, variable};
use crate::rust::types::{Ty, return_type};
use crate::torchgen::model::{Argument, DispatchKey, NativeFunction, NativeFunctionsGroup, Type};
use crate::{Result, ensure};

pub struct Parameter<'a> {
    /// The name in Rust.
    pub name: String,
    pub ty: Ty,
    /// The length that the definition gives a list, as in `int[2]`.
    pub size: Option<usize>,
    pub argument: &'a Argument,
}

impl<'a> Parameter<'a> {
    pub fn new(argument: &'a Argument) -> Parameter<'a> {
        let list = match &argument.type_ {
            Type::Optional(elem) => elem,
            other => other,
        };
        let size = match list {
            Type::List(_, size) => *size,
            _ => None,
        };
        let ty = Ty::from_schema(&argument.type_);
        Parameter { name: variable(&argument.name), ty, size, argument }
    }

    /// `name: type`.
    pub fn declaration(&self) -> Result<String> {
        Ok(format!("{}: {}", self.name, self.ty.parameter()?))
    }

    /// The value of a field that has the owned type, as an argument.
    pub fn borrowed_from(&self, field: &str) -> String {
        crate::rust::translate::Value::new(
            field,
            self.ty.clone(),
            crate::rust::translate::Form::Place,
        )
        .borrow()
    }

    pub fn default(&self) -> Result<Option<String>> {
        self.argument.default.as_ref().map(|_| defaults::parameter(self.argument)).transpose()
    }
}

pub struct Operator<'a> {
    pub f: &'a NativeFunction,
    pub rust_name: &'a str,
    pub parameters: Vec<Parameter<'a>>,
    pub result: Ty,
    /// The keys for which the definition names a kernel.
    pub kernels: Vec<DispatchKey>,
    /// The structured group to which the operator belongs.
    pub group: Option<NativeFunctionsGroup<'a>>,
}

impl<'a> Operator<'a> {
    pub fn new(
        f: &'a NativeFunction,
        rust_name: &'a str,
        kernels: Vec<DispatchKey>,
        group: Option<NativeFunctionsGroup<'a>>,
    ) -> Result<Operator<'a>> {
        let parameters: Vec<Parameter> =
            f.func.schema_order_arguments().map(Parameter::new).collect();
        let result = return_type(&f.func);
        for (i, p) in parameters.iter().enumerate() {
            p.declaration()?;
            p.default()?;
            ensure!(
                parameters[..i].iter().all(|other| other.name != p.name),
                "two arguments have the name {} in Rust",
                p.name
            );
        }
        result.owned()?;
        Ok(Operator { f, rust_name, parameters, result, kernels, group })
    }

    /// Whether the operator takes named dimensions, and so exists only to say that it is not
    /// supported.
    pub fn is_unsupported(&self) -> bool {
        takes_dimname(&self.f.func)
    }

    /// BinaryOps.cpp returns the computation tensor even if it had to cast
    /// into a separate output. Dispatch wrappers must keep that return value.
    pub fn may_return_temporary(&self) -> bool {
        self.rust_name == "_add_relu_out"
    }

    /// The name with the overload, such as `add.Tensor`.
    pub fn name(&self) -> String {
        self.f.func.name.to_string()
    }

    pub fn declarations(&self) -> Result<Vec<String>> {
        self.parameters.iter().map(Parameter::declaration).collect()
    }

    pub fn arguments(&self) -> Vec<String> {
        self.parameters.iter().map(|p| p.name.clone()).collect()
    }

    /// The type of the function without the keys, or with them as its first parameter.
    pub fn pointer_type(&self, has_keys: bool) -> Result<String> {
        let mut types = if has_keys { vec!["DispatchKeySet".to_owned()] } else { Vec::new() };
        for p in &self.parameters {
            types.push(p.ty.parameter()?);
        }
        Ok(format!("fn({}) -> Result<{}>", types.join(", "), self.result.owned()?))
    }

    /// The union of the key sets of the arguments (`multi_dispatch_key_set`).
    pub fn key_set(&self) -> String {
        let is_key = |ty: &Ty| ty.is_tensor_like() || ty.contains(&Ty::Generator);
        let keys = self.parameters.iter().filter(|p| is_key(&p.ty)).map(|p| {
            let name = &p.name;
            match &p.ty {
                Ty::Tensor => format!("{name}.key_set()"),
                Ty::Generator => format!("{name}.lock().key_set()"),
                Ty::Optional(elem) if **elem == Ty::Generator => {
                    format!("{name}.map_or(DispatchKeySet::EMPTY, |generator| generator.key_set())")
                }
                Ty::Optional(_) => {
                    format!("{name}.map_or(DispatchKeySet::EMPTY, Tensor::key_set)")
                }
                Ty::List(elem) if **elem == Ty::Tensor => format!(
                    "{name}.iter().fold(DispatchKeySet::EMPTY, |keys, t| keys | t.key_set())"
                ),
                _ => format!(
                    "{name}.iter().flatten()\
                     .fold(DispatchKeySet::EMPTY, |keys, t| keys | t.key_set())"
                ),
            }
        });
        let keys: Vec<String> = keys.collect();
        if keys.is_empty() { "DispatchKeySet::EMPTY".to_owned() } else { keys.join(" | ") }
    }

    /// The calls that give the tensors among the arguments to `with_arguments`.
    pub fn tensors(&self) -> Vec<String> {
        let tensors = self.parameters.iter().filter(|p| p.ty.is_tensor_like());
        let calls = tensors.map(|Parameter { name, ty, .. }| match ty {
            Ty::Tensor => format!("add({name})"),
            Ty::Optional(_) => format!("extend({name})"),
            Ty::List(elem) if **elem == Ty::Tensor => format!("extend({name})"),
            _ => format!("extend({name}.iter().flatten())"),
        });
        calls.collect()
    }
}

/// What the shape function of a structured operator hands to its kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct State {
    pub has_iterator: bool,
    pub has_precomputed: bool,
}

impl State {
    pub fn of(g: &NativeFunctionsGroup) -> Result<State> {
        let inherits = g.out.structured_inherits.as_deref();
        ensure!(
            matches!(inherits, None | Some("TensorIteratorBase")),
            "{} inherits {inherits:?}, which is not supported",
            g.out.func.name
        );
        Ok(State { has_iterator: inherits.is_some(), has_precomputed: g.out.precomputed.is_some() })
    }

    pub fn ty(self) -> &'static str {
        match (self.has_iterator, self.has_precomputed) {
            (true, true) => "(TensorIterator, Precomputed)",
            (true, false) => "TensorIterator",
            (false, true) => "Precomputed",
            (false, false) => "()",
        }
    }
}
