// SPDX-License-Identifier: BSD-3-Clause

//! Puts the parts together: the definitions, the selection of operators and the files.

use crate::rust::functions_manual::ManualFunction;
use crate::rust::operator::Operator;
use crate::rust::translate::Definitions;
use crate::rust::writer::Writer;
use crate::rust::{api, boxing, kernels, naming, operators};
use crate::selection;
use crate::tools::autograd::{gen_autograd, load_derivatives::load_derivatives};
use crate::torchgen::api::autograd::{
    DifferentiabilityInfos, NativeFunctionWithDifferentiabilityInfo, match_differentiability_info,
};
use crate::torchgen::gen_::{Grouped, ParsedYaml, get_grouped_native_functions, parse_native_yaml};
use crate::torchgen::model::{NativeFunction, NativeFunctionsGroup, OperatorName};
use crate::{DERIVATIVES, Error, FUNCTIONS_MANUAL, NATIVE_FUNCTIONS, Result, TAGS, ensure};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Everything that the original files define, whatever is selected.
pub struct Model {
    pub parsed: ParsedYaml,
    pub derivatives: DifferentiabilityInfos,
    /// The name of every operator in Rust.
    pub names: HashMap<OperatorName, String>,
}

impl Model {
    pub fn load() -> Result<Model> {
        let parsed = parse_native_yaml(NATIVE_FUNCTIONS, TAGS, "native_functions.yaml")?;
        let (derivatives, _) = load_derivatives(DERIVATIVES, &parsed.native_functions)?;
        let names =
            naming::rust_names(parsed.native_functions.iter().filter(|f| !f.is_generated()));
        Ok(Model { parsed, derivatives, names })
    }

    /// The operators of the yaml, without those that the original derives from them.
    pub fn functions(&self) -> impl Iterator<Item = &NativeFunction> {
        self.parsed.native_functions.iter().filter(|f| !f.is_generated())
    }
}

/// The names of the operators for which code is wanted.
#[derive(Debug, Clone)]
pub struct Selection {
    pub operators: Vec<String>,
}

impl Selection {
    /// The operators listed in `selection.rs`.
    pub fn stage1() -> Selection {
        let names = selection::names(selection::OPERATORS)
            .chain(selection::names(selection::INTERNAL_OPERATORS));
        Selection { operators: names.map(str::to_owned).collect() }
    }
}

/// The selected operators and everything needed to write code for them.
pub struct Codegen<'a> {
    pub operators: Vec<Operator<'a>>,
    pub definitions: Definitions<'a>,
    pub differentiability: BTreeMap<&'a OperatorName, NativeFunctionWithDifferentiabilityInfo<'a>>,
}

impl<'a> Codegen<'a> {
    pub fn new(model: &'a Model, selection: &Selection) -> Result<Codegen<'a>> {
        let mut by_base: HashMap<String, Vec<&NativeFunction>> = HashMap::new();
        for f in model.functions() {
            by_base.entry(f.func.name.name.to_string()).or_default().push(f);
        }
        let mut selected: BTreeSet<String> = BTreeSet::new();
        for name in &selection.operators {
            ensure!(
                by_base.contains_key(name),
                "the operator `{name}` in crates/torch2rust-codegen/src/selection.rs is not \
                 defined in native_functions.yaml"
            );
            ensure!(
                selected.insert(name.clone()),
                "the operator `{name}` is twice in crates/torch2rust-codegen/src/selection.rs"
            );
        }

        let manual = ManualFunction::parse_header(FUNCTIONS_MANUAL)?;
        let mut definitions =
            Definitions::new(&model.parsed.native_functions, &model.names, manual);
        gen_autograd::find_undefined_arguments(&mut definitions, &model.derivatives)?;
        let differentiability: BTreeMap<_, _> =
            match_differentiability_info(model.functions(), &model.derivatives)
                .into_iter()
                .map(|function| (&function.func.func.name, function))
                .collect();

        // Add what the selected operators call, until nothing is missing.
        let mut pending: Vec<String> = selected.iter().cloned().collect();
        while let Some(name) = pending.pop() {
            for f in &by_base[&name] {
                let mut needed: BTreeSet<String> =
                    f.structured_delegate.iter().map(|name| name.name.to_string()).collect();
                if !naming::takes_dimname(&f.func) {
                    let function = &differentiability[&f.func.name];
                    let called = gen_autograd::called_operators(&definitions, function)?;
                    needed.extend(called.iter().map(|name| name.name.to_string()));
                }
                for name in needed {
                    if selected.insert(name.clone()) {
                        pending.push(name);
                    }
                }
            }
        }

        let mut group_of: HashMap<&OperatorName, NativeFunctionsGroup> = HashMap::new();
        for grouped in get_grouped_native_functions(&model.parsed.native_functions)? {
            if let Grouped::Group(group) = grouped {
                group_of.extend(group.functions().map(|f| (&f.func.name, group.clone())));
            }
        }
        let mut operators = Vec::new();
        for f in model.functions().filter(|f| selected.contains(&f.func.name.name.to_string())) {
            let kernels = model
                .parsed
                .backend_indices
                .values()
                .filter(|index| index.has_kernel(f))
                .map(|index| index.dispatch_key)
                .collect();
            let group = group_of.remove(&f.func.name);
            let operator = Operator::new(f, &model.names[&f.func.name], kernels, group)
                .map_err(|e| Error::new(format!("cannot generate {}: {e}", f.func)))?;
            operators.push(operator);
        }
        check_names(&operators)?;
        Ok(Codegen { operators, definitions, differentiability })
    }

    /// The code of the operator crate: the modules `ops`, `kernels`, `options` and `functions`,
    /// and the methods of `Tensor`.
    pub fn aten(&self) -> Result<String> {
        let mut w = Writer::default();
        write_header(&mut w, "native_functions.yaml");
        w.line("use ::torch2rust_c10::dispatch_key_set::*;");
        w.line("use ::torch2rust_c10::local_dispatch_key_set::tls_local_dispatch_key_set;");
        w.line("#[allow(unused_imports)]");
        w.line("use ::torch2rust_c10::{");
        w.line("Device, DimVector, DispatchKey, Error, Layout, MemoryFormat, Result, Scalar,");
        w.line("ScalarType, compute_dispatch_key, torch_error,");
        w.line("};");
        w.line("");
        operators::write(&mut w, &self.operators)?;
        w.line("");
        kernels::write(&mut w, &self.operators)?;
        w.line("");
        api::write(&mut w, &self.operators)?;
        Ok(w.finish())
    }

    /// The function `call_boxed`, which calls an operator by its name. The module that includes it
    /// has in scope `ops` and the types of the arguments, and provides `Arguments` with `get<T>(&self,
    /// name: &str) -> Result<T>` and `find<T>(&self, name: &str) -> Result<Option<T>>`, `IValue`, and the trait `Results` with `results(self) ->
    /// Result<Vec<IValue>>` for everything that an operator returns.
    pub fn boxed(&self) -> Result<String> {
        let mut w = Writer::default();
        write_header(&mut w, "native_functions.yaml");
        boxing::write(&mut w, &self.operators)?;
        Ok(w.finish())
    }

    /// The code of the autograd crate: the nodes in `functions`, the kernels around the operators
    /// and `register`.
    pub fn autograd(&self) -> Result<String> {
        let mut w = Writer::default();
        write_header(&mut w, "derivatives.yaml");
        // Which of these the formulas need depends on the selection.
        w.line("#[allow(unused_imports)]");
        w.line("use ::torch2rust_c10::{");
        w.line("Complex, Device, DeviceType, DimVector, Layout, MemoryFormat, Scalar, ScalarType,");
        w.line("TensorOptions,");
        w.line("};");
        w.line("use ::parking_lot::Mutex;");
        w.line("use ::std::sync::Arc;");
        w.line("use ::torch2rust_c10::dispatch_key_set::*;");
        w.line("use ::torch2rust_c10::local_dispatch_key_set::ExcludeDispatchKeyGuard;");
        w.line("use ::torch2rust_c10::{");
        w.line("DispatchKey, DispatchKeySet, GradMode, InferenceMode, Result, torch_error,");
        w.line("};");
        w.line("");
        gen_autograd::write(&mut w, &self.definitions, &self.operators, &self.differentiability)?;
        Ok(w.finish())
    }

    /// The operators as functions for C. Those with named dimensions, which only return an error, are in a
    /// file of their own. See [`crate::c::functions`] for the names that the code expects.
    pub fn c_functions(&self, with_names: bool) -> Result<String> {
        let mut w = Writer::default();
        crate::c::functions::write(&mut w, &self.operators, with_names)?;
        Ok(w.finish())
    }

    /// The two files with which tests call the operators in C, the first in C and the second in Rust. See
    /// [`crate::c::calls`].
    pub fn c_calls(&self) -> Result<(String, String)> {
        let mut w = Writer::default();
        write_header(&mut w, "native_functions.yaml");
        crate::c::calls::write_rust(&mut w, &self.operators)?;
        Ok((crate::c::calls::write_c(&self.operators)?, w.finish()))
    }

    /// The functions of `FunctionsManual.h` that the code from [`Codegen::autograd`] calls.
    pub fn manual_functions(&self) -> Result<Vec<&ManualFunction>> {
        let functions = self.operators.iter().map(|o| &self.differentiability[&o.f.func.name]);
        gen_autograd::called_manual_functions(&self.definitions, functions)
    }

    /// Functions with the right signatures that only return errors, except the named ones. This is
    /// where writing the module `functions_manual` starts.
    pub fn manual_skeleton(&self, except: &[&str]) -> Result<String> {
        let mut w = Writer::default();
        let functions = self.manual_functions()?.into_iter();
        let functions = functions.filter(|f| !except.contains(&f.rust_name.as_str()));
        gen_autograd::write_manual_skeleton(&mut w, functions)?;
        Ok(w.finish())
    }
}

fn write_header(w: &mut Writer, source: &str) {
    w.line(format!("// Generated by torch2rust-codegen from {source}. Do not edit."));
    w.line("");
}

/// Rust would report a name that is defined twice as well, but not where it comes from.
fn check_names(operators: &[Operator]) -> Result<()> {
    let mut seen: HashMap<String, &OperatorName> = HashMap::new();
    for operator in operators {
        let has_options = operator.parameters.iter().any(|p| p.argument.default.is_some());
        for name in api::function_names(operator.rust_name, has_options) {
            if let Some(other) = seen.insert(name.clone(), &operator.f.func.name) {
                return Err(Error::new(format!(
                    "`{name}` would stand for both {other} and {}",
                    operator.f.func.name
                )));
            }
        }
    }
    Ok(())
}
