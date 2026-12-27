// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial tools/autograd/gen_inplace_or_view_type.py (missing: reverse view functions, unpack_args)
//   replaced tools/autograd/templates/ADInplaceOrViewType.cpp

//! Writes the kernels between autograd and the backends: they count changes in place, and tell a
//! view of which tensor it is.

use crate::rust::naming::variable;
use crate::rust::operator::Operator;
use crate::rust::translate::{Form, Value};
use crate::rust::types::Ty;
use crate::rust::writer::Writer;
use crate::torchgen::api::autograd::{DEFAULT_KEY, NativeFunctionWithDifferentiabilityInfo};
use crate::torchgen::api::cpp;
use crate::torchgen::model::{NativeFunction, SchemaKind};
use crate::{Result, bail, ensure};

/// Views whose result looks at the memory in another way than strides can describe.
const VIEW_FUNCTIONS_WITH_METADATA_CHANGE: &[&str] = &[
    "view_as_complex",
    "view_as_real",
    "_conj",
    "_neg_view",
    "_nested_get_values",
    "_nested_view_from_buffer",
    "_nested_view_from_jagged",
];

const VIEW_FUNCTIONS: &[&str] = &[
    "numpy_T",
    "alias",
    "as_strided",
    "diagonal",
    "expand",
    "permute",
    "select",
    "slice",
    "slice_inverse",
    "split",
    "split_with_sizes",
    "squeeze",
    "t",
    "transpose",
    "unfold",
    "unsqueeze",
    "flatten",
    "view",
    "unbind",
    "_indices",
    "_values",
    "indices",
    "values",
    "crow_indices",
    "col_indices",
    "ccol_indices",
    "row_indices",
    "_reshape_alias",
    "_test_autograd_multiple_dispatch_view",
];

/// Functions that consist of the above, or return a view only sometimes.
const ALSO_RETURNS_VIEWS_OF_INPUT: &[&str] = &[
    "chunk",
    "detach",
    "contiguous",
    "reshape",
    "reshape_as",
    "expand_as",
    "view_as",
    "real",
    "imag",
    "narrow",
    "movedim",
    "tensor_split",
    "swapdims",
    "swapaxes",
    "mT",
    "mH",
    "adjoint",
    "matrix_H",
];

/// The name of the argument of which the results are views.
pub fn get_view_info(f: &NativeFunction) -> Option<&'static str> {
    let base = f.root_name();
    if base == "sparse_coo_tensor_with_dims_and_tensors" {
        return Some("values");
    }
    [VIEW_FUNCTIONS, VIEW_FUNCTIONS_WITH_METADATA_CHANGE, ALSO_RETURNS_VIEWS_OF_INPUT]
        .iter()
        .any(|list| list.contains(&base))
        .then_some("self")
}

pub fn modifies_arguments(f: &NativeFunction) -> bool {
    matches!(f.func.kind(), SchemaKind::Inplace | SchemaKind::Out)
}

/// Whether the operator needs a kernel here.
pub fn has_inplace_or_view_kernel(f: &NativeFunction) -> bool {
    get_view_info(f).is_some() || (modifies_arguments(f) && !f.func.returns.is_empty())
}

pub fn write_kernel(
    w: &mut Writer,
    operator: &Operator,
    function: &NativeFunctionWithDifferentiabilityInfo,
) -> Result<()> {
    let f = operator.f;
    let mut declarations = vec!["keys: DispatchKeySet".to_owned()];
    declarations.extend(operator.declarations()?);
    let mut arguments = vec!["keys & AFTER_AD_INPLACE_OR_VIEW_KEYSET".to_owned()];
    arguments.extend(operator.arguments());
    let redispatch = format!("ops::{}::redispatch", operator.rust_name);
    let guard = "let _guard = \
                 ExcludeDispatchKeyGuard::new(AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW);";

    w.line("");
    w.doc(format!("`{}`", f.func));
    let tail = format!(" -> Result<{}> {{", operator.result.owned()?);
    w.call(&format!("pub fn {}", operator.rust_name), &declarations, &tail);
    if operator.may_return_temporary() {
        w.line("let result = {");
        w.line(guard);
        w.call(&redispatch, &arguments, "?");
        w.line("};");
        w.line("increment_version(out)?;");
        w.line("Ok(result)");
        w.line("}");
        return Ok(());
    }
    if modifies_arguments(f) {
        w.line("{");
        w.line(guard);
        w.call(&redispatch, &arguments, "?;");
        w.line("}");
        let names: Vec<String> = cpp::return_names(f).iter().map(|name| variable(name)).collect();
        for name in &names {
            w.line(format!("increment_version({name})?;"));
        }
        w.line(return_handles(&names));
        w.line("}");
        return Ok(());
    }

    w.line("let result = {");
    w.line(guard);
    w.call(&redispatch, &arguments, "?");
    w.line("};");
    write_view(w, operator, function)?;
    w.line("}");
    Ok(())
}

/// Returns arguments that the function has changed.
pub fn return_handles(names: &[String]) -> String {
    let handles: Vec<String> = names.iter().map(|name| format!("Clone::clone({name})")).collect();
    match handles.as_slice() {
        [only] => format!("Ok({only})"),
        _ => format!("Ok(({}))", handles.join(", ")),
    }
}

fn write_view(
    w: &mut Writer,
    operator: &Operator,
    function: &NativeFunctionWithDifferentiabilityInfo,
) -> Result<()> {
    let f = operator.f;
    let base = variable(get_view_info(f).expect("the operator is a view"));
    let outputs = function.differentiable_outputs(DEFAULT_KEY)?;
    let output = match outputs.as_slice() {
        [] => {
            w.line(format!("as_view({base}, result, false, false, None, CreationMeta::Default)"));
            return Ok(());
        }
        [output] => output,
        _ => bail!("{} returns several views", f.func.name),
    };
    let has_metadata_change = VIEW_FUNCTIONS_WITH_METADATA_CHANGE.contains(&f.root_name());

    // The function that repeats the view keeps copies of the arguments.
    let mut copies = Vec::new();
    let mut arguments = Vec::new();
    for p in &operator.parameters {
        if p.name == base {
            arguments.push("base".to_owned());
            continue;
        }
        let owned = Value::new(&p.name, p.ty.clone(), Form::Borrowed).own();
        if owned != p.name {
            copies.push(format!("let {} = {owned};", p.name));
        }
        arguments.push(p.borrowed_from(&p.name));
    }
    let call = format!("ops::{}::call({})", operator.rust_name, arguments.join(", "));
    let write_view_func = |w: &mut Writer, body: &str| {
        w.line(format!(
            "let view_func = needs_view_func({base}, {has_metadata_change}).then(|| {{"
        ));
        for copy in &copies {
            w.line(copy);
        }
        w.line(format!("let view: ViewFunc = Arc::new(move |base: &Tensor| {body});"));
        w.line("view");
        w.line("});");
    };
    match &output.ty {
        Ty::Tensor => {
            ensure!(operator.result == Ty::Tensor, "{} returns more than a view", f.func.name);
            write_view_func(w, &call);
            w.line("let creation_meta = creation_meta_in_mode(CreationMeta::Default);");
            w.line(format!("as_view({base}, result, true, true, view_func, creation_meta)"));
        }
        ty if *ty == Ty::Tensor.list() => {
            w.line("let creation_meta = creation_meta_in_mode(CreationMeta::MultiOutputNode);");
            w.line("let mut views = Vec::with_capacity(result.len());");
            w.line("for (view_index, output) in result.into_iter().enumerate() {");
            write_view_func(w, &format!("Ok({call}?.swap_remove(view_index))"));
            w.line(format!(
                "views.push(as_view({base}, output, true, true, view_func, creation_meta)?);"
            ));
            w.line("}");
            w.line("Ok(views)");
        }
        ty => bail!("{} returns a view of type {ty}", f.func.name),
    }
    Ok(())
}
