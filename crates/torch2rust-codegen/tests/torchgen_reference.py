# SPDX-License-Identifier: BSD-3-Clause
"""Prints what the original torchgen makes of the definitions, as JSON.

Usage: torchgen_reference.py <folder with the yaml files> < documents.json

torchgen comes with the reference PyTorch, but the module `yaml` that it needs does not. When it
is missing, the documents on the standard input take its place: the Rust side has read them from
the same files. With PyYAML on PYTHONPATH the reading of the files is compared as well.
"""

import json
import re
import sys
import types
from pathlib import Path

folder = Path(sys.argv[1])
documents = json.load(sys.stdin)


def to_python(node, with_lines):
    if isinstance(node, list):
        return [to_python(item, with_lines) for item in node]
    if isinstance(node, dict):
        result = {key: to_python(value, with_lines) for key, value in node["entries"]}
        return {**result, "__line__": node["line"]} if with_lines else result
    return node


try:
    import yaml  # noqa: F401
except ImportError:
    yaml = types.ModuleType("yaml")
    yaml.SafeLoader = type("SafeLoader", (), {})
    yaml.SafeDumper = type("SafeDumper", (), {})
    yaml.load = lambda file, Loader: to_python(
        documents[Path(file.name).name], Loader.__name__ == "LineLoader"
    )
    sys.modules["yaml"] = yaml

from torchgen.api import cpp  # noqa: E402
from torchgen.api.autograd import (  # noqa: E402
    dispatch_strategy,
    gen_differentiable_outputs,
    match_differentiability_info,
)
from torchgen.context import native_function_manager  # noqa: E402
from torchgen.gen import (  # noqa: E402
    get_grouped_by_view_native_functions,
    get_grouped_native_functions,
    parse_native_yaml,
)
from torchgen.model import NativeFunction  # noqa: E402
from torchgen.packaged.autograd import gen_python_functions as python_functions  # noqa: E402
from torchgen.packaged.autograd import gen_variable_type as variable_type  # noqa: E402
from torchgen.packaged.autograd.gen_inplace_or_view_type import (  # noqa: E402
    get_view_info,
    use_derived,
)
from torchgen.packaged.autograd.load_derivatives import load_derivatives  # noqa: E402

native_path, tags_path = str(folder / "native_functions.yaml"), str(folder / "tags.yaml")
parsed = parse_native_yaml(native_path, tags_path)
functions = parsed.native_functions


def names(items):
    return sorted(str(item) for item in items)


def function(f):
    precomputed = f.precomputed
    return {
        "schema": str(f.func),
        "line": f.loc.line,
        "namespace": f.namespace,
        "kind": f.func.kind().name,
        "signature": str(f.func.signature()),
        "stripped_signature": str(f.func.signature(strip_default=True)),
        "view_signature": str(f.func.view_signature()),
        "aliased_returns": f.func.aliased_return_names(),
        "cpp_name": cpp.name(f.func),
        "return_names": list(cpp.return_names(f)),
        "variants": names(v.name for v in f.variants),
        "structured": f.structured,
        "structured_delegate": str(f.structured_delegate or ""),
        "structured_inherits": f.structured_inherits or "",
        "precomputed": precomputed.to_list() if precomputed else [],
        "precomputed_add": [str(a) for a in precomputed.add] if precomputed else [],
        "autogen": [str(name) for name in f.autogen],
        "ufunc": [
            [str(key), loop.name, [str(t) for t in loop.supported_dtypes]]
            for key, loop in sorted(f.ufunc_inner_loop.items(), key=lambda item: str(item[0]))
        ],
        "tags": names(f.tags),
        "python_module": f.python_module or "",
        "category_override": f.category_override or "",
        "manual_kernel_registration": f.manual_kernel_registration,
        "manual_cpp_binding": f.manual_cpp_binding,
        "device_guard": f.device_guard,
        "device_check": f.device_check.name,
        "cpp_no_default_args": names(f.cpp_no_default_args),
        "is_abstract": f.is_abstract,
        "is_view_op": f.is_view_op,
        "view_schema_kind": f.view_schema_kind.name,
        "kernels": sorted(
            [str(key), index.index[f.func.name].cpp_namespace, index.index[f.func.name].kernel]
            for key, index in parsed.backend_indices.items()
            if f.func.name in index.index
        ),
    }


def groups(grouped):
    return [
        [str(g.func.name)]
        if isinstance(g, NativeFunction)
        else ["group", *(str(f.func.name) for f in g.functions())]
        for g in grouped
    ]


def saved(attributes):
    result = []
    for a in attributes:
        name = getattr(a.nctype.name, "name", a.nctype.name)
        result.append([name, a.nctype.type.cpp_type(strip_ref=True), a.expr])
    return result


def forward(derivative):
    return {
        "formula": derivative.formula,
        "var_names": list(derivative.var_names),
        "var_types": [str(t) for t in derivative.var_types],
        "required_inputs_fw_grad": sorted(derivative.required_inputs_fw_grad or ()),
        "required_inputs_primal": sorted(derivative.required_inputs_primal or ()),
        "required_original_self_value": derivative.required_original_self_value,
        "is_reusing_outplace_formula": derivative.is_reusing_outplace_formula,
    }


def differentiability(info):
    return {
        "name": info.name,
        "func": str(info.func.func.name),
        "op": info.op or "",
        "derivatives": [
            {
                "formula": d.formula,
                "original_formula": d.original_formula,
                "var_names": list(d.var_names),
                "saved_inputs": saved(d.saved_inputs),
                "saved_outputs": saved(d.saved_outputs),
                "named_gradients": sorted(d.named_gradients),
            }
            for d in info.derivatives
        ],
        "forward_derivatives": [forward(d) for d in info.forward_derivatives],
        "all_saved_inputs": saved(info.all_saved_inputs),
        "all_saved_outputs": saved(info.all_saved_outputs),
        "available_named_gradients": list(info.available_named_gradients),
        "used_named_gradients": sorted(info.used_named_gradients),
        "args_with_derivatives": [a.name for a in info.args_with_derivatives],
        "non_differentiable_arg_names": list(info.non_differentiable_arg_names),
        "output_differentiability": info.output_differentiability,
        "output_differentiability_conditions": info.output_differentiability_conditions,
    }


def kernel(fn, key):
    """The decisions in the C++ kernel that computes the gradient, read from its text."""
    body = "\n".join(variable_type.emit_body(fn, key))
    requires_grad = re.search(r"_any_requires_grad = compute_requires_grad\((.*?)\);", body)
    saves, guard = [], ""
    for line in body.splitlines():
        line = line.strip()
        if match := re.fullmatch(r"if \((.*)\) \{", line):
            guard = match[1]
        elif line == "}":
            guard = ""
        elif match := re.match(r"grad_fn->(\w+) = ", line):
            is_guard = "should_compute_output" in guard or "grad_input_mask" in guard
            saves.append([match[1], guard if is_guard else ""])
    history = re.search(r"(set|rebase)_history\(flatten_tensor_args\((.*?)\)", body)
    return {
        "requires_grad": [a.strip() for a in requires_grad[1].split(",")] if requires_grad else [],
        "is_conditional": "_any_requires_grad &=" in body,
        "node": (re.search(r"std::shared_ptr<(\w+)> grad_fn;", body) or ["", ""])[1],
        "check_inplace": "check_inplace(" in body,
        "clones_self": "original_self.value()" in body,
        "saves": saves,
        "check_no_requires_grad": re.findall(r"check_no_requires_grad\((\w+),", body),
        "throws_for_out": "throw_error_out_requires_grad" in body,
        "history": [history[1], [a.strip() for a in history[2].split(",")]] if history else [],
        "complex": re.findall(r"throw_error_for_complex_autograd\((\w+),", body),
        "guards_all": "at::AutoDispatchBelowAutograd guard;" in body,
    }


infos, used_keys = load_derivatives(str(folder / "derivatives.yaml"), native_path, tags_path)
derivatives = [
    [str(schema), {key: differentiability(info) for key, info in by_key.items()}]
    for schema, by_key in infos.items()
]


def matched(fn):
    with native_function_manager(fn.func):
        return describe_match(fn)


def describe_match(fn):
    keys = list(fn.info) if fn.info else ["Default"]
    is_foreach = fn.func.func.name.name.base.startswith("_foreach")
    return {
        "name": str(fn.func.func.name),
        "infos": {key: info.op or "" for key, info in (fn.info or {}).items()},
        "forward": {
            key: [forward(d) for d in value] for key, value in (fn.fw_derivatives or {}).items()
        },
        "outputs": {key: [o.name for o in gen_differentiable_outputs(fn, key)] for key in keys},
        "dispatch_strategy": dispatch_strategy(fn),
        "view_info": get_view_info(fn.func) or "",
        "use_derived": use_derived(fn),
        "kernels": {key: kernel(fn, key) for key in keys}
        if use_derived(fn) and not is_foreach
        else {},
    }


def python_bindings(predicate, method):
    """The signatures from which the parser of arguments learns, in the order in which it tries them."""
    natives = list(filter(python_functions.should_generate_py_binding, functions))
    path = str(folder / "deprecated.yaml")
    pairs = python_functions.load_signatures(natives, path, method=method)
    grouped = python_functions.group_filter_overloads(pairs, predicate)
    return [
        {
            "name": str(name),
            "overloads": [
                [
                    g.signature.signature_str(symint=True),
                    str(g.base.func.name),
                    str(g.outplace.func.name) if g.outplace else "",
                ]
                for g in python_functions.group_overloads(grouped[name])
            ],
        }
        for name in sorted(grouped, key=str)
    ]


ordered = sorted(functions, key=lambda f: cpp.name(f.func))
json.dump(
    {
        "functions": [function(f) for f in functions],
        "groups": groups(get_grouped_native_functions(functions)),
        "view_groups": groups(get_grouped_by_view_native_functions(functions)),
        "derivatives": derivatives,
        "used_keys": sorted(used_keys),
        "python": {
            "Tensor": python_bindings(python_functions.is_py_variable_method, True),
            "Torch": python_bindings(python_functions.is_py_torch_function, False),
            "Nn": python_bindings(python_functions.is_py_nn_function, False),
            "Linalg": python_bindings(python_functions.is_py_linalg_function, False),
        },
        "matched": [matched(fn) for fn in match_differentiability_info(ordered, infos)],
    },
    sys.stdout,
)
