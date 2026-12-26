// SPDX-License-Identifier: BSD-3-Clause

fn numel<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    r.call(|| Ok(input.numel()))
}

fn core_bindings(namespace: Namespace) -> Vec<&'static Binding> {
    match namespace {
        Namespace::Torch => vec![binding!(Torch, c"numel", ["numel(Tensor input)"], numel)],
        Namespace::Functional => vec![],
    }
}
