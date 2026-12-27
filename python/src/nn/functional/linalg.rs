// SPDX-License-Identifier: BSD-3-Clause

fn grouped_mm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let a = r.tensor(0)?;
    let b = r.tensor(1)?;
    let offs = r.optional_tensor(2)?;
    let bias = r.optional_tensor(3)?;
    let dtype = r.get(4)?;
    r.call(|| {
        torch2rust_aten::ops::_grouped_mm::call(&a, &b, offs.as_deref(), bias.as_deref(), dtype)
    })
}

fn linalg_bindings() -> Vec<&'static Binding> {
    vec![binding!(
        Torch,
        c"grouped_mm",
        [
            "grouped_mm(Tensor mat_a, Tensor mat_b, *, Tensor? offs=None, Tensor? bias=None, ScalarType? out_dtype=None)"
        ],
        grouped_mm
    )]
}
