// SPDX-License-Identifier: BSD-3-Clause

/// `torch.norm`. Its arguments `p`, `dim`, `keepdim` and `dtype` begin at `first`; `out` comes before
/// `dtype` if there is one.
pub fn norm<'py>(r: &PythonArgs<'_, 'py>, input: &Tensor, first: usize) -> PyResult<Object<'py>> {
    let dim: Option<DimVector> = r.get(first + 1)?;
    let ord = match r.object(first) {
        Some(p) if p.is_instance_of::<PyString>() => {
            let name: String = p.extract()?;
            if name != "fro" || dim.as_ref().is_some_and(|dim| dim.len() > 2) {
                return Err(NotInTorch2rust::error(&format!("torch.norm with p='{name}'")));
            }
            Scalar::Long(2)
        }
        Some(p) => unpack_scalar(&p)?,
        // As in the original, the text `fro` is the default, and `None` means the same.
        None => Scalar::Double(2.0),
    };
    let keepdim = r.get(first + 2)?;
    let has_out = first > 0;
    let dtype = r.get(first + 3 + usize::from(has_out))?;
    let out = if has_out { r.optional_tensor(first + 3)? } else { None };
    r.call(|| match out {
        Some(out) => {
            ops::linalg_vector_norm_out::call(input, ord, dim.as_deref(), keepdim, dtype, &out)
        }
        None => ops::linalg_vector_norm::call(input, ord, dim.as_deref(), keepdim, dtype),
    })
}

fn torch_norm<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    norm(r, &input, 1)
}

fn reductions_bindings(namespace: Namespace) -> Vec<&'static Binding> {
    match namespace {
        Namespace::Torch => vec![],
        Namespace::Functional => vec![
            binding!(
                Torch,
                c"unique",
                [
                    "unique(Tensor input, bool sorted=True, bool return_inverse=False, bool return_counts=False, int64_t? dim=None)"
                ],
                torch_unique
            ),
            binding!(
                Torch,
                c"unique_consecutive",
                [
                    "unique_consecutive(Tensor input, bool return_inverse=False, bool return_counts=False, int64_t? dim=None)"
                ],
                torch_unique_consecutive
            ),
            binding!(
                Torch,
                c"norm",
                [
                    "norm(Tensor input, PyObject* p=\"fro\", IntArrayRef[1]? dim=None, bool keepdim=False, Tensor? out=None, ScalarType? dtype=None)"
                ],
                torch_norm
            ),
        ],
    }
}

fn unique_result<'py>(
    r: &PythonArgs<'_, 'py>,
    x: &Tensor,
    first: usize,
    consecutive: bool,
) -> PyResult<Object<'py>> {
    let sorted = !consecutive && r.get(first)?;
    let base = first + usize::from(!consecutive);
    let inverse: bool = r.get(base)?;
    let counts: bool = r.get(base + 1)?;
    let dim: Option<i64> = r.get(base + 2)?;
    let run = || {
        if consecutive {
            ops::unique_consecutive::call(x, inverse, counts, dim)
        } else if let Some(d) = dim {
            ops::unique_dim::call(x, d, sorted, inverse, counts)
        } else {
            ops::_unique2::call(x, sorted, inverse, counts)
        }
    };
    match (inverse, counts) {
        (true, true) => r.call(run),
        (true, false) => r.call(|| run().map(|(v, i, _)| (v, i))),
        (false, true) => r.call(|| run().map(|(v, _, c)| (v, c))),
        (false, false) => r.call(|| run().map(|(v, _, _)| v)),
    }
}

fn torch_unique<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    unique_result(r, &input, 1, false)
}
fn torch_unique_consecutive<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let input = r.tensor(0)?;
    unique_result(r, &input, 1, true)
}
pub fn tensor_unique<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    unique_result(r, r.self_tensor(), 0, false)
}
pub fn tensor_unique_consecutive<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    unique_result(r, r.self_tensor(), 0, true)
}
