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
        Namespace::Functional => vec![binding!(
            Torch,
            c"norm",
            [
                "norm(Tensor input, PyObject* p=\"fro\", IntArrayRef[1]? dim=None, bool keepdim=False, Tensor? out=None, ScalarType? dtype=None)"
            ],
            torch_norm
        )],
    }
}
