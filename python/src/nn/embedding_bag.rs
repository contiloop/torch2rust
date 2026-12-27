// SPDX-License-Identifier: BSD-3-Clause

use super::*;

fields! {
    EmbeddingBag { num_embeddings, embedding_dim, max_norm, norm_type, scale_grad_by_freq,
        mode, sparse, include_last_offset, padding_idx, weight }
}
reset! { EmbeddingBag }
options! {
    nn::EmbeddingBagFromPretrainedOpts {
        freeze, max_norm, norm_type, scale_grad_by_freq, mode, sparse, include_last_offset, padding_idx
    }
}

// The constructor and functional API share settings, with a different tensor
// argument between sparse and include_last_offset.
fn signature(functional: bool) -> String {
    let (head, tensor, tail) = if functional {
        (
            "embedding_bag(Tensor input, Tensor weight, Tensor? offsets=None",
            "per_sample_weights",
            "",
        )
    } else {
        (
            "__init__(int64_t num_embeddings, int64_t embedding_dim",
            "_weight",
            ", Device? device=None, ScalarType? dtype=None",
        )
    };
    let o = nn::EmbeddingBagOpts::default();
    format!(
        "{head}, PyObject* max_norm={}, PyObject* norm_type={}, PyObject* scale_grad_by_freq={}, PyObject* mode={}, PyObject* sparse={}, Tensor? {tensor}=None, PyObject* include_last_offset={}, PyObject* padding_idx={}{tail})",
        default_of(o.max_norm),
        default_of(o.norm_type),
        default_of(o.scale_grad_by_freq),
        default_of(o.mode),
        default_of(o.sparse),
        default_of(o.include_last_offset),
        default_of(o.padding_idx)
    )
}

fn settings(r: &PythonArgs, i: usize) -> PyResult<nn::EmbeddingBagOpts> {
    let o = nn::EmbeddingBagOpts::default();
    Ok(nn::EmbeddingBagOpts {
        max_norm: Optional::read(r, i, o.max_norm)?,
        norm_type: Optional::read(r, i + 1, o.norm_type)?,
        scale_grad_by_freq: Optional::read(r, i + 2, o.scale_grad_by_freq)?,
        mode: Optional::read(r, i + 3, o.mode)?,
        sparse: Optional::read(r, i + 4, o.sparse)?,
        include_last_offset: Optional::read(r, i + 6, o.include_last_offset)?,
        padding_idx: Optional::read(r, i + 7, o.padding_idx)?,
        device: None,
        dtype: None,
    })
}

fn init_bag<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (n, d) = (r.get(0)?, r.get(1)?);
    let mut o = settings(r, 2)?;
    (o.device, o.dtype) = read_factory(r, 10)?;
    let Some(w) = r.optional_tensor(7)? else {
        return finish_and_reset(r, move || nn::EmbeddingBag::try_uninit_opts(n, d, o));
    };
    if w.sizes()[..] != [n, d] {
        return Err(pyo3::exceptions::PyAssertionError::new_err(
            "Shape of weight does not match num_embeddings and embedding_dim",
        ));
    }
    let opts = nn::EmbeddingBagFromPretrainedOpts {
        freeze: false,
        max_norm: o.max_norm,
        norm_type: o.norm_type,
        scale_grad_by_freq: o.scale_grad_by_freq,
        mode: o.mode,
        sparse: o.sparse,
        include_last_offset: o.include_last_offset,
        padding_idx: o.padding_idx,
    };
    finish(r, move || nn::EmbeddingBag::try_from_pretrained_opts(&w, opts))
}

fn pretrained<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (class, w) = (r.required(0)?, r.tensor(1)?);
    let o = nn::EmbeddingBagFromPretrainedOpts::read(r, 2)?;
    if w.dim() != 2 {
        return Err(pyo3::exceptions::PyAssertionError::new_err(
            "Embeddings parameter is expected to be 2-dimensional",
        ));
    }
    let kwargs = PyDict::new(r.py());
    kwargs.set_item("_weight", r.required(1)?)?;
    kwargs.set_item("max_norm", o.max_norm)?;
    kwargs.set_item("norm_type", o.norm_type)?;
    kwargs.set_item("scale_grad_by_freq", o.scale_grad_by_freq)?;
    kwargs.set_item("mode", o.mode)?;
    kwargs.set_item("sparse", o.sparse)?;
    kwargs.set_item("include_last_offset", o.include_last_offset)?;
    kwargs.set_item("padding_idx", o.padding_idx)?;
    let layer = class.call((w.sizes()[0], w.sizes()[1]), Some(&kwargs))?;
    layer.getattr("weight")?.call_method1("requires_grad_", (!o.freeze,))?;
    Ok(layer)
}

fn forward_bag<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = nn::EmbeddingBag::load(r.self_object())?;
    let input = r.tensor(0)?;
    let offsets = r.optional_tensor(1)?;
    let samples = r.optional_tensor(2)?;
    r.call(|| layer.try_forward((&*input, offsets.as_deref(), samples.as_deref())))
}

fn functional_bag<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (input, weight) = (r.tensor(0)?, r.tensor(1)?);
    let (offsets, samples) = (r.optional_tensor(2)?, r.optional_tensor(8)?);
    let o = settings(r, 3)?;
    let opts = nn::functional::EmbeddingBagOpts {
        offsets: offsets.as_deref(),
        max_norm: o.max_norm,
        norm_type: o.norm_type,
        scale_grad_by_freq: o.scale_grad_by_freq,
        mode: &o.mode,
        sparse: o.sparse,
        per_sample_weights: samples.as_deref(),
        include_last_offset: o.include_last_offset,
        padding_idx: o.padding_idx,
    };
    r.call(|| nn::functional::try_embedding_bag_opts(&input, &weight, opts))
}

pub(in crate::nn) fn bindings() -> Vec<&'static Binding> {
    vec![binding!(
        Torch,
        c"embedding_bag",
        || signature(true),
        functional_bag,
        "Pool the embedding vectors of each bag."
    )]
}

pub(super) fn register(file: &File<'_, '_>, module: &Bound<'_, PyType>) -> PyResult<()> {
    let methods = with_reset!(
        nn::EmbeddingBag,
        vec![
            binding!(Class, c"__init__", || signature(false), init_bag, ""),
            binding!(
                Class,
                c"forward",
                ["forward(Tensor input, Tensor? offsets=None, Tensor? per_sample_weights=None)"],
                forward_bag
            ),
            binding!(Class, c"extra_repr", ["extra_repr()"], extra_repr::<nn::EmbeddingBag>),
        ]
    );
    let class =
        file.add("EmbeddingBag", module, "Pool embeddings by sum, mean or maximum.", methods)?;
    let function = binding!(
        Torch,
        c"from_pretrained",
        || signature_with::<nn::EmbeddingBagFromPretrainedOpts>(
            "from_pretrained(PyObject* cls, Tensor embeddings"
        ),
        pretrained,
        "Use the rows of an existing embedding matrix."
    );
    let py = module.py();
    let function = function.function(py, "torch2rust.nn.modules.sparse")?;
    class.setattr(
        "from_pretrained",
        crate::utils::disable_torch_function::class_method(py, function)?,
    )
}
