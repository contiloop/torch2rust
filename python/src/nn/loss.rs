// SPDX-License-Identifier: BSD-3-Clause

use super::*;
use nn::functional;

// The constructor and the functional call have the same options, apart from
// the leading tensors and Huber's functional-only weight.
trait LossArgs: Fields + Send + Sized {
    fn signature() -> String;
    fn read(r: &PythonArgs, first: usize) -> PyResult<Self>;
}

fn legacy(r: &PythonArgs, i: usize) -> PyResult<Reduction> {
    Legacy { size_average: i, reduce: i + 1, reduction: i + 2 }.read(r)
}

fn legacy_signature() -> String {
    format!(
        "PyObject* size_average=None, PyObject* reduce=None, PyObject* reduction={}",
        default_of(Reduction::default())
    )
}

fields! {
    BCELoss {weight,reduction}
    MultiLabelSoftMarginLoss {weight,reduction}
    SmoothL1Loss {reduction,beta}
    HuberLoss {reduction,delta}
    KLDivLoss {reduction,log_target}
    SoftMarginLoss {reduction}
    HingeEmbeddingLoss {margin,reduction}
    PoissonNLLLoss {log_input,full,eps,reduction}
}

macro_rules! weighted_loss {
    ($ty:ident) => {
        impl LossArgs for nn::$ty {
            fn signature() -> String {
                format!("Tensor? weight=None, {}", legacy_signature())
            }

            fn read(r: &PythonArgs, i: usize) -> PyResult<Self> {
                Ok(Self { weight: read_weight(r, i)?, reduction: legacy(r, i + 1)? })
            }
        }
    };
}
weighted_loss!(BCELoss);
weighted_loss!(MultiLabelSoftMarginLoss);

impl LossArgs for nn::SmoothL1Loss {
    fn signature() -> String {
        format!(
            "{}, double beta={}",
            legacy_signature(),
            default_of(nn::SmoothL1LossOpts::default().beta)
        )
    }
    fn read(r: &PythonArgs, i: usize) -> PyResult<Self> {
        Ok(Self { reduction: legacy(r, i)?, beta: r.get(i + 3)? })
    }
}

impl LossArgs for nn::HuberLoss {
    fn signature() -> String {
        let opts = nn::HuberLossOpts::default();
        format!(
            "PyObject* reduction={}, double delta={}",
            default_of(opts.reduction),
            default_of(opts.delta)
        )
    }
    fn read(r: &PythonArgs, i: usize) -> PyResult<Self> {
        Ok(Self { reduction: Optional::read(r, i, Reduction::default())?, delta: r.get(i + 1)? })
    }
}

impl LossArgs for nn::KLDivLoss {
    fn signature() -> String {
        format!(
            "{}, bool log_target={}",
            legacy_signature(),
            default_of(nn::KLDivLossOpts::default().log_target)
        )
    }
    fn read(r: &PythonArgs, i: usize) -> PyResult<Self> {
        let reduction = if r.is_none(i) && r.is_none(i + 1) {
            Optional::read(r, i + 2, nn::KLDivLossOpts::default().reduction)?
        } else {
            legacy(r, i)?.name().to_owned()
        };
        Ok(Self { reduction, log_target: r.get(i + 3)? })
    }
}

impl LossArgs for nn::SoftMarginLoss {
    fn signature() -> String {
        legacy_signature()
    }
    fn read(r: &PythonArgs, i: usize) -> PyResult<Self> {
        Ok(Self { reduction: legacy(r, i)? })
    }
}

impl LossArgs for nn::HingeEmbeddingLoss {
    fn signature() -> String {
        format!(
            "double margin={}, {}",
            default_of(nn::HingeEmbeddingLossOpts::default().margin),
            legacy_signature()
        )
    }
    fn read(r: &PythonArgs, i: usize) -> PyResult<Self> {
        Ok(Self { margin: r.get(i)?, reduction: legacy(r, i + 1)? })
    }
}

impl LossArgs for nn::PoissonNLLLoss {
    fn signature() -> String {
        let opts = nn::PoissonNLLLossOpts::default();
        format!(
            "bool log_input={}, bool full={}, PyObject* size_average=None, double eps={}, PyObject* reduce=None, PyObject* reduction={}",
            default_of(opts.log_input),
            default_of(opts.full),
            default_of(opts.eps),
            default_of(opts.reduction)
        )
    }
    fn read(r: &PythonArgs, i: usize) -> PyResult<Self> {
        let reduction = Legacy { size_average: i + 2, reduce: i + 4, reduction: i + 5 }.read(r)?;
        Ok(Self { log_input: r.get(i)?, full: r.get(i + 1)?, eps: r.get(i + 3)?, reduction })
    }
}

fn construct<'py, L: LossArgs>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = L::read(r, 0)?;
    finish(r, move || Ok(layer))
}

fn apply_loss<'py, L>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>>
where
    L: LossArgs + Sync + for<'a> Forward<(&'a Tensor, &'a Tensor), Output = Tensor>,
{
    let (x, y) = (r.tensor(0)?, r.tensor(1)?);
    let layer = L::read(r, 2)?;
    r.call(|| layer.try_forward((&x, &y)))
}

fn huber<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (x, y, w) = (r.tensor(0)?, r.tensor(1)?, r.optional_tensor(4)?);
    let nn::HuberLoss { reduction, delta } = nn::HuberLoss::read(r, 2)?;
    let opts = functional::HuberLossOpts { reduction, delta, weight: w.as_deref() };
    r.call(|| functional::try_huber_loss_opts(&x, &y, opts))
}

pub(super) fn register(
    file: &File<'_, '_>,
    base: &Bound<'_, PyType>,
    weighted: &Bound<'_, PyType>,
) -> PyResult<()> {
    macro_rules! add {
        ($ty:ident, $parent:expr) => {{
            let methods = loss!(
                binding!(
                    Class,
                    c"__init__",
                    || format!("__init__({})", nn::$ty::signature()),
                    construct::<nn::$ty>,
                    ""
                ),
                forward_loss::<nn::$ty>
            );
            file.add(
                stringify!($ty),
                $parent,
                concat!(stringify!($ty), " with optional reduction.\n"),
                methods,
            )?;
        }};
    }
    add!(BCELoss, weighted);
    add!(MultiLabelSoftMarginLoss, weighted);
    add!(SmoothL1Loss, base);
    add!(HuberLoss, base);
    add!(KLDivLoss, base);
    add!(SoftMarginLoss, base);
    add!(HingeEmbeddingLoss, base);
    add!(PoissonNLLLoss, base);
    Ok(())
}

pub(in crate::nn) fn bindings() -> Vec<&'static Binding> {
    macro_rules! loss_fn {
        ($name:literal, $ty:ident) => {
            binding!(
                Torch,
                $name,
                || format!(
                    "{}(Tensor input, Tensor target, {})",
                    $name.to_str().unwrap(),
                    nn::$ty::signature()
                ),
                apply_loss::<nn::$ty>,
                stringify!($ty)
            )
        };
    }
    vec![
        loss_fn!(c"binary_cross_entropy", BCELoss),
        loss_fn!(c"multilabel_soft_margin_loss", MultiLabelSoftMarginLoss),
        loss_fn!(c"smooth_l1_loss", SmoothL1Loss),
        loss_fn!(c"kl_div", KLDivLoss),
        loss_fn!(c"soft_margin_loss", SoftMarginLoss),
        loss_fn!(c"hinge_embedding_loss", HingeEmbeddingLoss),
        loss_fn!(c"poisson_nll_loss", PoissonNLLLoss),
        binding!(
            Torch,
            c"huber_loss",
            || format!(
                "huber_loss(Tensor input, Tensor target, {}, Tensor? weight=None)",
                nn::HuberLoss::signature()
            ),
            huber,
            "Huber loss with optional weights."
        ),
    ]
}
