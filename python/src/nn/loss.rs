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
        ($ty:ident, $parent:expr) => {
            add!($ty, $parent, "forward(Tensor input, Tensor target)")
        };
        ($ty:ident, $parent:expr, $signature:literal) => {{
            let methods = vec![
                binding!(
                    Class,
                    c"__init__",
                    || format!("__init__({})", nn::$ty::signature()),
                    construct::<nn::$ty>,
                    ""
                ),
                binding!(Class, c"forward", [$signature], forward_loss::<nn::$ty>),
            ];
            file.add(
                stringify!($ty),
                $parent,
                concat!(stringify!($ty), " with optional reduction.\n"),
                methods,
            )?;
        }};
    }
    register_three(file, base)?;
    let methods = vec![
        binding!(
            Class,
            c"__init__",
            || signature_with::<nn::CTCLossOpts>("__init__("),
            init_ctc,
            ""
        ),
        binding!(Class, c"forward", || format!("forward({CTC_INPUTS})"), ctc::<true>, ""),
    ];
    file.add("CTCLoss", base, "Connectionist temporal classification loss.", methods)?;
    add!(MultiMarginLoss, weighted);
    add!(MultiLabelMarginLoss, base);
    let methods = vec![
        binding!(
            Class,
            c"__init__",
            || format!("__init__({})", distance_signature()),
            init_distance_loss,
            ""
        ),
        binding!(Class, c"forward", || format!("forward({TRIPLET})"), distance_loss::<true>, ""),
    ];
    file.add(
        "TripletMarginWithDistanceLoss",
        base,
        "Triplet loss with a custom distance.",
        methods,
    )?;
    add!(BCELoss, weighted);
    add!(MultiLabelSoftMarginLoss, weighted);
    add!(SmoothL1Loss, base);
    add!(HuberLoss, base);
    add!(KLDivLoss, base);
    add!(SoftMarginLoss, base);
    add!(HingeEmbeddingLoss, base);
    add!(PoissonNLLLoss, base, "forward(Tensor log_input, Tensor target)");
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
    macro_rules! triple {
        ($name:literal, $ty:ident, $args:expr) => {
            binding!(
                Torch,
                $name,
                || format!("{}({}, {})", $name.to_str().unwrap(), $args, nn::$ty::signature()),
                three::<nn::$ty, false>,
                stringify!($ty)
            )
        };
    }
    vec![
        binding!(
            Torch,
            c"ctc_loss",
            || signature_with::<nn::CTCLossOpts>(&format!("ctc_loss({CTC_INPUTS}")),
            ctc::<false>,
            "Connectionist temporal classification loss."
        ),
        binding!(
            Torch,
            c"cosine_similarity",
            || signature_with::<nn::CosineSimilarityOpts>("cosine_similarity(Tensor x1, Tensor x2"),
            cosine,
            "Cosine similarity along dim."
        ),
        binding!(
            Torch,
            c"gaussian_nll_loss",
            || signature_with::<nn::GaussianNLLLossOpts>(&format!("gaussian_nll_loss({GAUSSIAN}")),
            gaussian::<false>,
            "Gaussian negative log likelihood."
        ),
        triple!(c"cosine_embedding_loss", CosineEmbeddingLoss, RANK),
        triple!(c"margin_ranking_loss", MarginRankingLoss, RANK),
        triple!(c"triplet_margin_loss", TripletMarginLoss, TRIPLET),
        binding!(
            Torch,
            c"triplet_margin_with_distance_loss",
            || format!("triplet_margin_with_distance_loss({TRIPLET}, {})", distance_signature()),
            distance_loss::<false>,
            "Triplet loss with a custom distance."
        ),
        loss_fn!(c"multi_margin_loss", MultiMarginLoss),
        loss_fn!(c"multilabel_margin_loss", MultiLabelMarginLoss),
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

fields! {
    PairwiseDistance { norm, eps, keepdim }
    CosineSimilarity { dim, eps }
    CosineEmbeddingLoss { margin, reduction }
    MarginRankingLoss { margin, reduction }
    TripletMarginLoss { margin, p, eps, swap, reduction }
    GaussianNLLLoss { full, eps, reduction }
}

options! {
    nn::PairwiseDistanceOpts { p, eps, keepdim }
    nn::CosineSimilarityOpts { dim, eps }
    nn::GaussianNLLLossOpts { full, eps, reduction }
}

pub(super) fn distances(file: &File<'_, '_>, module: &Bound<'_, PyType>) -> PyResult<()> {
    macro_rules! add_distance {
        ($ty:ident, $opts:ident, $doc:literal) => {{
            let methods = vec![
                binding!(
                    Class,
                    c"__init__",
                    || signature_with::<nn::$opts>("__init__("),
                    |r| {
                        let opts = nn::$opts::read(r, 0)?;
                        finish(r, move || Ok(nn::$ty::new_opts(opts)))
                    },
                    ""
                ),
                binding!(
                    Class,
                    c"forward",
                    ["forward(Tensor x1, Tensor x2)"],
                    forward_loss::<nn::$ty>
                ),
            ];
            file.add(stringify!($ty), module, $doc, methods)?;
        }};
    }
    add_distance!(PairwiseDistance, PairwiseDistanceOpts, "Distance along the last dimension.");
    add_distance!(CosineSimilarity, CosineSimilarityOpts, "Cosine of the angle between vectors.");
    Ok(())
}

fn cosine<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (a, b) = (r.tensor(0)?, r.tensor(1)?);
    let opts = nn::CosineSimilarityOpts::read(r, 2)?;
    r.call(|| functional::try_cosine_similarity_opts(&a, &b, opts))
}

macro_rules! margin_args {
    ($ty:ident, $opts:ident) => {
        impl LossArgs for nn::$ty {
            fn signature() -> String {
                format!(
                    "double margin={}, {}",
                    default_of(nn::$opts::default().margin),
                    legacy_signature()
                )
            }
            fn read(r: &PythonArgs, i: usize) -> PyResult<Self> {
                Ok(Self { margin: r.get(i)?, reduction: legacy(r, i + 1)? })
            }
        }
    };
}
margin_args!(CosineEmbeddingLoss, CosineEmbeddingLossOpts);
margin_args!(MarginRankingLoss, MarginRankingLossOpts);

impl LossArgs for nn::TripletMarginLoss {
    fn signature() -> String {
        let opts = nn::TripletMarginLossOpts::default();
        format!(
            "double margin={}, double p={}, double eps={}, bool swap={}, {}",
            default_of(opts.margin),
            default_of(opts.p),
            default_of(opts.eps),
            default_of(opts.swap),
            legacy_signature()
        )
    }

    fn read(r: &PythonArgs, i: usize) -> PyResult<Self> {
        let margin = r.get(i)?;
        without_gil(r.py(), || functional::check_margin(margin))?;
        Ok(Self {
            margin,
            p: r.get(i + 1)?,
            eps: r.get(i + 2)?,
            swap: r.get(i + 3)?,
            reduction: legacy(r, i + 4)?,
        })
    }
}

impl LossArgs for nn::GaussianNLLLoss {
    fn signature() -> String {
        let opts = signature_with::<nn::GaussianNLLLossOpts>("(");
        format!("*, {}", &opts[1..opts.len() - 1])
    }

    fn read(r: &PythonArgs, i: usize) -> PyResult<Self> {
        Ok(Self::new_opts(nn::GaussianNLLLossOpts::read(r, i)?))
    }
}

fn three<'py, L, const MODULE_CALL: bool>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>>
where
    L: LossArgs + Sync + for<'a> Forward<(&'a Tensor, &'a Tensor, &'a Tensor), Output = Tensor>,
{
    let layer = if MODULE_CALL { L::load(r.self_object())? } else { L::read(r, 3)? };
    let (a, b, c) = (r.tensor(0)?, r.tensor(1)?, r.tensor(2)?);
    r.call(|| layer.try_forward((&a, &b, &c)))
}

fn gaussian<'py, const MODULE_CALL: bool>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = if MODULE_CALL {
        nn::GaussianNLLLoss::load(r.self_object())?
    } else {
        nn::GaussianNLLLoss::read(r, 3)?
    };
    let (x, y) = (r.tensor(0)?, r.tensor(1)?);
    let var = r.required(2)?;
    if let Some(v) = as_tensor(&var) {
        r.call(|| layer.try_forward((&x, &y, v)))
    } else {
        let value = var.extract::<f64>()?;
        r.call(|| layer.try_forward((&x, &y, &functional::try_variance_like(&x, value)?)))
    }
}

const RANK: &str = "Tensor input1, Tensor input2, Tensor target";
const TRIPLET: &str = "Tensor anchor, Tensor positive, Tensor negative";
const GAUSSIAN: &str = "Tensor input, Tensor target, PyObject* var";

fn register_three(file: &File<'_, '_>, base: &Bound<'_, PyType>) -> PyResult<()> {
    macro_rules! add {
        ($ty:ident, $args:expr, $forward:expr) => {{
            let methods = vec![
                binding!(
                    Class,
                    c"__init__",
                    || format!("__init__({})", nn::$ty::signature()),
                    construct::<nn::$ty>,
                    ""
                ),
                binding!(Class, c"forward", || format!("forward({})", $args), $forward, ""),
            ];
            file.add(stringify!($ty), base, stringify!($ty), methods)?;
        }};
    }
    add!(CosineEmbeddingLoss, RANK, three::<nn::CosineEmbeddingLoss, true>);
    add!(MarginRankingLoss, RANK, three::<nn::MarginRankingLoss, true>);
    add!(TripletMarginLoss, TRIPLET, three::<nn::TripletMarginLoss, true>);
    add!(GaussianNLLLoss, GAUSSIAN, gaussian::<true>);
    Ok(())
}

fields! {
    MultiMarginLoss { p, margin, weight, reduction }
    MultiLabelMarginLoss { reduction }
}

impl LossArgs for nn::MultiLabelMarginLoss {
    fn signature() -> String {
        legacy_signature()
    }
    fn read(r: &PythonArgs, i: usize) -> PyResult<Self> {
        Ok(Self { reduction: legacy(r, i)? })
    }
}

impl LossArgs for nn::MultiMarginLoss {
    fn signature() -> String {
        let opts = nn::MultiMarginLossOpts::default();
        format!(
            "int64_t p={}, double margin={}, Tensor? weight=None, {}",
            opts.p,
            default_of(opts.margin),
            legacy_signature()
        )
    }

    fn read(r: &PythonArgs, i: usize) -> PyResult<Self> {
        let p = r.get(i)?;
        let weight = r.optional_tensor(i + 2)?;
        without_gil(r.py(), || functional::check_multi_margin(p, weight.as_deref()))?;
        Ok(Self {
            p,
            margin: r.get(i + 1)?,
            weight: weight.as_deref().map(Buffer::new),
            reduction: legacy(r, i + 3)?,
        })
    }
}

fn distance_signature() -> String {
    let opts = nn::TripletMarginWithDistanceLossOpts::default();
    format!(
        "*, PyObject* distance_function=None, double margin={}, bool swap={}, PyObject* reduction={}",
        default_of(opts.margin),
        default_of(opts.swap),
        default_of(opts.reduction)
    )
}

fn distance_args(r: &PythonArgs, i: usize) -> PyResult<nn::TripletMarginWithDistanceLossOpts> {
    let margin = r.get(i + 1)?;
    without_gil(r.py(), || functional::check_margin(margin))?;
    Ok(nn::TripletMarginWithDistanceLossOpts {
        distance_function: None,
        margin,
        swap: r.get(i + 2)?,
        reduction: Optional::read(r, i + 3, Reduction::default())?,
    })
}

fn init_distance_loss<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = distance_args(r, 0)?;
    let module = r.self_object();
    init_state(module)?;
    let distance = if let Some(given) = r.object(0).filter(|obj| !obj.is_none()) {
        given.to_owned()
    } else {
        r.py().import("torch2rust._C._modules")?.getattr("PairwiseDistance")?.call0()?
    };
    module.setattr("distance_function", distance)?;
    module.setattr("margin", opts.margin)?;
    module.setattr("swap", opts.swap)?;
    module.setattr("reduction", opts.reduction.name())?;
    none(r.py())
}

fn distance_loss<'py, const MODULE_CALL: bool>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (a, p, n) = (r.tensor(0)?, r.tensor(1)?, r.tensor(2)?);
    let (distance, opts) = if MODULE_CALL {
        let module = r.self_object();
        let opts = nn::TripletMarginWithDistanceLossOpts {
            distance_function: None,
            margin: module.getattr("margin")?.extract()?,
            swap: module.getattr("swap")?.extract()?,
            reduction: Reduction::from_object(&module.getattr("reduction")?)?,
        };
        (Some(module.getattr("distance_function")?), opts)
    } else {
        (r.object(3).map(|obj| obj.to_owned()), distance_args(r, 3)?)
    };
    let Some(distance) = distance.filter(|obj| !obj.is_none()) else {
        return r.call(|| functional::try_triplet_margin_with_distance_loss_opts(&a, &p, &n, opts));
    };
    without_gil(r.py(), || functional::check_triplet(&a, &p, &n, opts.margin))?;
    // Pass the original Python objects so that module hooks and user callbacks see the same tensors.
    let call = |i, j| -> PyResult<Tensor> {
        let value = distance.call1((r.required(i)?, r.required(j)?))?;
        as_tensor(&value).cloned().ok_or_else(|| {
            pyo3::exceptions::PyTypeError::new_err("distance_function must return a Tensor")
        })
    };
    let pos = call(0, 1)?;
    let neg = call(0, 2)?;
    let swap = opts.swap.then(|| call(1, 2)).transpose()?;
    r.call(|| {
        functional::try_triplet_reduction(&pos, &neg, swap.as_ref(), opts.margin, opts.reduction)
    })
}

pub(super) fn init_nll2d<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    PyErr::warn(r.py(),&r.py().get_type::<pyo3::exceptions::PyFutureWarning>(),
        c"`NLLLoss2d` has been deprecated. Please use `NLLLoss` instead as a drop-in replacement and see https://pytorch.org/docs/main/nn.html#torch.nn.NLLLoss for more details.",1)?;
    init_nll_loss(r)
}

fields! { CTCLoss { blank, reduction, zero_infinity } }
options! { nn::CTCLossOpts { blank, reduction, zero_infinity } }

const CTC_INPUTS: &str =
    "Tensor log_probs, Tensor targets, PyObject* input_lengths, PyObject* target_lengths";

fn init_ctc<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let opts = nn::CTCLossOpts::read(r, 0)?;
    finish(r, move || Ok(nn::CTCLoss::new_opts(opts)))
}

fn ctc_lengths(r: &PythonArgs, i: usize) -> PyResult<Tensor> {
    let value = r.required(i)?;
    if let Some(tensor) = as_tensor(&value) {
        return Ok(tensor.shallow_clone());
    }
    let values = Vec::<i64>::from_object(&value)?;
    without_gil(r.py(), || Tensor::try_from_slice(&values, [values.len() as i64]))
}

fn ctc<'py, const MODULE_CALL: bool>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let layer = if MODULE_CALL {
        nn::CTCLoss::load(r.self_object())?
    } else {
        nn::CTCLoss::new_opts(nn::CTCLossOpts::read(r, 4)?)
    };
    let (x, targets) = (r.tensor(0)?, r.tensor(1)?);
    let (times, sizes) = (ctc_lengths(r, 2)?, ctc_lengths(r, 3)?);
    r.call(|| layer.try_forward((&x, &targets, &times, &sizes)))
}
