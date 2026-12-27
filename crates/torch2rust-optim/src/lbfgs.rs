// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/optim/lbfgs.py (missing: sparse gradients)

//! Limited-memory BFGS with optional strong Wolfe line search.

use crate::adaptive::real;
use crate::optimizer::option;
use std::borrow::Borrow;
use torch2rust_aten::{Dict, IValue, Tensor, ops};
use torch2rust_autograd::{ZeroGradOpts, enable_grad, no_grad};
use torch2rust_c10::{MemoryFormat, Result, torch_check_value, torch_error};

/// A single group shares one limited-memory inverse Hessian.
#[derive(Clone, Debug)]
pub struct LBFGSOpts {
    pub lr: f64,
    pub max_iter: i64,
    pub max_eval: Option<i64>,
    pub tolerance_grad: f64,
    pub tolerance_change: f64,
    pub history_size: usize,
    pub line_search_fn: Option<String>,
}
impl Default for LBFGSOpts {
    fn default() -> Self {
        Self {
            lr: 1.0,
            max_iter: 20,
            max_eval: None,
            tolerance_grad: 1e-7,
            tolerance_change: 1e-9,
            history_size: 100,
            line_search_fn: None,
        }
    }
}

fn number(v: &IValue) -> Result<f64> {
    if let IValue::Tensor(t) = v { item(t) } else { v.try_to_double() }
}
fn item(x: &Tensor) -> Result<f64> {
    x.try_item()?.to::<f64>()
}
fn maximum(x: &Tensor) -> Result<f64> {
    item(&ops::max::call(&ops::abs::call(x)?)?)
}
fn copy(x: &Tensor) -> Result<Tensor> {
    ops::clone::call(x, Some(MemoryFormat::Contiguous))
}
fn max_eval(iter: i64) -> i64 {
    iter.saturating_mul(5).div_euclid(4)
}

impl LBFGSOpts {
    pub fn to_dict(&self) -> Dict {
        Dict::from([
            ("lr", IValue::from(self.lr)),
            ("max_iter", self.max_iter.into()),
            ("max_eval", self.max_eval.unwrap_or_else(|| max_eval(self.max_iter)).into()),
            ("tolerance_grad", self.tolerance_grad.into()),
            ("tolerance_change", self.tolerance_change.into()),
            ("history_size", (self.history_size as i64).into()),
            ("line_search_fn", self.line_search_fn.clone().into()),
        ])
    }
    pub fn try_from_dict(o: &Dict) -> Result<Self> {
        let d = Self::default();
        let max_iter = option(o, "max_iter", d.max_iter, IValue::try_to_int)?;
        let history = option(o, "history_size", d.history_size as i64, IValue::try_to_int)?;
        Ok(Self {
            lr: option(o, "lr", d.lr, number)?,
            max_iter,
            max_eval: Some(match o.get("max_eval") {
                None | Some(IValue::None) => max_eval(max_iter),
                Some(v) => v.try_to_int()?,
            }),
            tolerance_grad: option(o, "tolerance_grad", d.tolerance_grad, IValue::try_to_double)?,
            tolerance_change: option(
                o,
                "tolerance_change",
                d.tolerance_change,
                IValue::try_to_double,
            )?,
            history_size: usize::try_from(history)
                .map_err(|_| torch_error!(Value, "history_size must be non-negative"))?,
            line_search_fn: match o.get("line_search_fn") {
                None | Some(IValue::None) => None,
                Some(v) => Some(v.try_to_str()?.to_owned()),
            },
        })
    }
    pub fn from_dict(o: &Dict) -> Self {
        Self::try_from_dict(o).unwrap_or_else(|e| panic!("{e}"))
    }
}

/// LBFGS calls the closure repeatedly to reevaluate the objective and gradients.
pub struct LBFGS {
    params: Vec<Tensor>,
    pub opts: LBFGSOpts,
    state: Dict,
}

impl LBFGS {
    pub fn try_new(
        params: impl IntoIterator<Item = impl Borrow<Tensor>>,
        opts: LBFGSOpts,
    ) -> Result<Self> {
        torch_check_value!(opts.lr >= 0.0, "Invalid learning rate: {:?}", opts.lr);
        let params: Vec<_> = params.into_iter().map(|p| p.borrow().shallow_clone()).collect();
        torch_check_value!(!params.is_empty(), "optimizer got an empty parameter list");
        for p in &params {
            torch_check_value!(p.is_leaf() || p.retains_grad(), "can't optimize a non-leaf Tensor");
        }
        Ok(Self { params, opts, state: Dict::new() })
    }
    pub fn new(params: impl IntoIterator<Item = impl Borrow<Tensor>>, opts: LBFGSOpts) -> Self {
        Self::try_new(params, opts).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn zero_grad(&self) {
        self.try_zero_grad().unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_zero_grad(&self) -> Result<()> {
        self.params.iter().try_for_each(|p| ZeroGradOpts::default().zero_grad(p))
    }
    pub fn state_dict(&self) -> Dict {
        let mut group = self.opts.to_dict();
        group.insert("params", (0..self.params.len() as i64).collect::<IValue>());
        let mut state = Dict::new();
        if !self.state.is_empty() {
            state.insert(0, &self.state);
        }
        Dict::from([("state", IValue::from(state)), ("param_groups", vec![group].into())])
    }
    pub fn try_load_state_dict(&mut self, saved: &Dict) -> Result<()> {
        let groups = saved.try_at("param_groups")?.try_to_list()?;
        torch_check_value!(
            groups.len() == 1,
            "loaded state dict has a different number of parameter groups"
        );
        let group = groups[0].try_to_dict()?;
        let ids = group.try_at("params")?.try_to_list()?;
        torch_check_value!(
            ids.len() == self.params.len(),
            "loaded state dict contains a parameter group that doesn't match the size of optimizer's group"
        );
        let opts = LBFGSOpts::try_from_dict(group)?;
        let mut state = Dict::new();
        if let Some(data) = saved.try_at("state")?.try_to_dict()?.get(ids[0].try_to_int()?) {
            for (key, v) in data.try_to_dict()?.iter() {
                let cast = |v: &IValue| -> Result<IValue> {
                    if v.is_tensor() {
                        Ok(crate::optimizer::cast(v, &self.params[0])?.into())
                    } else {
                        Ok(v.clone())
                    }
                };
                let value = if let IValue::List(xs) = v {
                    IValue::List(xs.iter().map(cast).collect::<Result<_>>()?)
                } else {
                    cast(v)?
                };
                state.insert(key.clone(), value);
            }
        }
        self.opts = opts;
        self.state = state;
        Ok(())
    }
    pub fn load_state_dict(&mut self, saved: &Dict) {
        self.try_load_state_dict(saved).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_step(&mut self, mut closure: impl FnMut() -> Result<Tensor>) -> Result<Tensor> {
        let mut first = None;
        try_step_with_state(&self.params, &self.opts.to_dict(), &mut self.state, || {
            let result = closure()?;
            let loss = item(&result)?;
            first.get_or_insert(result);
            Ok(loss)
        })?;
        first.ok_or_else(|| torch_error!(Runtime, "closure returned no loss"))
    }
    pub fn step(&mut self, mut closure: impl FnMut() -> Tensor) -> Tensor {
        self.try_step(|| Ok(closure())).unwrap_or_else(|e| panic!("{e}"))
    }
}

fn gather_flat_grad(params: &[Tensor]) -> Result<Tensor> {
    let mut views = Vec::with_capacity(params.len());
    for p in params {
        let g = match p.grad() {
            Some(g) => ops::view::call(&g, &[-1])?,
            None => ops::zeros::call(&[p.numel()], Some(p.dtype()), None, Some(p.device()), None)?,
        };
        views.push(ops::view::call(&real(&g)?, &[-1])?);
    }
    ops::cat::call(&views, 0)
}

fn add_grad(params: &[Tensor], t: f64, d: &Tensor) -> Result<()> {
    let mut offset = 0;
    for p in params {
        let p = real(p)?;
        let update = ops::narrow::call(d, 0, offset, p.numel())?;
        ops::add_::call(&p, &ops::view::call(&update, &p.sizes())?, t.into())?;
        offset += p.numel();
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Step {
    value: f64,
    tensor: bool,
}
impl Step {
    fn scaled(self, value: f64) -> Self {
        Self { value, tensor: self.tensor }
    }
    fn saved(self, like: &Tensor) -> Result<IValue> {
        if self.tensor {
            Ok(ops::full::call(
                &[],
                self.value.into(),
                Some(like.dtype()),
                None,
                Some(like.device()),
                None,
            )?
            .into())
        } else {
            Ok(self.value.into())
        }
    }
}

struct Point {
    step: Step,
    loss: f64,
    grad: Tensor,
    slope: f64,
}
fn cubic_interpolate(a: &Point, b: &Point, bounds: Option<(Step, Step)>) -> Step {
    let (x, y) = if a.step.value <= b.step.value { (a, b) } else { (b, a) };
    let (lo, hi) = bounds.unwrap_or((x.step, y.step));
    let d1 = x.slope + y.slope - 3.0 * (x.loss - y.loss) / (x.step.value - y.step.value);
    let sq = d1 * d1 - x.slope * y.slope;
    if sq >= 0.0 {
        let d2 = sq.sqrt();
        let pos = y.step.value
            - (y.step.value - x.step.value)
                * ((y.slope + d2 - d1) / (y.slope - x.slope + 2.0 * d2));
        if pos < lo.value {
            lo
        } else if pos > hi.value {
            hi
        } else {
            Step { value: pos, tensor: true }
        }
    } else {
        Step { value: (lo.value + hi.value) / 2.0, tensor: lo.tensor || hi.tensor }
    }
}

fn strong_wolfe(
    initial: Point,
    step: Step,
    d: &Tensor,
    max_ls: i64,
    mut evaluate: impl FnMut(Step) -> Result<Point>,
) -> Result<(Point, i64)> {
    let norm = maximum(d)?;
    let f = initial.loss;
    let slope = initial.slope;
    let armijo = |p: &Point| p.loss > f + 1e-4 * p.step.value * slope;
    let wolfe = |p: &Point| p.slope.abs() <= -0.9 * slope;
    let mut current = evaluate(step)?;
    let mut iter = 0;
    let mut prev = Point { step: initial.step, loss: f, grad: initial.grad.shallow_clone(), slope };
    while iter < max_ls {
        if armijo(&current) || (iter > 1 && current.loss >= prev.loss) {
            break;
        }
        if wolfe(&current) {
            return Ok((current, iter + 1));
        }
        if current.slope >= 0.0 {
            break;
        }
        let t = current.step;
        let min = Step {
            value: t.value + 0.01 * (t.value - prev.step.value),
            tensor: t.tensor || prev.step.tensor,
        };
        let next = cubic_interpolate(&prev, &current, Some((min, t.scaled(10.0 * t.value))));
        prev = current;
        current = evaluate(next)?;
        iter += 1;
    }
    if iter == max_ls {
        prev = initial;
    }
    let (mut low, mut high) =
        if prev.loss <= current.loss { (prev, current) } else { (current, prev) };
    let mut insufficient = false;
    while iter < max_ls {
        let width = (low.step.value - high.step.value).abs();
        if width * norm < 1e-9 {
            break;
        }
        let mut trial = cubic_interpolate(&low, &high, None);
        let left = low.step.value.min(high.step.value);
        let right = low.step.value.max(high.step.value);
        let eps = 0.1 * width;
        if (right - trial.value).min(trial.value - left) < eps {
            if insufficient || trial.value >= right || trial.value <= left {
                trial = Step {
                    value: if (trial.value - right).abs() < (trial.value - left).abs() {
                        right - eps
                    } else {
                        left + eps
                    },
                    tensor: low.step.tensor || high.step.tensor,
                };
                insufficient = false;
            } else {
                insufficient = true;
            }
        } else {
            insufficient = false;
        }
        let point = evaluate(trial)?;
        iter += 1;
        if armijo(&point) || point.loss >= low.loss {
            high = point;
            if high.loss < low.loss {
                std::mem::swap(&mut low, &mut high);
            }
        } else {
            if wolfe(&point) {
                return Ok((point, iter + 1));
            }
            if point.slope * (high.step.value - low.step.value) >= 0.0 {
                high = low;
            }
            low = point;
        }
    }
    Ok((low, iter + 1))
}

struct History {
    dirs: Vec<Tensor>,
    steps: Vec<Tensor>,
    ro: Vec<Tensor>,
    diagonal: IValue,
}
impl History {
    fn read(state: &Dict) -> Result<Self> {
        let tensors = |key: &str| -> Result<Vec<Tensor>> {
            let Some(values) = state.get(key) else { return Ok(Vec::new()) };
            values.try_to_list()?.iter().map(|v| Ok(v.try_to_tensor()?.shallow_clone())).collect()
        };
        let h = Self {
            dirs: tensors("old_dirs")?,
            steps: tensors("old_stps")?,
            ro: tensors("ro")?,
            diagonal: state.get("H_diag").cloned().unwrap_or_else(|| 1.into()),
        };
        torch_check_value!(
            h.dirs.len() == h.steps.len() && h.steps.len() == h.ro.len(),
            "inconsistent LBFGS history"
        );
        Ok(h)
    }

    fn direction(
        &mut self,
        state: &mut Dict,
        g: &Tensor,
        y: Tensor,
        s: Tensor,
        limit: usize,
    ) -> Result<Tensor> {
        let ys = ops::dot::call(&y, &s)?;
        if item(&ys)? > 1e-10 {
            if self.dirs.len() == limit {
                if limit == 0 {
                    return Err(torch_error!(Index, "pop from empty list"));
                }
                self.dirs.remove(0);
                self.steps.remove(0);
                self.ro.remove(0);
            }
            self.diagonal = ops::div::call(&ys, &ops::dot::call(&y, &y)?)?.into();
            self.dirs.push(y);
            self.steps.push(s);
            self.ro.push(ops::reciprocal::call(&ys)?);
        }
        if !state.contains_key("al") {
            let mut values = Vec::new();
            values
                .try_reserve_exact(limit)
                .map_err(|_| torch_error!(Runtime, "LBFGS history is too large"))?;
            values.resize(limit, IValue::None);
            state.insert("al", IValue::List(values));
        }
        let Some(IValue::List(alpha)) = state.get_mut("al") else {
            return Err(torch_error!(Type, "expected a list of coefficients"));
        };
        let count = self.dirs.len();
        torch_check_value!(alpha.len() >= count, "inconsistent LBFGS coefficients");
        let q = ops::neg::call(g)?;
        for i in (0..count).rev() {
            let a = ops::mul::call(&ops::dot::call(&self.steps[i], &q)?, &self.ro[i])?;
            ops::add_::call(&q, &self.dirs[i], (-item(&a)?).into())?;
            alpha[i] = a.into();
        }
        let r = match &self.diagonal {
            IValue::Tensor(t) => ops::mul::call(&q, t)?,
            v => ops::mul_scalar::call(&q, v.try_to_double()?.into())?,
        };
        for (i, a) in alpha.iter().enumerate().take(count) {
            let b = ops::mul::call(&ops::dot::call(&self.dirs[i], &r)?, &self.ro[i])?;
            let diff = ops::sub::call(a.try_to_tensor()?, &b, 1.into())?;
            ops::add_::call(&r, &self.steps[i], item(&diff)?.into())?;
        }
        Ok(r)
    }
}

fn increment(state: &mut Dict, key: &str, n: i64) -> Result<i64> {
    let next = state.try_at(key)?.try_to_int()?.saturating_add(n);
    state.insert(key, next);
    Ok(next)
}

/// The Python binding keeps history in the first parameter's dictionary.
#[doc(hidden)]
pub fn try_step_with_state(
    params: &[Tensor],
    group: &Dict,
    state: &mut Dict,
    mut closure: impl FnMut() -> Result<f64>,
) -> Result<()> {
    let _guard = no_grad();
    let opts = LBFGSOpts::try_from_dict(group)?;
    let max_eval = opts.max_eval.unwrap_or_else(|| max_eval(opts.max_iter));
    for key in ["func_evals", "n_iter"] {
        if !state.contains_key(key) {
            state.insert(key, 0);
        }
    }
    let mut evaluate = || {
        let _guard = enable_grad();
        closure()
    };
    let mut loss = evaluate()?;
    let mut evals = 1;
    increment(state, "func_evals", 1)?;
    let mut grad = gather_flat_grad(params)?;
    if maximum(&grad)? <= opts.tolerance_grad {
        return Ok(());
    }
    let mut history = History::read(state)?;
    let mut direction = state.get("d").cloned().unwrap_or(IValue::None);
    let mut step = state.get("t").cloned().unwrap_or(IValue::None);
    let mut prev = state.get("prev_flat_grad").cloned().unwrap_or(IValue::None);
    let mut prev_loss = state.get("prev_loss").cloned().unwrap_or(IValue::None);
    for i in 1..=opts.max_iter {
        let iter = increment(state, "n_iter", 1)?;
        let d = if iter == 1 {
            ops::neg::call(&grad)?
        } else {
            let y = ops::sub::call(&grad, prev.try_to_tensor()?, 1.into())?;
            let s = ops::mul_scalar::call(direction.try_to_tensor()?, number(&step)?.into())?;
            history.direction(state, &grad, y, s, opts.history_size)?
        };
        if prev.is_none() {
            prev = copy(&grad)?.into();
        } else {
            ops::copy_::call(prev.try_to_tensor()?, &grad, false)?;
        }
        let last = loss;
        prev_loss = loss.into();
        let mut t = Step { value: opts.lr, tensor: group.get("lr").is_some_and(IValue::is_tensor) };
        if iter == 1 {
            let reciprocal =
                ops::reciprocal::call(&ops::sum::call(&ops::abs::call(&grad)?, None)?)?;
            if item(&reciprocal)? < 1.0 {
                t = Step {
                    value: item(&ops::mul_scalar::call(&reciprocal, opts.lr.into())?)?,
                    tensor: true,
                };
            }
        }
        let slope = item(&ops::dot::call(&grad, &d)?)?;
        let stopped = slope > -opts.tolerance_change;
        let mut used = 0;
        if !stopped {
            if let Some(name) = &opts.line_search_fn {
                if name != "strong_wolfe" {
                    return Err(torch_error!(Runtime, "only 'strong_wolfe' is supported"));
                }
                let saved = params.iter().map(copy).collect::<Result<Vec<_>>>()?;
                let initial = Point { step: Step { value: 0.0, tensor: false }, loss, grad, slope };
                let (best, n) =
                    strong_wolfe(initial, t, &d, max_eval.saturating_sub(evals), |step| {
                        add_grad(params, step.value, &d)?;
                        let loss = evaluate()?;
                        let grad = gather_flat_grad(params)?;
                        for (p, old) in params.iter().zip(&saved) {
                            ops::copy_::call(p, old, false)?;
                        }
                        let slope = item(&ops::dot::call(&grad, &d)?)?;
                        Ok(Point { step, loss, grad, slope })
                    })?;
                t = best.step;
                loss = best.loss;
                grad = best.grad;
                used = n;
                add_grad(params, t.value, &d)?;
            } else {
                add_grad(params, t.value, &d)?;
                if i != opts.max_iter {
                    loss = evaluate()?;
                    grad = gather_flat_grad(params)?;
                    used = 1;
                }
            }
            evals += used;
            increment(state, "func_evals", used)?;
        }
        // After the initial rescaling, an unchanged tensor rate is itself the
        // cached step. Schedulers can mutate it before the next history update.
        step = match group.get("lr") {
            Some(IValue::Tensor(rate)) if iter > 1 && t.value == opts.lr => {
                ops::view::call(rate, &[])?.into()
            }
            Some(IValue::Int(rate)) if !t.tensor && t.value == opts.lr => (*rate).into(),
            _ => t.saved(&d)?,
        };
        direction = d.shallow_clone().into();
        if stopped
            || i == opts.max_iter
            || evals >= max_eval
            || maximum(&grad)? <= opts.tolerance_grad
            || maximum(&ops::mul_scalar::call(&d, t.value.into())?)? <= opts.tolerance_change
            || (loss - last).abs() < opts.tolerance_change
        {
            break;
        }
    }
    state.insert("d", direction);
    state.insert("t", step);
    state.insert("old_dirs", history.dirs);
    state.insert("old_stps", history.steps);
    state.insert("ro", history.ro);
    state.insert("H_diag", history.diagonal);
    state.insert("prev_flat_grad", prev);
    state.insert("prev_loss", prev_loss);
    Ok(())
}
