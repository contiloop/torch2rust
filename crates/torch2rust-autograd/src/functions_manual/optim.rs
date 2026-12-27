// SPDX-License-Identifier: BSD-3-Clause

/// The explicit Tensor[] formulas in derivatives.yaml share one node across all
/// outputs. Edges are grouped by argument, then by position within the list.
pub(crate) mod foreach {
    use crate::forward_ad as fw;
    use crate::functions::utils::check_input_variables;
    use crate::variable_type_utils::{collect_next_edges, compute_requires_grad, set_history};
    use crate::{IndexRange, Node, NodeBase, SavedVariableList, VariableList};
    use parking_lot::Mutex;
    use std::sync::Arc;
    use torch2rust_aten::{KernelFunction, Tensor, ops};
    use torch2rust_c10::dispatch_key_set::{
        AFTER_AUTOGRAD_KEYSET, AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW,
    };
    use torch2rust_c10::local_dispatch_key_set::ExcludeDispatchKeyGuard;
    use torch2rust_c10::{DispatchKey, Result, Scalar};

    enum Formula {
        Div,
        Pow,
        Powers(Vec<Scalar>),
        Base(Scalar),
        Norm(Scalar),
        Maximum(Scalar),
        Minimum(Scalar),
        Maxima(Vec<Scalar>),
        Minima(Vec<Scalar>),
    }
    use Formula::*;

    pub(crate) fn register() {
        macro_rules! kernel {
            ($op:ident($($arg:ident),*) => $x:expr, $other:expr, $formula:expr) => {
                ops::$op::OP.register(DispatchKey::Autograd, KernelFunction::Keyed(|keys, $($arg),*| {
                    run($x, $other, || $formula, || {
                        ops::$op::redispatch(keys & AFTER_AUTOGRAD_KEYSET, $($arg),*)
                    })
                }));
            };
        }
        kernel!(_foreach_div_list(x, y) => x, y, Div);
        kernel!(_foreach_pow(x, y) => x, y, Pow);
        kernel!(_foreach_pow_scalarlist(x, p) => x, &[], Powers(p.to_vec()));
        kernel!(_foreach_pow_scalarandtensor(b, x) => x, &[], Base(b));
        kernel!(_foreach_norm(x, p, dtype) => x, &[], Norm(p));
        kernel!(_foreach_maximum(x, s) => x, &[], Maximum(s));
        kernel!(_foreach_minimum(x, s) => x, &[], Minimum(s));
        kernel!(_foreach_maximum_scalarlist(x, s) => x, &[], Maxima(s.to_vec()));
        kernel!(_foreach_minimum_scalarlist(x, s) => x, &[], Minima(s.to_vec()));
    }

    impl Formula {
        fn bound(&self, i: usize) -> (Scalar, bool) {
            match self {
                Maximum(s) => (*s, true),
                Minimum(s) => (*s, false),
                Maxima(s) => (s[i], true),
                Minima(s) => (s[i], false),
                _ => unreachable!(),
            }
        }
    }

    fn tangents(formula: &Formula, xs: &[Tensor], ys: &[Tensor], outputs: &[Tensor]) -> Result<()> {
        if matches!(formula, Base(_)) {
            return fw::unsupported("_foreach_pow");
        }
        let _guard = fw::disable();
        for (i, (x, out)) in xs.iter().zip(outputs).enumerate() {
            if !fw::any_defined([Some(x), ys.get(i)]) {
                continue;
            }
            let t = fw::tangent_or_zero(x)?;
            let value = match formula {
                Div => {
                    let dt = fw::tangent_or_zero(&ys[i])?;
                    t.try_sub(&dt.try_mul(out)?)?.try_div(&ys[i])?
                }
                Pow => {
                    let dt = fw::tangent_or_zero(&ys[i])?;
                    let a = super::pow_backward_self(&super::conj(&t)?, x, &ys[i])?;
                    let b = super::pow_backward_exponent(&super::conj(&dt)?, x, &ys[i], out)?;
                    super::conj(&a.try_add(&b)?)?
                }
                Powers(p) => super::conj(&super::pow_backward(&super::conj(&t)?, x, p[i])?)?,
                Norm(p) => super::norm_jvp_dim(x, &t, Some(*p), out)?,
                Base(_) => unreachable!(),
                _ => {
                    let (s, maximum) = formula.bound(i);
                    let active = if maximum { x.try_gt_scalar(s)? } else { x.try_lt_scalar(s)? };
                    let slope = ops::where_scalarself::call(
                        &x.try_eq_scalar(s)?,
                        0.5.into(),
                        &active.try_to(out.dtype())?,
                    )?;
                    slope.try_mul(&t.try_sub_scalar(s)?)?.try_add_scalar(s)?
                }
            };
            fw::set(out, value, false)?;
        }
        Ok(())
    }

    struct Backward {
        base: NodeBase,
        formula: Formula,
        count: usize,
        saved: Mutex<(SavedVariableList, SavedVariableList)>,
    }

    fn run(
        x: &[Tensor],
        y: &[Tensor],
        formula: impl FnOnce() -> Formula,
        redispatch: impl FnOnce() -> Result<Vec<Tensor>>,
    ) -> Result<Vec<Tensor>> {
        let inputs = x.iter().chain(y).map(Some);
        let forward = fw::any(inputs.clone());
        let reverse = compute_requires_grad(inputs.clone());
        let saved = if reverse {
            Some((
                NodeBase::new(collect_next_edges(inputs.clone())?),
                SavedVariableList::new(inputs, false)?,
            ))
        } else {
            None
        };
        let outputs = {
            let _guard =
                ExcludeDispatchKeyGuard::new(AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW);
            redispatch()?
        };
        if !forward && !reverse {
            return Ok(outputs);
        }
        let formula = formula();
        if let Some((base, inputs)) = saved {
            let node = Arc::new(Backward {
                base,
                formula,
                count: x.len(),
                saved: Mutex::new((inputs, SavedVariableList::default())),
            });
            let history: Arc<dyn Node> = node.clone();
            set_history(outputs.iter().map(Some), &history)?;
            if forward {
                tangents(&node.formula, x, y, &outputs)?;
            }
            // Save outputs after attaching their edges so they cannot retain this node.
            if matches!(node.formula, Pow | Base(_) | Norm(_)) {
                let saved = SavedVariableList::new(outputs.iter().map(Some), true)?;
                node.saved.lock().1 = saved;
            }
        } else {
            tangents(&formula, x, y, &outputs)?;
        }
        Ok(outputs)
    }

    impl Node for Backward {
        fn base(&self) -> &NodeBase {
            &self.base
        }

        fn name(&self) -> &'static str {
            match self.formula {
                Div => "ForeachDivBackward0",
                Pow => "ForeachPowBackward0",
                Powers(_) => "ForeachPowBackward1",
                Base(_) => "ForeachPowBackward2",
                Norm(_) => "ForeachNormBackward0",
                Maximum(_) => "ForeachMaximumBackward0",
                Maxima(_) => "ForeachMaximumBackward1",
                Minimum(_) => "ForeachMinimumBackward0",
                Minima(_) => "ForeachMinimumBackward1",
            }
        }

        fn release_variables(&self) {
            let mut saved = self.saved.lock();
            saved.0.reset_data();
            saved.1.reset_data();
        }

        fn apply(self: Arc<Self>, grads: VariableList) -> Result<VariableList> {
            check_input_variables(self.name(), &grads, self.count)?;
            let history: Arc<dyn Node> = self.clone();
            let saved = self.saved.lock().clone();
            let inputs = saved.0.unpack(None)?;
            let outputs = saved.1.unpack(Some(&history))?;
            let mut result = vec![None; inputs.len()];
            let needed =
                |j| self.base.task_should_compute_output(IndexRange { start: j, end: j + 1 });
            for (i, grad) in grads.iter().enumerate() {
                let Some(g) = grad else { continue };
                let x = inputs[i].as_ref().unwrap();
                let j = i + self.count;
                let y = || inputs[j].as_ref().unwrap();
                let out = || outputs[i].as_ref().unwrap();
                if needed(i) {
                    result[i] = Some(match &self.formula {
                        Div => super::div_tensor_self_backward(g, y(), x.dtype(), None)?,
                        Pow => super::pow_backward_self(g, x, y())?,
                        Powers(p) => super::pow_backward(g, x, p[i])?,
                        Base(b) => super::pow_backward_exponent_scalar(g, *b, x, out())?,
                        Norm(p) => {
                            result[i] = super::norm_backward(g, x, Some(*p), out())?;
                            continue;
                        }
                        bound => {
                            let (s, maximum) = bound.bound(i);
                            let mask =
                                if maximum { x.try_lt_scalar(s)? } else { x.try_gt_scalar(s)? };
                            let scaled = ops::where_self::call(
                                &x.try_eq_scalar(s)?,
                                &g.try_div_scalar(2)?,
                                g,
                            )?;
                            ops::masked_fill_scalar::call(&scaled, &mask, 0.into())?
                        }
                    });
                }
                if j < inputs.len() && needed(j) {
                    result[j] = Some(match self.formula {
                        Div => super::div_tensor_other_backward(g, x, y(), None)?,
                        Pow => super::pow_backward_exponent(g, x, y(), out())?,
                        _ => unreachable!(),
                    });
                }
            }
            Ok(result)
        }
    }
}
