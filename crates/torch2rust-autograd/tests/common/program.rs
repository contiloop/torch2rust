// SPDX-License-Identifier: BSD-3-Clause

//! Runs the programs of `tests/parity/suites/autograd_programs.py`, whose class `Machine` this
//! follows, and compares what they do with PyTorch.

use super::grad_fn_name;
use parking_lot::Mutex;
use serde_json::{Map, Value, json};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;
use torch2rust_aten::scalar_ops::wrapped_scalar_tensor;
use torch2rust_aten::{Tensor, TensorHook};
use torch2rust_autograd::{
    BackwardOpts, GradOpts, enable_grad, inference_mode, no_grad, try_backward_opts, try_grad_opts,
};
use torch2rust_c10::{Device, DeviceType, InferenceMode, Result, Scalar, ScalarType, torch_error};
use torch2rust_parity::Case;
use torch2rust_parity::boxed::{Arguments, IValue};
use torch2rust_parity::calls::call_operator;
use torch2rust_parity::tensors::data;

type Log = Arc<Mutex<Vec<Value>>>;

struct Machine {
    device: Device,
    watches_each: bool,
    names: HashMap<String, Tensor>,
    hooks: HashMap<String, usize>,
    log: Log,
    records: Vec<Value>,
    /// Whether the program does something in which PyTorch contradicts itself.
    is_unclear: bool,
}

fn values(tensor: &Tensor) -> Value {
    data(tensor).to_f64().into_iter().map(Value::from).collect()
}

fn name_of(value: &Value) -> &str {
    value.as_str().expect("a name").trim_start_matches('$')
}

fn items(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

impl Machine {
    /// A tensor of the program, or one that the value describes.
    fn tensor(&self, value: &Value) -> Result<Tensor> {
        let arguments = json!({ "self": value });
        let arguments = Arguments::new(&arguments, self.device).with_variables(&self.names);
        arguments.get("self")
    }

    fn tensors(&self, value: Option<&Value>) -> Result<Option<Vec<Tensor>>> {
        let Some(list) = value.and_then(Value::as_array) else { return Ok(None) };
        list.iter().map(|value| self.tensor(value)).collect::<Result<_>>().map(Some)
    }

    fn gradients(&self, statement: &Value) -> Result<Option<Vec<Option<Tensor>>>> {
        let Some(list) = statement.get("with").and_then(Value::as_array) else { return Ok(None) };
        let gradient = |value: &Value| {
            if value.is_null() { Ok(None) } else { self.tensor(value).map(Some) }
        };
        list.iter().map(gradient).collect::<Result<_>>().map(Some)
    }

    fn assign(&mut self, names: &Value, results: Vec<Option<Tensor>>) {
        let names = if names.is_array() { items(names) } else { std::slice::from_ref(names) };
        if names != [Value::Null] {
            assert_eq!(names.len(), results.len(), "a name for each result");
        }
        for (name, result) in names.iter().zip(results) {
            if let (Some(name), Some(result)) = (name.as_str(), result) {
                self.names.insert(name.to_owned(), result);
            }
        }
    }

    /// Whether a statement uses a tensor that an earlier error kept from being made.
    fn is_missing(&self, statement: &Value) -> bool {
        let text = statement.to_string();
        let mut used = text.split("\"$").skip(1).map(|part| part.split('"').next().unwrap());
        used.any(|name| !self.names.contains_key(name))
    }

    fn hook(&self, name: &str, action: &str) -> TensorHook {
        let (name, action, log) = (name.to_owned(), action.to_owned(), self.log.clone());
        let other =
            action.strip_prefix("backward $").map(|other| self.names[other].shallow_clone());
        Arc::new(move |grad: &Tensor| {
            log.lock().push(json!([name, values(grad)]));
            if let Some(other) = &other {
                return other.try_backward().map(|()| None);
            }
            match action.as_str() {
                "see" => Ok(None),
                // What Python makes of `grad * 2`.
                "double" => grad.try_mul(&wrapped_scalar_tensor(Scalar::Long(2))?).map(Some),
                "other size" => Ok(Some(Tensor::from_slice(&[0f64; 7], [7]))),
                "other type" => grad.try_to(ScalarType::Float).map(Some),
                "fail" => Err(torch_error!(Index, "the hook fails")),
                other => panic!("no action {other}"),
            }
        })
    }

    /// Outside of inference mode, PyTorch says that `x.detach()` and `x.data` of an inference tensor
    /// are inference tensors, but they have a version and can be changed in place. Here they are like
    /// every other inference tensor.
    ///
    /// ```python
    /// with torch.inference_mode():
    ///     x = torch.ones(2)
    /// x.detach().is_inference()  # True
    /// x.detach()._version        # 0, while x._version is an error
    /// x.detach().add_(1)         # works, while x.add_(1) is an error
    /// ```
    fn detaches_inference_tensor(&self, s: &Value) -> bool {
        let subject = match (&s["op"], &s["do"]) {
            (op, _) if op == "detach" => &s["args"]["self"],
            (_, what) if what == "data" => &s["of"],
            _ => return false,
        };
        self.names[name_of(subject)].as_impl().is_inference() && !InferenceMode::is_enabled()
    }

    fn execute(&mut self, s: &Value) -> Result<()> {
        self.is_unclear |= self.detaches_inference_tensor(s);
        if let Some(op) = s.get("op") {
            let arguments = Arguments::new(&s["args"], self.device).with_variables(&self.names);
            let name = op.as_str().unwrap();
            let results =
                call_operator(name, &arguments).unwrap_or_else(|| panic!("no operator {name}"))?;
            let results = results.into_iter().map(|result| match result {
                IValue::Tensor(tensor) => Some(tensor),
                _ => None,
            });
            self.assign(&s["to"], results.collect());
            return Ok(());
        }
        let subject = match s.get("of") {
            Some(of) if of.is_string() => Some(self.tensor(of)?),
            _ => None,
        };
        let subject = || subject.as_ref().expect("the statement has a subject");
        let (retain_graph, create_graph) =
            (s["retain"].as_bool(), s["create"].as_bool().unwrap_or(false));
        match s["do"].as_str().unwrap() {
            "leaf" => {
                let leaf = self.tensor(&s["value"])?;
                self.names.insert(name_of(&s["to"]).to_owned(), leaf.shallow_clone());
                if s["requires_grad"] == true {
                    let result = leaf.try_requires_grad_();
                    if result.is_err() {
                        self.names.remove(name_of(&s["to"]));
                    }
                    result?;
                }
            }
            "backward" => {
                let (gradients, inputs) = (self.gradients(s)?, self.tensors(s.get("inputs"))?);
                let opts = BackwardOpts {
                    grad_tensors: gradients.as_deref(),
                    retain_graph,
                    create_graph,
                    inputs: inputs.as_deref(),
                };
                try_backward_opts(&self.tensors(s.get("of"))?.unwrap(), opts)?;
            }
            "grad" => {
                let gradients = self.gradients(s)?;
                let opts = GradOpts {
                    grad_outputs: gradients.as_deref(),
                    retain_graph,
                    create_graph,
                    allow_unused: s["allow_unused"].as_bool(),
                    materialize_grads: s["materialize"].as_bool().unwrap_or(false),
                };
                let outputs = self.tensors(s.get("of"))?.unwrap();
                let inputs = self.tensors(s.get("inputs"))?.unwrap();
                let results = try_grad_opts(&outputs, &inputs, opts)?;
                self.assign(&s["to"], results);
            }
            "hook" => {
                let id = s["id"].as_str().unwrap();
                let hook = self.hook(id, s["action"].as_str().unwrap());
                let number = subject().try_register_hook(hook)?;
                self.hooks.insert(id.to_owned(), number);
            }
            "remove hook" => {
                subject().try_remove_hook(self.hooks[s["id"].as_str().unwrap()])?;
            }
            "retain_grad" => subject().try_retain_grad()?,
            "requires_grad_" => {
                torch2rust_aten::ops::requires_grad_::call(subject(), s["value"] == true)?;
            }
            "data" => {
                let data = subject().try_data()?;
                self.names.insert(name_of(&s["to"]).to_owned(), data);
            }
            "set_data" => subject().try_set_data(&self.tensor(&s["from"])?)?,
            "set_grad" => match &s["value"] {
                Value::Null => subject().try_set_grad(None)?,
                value => subject().try_set_grad(Some(&self.tensor(value)?))?,
            },
            "get_grad" => {
                let grad = subject().grad().expect("the program knows that there is one");
                self.names.insert(name_of(&s["to"]).to_owned(), grad);
            }
            "drop" => {
                self.names.remove(name_of(&s["of"]));
            }
            "look" => {}
            other => panic!("no statement {other}"),
        }
        Ok(())
    }

    fn sorted(&self) -> BTreeMap<&String, &Tensor> {
        self.names.iter().collect()
    }

    fn describe(&self, tensor: &Tensor) -> Value {
        // Both ask for the node. The first may fail and the second succeed, as in the original.
        let is_leaf = tensor.try_grad_fn().map(|_| tensor.is_leaf());
        let grad_fn = tensor.try_grad_fn().map(|_| grad_fn_name(tensor));
        let base = tensor.is_view().then(|| tensor.base());
        let is_base = |other: &Tensor| base.as_ref().is_some_and(|base| base.is_same(other));
        let base = self.sorted().into_iter().find(|(_, other)| is_base(other));
        json!([
            tensor.requires_grad(),
            is_leaf.map_or(json!("error"), |is_leaf| json!(is_leaf)),
            grad_fn.map_or(json!("error"), |name| json!(name)),
            tensor.output_nr(),
            tensor.try_version().map_or(json!("error"), |version| json!(version)),
            tensor.is_view(),
            base.map(|(name, _)| name),
            tensor.retains_grad(),
        ])
    }

    fn look(&self) -> Value {
        let describe = |(name, tensor): (&String, &Tensor)| (name.clone(), self.describe(tensor));
        Value::Object(self.sorted().into_iter().map(describe).collect())
    }

    fn grads(&self) -> Value {
        let grads = self.sorted().into_iter().filter_map(|(name, tensor)| {
            let grad = tensor.grad()?;
            let record = json!([grad.strides().to_vec(), values(&grad), grad.requires_grad()]);
            Some((name.clone(), record))
        });
        Value::Object(grads.collect())
    }

    fn run(&mut self, program: &[Value]) {
        for s in program {
            if let Some(mode) = s.get("mode") {
                let body = items(&s["body"]);
                match mode.as_str().unwrap() {
                    "no_grad" => {
                        let _guard = no_grad();
                        self.run(body);
                    }
                    "enable_grad" => {
                        let _guard = enable_grad();
                        self.run(body);
                    }
                    "inference_mode" => {
                        let _guard = inference_mode();
                        self.run(body);
                    }
                    "normal_mode" => {
                        let _guard = InferenceMode::new(false);
                        self.run(body);
                    }
                    other => panic!("no mode {other}"),
                }
                continue;
            }
            let mut record = Map::new();
            if self.is_missing(s) {
                record.insert("skipped".into(), true.into());
            } else if let Err(error) = self.execute(s) {
                record.insert("error".into(), error.kind().python_name().into());
                record.insert("message".into(), error.message().into());
            }
            if self.watches_each || s["do"] == "look" {
                record.insert("state".into(), self.look());
            }
            if s["do"] == "backward" {
                record.insert("grads".into(), self.grads());
            }
            self.records.push(record.into());
        }
    }
}

impl Machine {
    /// Drops every tensor of the program and checks that this frees them, which shows that no node
    /// and tensor own each other.
    fn check_that_nothing_is_left(&mut self, program: &Value) {
        // A hook that keeps a tensor of the graph to which it belongs is the program's own doing.
        if program.to_string().contains("backward $") {
            return;
        }
        // `create_graph` leaves gradients that lead back to their leaf, also in the original.
        self.names.values().for_each(|tensor| tensor.set_grad(None));
        let tensors: Vec<_> =
            self.names.drain().map(|(_, tensor)| Arc::downgrade(tensor.as_impl())).collect();
        let left = tensors.iter().filter(|tensor| tensor.strong_count() > 0).count();
        assert!(left == 0, "{left} tensors are left of {program}");
    }
}

/// Runs a program and describes what it does as the suite does. `None` if PyTorch contradicts itself
/// about it.
pub fn run(program: &Value, device: Device) -> Option<Value> {
    let mut machine = Machine {
        device,
        watches_each: program["watch"] == "each",
        names: HashMap::new(),
        hooks: HashMap::new(),
        log: Log::default(),
        records: Vec::new(),
        is_unclear: false,
    };
    machine.run(items(&program["body"]));
    let (state, grads) = (machine.look(), machine.grads());
    let all = machine.sorted().into_iter().map(|(name, x)| (name.clone(), values(x)));
    let all: Map<String, Value> = all.collect();
    let log = std::mem::take(&mut *machine.log.lock());
    machine.check_that_nothing_is_left(program);
    (!machine.is_unclear).then(|| {
        json!({
            "steps": machine.records, "state": state, "grads": grads, "values": all, "log": log,
        })
    })
}

/// Where two values differ by more than the tolerance, without the messages of errors.
pub fn difference(
    actual: &Value,
    expected: &Value,
    tolerance: f64,
    place: String,
) -> Option<String> {
    match (actual, expected) {
        (Value::Object(a), Value::Object(e)) => {
            let mut names: Vec<&String> = a.keys().chain(e.keys()).collect();
            names.sort();
            names.dedup();
            names.into_iter().filter(|name| *name != "message").find_map(|name| {
                let get = |map: &Map<String, Value>| map.get(name).cloned().unwrap_or_default();
                difference(&get(a), &get(e), tolerance, format!("{place}.{name}"))
            })
        }
        (Value::Array(a), Value::Array(e)) if a.len() == e.len() => {
            let mut pairs = a.iter().zip(e).enumerate();
            pairs.find_map(|(i, (a, e))| difference(a, e, tolerance, format!("{place}[{i}]")))
        }
        (Value::Number(a), Value::Number(e)) => {
            let (a, e) = (a.as_f64().unwrap(), e.as_f64().unwrap());
            let is_close = (a - e).abs() <= tolerance + tolerance * e.abs();
            (!is_close).then(|| format!("{place}: {a} instead of {e}"))
        }
        (a, e) if a == e => None,
        (a, e) => Some(format!("{place}: {a} instead of {e}")),
    }
}

/// A program as text, one statement in a line.
fn listing(body: &[Value], indent: usize, actual: &mut std::slice::Iter<Value>) -> String {
    let mut text = String::new();
    for s in body {
        let space = " ".repeat(indent);
        if let Some(mode) = s.get("mode") {
            text += &format!("{space}{}:\n", mode.as_str().unwrap());
            text += &listing(items(&s["body"]), indent + 2, actual);
            continue;
        }
        let mut s = s.clone();
        // The numbers would hide the rest.
        if s["do"] == "leaf" {
            s["value"].as_object_mut().unwrap().remove("value");
        }
        s.as_object_mut().unwrap().remove("with");
        let record = actual.next().cloned().unwrap_or_default();
        let message = record["message"].as_str().map_or(String::new(), |m| format!("  -> {m}"));
        text += &format!("{space}{s}{message}\n");
    }
    text
}

/// Runs the programs of a case. Panics with an example of each difference.
pub fn compare(case: &Case) {
    let programs = items(&case.args["programs"]);
    let expected: Vec<Value> = serde_json::from_slice(&case.outputs[0].bytes).unwrap();
    assert_eq!(programs.len(), expected.len());
    let (mut failed, mut skipped, mut text) = (0, 0, String::new());
    for (program, expected) in programs.iter().zip(&expected) {
        let name = program["name"].as_str().unwrap();
        let Some(actual) = run(program, DeviceType::CPU.into()) else {
            skipped += 1;
            continue;
        };
        // The tolerance for `float64` in the requirements.
        let Some(why) = difference(&actual, expected, 1e-7, String::new()) else { continue };
        failed += 1;
        if failed <= 5 {
            let mut steps = items(&actual["steps"]).iter();
            let listing = listing(items(&program["body"]), 4, &mut steps);
            text += &format!("  {name}: {why}\n{listing}");
        }
    }
    println!("{}: {} programs, {skipped} skipped, {failed} wrong", case.name, programs.len());
    assert!(
        failed == 0,
        "{failed} of {} programs in {} differ:\n{text}",
        programs.len(),
        case.name
    );
}
