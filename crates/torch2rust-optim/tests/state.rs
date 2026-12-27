// SPDX-License-Identifier: BSD-3-Clause

//! Trainings that go on from a file, which PyTorch or torch2rust wrote. See
//! `tests/parity/suites/optim_state.py`.

#[path = "../../torch2rust-nn/tests/support/mod.rs"]
mod support;

use serde_json::{Value, json};
use std::io::Cursor;
use std::path::Path;
use std::process::Command;
use support::{devices, text, tolerance, turn};
use torch2rust_aten::{Dict, IValue, Tensor, manual_seed};
use torch2rust_c10::{Device, ErrorKind, Result};
use torch2rust_nn::{Forward, Linear, MSELoss, Module, Sequential, Tanh};
use torch2rust_optim::{
    Adam, AdamOpts, AdamW, AdamWOpts, Algorithm, Optimizer, ParamGroup, SGD, SGDOpts,
};
use torch2rust_parity::tensors::assert_close;
use torch2rust_parity::{Case, Suite, Tolerance};
use torch2rust_serialize::{load, load_from, save};

fn options<A: Algorithm>(given: &Value) -> A {
    let mut dict = A::default().to_dict();
    for (name, value) in given.as_object().unwrap() {
        let value: IValue = match value {
            Value::Bool(value) => (*value).into(),
            Value::Number(value) => value.as_f64().unwrap().into(),
            Value::Array(betas) => (betas[0].as_f64().unwrap(), betas[1].as_f64().unwrap()).into(),
            other => panic!("{other}"),
        };
        dict.insert(name.as_str(), value);
    }
    A::from_dict(&dict).unwrap()
}

struct Training<A: Algorithm> {
    model: Sequential,
    optimizer: Optimizer<A>,
    device: Device,
}

impl<A: Algorithm> Training<A> {
    /// `training` in the suite.
    fn new(case: &Case, seed: u64, device: Device) -> Training<A> {
        manual_seed(seed);
        let model = Sequential::new((Linear::new(4, 3), Tanh::new(), Linear::new(3, 2)));
        model.to(device);
        let groups = case.args["groups"].as_array().unwrap();
        let parts: Vec<&dyn Module> =
            if groups.len() == 1 { vec![&model] } else { vec![&model[0], &model[2]] };
        let groups = parts.into_iter().zip(groups).map(|(part, group)| {
            let opts = options::<A>(group);
            if case.args["is_named"] == true {
                ParamGroup::named(part.named_parameters(), opts)
            } else {
                ParamGroup::new(part.parameters(), opts)
            }
        });
        let optimizer = Optimizer::new(groups.collect::<Vec<_>>(), A::default());
        Training { model, optimizer, device }
    }

    fn go_on(&mut self) {
        let line = |count: i64, by: f32, less: f32| -> Vec<f32> {
            (0..count).map(|i| i as f32 / by - less).collect()
        };
        let x = Tensor::from_slice(&line(24, 12.0, 1.0), [6, 4]).to(self.device);
        let y = Tensor::from_slice(&line(12, 6.0, 0.0), [6, 2]).to(self.device);
        for _ in 0..5 {
            self.optimizer.zero_grad();
            MSELoss::new().forward((&self.model.forward(&x), &y)).backward();
            self.optimizer.step();
        }
    }

    fn save(&self, path: &Path) {
        let checkpoint = Dict::from([
            ("model", self.model.state_dict()),
            ("optimizer", self.optimizer.state_dict()),
        ]);
        save(checkpoint, path);
    }

    fn load(&mut self, checkpoint: &IValue) {
        self.model.load_state_dict(checkpoint["model"].to_dict());
        self.optimizer.load_state_dict(checkpoint["optimizer"].to_dict());
    }

    fn check(&self, name: &str, case: &Case) {
        for (actual, expected) in self.model.parameters().iter().zip(&case.outputs[1..]) {
            assert_close(name, actual, expected, tolerance(self.device, &expected.dtype));
        }
    }
}

macro_rules! with_algorithm {
    ($name:expr, $call:ident($($argument:expr),*)) => {
        match $name {
            "SGD" => $call::<SGDOpts>($($argument),*),
            "Adam" => $call::<AdamOpts>($($argument),*),
            "AdamW" => $call::<AdamWOpts>($($argument),*),
            other => panic!("no optimizer {other}"),
        }
    };
}

/// A value as JSON. Python writes `0` where the default is `0.0`, and the options of a dictionary in the
/// order in which the program gave them, so they are sorted here.
fn describe(value: &IValue) -> Value {
    match value {
        IValue::None => Value::Null,
        IValue::Bool(value) => json!(value),
        IValue::Int(value) => json!(*value as f64),
        IValue::Double(value) => json!(value),
        IValue::String(text) => json!(&**text),
        IValue::List(items) | IValue::Tuple(items) => items.iter().map(describe).collect(),
        IValue::Dict(dict) => {
            let entries =
                dict.iter().map(|(key, value)| (key.to_str().to_owned(), describe(value)));
            Value::Object(entries.collect())
        }
        other => panic!("{other:?}"),
    }
}

fn with_floats(value: &Value) -> Value {
    match value {
        Value::Number(number) => json!(number.as_f64()),
        Value::Array(items) => items.iter().map(with_floats).collect(),
        Value::Object(entries) => Value::Object(
            entries.iter().map(|(key, value)| (key.clone(), with_floats(value))).collect(),
        ),
        other => other.clone(),
    }
}

fn continue_from_pytorch<A: Algorithm>(case: &Case, device: Device) {
    let checkpoint = load_from(Cursor::new(&case.outputs[0].bytes));
    let mut training = Training::<A>::new(case, 2, device);
    training.load(&checkpoint);

    let state_dict = training.optimizer.state_dict();
    let name = format!("{} on {device}", case.name);
    let saved = checkpoint["optimizer"].to_dict();
    assert_eq!(state_dict.keys().collect::<Vec<_>>(), saved.keys().collect::<Vec<_>>());
    let groups = describe(&state_dict["param_groups"]);
    assert_eq!(groups, with_floats(&case.args["param_groups"]), "{name}");
    assert_eq!(state_dict["state"].to_dict().len(), saved["state"].to_dict().len());
    for (index, values) in saved["state"].to_dict() {
        let own = state_dict["state"][index].to_dict();
        assert_eq!(own.keys().collect::<Vec<_>>(), values.to_dict().keys().collect::<Vec<_>>());
        for (key, value) in values.to_dict() {
            let (own, value) = (own[key].to_tensor(), value.to_tensor());
            assert_eq!((own.dtype(), own.sizes()), (value.dtype(), value.sizes()));
            let target = if device.is_cpu() { "cpu" } else { "mps" };
            let id = IValue::from(index.clone()).to_int().to_string();
            let placement = &case.args["state_devices"][target][id][key.to_str()];
            assert_eq!(
                own.device().device_type().to_string(),
                placement.as_str().unwrap(),
                "{name}"
            );
            let expected = torch2rust_parity::tensors::data(value);
            assert_close(&name, own, &expected, Tolerance::EXACT);
        }
    }

    training.go_on();
    training.check(&name, case);
}

#[test]
fn a_training_of_pytorch_goes_on_here() {
    let _turn = turn();
    for device in devices() {
        for case in &Suite::load("optim_state").cases {
            with_algorithm!(text(&case.args, "name"), continue_from_pytorch(case, device));
        }
    }
}

/// Trains half of the way, saves, checks that another training can go on, and leaves the file.
fn stop_in_the_middle<A: Algorithm>(case: &Case, device: Device, path: &Path) {
    let mut training = Training::<A>::new(case, 1, device);
    training.go_on();
    training.save(path);
    let mut other = Training::<A>::new(case, 3, device);
    other.load(&load(path));
    other.go_on();
    other.check(&format!("{} on {device}", case.name), case);
}

#[test]
fn a_training_from_here_goes_on_in_pytorch() {
    let _turn = turn();
    let folder = Path::new(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("torch2rust-optim-{}", std::process::id()));
    std::fs::create_dir_all(&folder).unwrap();
    let suite = Suite::load("optim_state");
    // The last device leaves the files, so that PyTorch gets those of the GPU if there is one.
    for device in devices() {
        for (number, case) in suite.cases.iter().enumerate() {
            let path = folder.join(format!("{number}.pt"));
            with_algorithm!(text(&case.args, "name"), stop_in_the_middle(case, device, &path));
        }
    }
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let output = Command::new(root.join(".venv/bin/python"))
        .arg(root.join("tests/parity/suites/optim_state.py"))
        .arg(&folder)
        .env("PYTHONPATH", root.join("tests/parity"))
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .output()
        .expect("Python starts; if not, run `cargo xtask setup`");
    let errors = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "PyTorch cannot go on:\n{errors}");
    for (number, case) in suite.cases.iter().enumerate() {
        let results = load(folder.join(format!("{number}.out.pt")));
        assert_eq!(results.to_list().len(), case.outputs.len() - 1);
        for (actual, expected) in results.to_list().iter().zip(&case.outputs[1..]) {
            // The first half may have run on the GPU.
            let tolerance = Tolerance::gpu(&expected.dtype);
            assert_close(&case.name, actual.to_tensor(), expected, tolerance);
        }
    }
    std::fs::remove_dir_all(&folder).unwrap();
}

#[test]
fn a_state_that_does_not_fit_is_refused() {
    let _turn = turn();
    let params = |count: usize| -> Vec<Tensor> {
        let make = |_| torch2rust_aten::functions::ones([2]).requires_grad_();
        (0..count).map(make).collect()
    };
    let opts = SGDOpts { lr: 0.5, momentum: 0.9, ..Default::default() };
    let saved = SGD::new(params(2), opts).state_dict();
    let refused = |mut optimizer: SGD, state: &Dict| {
        let error = optimizer.try_load_state_dict(state).unwrap_err();
        assert_eq!(optimizer.param_groups()[0].opts.lr, 0.25, "a failed call changes nothing");
        error.kind()
    };
    let other = SGDOpts { lr: 0.25, ..opts };
    assert_eq!(refused(SGD::new(params(3), other), &saved), ErrorKind::Value);
    let groups = params(2).into_iter().map(|param| ParamGroup::new([param], other));
    let groups: Vec<_> = groups.collect();
    assert_eq!(refused(SGD::new(groups, other), &saved), ErrorKind::Value);
    assert_eq!(refused(SGD::new(params(2), other), &Dict::new()), ErrorKind::Key);
    // The options of Adam have no momentum.
    let adam = Adam::new(params(2), AdamOpts::default()).state_dict();
    assert_eq!(refused(SGD::new(params(2), other), &adam), ErrorKind::Key);
    let differentiable = SGDOpts { differentiable: true, ..opts }.to_dict();
    let mut group = differentiable;
    group.insert("params", vec![0, 1]);
    let state =
        Dict::from([("state", IValue::from(Dict::new())), ("param_groups", vec![group].into())]);
    assert_eq!(refused(SGD::new(params(2), other), &state), ErrorKind::NotImplemented);
}

/// Before version 1.12, PyTorch saved the number of steps as a number, and fewer options.
#[test]
fn old_files_get_the_defaults() -> Result<()> {
    let _turn = turn();
    let ones = |size| torch2rust_aten::functions::ones([size]);
    let state = Dict::from([
        ("step", IValue::from(4)),
        ("exp_avg", ones(2).into()),
        ("exp_avg_sq", ones(2).into()),
    ]);
    let group = Dict::from([
        ("lr", IValue::from(1)),
        ("betas", (0.5, 0.5).into()),
        ("eps", 1e-8.into()),
        ("weight_decay", 0.into()),
        ("params", vec![7].into()),
    ]);
    let saved = Dict::from([
        ("state", IValue::from(Dict::from([(7, state)]))),
        ("param_groups", vec![group].into()),
    ]);
    let param = ones(2).requires_grad_();
    let mut optimizer = AdamW::new([&param], AdamWOpts::default());
    optimizer.try_load_state_dict(&saved)?;
    let state = optimizer.state_dict();
    assert_eq!(state["state"][0]["step"].to_tensor().to_vec::<f32>(), [4.0]);
    assert!(state["param_groups"][0]["decoupled_weight_decay"].to_bool());
    assert_eq!(state["param_groups"][0]["lr"].to_double(), 1.0);
    param.set_grad(Some(&ones(2)));
    optimizer.try_step()?;
    let state = optimizer.state_dict();
    assert_eq!(state["state"][0]["step"].to_tensor().to_vec::<f32>(), [5.0]);
    Ok(())
}
