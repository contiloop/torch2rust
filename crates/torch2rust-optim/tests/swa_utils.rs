// SPDX-License-Identifier: BSD-3-Clause

#[path = "../../torch2rust-nn/tests/support/mod.rs"]
mod support;

use torch2rust_aten::Tensor;
use torch2rust_c10::Result;
use torch2rust_nn::{BatchNorm1d, Forward, Module};
use torch2rust_optim::swa_utils::{
    AveragedModel, AveragedModelOpts, BatchNormModel, BatchNormVisitor, NamedTensors, try_update_bn,
};
use torch2rust_parity::{Suite, Tolerance, tensors::assert_close};

struct Model(BatchNorm1d);

impl BatchNormModel for Model {
    fn training(&self) -> bool {
        self.0.training.get()
    }
    fn train(&mut self, mode: bool) {
        self.0.train(mode);
    }
    fn visit_batch_norm(&mut self, visit: &mut BatchNormVisitor<'_>) -> Result<()> {
        let mut momentum = self.0.momentum;
        visit(&mut momentum, &|| self.0.try_reset_running_stats())?;
        self.0.momentum = momentum;
        Ok(())
    }
    fn forward_batch(&mut self, input: &Tensor) -> Result<()> {
        self.0.try_forward(input).map(drop)
    }
}

#[test]
fn resume_and_recalibrate_batch_norm() -> Result<()> {
    let _turn = support::turn();
    let suite = Suite::load("optim_swa");
    let case = &suite.cases[0];
    let source = BatchNorm1d::new(2);
    let params: NamedTensors = source
        .named_parameters()
        .into_iter()
        .map(|(name, p)| (name, Tensor::shallow_clone(&p)))
        .collect();
    let buffers = source.named_buffers();
    let make = || {
        AveragedModel::new(
            &params,
            &buffers,
            AveragedModelOpts { use_buffers: true, ..Default::default() },
        )
    };
    let mut avg = make();
    for i in 0..3 {
        if i == 2 {
            let state = avg.state_dict();
            avg = make();
            avg.try_load_state_dict(&state)?;
        }
        {
            let _guard = torch2rust_autograd::no_grad();
            source.weight.as_ref().unwrap().fill__scalar(i as f64 + 1.0);
            source.running_mean.as_ref().unwrap().get().fill__scalar(2.0 * i as f64);
        }
        avg.try_update_parameters(&params, &buffers)?;
    }
    let mut model = Model(BatchNorm1d::new(2));
    model.0.try_load_state_dict(&avg.module_state_dict())?;
    model.0.eval();
    let x = Tensor::from_slice(&[1f32, 3., 3., 9., 5., 6.], [3, 2]);
    let before = model.0.try_forward(&x)?;
    let momentum = model.0.momentum;
    try_update_bn([x.shallow_clone(), x.narrow(0, 0, 2)], &mut model, Some(support::CPU))?;
    assert!(!model.training());
    assert_eq!(model.0.momentum, momentum);
    let outputs = [
        before,
        avg.n_averaged,
        model.0.running_mean.as_ref().unwrap().get(),
        model.0.running_var.as_ref().unwrap().get(),
        model.0.num_batches_tracked.as_ref().unwrap().get(),
        model.0.try_forward(&x)?,
    ];
    assert_eq!(outputs.len(), case.outputs.len());
    for (actual, expected) in outputs.iter().zip(&case.outputs) {
        assert_close(&case.name, actual, expected, Tolerance::cpu(&expected.dtype));
    }
    Ok(())
}
