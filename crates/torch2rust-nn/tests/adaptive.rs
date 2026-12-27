// SPDX-License-Identifier: BSD-3-Clause

mod support;

use support::{devices, turn};
use torch2rust_aten::{Tensor, functions::randn};
use torch2rust_nn::{AdaptiveLogSoftmaxWithLoss, Forward, Module};

#[derive(Module)]
struct Model {
    classifier: AdaptiveLogSoftmaxWithLoss,
}

#[test]
fn nested_classifier_restores_all_projections() {
    let _turn = turn();
    for device in devices() {
        let make = || Model { classifier: AdaptiveLogSoftmaxWithLoss::new(16, 10, [2, 5]) };
        let original = make();
        let restored = make();
        original.to(device);
        restored.to(device);
        let state = original.state_dict();
        assert!(state.contains_key("classifier.tail.1.1.weight"));
        restored.classifier.reset_parameters();
        restored.load_state_dict(&state);
        let x = randn([3, 16]).to(device);
        let y = Tensor::from_slice(&[0_i64, 5, 3], [3]).to(device);
        let before = original.classifier.forward((&x, &y));
        let after = restored.classifier.forward((&x, &y));
        assert_eq!(before.output.to_vec::<f32>(), after.output.to_vec::<f32>());
        assert_eq!(
            original.classifier.log_prob(&x).to_vec::<f32>(),
            restored.classifier.log_prob(&x).to_vec::<f32>()
        );
        assert_eq!(
            original.classifier.predict(&x).to_vec::<i64>(),
            restored.classifier.predict(&x).to_vec::<i64>()
        );
        after.loss.backward();
    }
}
