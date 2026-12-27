// SPDX-License-Identifier: BSD-3-Clause
//! Derived models register all cell and sequence parameters under the enclosing field.

mod support;

use torch2rust_nn::{GRU, GRUCell, LSTM, LSTMCell, LSTMOpts, Module, RNN, RNNCell};

#[derive(Module)]
struct Network {
    rnn_cell: RNNCell,
    gru_cell: GRUCell,
    lstm_cell: LSTMCell,
    rnn: RNN,
    gru: GRU,
    lstm: LSTM,
}

#[test]
fn derived_recurrent_model_preserves_registration_order() {
    let _turn = support::turn();
    let model = Network {
        rnn_cell: RNNCell::new(3, 4),
        gru_cell: GRUCell::new(3, 4),
        lstm_cell: LSTMCell::new(3, 4),
        rnn: RNN::new(3, 4),
        gru: GRU::new(3, 4),
        lstm: LSTM::new_opts(
            3,
            4,
            LSTMOpts { num_layers: 2, bidirectional: true, proj_size: 2, ..Default::default() },
        ),
    };
    let mut expected = Vec::new();
    for (prefix, child) in model.named_children() {
        for key in child.state_dict().keys() {
            expected.push(format!("{prefix}.{}", key.to_str()));
        }
    }
    let keys: Vec<_> = model.state_dict().keys().map(|key| key.to_str().to_owned()).collect();
    assert!(!keys.is_empty());
    assert_eq!(keys, expected);
    assert_eq!(model.parameters().len(), keys.len());
    model.eval();
    assert!(!model.lstm.training.get());
}
