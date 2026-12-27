// SPDX-License-Identifier: BSD-3-Clause

mod support;

use torch2rust_aten::Tensor;
use torch2rust_nn::{LSTM, LSTMOpts};
use torch2rust_parity::{Suite, Tolerance, tensors::assert_close};

#[test]
fn projected_lstm_packed_state() {
    let _turn = support::turn();
    let suite = Suite::load("nn_rnn_methods");
    let case = &suite.cases[0];
    let model = LSTM::new_opts(
        3,
        4,
        LSTMOpts { num_layers: 2, bidirectional: true, proj_size: 2, ..Default::default() },
    );
    let x = Tensor::from_slice(&[0f32; 15], [5, 3]);
    let batches = Tensor::from_slice(&[3i64, 2], [2]);
    let sizes = Some(&batches);
    let h = model.get_expected_hidden_size(&x, sizes);
    let c = model.get_expected_cell_size(&x, sizes);
    let hidden = Tensor::from_slice(&(0..24i64).collect::<Vec<_>>(), h);
    let cell = Tensor::from_slice(&(0..48i64).collect::<Vec<_>>(), c);
    model.check_forward_args(&x, (&hidden, &cell), sizes);
    let idx = Tensor::from_slice(&[2i64, 0, 2], [3]);
    let (hp, cp) = model.permute_hidden((&hidden, &cell), Some(&idx));
    let actual = [Tensor::from_slice(&h, [3]), Tensor::from_slice(&c, [3]), hp, cp];
    assert_eq!(actual.len(), case.outputs.len());
    for (value, expected) in actual.iter().zip(&case.outputs) {
        assert_close(&case.name, value, expected, Tolerance::EXACT);
    }
}
