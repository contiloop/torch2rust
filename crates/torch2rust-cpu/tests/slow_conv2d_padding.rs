// SPDX-License-Identifier: BSD-3-Clause

use torch2rust_aten::ops;
use torch2rust_c10::MemoryFormat;
use torch2rust_parity::{
    Suite, Tolerance,
    tensors::{assert_close, tensor},
};

#[test]
fn slow_conv2d_padding_origin_and_adjoint() {
    torch2rust_cpu::register();
    let suite = Suite::load("slow_conv2d_padding");
    assert_eq!(suite.cases.len(), 42);
    for case in suite.cases {
        let pair = |key: &str| [0, 1].map(|i: usize| case.args[key][i].as_i64().unwrap());
        let (padding, stride) = (pair("padding"), pair("stride"));
        let format = if case.args["channels_last"] == true {
            MemoryFormat::ChannelsLast
        } else {
            MemoryFormat::Contiguous
        };
        let image = |data| ops::contiguous::call(&tensor(data), format).unwrap();
        let x = image(&case.inputs["x"]);
        let w = image(&case.inputs["w"]);
        let b = tensor(&case.inputs["b"]);
        let y =
            ops::_slow_conv2d_forward::call(&x, &w, &[2, 2], Some(&b), &stride, &padding).unwrap();
        let dy = image(&case.outputs[1]);
        let (dx, dw, db) =
            ops::_slow_conv2d_backward::call(&dy, &x, &w, &[2, 2], &stride, &padding, [true; 3])
                .unwrap();
        for (index, actual) in [(0, y), (2, dx.unwrap()), (3, dw.unwrap()), (4, db.unwrap())] {
            let expected = &case.outputs[index];
            assert_close(
                &format!("{} output {index}", case.name),
                &actual,
                expected,
                Tolerance::cpu(&expected.dtype),
            );
        }
    }
}
