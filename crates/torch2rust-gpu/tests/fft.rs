// SPDX-License-Identifier: BSD-3-Clause

mod common;

use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::DeviceType;

#[test]
fn real_fft_roundtrip_on_device() {
    let Some(device) = common::gpu() else { return };
    for n in [1, 2, 3, 4, 5, 8, 12, 17, 1009] {
        let data: Vec<f32> = (0..2 * n).map(|i| (i as f32 * 0.3).sin()).collect();
        let x = Tensor::from_slice(&data, [n, 2]).to(device).t();
        let spectrum = ops::_fft_r2c::call(&x, &[0, 1], 1, true).unwrap();
        assert_eq!(spectrum.device(), device);
        let inverse = ops::_fft_c2r::call(&spectrum, &[0, 1], 1, n).unwrap();
        assert_eq!(inverse.device(), device);
        let actual = inverse.t().to(torch2rust_c10::Device::from(DeviceType::CPU)).to_vec::<f32>();
        for (i, (&a, &b)) in actual.iter().zip(&data).enumerate() {
            assert!((a - b).abs() <= 1e-4, "n={n} i={i} actual={a} expected={b}");
        }
    }
}
