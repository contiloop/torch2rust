// SPDX-License-Identifier: BSD-3-Clause

//! The comparison of random numbers in `torch2rust-aten`, with the kernels of this crate.

#[path = "../../torch2rust-aten/tests/random.rs"]
mod random;

fn register_backend() {
    torch2rust_cpu::register();
}

/// Numbers come in blocks, and a tensor with gaps takes another way than one without. Both have to
/// use the same numbers and leave the generator in the same state.
#[test]
fn gaps_do_not_change_the_numbers() {
    use torch2rust_aten::{make_generator, ops};
    use torch2rust_c10::{DeviceType, ScalarType};

    register_backend();
    let draw = |dtype: ScalarType, has_gaps: bool| {
        let generator = make_generator(DeviceType::CPU.into()).unwrap();
        generator.lock().set_current_seed(3);
        let generator = Some(&generator);
        let whole = ops::zeros::call(&[5, 1200], Some(dtype), None, None, None).unwrap();
        let step = if has_gaps { 2 } else { 1 };
        let x = ops::slice::call(&whole, 1, None, Some(600 * step), step).unwrap();
        let x = if has_gaps { x } else { x.contiguous() };
        ops::uniform_::call(&x, -1.0, 2.0, generator).unwrap();
        let uniform = x.to(ScalarType::Double).contiguous().to_vec::<f64>();
        ops::bernoulli__float::call(&x, 0.3, generator).unwrap();
        let bernoulli = x.to(ScalarType::Double).contiguous().to_vec::<f64>();
        ops::uniform_::call(&x, 0.0, 1.0, generator).unwrap();
        (uniform, bernoulli, x.to(ScalarType::Double).contiguous().to_vec::<f64>())
    };
    for dtype in [ScalarType::Float, ScalarType::Double] {
        assert!(draw(dtype, false) == draw(dtype, true), "{dtype}");
    }
}
