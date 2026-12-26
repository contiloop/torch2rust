// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported torch/nn/modules/padding.py

//! Padding pairs run from the last dimension toward the first.

use super::python_float;
use super::utils::python_tuple;
use crate::{
    Forward, Module, Size,
    functional::{PadOpts, try_pad_opts},
};
use torch2rust_aten::Tensor;
use torch2rust_c10::Result;

macro_rules! padding {
    ($name:ident, $n:literal, $mode:literal $(, $value:ident, $show:literal)?) => {
        #[derive(Debug, Module)]
        #[module(extra_repr)]
        pub struct $name {
            pub padding: [i64; $n],
            $(pub $value: f64,)?
        }

        impl $name {
            fn extra_repr(&self) -> String {
                let padding = python_tuple(&self.padding);
                $(if $show {
                    return format!("padding={padding}, value={}", python_float(self.$value));
                })?
                padding
            }
        }

        impl Forward<&Tensor> for $name {
            type Output = Tensor;
            fn try_forward(&self, input: &Tensor) -> Result<Tensor> {
                if $mode == "circular" {
                    let low = $n / 2 + 1;
                    let high = low + 1;
                    torch2rust_c10::torch_check_value!(
                        (low..=high).contains(&input.dim()),
                        "expected {low}D or {high}D input (got {}D input)", input.dim()
                    );
                }
                let value = padding!(@value self $(, $value)?);
                try_pad_opts(input, &self.padding[..], PadOpts {mode: $mode, value})
            }
        }
    };
    (@value $this:ident, $value:ident) => { Some($this.$value) };
    (@value $this:ident) => { None };
}

macro_rules! dimensions {
    ($n:literal, $constant:ident, $zero:ident, $reflect:ident, $replicate:ident, $circular:ident) => {
        padding!($constant, $n, "constant", value, true);
        padding!($zero, $n, "constant", value, false);
        padding!($reflect, $n, "reflect");
        padding!($replicate, $n, "replicate");
        padding!($circular, $n, "circular");

        impl $constant {
            pub fn new(padding: impl Into<Size<$n>>, value: f64) -> Self {
                Self { padding: padding.into().each(), value }
            }
        }
        dimensions!(@new $n, $zero, value: 0.0);
        dimensions!(@new $n, $reflect);
        dimensions!(@new $n, $replicate);
        dimensions!(@new $n, $circular);
    };
    (@new $n:literal, $name:ident $(, $field:ident: $value:expr)?) => {
        impl $name {
            pub fn new(padding: impl Into<Size<$n>>) -> Self {
                Self {padding: padding.into().each(), $($field: $value)?}
            }
        }
    };
}

dimensions!(2, ConstantPad1d, ZeroPad1d, ReflectionPad1d, ReplicationPad1d, CircularPad1d);
dimensions!(4, ConstantPad2d, ZeroPad2d, ReflectionPad2d, ReplicationPad2d, CircularPad2d);
dimensions!(6, ConstantPad3d, ZeroPad3d, ReflectionPad3d, ReplicationPad3d, CircularPad3d);
