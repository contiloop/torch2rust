// SPDX-License-Identifier: BSD-3-Clause

//! `torch.nn.init`, which fills parameters with their first values, and `torch.nn.utils`.

use crate::binding::{Binding, Object, binding};
use crate::exceptions::OrRaise;
use crate::nn::settings::{Optional, default_of};
use crate::utils::python_arg_parser::PythonArgs;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use torch2rust::Generator;
use torch2rust::nn::init::{
    self, DiracOpts, FanMode, KaimingOpts, Nonlinearity, NormalOpts, OrthogonalOpts, SparseOpts,
    TruncNormalOpts, UniformOpts, XavierOpts,
};

/// Every function returns the tensor that it has changed.
macro_rules! initializers {
    ($($name:ident: $function:ident($opts:ident { $($field:ident: $ty:ty),* });)*) => { $(
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let tensor = r.tensor(0)?;
            let defaults = $opts::default();
            let mut place = 1;
            $(
                let text: $ty = Optional::read(r, place, defaults.$field.into_setting())?;
                let $field = FromSetting::from_setting(text)?;
                place += 1;
            )*
            let generator: Option<Generator> = r.get(place)?;
            r.call(|| init::$function(&tensor, $opts { $($field,)* generator: generator.as_ref() }))
        }
    )* };
}

/// An option as Python writes it, which is a text for those with names.
trait IntoSetting<T> {
    fn into_setting(self) -> T;
}

trait FromSetting<T>: Sized {
    fn from_setting(setting: T) -> PyResult<Self>;
}

impl IntoSetting<f64> for f64 {
    fn into_setting(self) -> f64 {
        self
    }
}

impl FromSetting<f64> for f64 {
    fn from_setting(setting: f64) -> PyResult<f64> {
        Ok(setting)
    }
}

macro_rules! names {
    ($($ty:ty)*) => { $(
        impl IntoSetting<String> for $ty {
            fn into_setting(self) -> String {
                self.to_string()
            }
        }

        impl FromSetting<String> for $ty {
            fn from_setting(setting: String) -> PyResult<$ty> {
                setting.parse().or_raise()
            }
        }
    )* };
}

names! { FanMode Nonlinearity }

initializers! {
    uniform_: try_uniform__opts(UniformOpts { a: f64, b: f64 });
    normal_: try_normal__opts(NormalOpts { mean: f64, std: f64 });
    orthogonal_: try_orthogonal__opts(OrthogonalOpts { gain: f64 });
    xavier_uniform_: try_xavier_uniform__opts(XavierOpts { gain: f64 });
    xavier_normal_: try_xavier_normal__opts(XavierOpts { gain: f64 });
    kaiming_uniform_: try_kaiming_uniform__opts(
        KaimingOpts { a: f64, mode: String, nonlinearity: String }
    );
    kaiming_normal_: try_kaiming_normal__opts(
        KaimingOpts { a: f64, mode: String, nonlinearity: String }
    );

}

fn signature(name: &str, options: &[(&str, String)]) -> String {
    let options: Vec<String> =
        options.iter().map(|(name, default)| format!("PyObject* {name}={default}")).collect();
    format!("{name}(Tensor tensor, {}, Generator? generator=None)", options.join(", "))
}

fn uniform_signature() -> String {
    let opts = UniformOpts::default();
    signature("uniform_", &[("a", default_of(opts.a)), ("b", default_of(opts.b))])
}

fn normal_signature() -> String {
    let opts = NormalOpts::default();
    signature("normal_", &[("mean", default_of(opts.mean)), ("std", default_of(opts.std))])
}

fn xavier_signature(name: &str) -> String {
    signature(name, &[("gain", default_of(XavierOpts::default().gain))])
}

fn kaiming_signature(name: &str) -> String {
    let opts = KaimingOpts::default();
    let (mode, nonlinearity) = (opts.mode.to_string(), opts.nonlinearity.to_string());
    let options = [
        ("a", default_of(opts.a)),
        ("mode", default_of(mode)),
        ("nonlinearity", default_of(nonlinearity)),
    ];
    signature(name, &options)
}

fn constant_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (tensor, val) = (r.tensor(0)?, r.get(1)?);
    r.call(|| init::try_constant_(&tensor, val))
}

fn ones_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.tensor(0)?;
    r.call(|| init::try_ones_(&tensor))
}

fn zeros_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.tensor(0)?;
    r.call(|| init::try_zeros_(&tensor))
}

fn eye_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.tensor(0)?;
    r.call(|| init::try_eye_(&tensor))
}

fn dirac_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.tensor(0)?;
    let groups: i64 = Optional::read(r, 1, DiracOpts::default().groups)?;
    if groups == 0 && (3..=5).contains(&tensor.dim()) {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
    }
    r.call(|| init::try_dirac__opts(&tensor, DiracOpts { groups }))
}

fn sparse_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.tensor(0)?;
    let sparsity: f64 = r.get(1)?;
    let std: f64 = Optional::read(r, 2, SparseOpts::default().std)?;
    let generator: Option<Generator> = r.get(3)?;
    r.call(|| {
        init::try_sparse__opts(&tensor, sparsity, SparseOpts { std, generator: generator.as_ref() })
    })
}

fn trunc_normal_<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.tensor(0)?;
    let defaults = TruncNormalOpts::default();
    let mean = Optional::read(r, 1, defaults.mean)?;
    let std = Optional::read(r, 2, defaults.std)?;
    let a = Optional::read(r, 3, defaults.a)?;
    let b = Optional::read(r, 4, defaults.b)?;
    let generator: Option<Generator> = r.get(5)?;
    if std == 0.0 && !tensor.is_meta() {
        return Err(pyo3::exceptions::PyZeroDivisionError::new_err("division by zero"));
    }
    r.call(|| {
        init::try_trunc_normal__opts(
            &tensor,
            TruncNormalOpts { mean, std, a, b, generator: generator.as_ref() },
        )
    })
}

fn trunc_normal_signature() -> String {
    let opts = TruncNormalOpts::default();
    signature(
        "trunc_normal_",
        &[
            ("mean", default_of(opts.mean)),
            ("std", default_of(opts.std)),
            ("a", default_of(opts.a)),
            ("b", default_of(opts.b)),
        ],
    )
}

fn calculate_gain<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let nonlinearity: Nonlinearity = r.text(0)?.parse().or_raise()?;
    let param: Option<f64> = Optional::read(r, 1, None)?;
    r.call(|| Ok(init::calculate_gain(nonlinearity, param)))
}

fn calculate_fan_in_and_fan_out<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let tensor = r.tensor(0)?;
    r.call(|| init::calculate_fan_in_and_fan_out(&tensor))
}

fn bindings() -> Vec<&'static Binding> {
    vec![
        binding!(
            Torch,
            c"uniform_",
            uniform_signature,
            uniform_,
            "Fills the tensor from a uniform distribution between `a` and `b`."
        ),
        binding!(
            Torch,
            c"normal_",
            normal_signature,
            normal_,
            "Fills the tensor from a normal distribution."
        ),
        binding!(
            Torch,
            c"orthogonal_",
            || xavier_signature("orthogonal_"),
            orthogonal_,
            "Fills a tensor with a scaled semi-orthogonal matrix."
        ),
        binding!(
            Torch,
            c"xavier_uniform_",
            || xavier_signature("xavier_uniform_"),
            xavier_uniform_,
            "Fills the tensor from a uniform distribution whose width fits the number of inputs and outputs \
             (Glorot and Bengio, 2010)."
        ),
        binding!(
            Torch,
            c"xavier_normal_",
            || xavier_signature("xavier_normal_"),
            xavier_normal_,
            "Fills the tensor from a normal distribution whose width fits the number of inputs and outputs \
             (Glorot and Bengio, 2010)."
        ),
        binding!(
            Torch,
            c"kaiming_uniform_",
            || kaiming_signature("kaiming_uniform_"),
            kaiming_uniform_,
            "Fills the tensor from a uniform distribution whose width fits the number of inputs, for layers \
             before a `relu` (He et al., 2015)."
        ),
        binding!(
            Torch,
            c"kaiming_normal_",
            || kaiming_signature("kaiming_normal_"),
            kaiming_normal_,
            "Fills the tensor from a normal distribution whose width fits the number of inputs, for layers \
             before a `relu` (He et al., 2015)."
        ),
        binding!(
            Torch,
            c"constant_",
            ["constant_(Tensor tensor, double val)"],
            constant_,
            "Fills the tensor with a number."
        ),
        binding!(Torch, c"ones_", ["ones_(Tensor tensor)"], ones_, "Fills the tensor with ones."),
        binding!(
            Torch,
            c"zeros_",
            ["zeros_(Tensor tensor)"],
            zeros_,
            "Fills the tensor with zeros."
        ),
        binding!(
            Torch,
            c"eye_",
            ["eye_(Tensor tensor)"],
            eye_,
            "Fills the 2-dimensional tensor with the identity matrix."
        ),
        binding!(
            Torch,
            c"dirac_",
            ["dirac_(Tensor tensor, int64_t groups=1)"],
            dirac_,
            "Fills the 3-, 4-, or 5-dimensional tensor with the Dirac delta function."
        ),
        binding!(
            Torch,
            c"sparse_",
            ["sparse_(Tensor tensor, double sparsity, double std=0.01, Generator? generator=None)"],
            sparse_,
            "Fills the 2-dimensional tensor as a sparse matrix."
        ),
        binding!(
            Torch,
            c"trunc_normal_",
            trunc_normal_signature,
            trunc_normal_,
            "Fills the tensor from a truncated normal distribution."
        ),
        binding!(
            Torch,
            c"calculate_gain",
            ["calculate_gain(PyObject* nonlinearity, PyObject* param=None)"],
            calculate_gain,
            "The factor for the first weights of a layer before this function."
        ),
        binding!(
            Torch,
            c"_calculate_fan_in_and_fan_out",
            ["_calculate_fan_in_and_fan_out(Tensor tensor)"],
            calculate_fan_in_and_fan_out
        ),
    ]
}

pub fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let functions = crate::add_module(module, "_nn_init")?;
    super::clip_grad::init(&functions)?;
    for binding in bindings() {
        let function = binding.function(module.py(), "torch2rust.nn.init")?;
        functions.add(binding.name(), function)?;
    }
    Ok(())
}
