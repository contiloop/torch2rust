// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/_tensor_str.py (missing: sparse, quantized, nested, named and functorch tensors, forward gradients)

//! What `print` shows of a tensor.

use crate::core::variable_hooks_interface::{get_variable_hooks, has_variable_hooks};
use crate::{Tensor, ops};
use parking_lot::RwLock;
use std::fmt;
use torch2rust_c10::{
    AutoGradMode, DeviceType, Result, Scalar, ScalarType, get_default_dtype, get_default_complex_dtype,
};

/// How tensors are printed. The defaults are those of PyTorch.
///
/// ```
/// use torch2rust_aten::{PrintOpts, get_printoptions, set_printoptions};
///
/// set_printoptions(PrintOpts { precision: 2, ..get_printoptions() });
/// # set_printoptions(PrintOpts::default());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrintOpts {
    /// Digits after the decimal point.
    pub precision: usize,
    /// A tensor with more elements is shown with its first and last ones only.
    pub threshold: f64,
    /// How many elements of each dimension are shown at the beginning and at the end then.
    pub edgeitems: usize,
    /// Characters per line.
    pub linewidth: usize,
    /// Whether numbers have an exponent. By default the numbers decide.
    pub sci_mode: Option<bool>,
}

impl PrintOpts {
    const DEFAULT: PrintOpts =
        PrintOpts { precision: 4, threshold: 1000.0, edgeitems: 3, linewidth: 80, sci_mode: None };
}

impl Default for PrintOpts {
    fn default() -> PrintOpts {
        PrintOpts::DEFAULT
    }
}

static PRINT_OPTS: RwLock<PrintOpts> = RwLock::new(PrintOpts::DEFAULT);

/// Changes how tensors are printed, for the whole program.
pub fn set_printoptions(opts: PrintOpts) {
    *PRINT_OPTS.write() = opts;
}

pub fn get_printoptions() -> PrintOpts {
    *PRINT_OPTS.read()
}

/// The elements that are shown, in row-major order.
enum Values {
    Floating(Vec<f64>),
    Integral(Vec<Scalar>),
}

/// Writes a number as Python does, with a sign and two digits in the exponent.
fn scientific(value: f64, precision: usize) -> String {
    let text = format!("{value:.precision$e}");
    let Some((digits, exponent)) = text.split_once('e') else { return special(value) };
    let (sign, exponent) = match exponent.strip_prefix('-') {
        Some(exponent) => ('-', exponent),
        None => ('+', exponent),
    };
    format!("{digits}e{sign}{exponent:0>2}")
}

fn special(value: f64) -> String {
    if value.is_nan() { "nan".to_owned() } else { format!("{value}") }
}

fn fixed(value: f64, precision: usize) -> String {
    if value.is_finite() { format!("{value:.precision$}") } else { special(value) }
}

fn integral(value: Scalar) -> String {
    match value {
        Scalar::Bool(true) => "True".to_owned(),
        Scalar::Bool(false) => "False".to_owned(),
        Scalar::Long(value) => value.to_string(),
        Scalar::UInt64(value) => value.to_string(),
        Scalar::Double(value) => value.to_string(),
        Scalar::ComplexDouble(value) => format!("{}+{}j", value.re, value.im),
    }
}

/// Writes all numbers of a tensor in the same way and width.
struct Formatter {
    int_mode: bool,
    sci_mode: bool,
    max_width: usize,
    precision: usize,
}

impl Formatter {
    fn new(values: &Values, is_single: bool, opts: &PrintOpts) -> Formatter {
        let precision = opts.precision;
        let mut result = Formatter { int_mode: true, sci_mode: false, max_width: 1, precision };
        let widest = |texts: &mut dyn Iterator<Item = String>| texts.map(|t| t.len()).max();
        let values = match values {
            Values::Integral(values) => {
                let width = widest(&mut values.iter().map(|value| integral(*value)));
                result.max_width = width.unwrap_or(1).max(1);
                return result;
            }
            Values::Floating(values) => values.iter().copied(),
        };
        let finite: Vec<f64> = values.filter(|value| value.is_finite() && *value != 0.0).collect();
        if finite.is_empty() {
            return result;
        }
        let smallest = finite.iter().map(|value| value.abs()).fold(f64::INFINITY, f64::min);
        let largest = finite.iter().map(|value| value.abs()).fold(0.0, f64::max);
        result.int_mode = finite.iter().all(|value| *value == value.ceil());
        // The GPU of a Mac has no numbers of 64 bits.
        let ratio = if is_single {
            f64::from(largest as f32 / smallest as f32)
        } else {
            largest / smallest
        };
        let is_wide = ratio > 1000.0 || largest > 1.0e8 || smallest < 1.0e-4;
        result.sci_mode = opts.sci_mode.unwrap_or(is_wide);
        let width = match (result.sci_mode, result.int_mode) {
            (true, _) => widest(&mut finite.iter().map(|value| scientific(*value, precision))),
            // The point follows the number.
            (false, true) => widest(&mut finite.iter().map(|value| fixed(*value, 0) + ".")),
            (false, false) => widest(&mut finite.iter().map(|value| fixed(*value, precision))),
        };
        result.max_width = width.unwrap_or(1).max(1);
        result
    }

    fn format(&self, values: &Values, i: usize) -> String {
        let text = match values {
            Values::Integral(values) => integral(values[i]),
            Values::Floating(values) => {
                let value = values[i];
                match (self.sci_mode, self.int_mode) {
                    (true, _) => scientific(value, self.precision),
                    (false, true) if value.is_finite() => fixed(value, 0) + ".",
                    (false, true) => special(value),
                    (false, false) => fixed(value, self.precision),
                }
            }
        };
        format!("{text:>width$}", width = self.max_width)
    }
}

/// The elements to show and how to arrange them.
struct Contents {
    values: Values,
    /// For each dimension the number of elements that are shown, and whether some are left out in the
    /// middle.
    dims: Vec<(usize, bool)>,
    formatter: Formatter,
    imag: Option<(Values, Formatter)>,
    opts: PrintOpts,
}

impl Contents {
    fn new(tensor: &Tensor, opts: PrintOpts) -> Result<Contents> {
        let summarize = tensor.numel() as f64 > opts.threshold;
        let mut shown = tensor.shallow_clone();
        let mut dims = Vec::new();
        for (dim, size) in tensor.sizes().into_iter().enumerate() {
            let edge = opts.edgeitems as i64;
            let is_cut = summarize && size > 2 * edge;
            if is_cut {
                let parts = [
                    ops::narrow::call(&shown, dim as i64, 0, edge)?,
                    ops::narrow::call(&shown, dim as i64, size - edge, edge)?,
                ];
                shown = ops::cat::call(&parts, dim as i64)?;
            }
            dims.push((shown.sizes()[dim] as usize, is_cut));
        }
        let shown = shown.try_cpu()?;
        let mut imag = None;
        let values = if tensor.is_complex() {
            let parts = |x: Tensor| -> Result<Values> {
                Ok(Values::Floating(x.try_to(ScalarType::Double)?.try_to_vec::<f64>()?))
            };
            let y = parts(ops::imag::call(&shown)?)?;
            let fmt = Formatter::new(&y, false, &opts);
            imag = Some((y, fmt));
            parts(ops::real::call(&shown)?)?
        } else if tensor.is_floating_point() {
            Values::Floating(shown.try_to(ScalarType::Double)?.try_to_vec::<f64>()?)
        } else if tensor.dtype() == ScalarType::Bool {
            Values::Integral(shown.try_to_vec::<bool>()?.into_iter().map(Scalar::Bool).collect())
        } else {
            let values = shown.try_to(ScalarType::Long)?.try_to_vec::<i64>()?;
            let is_unsigned = tensor.dtype() == ScalarType::UInt64;
            let number =
                |value| if is_unsigned { (value as u64).into() } else { Scalar::Long(value) };
            Values::Integral(values.into_iter().map(number).collect())
        };
        let formatter = Formatter::new(&values, tensor.is_mps(), &opts);
        Ok(Contents { values, dims, formatter, imag, opts })
    }

    fn element(&self, index: usize) -> String {
        let real = self.formatter.format(&self.values, index);
        let Some((values, fmt)) = &self.imag else { return real };
        let imag = fmt.format(values, index);
        let imag = imag.trim_start();
        let sign = if imag.starts_with(['-', '+']) { "" } else { "+" };
        format!("{real}{sign}{imag}j")
    }

    /// Writes the part that begins at `start` in dimension `dim`.
    fn write(&self, dim: usize, start: usize, indent: usize) -> String {
        let Some(&(size, is_cut)) = self.dims.get(dim) else {
            return self.element(start);
        };
        let rest = &self.dims[dim + 1..];
        if rest.is_empty() {
            return self.write_vector(size, is_cut, start, indent);
        }
        let step: usize = rest.iter().map(|(size, _)| size).product();
        let mut slices: Vec<String> =
            (0..size).map(|i| self.write(dim + 1, start + i * step, indent + 1)).collect();
        if is_cut {
            slices.insert(size / 2, "...".to_owned());
        }
        let separator = format!(",{}{}", "\n".repeat(rest.len()), " ".repeat(indent + 1));
        format!("[{}]", slices.join(&separator))
    }

    fn write_vector(&self, size: usize, is_cut: bool, start: usize, indent: usize) -> String {
        let width = self.opts.linewidth.saturating_sub(indent);
        let extra = self.imag.as_ref().map_or(0, |(_, fmt)| fmt.max_width + 1);
        let per_line = (width / (self.formatter.max_width + 2 + extra)).max(1);
        let mut data: Vec<String> =
            (start..start + size).map(|i| self.element(i)).collect();
        if is_cut {
            let dots = if self.opts.edgeitems == 0 { "..." } else { " ..." };
            data.insert(size / 2, dots.to_owned());
        }
        let lines: Vec<String> = data.chunks(per_line).map(|line| line.join(", ")).collect();
        format!("[{}]", lines.join(&format!(",\n{}", " ".repeat(indent + 1))))
    }
}

/// `(2, 3)` or `(2,)`.
fn tuple(sizes: &[i64]) -> String {
    let items: Vec<String> = sizes.iter().map(i64::to_string).collect();
    format!("({}{})", items.join(", "), if items.len() == 1 { "," } else { "" })
}

/// Appends what follows the elements, and starts a new line where the text gets too long.
fn add_suffixes(text: String, suffixes: &[String], indent: usize, linewidth: usize) -> String {
    let mut last_line_len = text.len() - text.rfind('\n').map_or(0, |i| i + 1) + 2;
    let mut result = text;
    for suffix in suffixes {
        if last_line_len + suffix.len() + 2 > linewidth {
            result += &format!(",\n{}{suffix}", " ".repeat(indent));
            last_line_len = indent + suffix.len();
        } else {
            result += &format!(", {suffix}");
            last_line_len += suffix.len() + 2;
        }
    }
    result + ")"
}

/// The text that Python shows for a tensor (`_str`). `class` is the name in front of the parenthesis, and
/// `contents` replaces the elements.
pub fn tensor_str(tensor: &Tensor, class: &str, contents: Option<&str>) -> Result<String> {
    let _no_grad = AutoGradMode::new(false);
    let opts = get_printoptions();
    let indent = class.len() + 1;
    let dtype = tensor.dtype();
    let mut suffixes = Vec::new();
    if tensor.device().device_type() != DeviceType::CPU {
        suffixes.push(format!("device='{}'", tensor.device()));
    }
    let size = || format!("size={}", tuple(&tensor.sizes()));
    let is_default = dtype == get_default_dtype() || dtype == get_default_complex_dtype();
    let dtype_suffix = format!("dtype=torch.{}", dtype.name());
    let own_contents = if tensor.is_meta() || tensor.numel() == 0 {
        if tensor.is_meta() || tensor.dim() != 1 {
            suffixes.push(size());
        }
        // Without elements, nothing shows that they would be integers.
        if !is_default {
            suffixes.push(dtype_suffix);
        }
        if tensor.is_meta() { "..." } else { "[]" }.to_owned()
    } else {
        if opts.edgeitems == 0 {
            suffixes.push(size());
        }
        if !(is_default || matches!(dtype, ScalarType::Long | ScalarType::Bool)) {
            suffixes.push(dtype_suffix);
        }
        match contents {
            Some(_) => String::new(),
            None => Contents::new(&ops::detach::call(tensor)?, opts)?.write(0, 0, indent),
        }
    };
    let grad_fn = match has_variable_hooks() {
        // A view that was changed in a forbidden way has no function that can be named.
        true => get_variable_hooks()?.grad_fn_name(tensor).unwrap_or(Some("Invalid")),
        false => None,
    };
    if let Some(name) = grad_fn {
        suffixes.push(format!("grad_fn=<{name}>"));
    } else if tensor.requires_grad() {
        suffixes.push("requires_grad=True".to_owned());
    }
    let text = format!("{class}({}", contents.unwrap_or(&own_contents));
    Ok(add_suffixes(text, &suffixes, indent, opts.linewidth))
}

/// Shows what `print` shows in Python.
///
/// This reads the elements, so it waits for the device and must not be called while they are locked. A
/// tensor whose elements cannot be read is shown with the error in their place.
impl fmt::Display for Tensor {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match tensor_str(self, "tensor", None) {
            Ok(text) => f.write_str(&text),
            Err(error) => write!(f, "tensor(<{error}>)"),
        }
    }
}
