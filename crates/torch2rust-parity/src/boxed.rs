// SPDX-License-Identifier: BSD-3-Clause

//! Calls operators by their name with arguments from JSON, as the parity suites describe them.

use serde_json::Value;
use std::cell::RefCell;
use std::collections::HashMap;
use std::str::FromStr;
use torch2rust_aten::{Generator, Tensor, ops};
use torch2rust_c10::{
    Device, DimVector, Element, Layout, MemoryFormat, Result, Scalar, ScalarType,
};

include!(concat!(env!("OUT_DIR"), "/boxed.rs"));

/// A result of an operator.
#[derive(Debug)]
pub enum IValue {
    None,
    Tensor(Tensor),
    Scalar(Scalar),
}

/// Gets a new tensor with the name of its argument and returns what the operator is called with. The
/// tensors in a list are named `tensors.0`, `tensors.1` and so on.
type Prepare<'a> = dyn Fn(&str, Tensor) -> Result<Tensor> + 'a;

pub struct Arguments<'a> {
    json: &'a serde_json::Map<String, Value>,
    /// The device for the tensors, because the description does not name it.
    device: Device,
    /// Every tensor that was made, with the name of its argument.
    pub tensors: RefCell<Vec<(String, Tensor)>>,
    prepare: Option<&'a Prepare<'a>>,
    variables: Option<&'a HashMap<String, Tensor>>,
}

impl<'a> Arguments<'a> {
    pub fn new(json: &'a Value, device: Device) -> Arguments<'a> {
        let json = json.as_object().expect("the arguments have names");
        Arguments { json, device, tensors: RefCell::default(), prepare: None, variables: None }
    }

    /// Calls the function with each tensor that is made.
    #[must_use]
    pub fn with_prepare(self, prepare: &'a Prepare<'a>) -> Arguments<'a> {
        Arguments { prepare: Some(prepare), ..self }
    }

    /// Lets an argument `"$x"` stand for the variable `x`.
    #[must_use]
    pub fn with_variables(self, variables: &'a HashMap<String, Tensor>) -> Arguments<'a> {
        Arguments { variables: Some(variables), ..self }
    }

    pub fn get<T: FromJson>(&self, name: &str) -> Result<T> {
        Ok(self.find(name)?.unwrap_or_else(|| panic!("the argument {name} is missing")))
    }

    /// `None` if the call does not name the argument, which then has its default.
    pub fn find<T: FromJson>(&self, name: &str) -> Result<Option<T>> {
        self.json.get(name).map(|value| T::from_json(value, name, self)).transpose()
    }
}

pub trait FromJson: Sized {
    fn from_json(value: &Value, name: &str, arguments: &Arguments) -> Result<Self>;
}

impl<T: FromJson> FromJson for Option<T> {
    fn from_json(value: &Value, name: &str, arguments: &Arguments) -> Result<Self> {
        if value.is_null() { Ok(None) } else { T::from_json(value, name, arguments).map(Some) }
    }
}

fn list(value: &Value) -> &[Value] {
    value.as_array().unwrap_or_else(|| panic!("{value} is no list"))
}

fn items<T: FromJson>(value: &Value, name: &str, arguments: &Arguments) -> Result<Vec<T>> {
    let item = |(i, item)| T::from_json(item, &format!("{name}.{i}"), arguments);
    list(value).iter().enumerate().map(item).collect()
}

impl FromJson for Vec<f64> {
    fn from_json(value: &Value, name: &str, arguments: &Arguments) -> Result<Self> {
        items(value, name, arguments)
    }
}

impl FromJson for Vec<Tensor> {
    fn from_json(value: &Value, name: &str, arguments: &Arguments) -> Result<Self> {
        items(value, name, arguments)
    }
}

impl FromJson for Vec<Option<Tensor>> {
    fn from_json(value: &Value, name: &str, arguments: &Arguments) -> Result<Self> {
        items(value, name, arguments)
    }
}

impl FromJson for Vec<Scalar> {
    fn from_json(value: &Value, name: &str, arguments: &Arguments) -> Result<Self> {
        items(value, name, arguments)
    }
}

impl FromJson for DimVector {
    fn from_json(value: &Value, _name: &str, _arguments: &Arguments) -> Result<Self> {
        Ok(list(value).iter().map(|item| item.as_i64().expect("an integer")).collect())
    }
}

impl FromJson for i64 {
    fn from_json(value: &Value, _name: &str, _arguments: &Arguments) -> Result<Self> {
        Ok(value.as_i64().unwrap_or_else(|| panic!("{value} is no integer")))
    }
}

impl FromJson for f64 {
    fn from_json(value: &Value, _name: &str, _arguments: &Arguments) -> Result<Self> {
        Ok(value.as_f64().unwrap_or_else(|| panic!("{value} is no number")))
    }
}

impl FromJson for bool {
    fn from_json(value: &Value, _name: &str, _arguments: &Arguments) -> Result<Self> {
        Ok(value.as_bool().unwrap_or_else(|| panic!("{value} is no boolean")))
    }
}

impl<const N: usize> FromJson for [bool; N] {
    fn from_json(value: &Value, _name: &str, _arguments: &Arguments) -> Result<Self> {
        Ok(std::array::from_fn(|i| list(value)[i].as_bool().expect("a boolean")))
    }
}

impl FromJson for Scalar {
    fn from_json(value: &Value, _name: &str, _arguments: &Arguments) -> Result<Self> {
        Ok(match value {
            Value::Bool(value) => Scalar::Bool(*value),
            // JSON has no word for it, so Python writes a name.
            Value::String(text) => Scalar::Double(text.parse().expect("an infinity")),
            _ => match value.as_i64() {
                Some(value) => Scalar::Long(value),
                None => value
                    .as_u64()
                    .map(Scalar::from)
                    .unwrap_or_else(|| Scalar::Double(value.as_f64().expect("a number"))),
            },
        })
    }
}

impl FromJson for String {
    fn from_json(value: &Value, _name: &str, _arguments: &Arguments) -> Result<Self> {
        Ok(value.as_str().unwrap_or_else(|| panic!("{value} is no text")).to_owned())
    }
}

/// `{"dtype": "float32"}` and the like.
fn named<'v>(value: &'v Value, kind: &str) -> &'v str {
    value[kind].as_str().unwrap_or_else(|| panic!("{value} is no {kind}"))
}

impl FromJson for ScalarType {
    fn from_json(value: &Value, _name: &str, _arguments: &Arguments) -> Result<Self> {
        Ok(ScalarType::from_name(named(value, "dtype")).expect("a known type"))
    }
}

impl FromJson for Device {
    fn from_json(value: &Value, _name: &str, _arguments: &Arguments) -> Result<Self> {
        Device::from_str(named(value, "device"))
    }
}

impl FromJson for MemoryFormat {
    fn from_json(value: &Value, _name: &str, _arguments: &Arguments) -> Result<Self> {
        Ok(match named(value, "format") {
            "contiguous_format" => MemoryFormat::Contiguous,
            "preserve_format" => MemoryFormat::Preserve,
            "channels_last" => MemoryFormat::ChannelsLast,
            other => panic!("unknown memory format {other}"),
        })
    }
}

impl FromJson for Layout {
    fn from_json(value: &Value, name: &str, _arguments: &Arguments) -> Result<Self> {
        panic!("no suite gives a layout, but {name} is {value}")
    }
}

/// `{"generator": 7}`, a new one with this seed.
impl FromJson for Generator {
    fn from_json(value: &Value, _name: &str, _arguments: &Arguments) -> Result<Self> {
        let seed = value["generator"].as_u64().unwrap_or_else(|| panic!("{value} has no seed"));
        Ok(Generator::new().manual_seed(seed))
    }
}

fn dims(value: &Value) -> Vec<i64> {
    list(value).iter().map(|item| item.as_i64().expect("an integer")).collect()
}

/// The element `i` of a storage without values (`pattern` in the suite).
pub fn pattern(i: usize, dtype: ScalarType, period: usize) -> Scalar {
    let base = ((i * 37 + 11) % period) as i64;
    let half = (period / 2) as i64;
    match dtype {
        ScalarType::Bool => Scalar::Bool(base % 2 == 0),
        ScalarType::Byte => Scalar::Long(base % 256),
        dtype if dtype.is_integral_type(false) || dtype.is_complex_type() => {
            Scalar::Long(base - half)
        }
        _ => Scalar::Double((base - half) as f64 / (half as f64 / 2.0)),
    }
}

/// Makes a tensor as `make` in the suite does.
impl FromJson for Tensor {
    fn from_json(value: &Value, name: &str, arguments: &Arguments) -> Result<Self> {
        fn storage<T: Element>(values: &[Scalar]) -> Tensor {
            let values: Vec<T> = values.iter().map(|value| T::from_scalar(*value)).collect();
            Tensor::from_slice(&values, [values.len() as i64])
        }
        if let Some(variable) = value.as_str() {
            let variables = arguments.variables.expect("the test has variables");
            return Ok(variables[variable.trim_start_matches('$')].shallow_clone());
        }
        let dtype = ScalarType::from_name(value["dtype"].as_str().expect("a type")).unwrap();
        let (size, stride) = (dims(&value["size"]), dims(&value["stride"]));
        let offset = value["offset"].as_i64().expect("an offset");
        if let Some(owner) = value.get("shares").and_then(Value::as_str) {
            let owner = arguments.tensors.borrow().iter().find(|(name, _)| name == owner).cloned();
            let (_, owner) = owner.expect("an argument that comes earlier");
            let mut tensor = ops::as_strided::call(&owner, &size, &stride, Some(offset))?;
            if value["conj"] == true {
                tensor = ops::conj::call(&tensor)?;
            }
            if value["neg"] == true {
                tensor = ops::_neg_view::call(&tensor)?;
            }
            arguments.tensors.borrow_mut().push((name.to_owned(), tensor.shallow_clone()));
            return Ok(tensor);
        }
        let count = if size.contains(&0) {
            0
        } else {
            let extent = size.iter().zip(&stride).map(|(size, stride)| (size - 1) * stride);
            1 + offset + extent.sum::<i64>()
        };
        let count = count.max(value["storage"].as_i64().unwrap_or(0));
        let values: Vec<Scalar> = match value.get("value") {
            Some(values) => list(values)
                .iter()
                .map(|v| {
                    if dtype.is_complex_type()
                        && let Some(pair) = v.as_array()
                    {
                        return Scalar::ComplexDouble(torch2rust_c10::Complex::new(
                            pair[0].as_f64().unwrap(),
                            pair[1].as_f64().unwrap(),
                        ));
                    }
                    Scalar::from_json(v, name, arguments).unwrap()
                })
                .collect(),
            None => {
                let period = value["period"].as_u64().unwrap_or(17) as usize;
                (0..count as usize).map(|i| pattern(i, dtype, period)).collect()
            }
        };
        let storage = torch2rust_aten::at_dispatch_stored_and_complex!(dtype, "make", T => {
            Ok(storage::<T>(&values))
        })?;
        let storage =
            if value["host"] == true { storage } else { storage.try_to(arguments.device)? };
        let offset = Some(if count == 0 { 0 } else { offset });
        // A view of a tensor that nobody else has; `detach` makes it a tensor of its own.
        let tensor = ops::as_strided::call(&storage, &size, &stride, offset)?;
        let mut tensor = ops::detach::call(&tensor)?;
        if let Some(prepare) = arguments.prepare {
            tensor = prepare(name, tensor)?;
        }
        arguments.tensors.borrow_mut().push((name.to_owned(), tensor.shallow_clone()));
        Ok(tensor)
    }
}

/// Everything that an operator returns, as a list.
pub trait Results {
    fn results(self) -> Result<Vec<IValue>>;
}

impl Results for Tensor {
    fn results(self) -> Result<Vec<IValue>> {
        Ok(vec![IValue::Tensor(self)])
    }
}

/// Some operators only change their arguments.
impl Results for () {
    fn results(self) -> Result<Vec<IValue>> {
        Ok(Vec::new())
    }
}

impl Results for Option<Tensor> {
    fn results(self) -> Result<Vec<IValue>> {
        Ok(vec![self.map_or(IValue::None, IValue::Tensor)])
    }
}

impl Results for Vec<Tensor> {
    fn results(self) -> Result<Vec<IValue>> {
        Ok(self.into_iter().map(IValue::Tensor).collect())
    }
}

impl Results for Scalar {
    fn results(self) -> Result<Vec<IValue>> {
        Ok(vec![IValue::Scalar(self)])
    }
}

impl Results for bool {
    fn results(self) -> Result<Vec<IValue>> {
        Ok(vec![IValue::Scalar(Scalar::Bool(self))])
    }
}

impl Results for i64 {
    fn results(self) -> Result<Vec<IValue>> {
        Ok(vec![IValue::Scalar(Scalar::Long(self))])
    }
}

macro_rules! tuples {
    ($(($($name:ident),+);)*) => { $(
        impl<$($name: Results),+> Results for ($($name,)+) {
            #[allow(non_snake_case)]
            fn results(self) -> Result<Vec<IValue>> {
                let ($($name,)+) = self;
                let mut all = Vec::new();
                $(all.extend($name.results()?);)+
                Ok(all)
            }
        }
    )* };
}

tuples! {
    (A, B);
    (A, B, C);
    (A, B, C, D);
    (A, B, C, D, E);
    (A, B, C, D, E, F);
    (A, B, C, D, E, F, G);
    (A, B, C, D, E, F, G, H);
    (A, B, C, D, E, F, G, H, I);
}
