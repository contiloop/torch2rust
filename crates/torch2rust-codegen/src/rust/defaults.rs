// SPDX-License-Identifier: BSD-3-Clause

//! The default values of arguments, which the schemas write in Python.

use crate::rust::types::Ty;
use crate::torchgen::model::{Argument, Type};
use crate::{Error, Result};

/// The default as the value of a parameter, such as `&[1, 1]` for `int[2] stride=1`.
pub fn parameter(argument: &Argument) -> Result<String> {
    let default = argument.default.as_deref();
    let default = default.ok_or_else(|| Error::new(format!("{argument} has no default")))?;
    let size = match &argument.type_ {
        Type::List(_, size) => *size,
        _ => None,
    };
    value(default, &Ty::from_schema(&argument.type_), size)
        .ok_or_else(|| Error::new(format!("cannot translate the default of `{argument}`")))
}

fn value(default: &str, ty: &Ty, size: Option<usize>) -> Option<String> {
    let quoted = |quote| default.strip_prefix(quote)?.strip_suffix(quote);
    let is_integer = default.parse::<i64>().is_ok();
    let float = || {
        let _: f64 = default.parse().ok()?;
        Some(if is_integer { format!("{default}.0") } else { default.to_owned() })
    };
    Some(match ty {
        Ty::Optional(_) if default == "None" => "None".to_owned(),
        Ty::Optional(elem) => format!("Some({})", value(default, elem, size)?),
        Ty::Bool => match default {
            "True" => "true".to_owned(),
            "False" => "false".to_owned(),
            _ => return None,
        },
        // `at::Reduction::Mean`.
        Ty::Int if default == "Mean" => "1".to_owned(),
        Ty::Int if is_integer => default.to_owned(),
        Ty::Float => float()?,
        Ty::Scalar if is_integer => format!("Scalar::Long({default})"),
        Ty::Scalar => format!("Scalar::Double({})", float()?),
        Ty::Str => format!("{:?}", quoted('\'').or_else(|| quoted('"'))?),
        Ty::ScalarType if default == "long" => "ScalarType::Long".to_owned(),
        Ty::MemoryFormat if default == "contiguous_format" => "MemoryFormat::Contiguous".to_owned(),
        Ty::List(elem) | Ty::Array(elem, _) => {
            let items = match default.strip_prefix('[').and_then(|text| text.strip_suffix(']')) {
                Some("") => Vec::new(),
                Some(items) => {
                    items.split(',').map(|i| value(i.trim(), elem, None)).collect::<Option<_>>()?
                }
                None => vec![value(default, elem, None)?; size?],
            };
            let reference = if matches!(ty, Ty::List(_)) { "&" } else { "" };
            format!("{reference}[{}]", items.join(", "))
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_are_translated_by_type() {
        for (argument, expected) in [
            ("Scalar alpha=1", "Scalar::Long(1)"),
            ("Scalar negative_slope=0.01", "Scalar::Double(0.01)"),
            ("float eps=1e-05", "1e-05"),
            ("float p=2", "2.0"),
            ("int[2] stride=1", "&[1, 1]"),
            ("int[2] stride=[]", "&[]"),
            ("SymInt[] shifts=[0,1]", "&[0, 1]"),
            ("int reduction=Mean", "1"),
            ("ScalarType? dtype=long", "Some(ScalarType::Long)"),
            ("Tensor? weight=None", "None"),
            ("str approximate='none'", "\"none\""),
            ("str padding=\"valid\"", "\"valid\""),
            ("bool[2] mask=[True, False]", "[true, false]"),
            ("MemoryFormat memory_format=contiguous_format", "MemoryFormat::Contiguous"),
        ] {
            assert_eq!(parameter(&Argument::parse(argument).unwrap()).unwrap(), expected);
        }
        assert!(parameter(&Argument::parse("int x=Median").unwrap()).is_err());
        assert!(parameter(&Argument::parse("int[] x=1").unwrap()).is_err());
    }
}
