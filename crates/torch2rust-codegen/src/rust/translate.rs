// SPDX-License-Identifier: BSD-3-Clause

//! Translates the formulas of `derivatives.yaml` to Rust.
//!
//! A formula is an expression over tensors, numbers and lists. The translation follows the types
//! of its parts, because C++ chooses overloads and converts values by them. Three things differ
//! in Rust:
//!
//! - A call can fail, so it ends with `?`.
//! - An undefined tensor is `None`. A formula that asks `x.defined()` or `x.has_value()` becomes
//!   an `if let`, inside of which `x` is a tensor.
//! - `Tensor` has no operators that return errors, so `a * b` becomes a call of `mul`.

use crate::rust::defaults;
use crate::rust::formula::{BinaryOp, Expr, UnaryOp};
use crate::rust::functions_manual::ManualFunction;
use crate::rust::naming;
use crate::rust::types::{Ty, return_type};
use crate::torchgen::model::{Argument, NativeFunction, OperatorName, Variant};
use crate::{Error, Result, bail};
use std::collections::{BTreeSet, HashMap};

/// Everything that a formula can call.
pub struct Definitions<'a> {
    operators: HashMap<String, Vec<&'a NativeFunction>>,
    names: &'a HashMap<OperatorName, String>,
    pub manual: Vec<ManualFunction>,
}

impl<'a> Definitions<'a> {
    pub fn new(
        functions: &'a [NativeFunction],
        names: &'a HashMap<OperatorName, String>,
        manual: Vec<ManualFunction>,
    ) -> Definitions<'a> {
        let mut operators: HashMap<String, Vec<&NativeFunction>> = HashMap::new();
        for f in functions {
            let is_callable =
                !f.is_generated() && !f.func.is_out_fn() && !naming::takes_dimname(&f.func);
            if is_callable {
                operators.entry(f.func.name.name.to_string()).or_default().push(f);
            }
        }
        Definitions { operators, names, manual }
    }
}

/// How the code of a value holds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Form {
    /// The code has the owned type, such as `Tensor`, and creates the value.
    Owned,
    /// The code has the owned type and names a place where the value stays.
    Place,
    /// The code has the type of a parameter, such as `&Tensor`.
    Borrowed,
}

/// The levels of Rust's operators that the translation uses, from the loosest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Precedence {
    /// `if` and blocks, which are always put in parentheses.
    Block,
    Or,
    And,
    Comparison,
    Sum,
    Product,
    Cast,
    Prefix,
    Atom,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Value {
    pub code: String,
    pub ty: Ty,
    pub form: Form,
    /// How tightly the outermost operator of the code binds.
    precedence: Precedence,
    /// The value of a condition that is known while generating.
    constant: Option<bool>,
}

impl Value {
    pub fn new(code: impl Into<String>, ty: Ty, form: Form) -> Value {
        Value { code: code.into(), ty, form, precedence: Precedence::Atom, constant: None }
    }

    fn compound(code: String, ty: Ty, precedence: Precedence) -> Value {
        Value { precedence, ..Value::new(code, ty, Form::Owned) }
    }

    fn constant(value: bool) -> Value {
        Value { constant: Some(value), ..Value::new(value.to_string(), Ty::Bool, Form::Owned) }
    }

    /// The code as an operand of an operator that needs at least the given precedence.
    fn operand_of(&self, minimum: Precedence) -> String {
        if self.precedence >= minimum { self.code.clone() } else { format!("({})", self.code) }
    }

    fn operand(&self) -> String {
        self.operand_of(Precedence::Atom)
    }

    /// The code as a value of the type of a parameter.
    pub fn borrow(&self) -> String {
        if self.form == Form::Borrowed || is_copy(&self.ty) {
            return self.code.clone();
        }
        match &self.ty {
            Ty::Optional(elem) if matches!(**elem, Ty::Tensor | Ty::Generator) => {
                format!("{}.as_ref()", self.operand())
            }
            Ty::Optional(_) => format!("{}.as_deref()", self.operand()),
            _ => format!("&{}", self.operand()),
        }
    }

    /// The code as a value of the owned type.
    pub fn own(&self) -> String {
        if self.form == Form::Owned || is_copy(&self.ty) {
            return self.code.clone();
        }
        if self.form == Form::Place {
            return format!("Clone::clone(&{})", self.operand());
        }
        let operand = self.operand();
        match &self.ty {
            Ty::Str => format!("{operand}.to_owned()"),
            Ty::List(elem) if **elem == Ty::Int => format!("DimVector::from_slice({})", self.code),
            Ty::List(_) => format!("{operand}.to_vec()"),
            Ty::Optional(elem) => match &**elem {
                Ty::Str => format!("{operand}.map(str::to_owned)"),
                Ty::List(_) => format!("{operand}.map(DimVector::from_slice)"),
                _ => format!("{operand}.cloned()"),
            },
            _ => format!("Clone::clone({})", self.code),
        }
    }
}

/// The type of `std::nullopt`, which converts to every optional type.
fn nothing() -> Ty {
    Ty::Tuple(Vec::new()).optional()
}

fn is_copy(ty: &Ty) -> bool {
    match ty {
        Ty::Scalar
        | Ty::Int
        | Ty::Float
        | Ty::Bool
        | Ty::Complex
        | Ty::ScalarType
        | Ty::Layout
        | Ty::Device
        | Ty::MemoryFormat
        | Ty::TensorOptions
        | Ty::Array(..) => true,
        Ty::Optional(elem) => is_copy(elem) || *ty == nothing(),
        _ => false,
    }
}

/// How far a conversion is from an exact match, or `None` if C++ does not convert.
fn conversion_cost(from: &Ty, to: &Ty) -> Option<u32> {
    if from == to {
        return Some(0);
    }
    match (from, to) {
        (from, Ty::Optional(_)) if *from == nothing() => Some(0),
        // The tensor may be undefined.
        (Ty::Optional(elem), Ty::Tensor) if **elem == Ty::Tensor => Some(1),
        (Ty::Optional(_), _) => None,
        (from, Ty::Optional(elem)) => Some(conversion_cost(from, elem)? + 1),
        (Ty::Int | Ty::Float | Ty::Complex, Ty::Scalar) | (Ty::Int, Ty::Float) => Some(1),
        (Ty::Bool, Ty::Scalar) => Some(2),
        // `IntArrayRef` takes a single integer.
        (Ty::Int, Ty::List(elem)) if **elem == Ty::Int => Some(3),
        (Ty::Tuple(from), Ty::Tuple(to)) if from.len() == to.len() => {
            from.iter().zip(to).map(|(from, to)| conversion_cost(from, to)).sum()
        }
        _ => None,
    }
}

/// The type to which both branches of a conditional convert.
fn common_type(a: &Ty, b: &Ty) -> Option<Ty> {
    match (a, b) {
        (Ty::Tuple(a), Ty::Tuple(b)) if a.len() == b.len() => {
            let items = a.iter().zip(b).map(|(a, b)| common_type(a, b));
            Some(Ty::Tuple(items.collect::<Option<_>>()?))
        }
        // An undefined tensor stays undefined.
        (Ty::Optional(elem), Ty::Tensor) if **elem == Ty::Tensor => Some(a.clone()),
        (Ty::Tensor, Ty::Optional(elem)) if **elem == Ty::Tensor => Some(b.clone()),
        (a, b) if *a == nothing() && !matches!(b, Ty::Optional(_)) => Some(b.clone().optional()),
        (a, b) if *b == nothing() && !matches!(a, Ty::Optional(_)) => Some(a.clone().optional()),
        (a, b) if conversion_cost(a, b).is_some() => Some(b.clone()),
        (a, b) if conversion_cost(b, a).is_some() => Some(a.clone()),
        _ => None,
    }
}

/// The names that a formula may use.
#[derive(Debug, Clone, Default)]
pub struct Scope {
    variables: HashMap<String, Value>,
}

impl Scope {
    pub fn insert(&mut self, name: &str, value: Value) {
        self.variables.insert(name.to_owned(), value);
    }

    pub fn get(&self, name: &str) -> Option<&Value> {
        self.variables.get(name)
    }
}

pub struct Translator<'a> {
    definitions: &'a Definitions<'a>,
    scope: Scope,
    /// The operators that the translated formulas call.
    pub operators: BTreeSet<OperatorName>,
    /// The functions of `FunctionsManual` that they call, by index.
    pub manual_functions: BTreeSet<usize>,
    /// The parameters of those functions that get a tensor which may be undefined.
    pub undefined_arguments: BTreeSet<(usize, usize)>,
    /// The variables that they use.
    pub variables: BTreeSet<String>,
    /// The variables that they use inside of `wrap_opt_if`, which takes them as they were saved.
    pub optional_variables: BTreeSet<String>,
}

impl<'a> Translator<'a> {
    pub fn new(definitions: &'a Definitions<'a>, scope: Scope) -> Translator<'a> {
        Translator {
            definitions,
            scope,
            operators: BTreeSet::new(),
            manual_functions: BTreeSet::new(),
            undefined_arguments: BTreeSet::new(),
            variables: BTreeSet::new(),
            optional_variables: BTreeSet::new(),
        }
    }

    pub fn translate(&mut self, formula: &str) -> Result<Value> {
        self.expr(&Expr::parse(formula)?)
            .map_err(|e| Error::new(format!("cannot translate the formula `{formula}`: {e}")))
    }

    /// Translates the condition of an `if`, which may introduce variables.
    pub fn translate_condition(&mut self, formula: &str) -> Result<String> {
        let value = self.translate(formula)?;
        self.owned(&value, &Ty::Bool)
    }

    /// Converts the value and passes it to a parameter of the given type.
    pub fn parameter(&mut self, value: &Value, ty: &Ty) -> Result<String> {
        if value.ty == *ty {
            return Ok(value.borrow());
        }
        Ok(match (&value.ty, ty) {
            (from, Ty::Optional(_)) if *from == nothing() => "None".to_owned(),
            (Ty::Optional(elem), Ty::Tensor) if **elem == Ty::Tensor => {
                format!("defined({})?", value.borrow())
            }
            (Ty::Optional(_), _) => bail!("{} does not convert to {ty}", value.ty),
            (_, Ty::Optional(elem)) => format!("Some({})", self.parameter(value, elem)?),
            (Ty::Int, Ty::List(elem)) if **elem == Ty::Int => format!("&[{}]", value.code),
            _ => self.number(value, ty)?.code,
        })
    }

    /// Converts the value to the owned type.
    pub fn owned(&mut self, value: &Value, ty: &Ty) -> Result<String> {
        if value.ty == *ty {
            return Ok(value.own());
        }
        Ok(match (&value.ty, ty) {
            (from, Ty::Optional(_)) if *from == nothing() => "None".to_owned(),
            (Ty::Optional(elem), Ty::Tensor) if **elem == Ty::Tensor => {
                format!("Clone::clone(defined({})?)", value.borrow())
            }
            (Ty::Optional(_), _) => bail!("{} does not convert to {ty}", value.ty),
            (_, Ty::Optional(elem)) => format!("Some({})", self.owned(value, elem)?),
            (Ty::Tuple(from), Ty::Tuple(to)) if from.len() == to.len() => {
                let names: Vec<String> = (0..from.len()).map(|i| format!("r{i}")).collect();
                let mut items = Vec::new();
                for ((from, to), name) in from.iter().zip(to).zip(&names) {
                    let item = Value::new(name, from.clone(), Form::Owned);
                    items.push(self.owned(&item, to)?);
                }
                let (names, items) = (names.join(", "), items.join(", "));
                format!("{{ let ({names}) = {}; ({items}) }}", value.code)
            }
            _ => self.number(value, ty)?.code,
        })
    }

    fn number(&self, value: &Value, ty: &Ty) -> Result<Value> {
        let code = match (&value.ty, ty) {
            (from, to) if from == to => return Ok(value.clone()),
            (Ty::Int, Ty::Scalar) => format!("Scalar::Long({})", value.code),
            (Ty::Float, Ty::Scalar) => format!("Scalar::Double({})", value.code),
            (Ty::Bool, Ty::Scalar) => format!("Scalar::Bool({})", value.code),
            (Ty::Complex, Ty::Scalar) => format!("Scalar::ComplexDouble({})", value.code),
            (Ty::Int, Ty::Float) if value.code.parse::<i64>().is_ok() => {
                format!("{}.0", value.code)
            }
            (Ty::Int, Ty::Float) => {
                let code = format!("{} as f64", value.operand());
                return Ok(Value::compound(code, Ty::Float, Precedence::Cast));
            }
            (Ty::Int | Ty::Float, Ty::Complex) => {
                format!("Complex::new({}, 0.0)", self.number(value, &Ty::Float)?.code)
            }
            (from, to) => bail!("{from} does not convert to {to}"),
        };
        Ok(Value::new(code, ty.clone(), Form::Owned))
    }

    fn expr(&mut self, expr: &Expr) -> Result<Value> {
        if let Expr::Name(_) | Expr::Index(..) = expr
            && let Some(value) = self.scope.get(&expr.to_string())
        {
            if let Expr::Name(name) = expr {
                self.variables.insert(name.clone());
            }
            return Ok(value.clone());
        }
        Ok(match expr {
            Expr::Int(value) => Value::new(value.to_string(), Ty::Int, Form::Owned),
            Expr::Float(value) if *value == std::f64::consts::LN_2 => constant("M_LN2")?,
            Expr::Float(value) => Value::new(format!("{value:?}"), Ty::Float, Form::Owned),
            Expr::Bool(value) => Value::constant(*value),
            Expr::Str(value) => Value::new(format!("{value:?}"), Ty::Str, Form::Borrowed),
            Expr::Name(name) => constant(name)?,
            Expr::Index(object, index) => {
                let object = self.expr(object)?;
                let index = self.expr(index)?;
                let (Ty::List(elem) | Ty::Array(elem, _)) = &object.ty else {
                    bail!("{} has no elements", object.ty);
                };
                let code = format!("{}[{}]", object.operand(), index.code);
                Value::new(code, (**elem).clone(), Form::Place)
            }
            Expr::List(items) => self.list(items)?,
            Expr::Unary(op, operand) => self.unary(*op, operand)?,
            Expr::Binary(op, left, right) => self.binary(*op, left, right)?,
            Expr::Conditional(condition, then, otherwise) => {
                self.conditional(condition, then, otherwise)?
            }
            Expr::Call { name, template, args } => self.call(name, template.as_deref(), args)?,
            Expr::Method { object, name, args, .. } => self.method(object, name, args)?,
            Expr::Lambda { .. } => bail!("a lambda is supported only in fmap"),
        })
    }

    fn list(&mut self, items: &[Expr]) -> Result<Value> {
        // `std::array` takes a second pair of braces.
        if let [Expr::List(inner)] = items {
            return self.list(inner);
        }
        let mut codes = Vec::new();
        let mut elem = Ty::Int;
        for item in items {
            let item = self.expr(item)?;
            elem = item.ty.clone();
            codes.push(item.code);
        }
        let codes = codes.join(", ");
        match elem {
            Ty::Int => Ok(Value::new(format!("&[{codes}]"), Ty::Int.list(), Form::Borrowed)),
            Ty::Bool => {
                let ty = Ty::Array(Box::new(Ty::Bool), items.len());
                Ok(Value::new(format!("[{codes}]"), ty, Form::Owned))
            }
            other => bail!("lists of {other} are not supported"),
        }
    }

    fn unary(&mut self, op: UnaryOp, operand: &Expr) -> Result<Value> {
        let value = self.expr(operand)?;
        match (op, &value.ty) {
            (UnaryOp::Dereference, ty) if !matches!(ty, Ty::Optional(_)) => Ok(value),
            (UnaryOp::Not, Ty::Bool) => Ok(match value.constant {
                Some(constant) => Value::constant(!constant),
                None => {
                    let code = format!("!{}", value.operand_of(Precedence::Prefix));
                    Value::compound(code, Ty::Bool, Precedence::Prefix)
                }
            }),
            (UnaryOp::Not, Ty::Optional(_)) => {
                Ok(Value::new(format!("{}.is_none()", value.operand()), Ty::Bool, Form::Owned))
            }
            (UnaryOp::Minus, Ty::Int | Ty::Float) => {
                let code = format!("-{}", value.operand_of(Precedence::Prefix));
                Ok(Value::compound(code, value.ty.clone(), Precedence::Prefix))
            }
            (UnaryOp::Minus, Ty::Scalar) => {
                let code = format!("{}.negate()?", value.operand());
                Ok(Value::new(code, Ty::Scalar, Form::Owned))
            }
            (UnaryOp::Minus, ty) if ty.is_tensor_like() => self.operator("neg", None, &[value]),
            (op, ty) => bail!("{op:?} does not apply to {ty}"),
        }
    }

    fn binary(&mut self, op: BinaryOp, left: &Expr, right: &Expr) -> Result<Value> {
        if op == BinaryOp::Or
            && let Expr::Unary(UnaryOp::Not, tested) = left
            && let Some((key, name, value)) = self.tested_optional(tested)?
        {
            let Ty::Optional(elem) = &value.ty else { bail!("{key} is not optional") };
            let outside = self.scope.clone();
            self.scope.insert(&key, Value::new(&name, (**elem).clone(), Form::Borrowed));
            let right = self.expr(right);
            self.scope = outside;
            let code = format!("{}.is_none_or(|{name}| {})", value.borrow(), right?.code);
            return Ok(Value::new(code, Ty::Bool, Form::Owned));
        }
        let left = self.expr(left)?;
        let right = self.expr(right)?;
        if left.ty.is_tensor_like() || right.ty.is_tensor_like() {
            return self.tensor_operator(op, left, right);
        }
        match op {
            BinaryOp::Or | BinaryOp::And => {
                // The value that decides the result by itself.
                let decisive = op == BinaryOp::Or;
                match (left.constant, right.constant) {
                    (Some(value), _) => Ok(if value == decisive { left } else { right }),
                    (None, Some(value)) if value != decisive => Ok(left),
                    _ => Ok(infix(op, &left, &right, Ty::Bool)),
                }
            }
            BinaryOp::BitAnd => bail!("& applies only to tensors"),
            _ => {
                let is_number = |ty: &Ty| matches!(ty, Ty::Int | Ty::Float | Ty::Complex);
                let (left, right) = if is_number(&left.ty) && is_number(&right.ty) {
                    let ty = if [&left, &right].iter().any(|v| v.ty == Ty::Complex) {
                        Ty::Complex
                    } else {
                        common_type(&left.ty, &right.ty).expect("numbers have a common type")
                    };
                    (self.number(&left, &ty)?, self.number(&right, &ty)?)
                } else {
                    (left, right)
                };
                let is_comparison = !matches!(
                    op,
                    BinaryOp::Add | BinaryOp::Subtract | BinaryOp::Multiply | BinaryOp::Divide
                );
                let can_apply = left.ty == right.ty && (is_comparison || is_number(&left.ty));
                if !can_apply {
                    bail!("{} does not apply to {} and {}", op.symbol(), left.ty, right.ty);
                }
                let ty = if is_comparison { Ty::Bool } else { left.ty.clone() };
                Ok(infix(op, &left, &right, ty))
            }
        }
    }

    /// The operators of `TensorOperators.h`.
    fn tensor_operator(&mut self, op: BinaryOp, left: Value, right: Value) -> Result<Value> {
        let name = |op: BinaryOp| {
            Ok(match op {
                BinaryOp::Add => "add",
                BinaryOp::Subtract => "sub",
                BinaryOp::Multiply => "mul",
                BinaryOp::Divide => "div",
                BinaryOp::BitAnd => "bitwise_and",
                BinaryOp::Equal => "eq",
                BinaryOp::NotEqual => "ne",
                BinaryOp::Less => "lt",
                BinaryOp::LessEqual => "le",
                BinaryOp::Greater => "gt",
                BinaryOp::GreaterEqual => "ge",
                BinaryOp::Or | BinaryOp::And => bail!("{} does not apply to tensors", op.symbol()),
            })
        };
        if left.ty.is_tensor_like() {
            return self.operator(name(op)?, None, &[left, right]);
        }
        let mirrored = match op {
            BinaryOp::Less => BinaryOp::Greater,
            BinaryOp::LessEqual => BinaryOp::GreaterEqual,
            BinaryOp::Greater => BinaryOp::Less,
            BinaryOp::GreaterEqual => BinaryOp::LessEqual,
            other => other,
        };
        if !matches!(op, BinaryOp::Subtract | BinaryOp::Divide) {
            return self.operator(name(mirrored)?, None, &[right, left]);
        }
        // `empty_like(y).fill_(x).sub_(y)`: the number becomes a tensor of its own.
        let is_name =
            right.form == Form::Borrowed && right.code.bytes().all(crate::torchgen::utils::is_word);
        let rhs = if is_name { right.clone() } else { Value::new("rhs", Ty::Tensor, Form::Place) };
        let none = Value::new("None", nothing(), Form::Owned);
        let preserve = Value::new("MemoryFormat::Preserve", Ty::MemoryFormat, Form::Owned);
        let empty = self.operator("empty_like", None, &[rhs.clone(), none, preserve])?;
        let filled = self.operator("fill_", None, &[empty, left])?;
        let result = self.operator(&format!("{}_", name(op)?), None, &[filled, rhs])?;
        if is_name {
            return Ok(result);
        }
        let rhs = self.owned(&right, &Ty::Tensor)?;
        let code = format!("{{ let rhs = {rhs}; {} }}", result.code);
        Ok(Value::compound(code, Ty::Tensor, Precedence::Block))
    }

    /// Recognizes `x`, `x.defined()` and `x.has_value()` for a variable that may be missing.
    /// Returns its text, a name for its value and the variable.
    fn tested_optional(&mut self, expr: &Expr) -> Result<Option<(String, String, Value)>> {
        let object = match expr {
            Expr::Method { object, name, args, .. }
                if args.is_empty() && matches!(name.as_str(), "defined" | "has_value") =>
            {
                object
            }
            other => other,
        };
        if !matches!(object, Expr::Name(_) | Expr::Index(..)) {
            return Ok(None);
        }
        let value = self.expr(object)?;
        if !matches!(value.ty, Ty::Optional(_)) {
            return Ok(None);
        }
        let key = object.to_string();
        let name = key.replace('[', "_").replace(']', "");
        Ok(Some((key, naming::variable(&name), value)))
    }

    fn conditional(&mut self, condition: &Expr, then: &Expr, otherwise: &Expr) -> Result<Value> {
        let mut conjuncts = Vec::new();
        flatten_and(condition, &mut conjuncts);
        // Each condition may define a variable for the next ones and for `then`, but not for
        // `otherwise`.
        let outside = self.scope.clone();
        let translated = self.conditions(&conjuncts).and_then(|conditions| {
            let then = if conditions.is_some() { Some(self.expr(then)?) } else { None };
            Ok(conditions.zip(then))
        });
        self.scope = outside;
        let Some((conditions, then)) = translated? else { return self.expr(otherwise) };
        if conditions.is_empty() {
            return Ok(then);
        }

        let otherwise = self.expr(otherwise)?;
        let ty = common_type(&then.ty, &otherwise.ty)
            .ok_or_else(|| Error::new(format!("{} and {} differ", then.ty, otherwise.ty)))?;
        if otherwise.ty == nothing()
            && let [Condition::Defined { name, value }] = conditions.as_slice()
        {
            if then.code == format!("Some({name})") {
                return Ok(value.clone());
            }
            // `if let Some(x) = y { Some(f(x)) } else { None }` is a map.
            let code = self.owned(&then, &ty)?;
            let inner = code.strip_prefix("Some(").and_then(|code| code.strip_suffix(')'));
            if let Some(inner) = inner.filter(|inner| !inner.contains('?')) {
                let code = format!("{}.map(|{name}| {inner})", value.borrow());
                return Ok(Value::new(code, ty, Form::Owned));
            }
        }
        let is_single = conditions.len() == 1;
        let conditions: Vec<String> = conditions
            .iter()
            .map(|condition| match condition {
                Condition::Defined { name, value }
                    if is_single && !crate::torchgen::utils::has_ident(&then.code, name) =>
                {
                    format!("{}.is_some()", value.operand())
                }
                Condition::Defined { name, value } => {
                    format!("let Some({name}) = {}", value.borrow())
                }
                Condition::True(value) if is_single => value.code.clone(),
                Condition::True(value) => value.operand_of(Precedence::And),
            })
            .collect();
        let then = block(self.owned(&then, &ty)?);
        let otherwise = self.owned(&otherwise, &ty)?;
        let otherwise = if otherwise.starts_with("if ") { otherwise } else { block(otherwise) };
        let code = format!("if {} {then} else {otherwise}", conditions.join(" && "));
        Ok(Value::compound(code, ty, Precedence::Block))
    }

    /// Translates conditions that must all hold and leaves their variables in the scope. Leaves
    /// out those that always hold, and returns `None` if one never does.
    fn conditions(&mut self, conditions: &[&Expr]) -> Result<Option<Vec<Condition>>> {
        let mut translated = Vec::new();
        for condition in conditions {
            if matches!(condition, Expr::Method { .. })
                && let Some((key, name, value)) = self.tested_optional(condition)?
            {
                let Ty::Optional(elem) = &value.ty else { bail!("{key} is not optional") };
                let defined = Value::new(&name, (**elem).clone(), Form::Borrowed);
                self.scope.insert(&key, defined);
                translated.push(Condition::Defined { name, value });
                continue;
            }
            let value = self.expr(condition)?;
            if value.ty != Ty::Bool {
                bail!("{} is not a condition", value.ty);
            }
            match value.constant {
                Some(true) => {}
                Some(false) => return Ok(None),
                None => translated.push(Condition::True(value)),
            }
        }
        Ok(Some(translated))
    }

    fn call(&mut self, name: &str, template: Option<&str>, args: &[Expr]) -> Result<Value> {
        let simple = |code: String, ty: Ty| Ok(Value::new(code, ty, Form::Owned));
        match (name, template, args) {
            ("GradMode::is_enabled", None, []) => {
                return simple("GradMode::is_enabled()".to_owned(), Ty::Bool);
            }
            ("Tensor" | "at::Tensor", None, []) => {
                return simple("None".to_owned(), Ty::Tensor.optional());
            }
            ("std::tuple", Some(items), []) => {
                let count = items.split(',').count();
                let code = format!("({})", vec!["None"; count].join(", "));
                return simple(code, Ty::Tuple(vec![Ty::Tensor.optional(); count]));
            }
            ("std::get", Some(index), [tuple]) => {
                let tuple = self.expr(tuple)?;
                let index: usize =
                    index.parse().map_err(|_| Error::new(format!("illegal index {index}")))?;
                let item = match &tuple.ty {
                    Ty::Tuple(items) => items.get(index).cloned(),
                    _ => None,
                };
                let item = item.ok_or_else(|| Error::new(format!("no item {index}")))?;
                return simple(format!("{}.{index}", tuple.operand()), item);
            }
            (
                "std::optional" | "at::OptionalArrayRef" | "c10::OptionalArrayRef",
                Some(_),
                [value],
            ) => {
                let value = self.expr(value)?;
                if let Ty::Optional(_) = value.ty {
                    return Ok(value);
                }
                return Ok(match value.form {
                    Form::Owned => {
                        let code = format!("Some({})", value.code);
                        Value::new(code, value.ty.optional(), Form::Owned)
                    }
                    _ => {
                        let code = format!("Some({})", value.borrow());
                        Value::new(code, value.ty.optional(), Form::Borrowed)
                    }
                });
            }
            ("std::vector", Some(_), [size, ..]) => {
                let size = self.expr(size)?;
                let size = match size.code.strip_suffix(" as i64") {
                    Some(size) => size.to_owned(),
                    None => format!("{} as usize", size.operand()),
                };
                let (fill, elem) = match args.get(1) {
                    Some(fill) => (self.expr(fill)?.code, Ty::Int),
                    None => ("None".to_owned(), Ty::Tensor.optional()),
                };
                return Ok(Value::new(
                    format!("&vec![{fill}; {size}]"),
                    elem.list(),
                    Form::Borrowed,
                ));
            }
            ("fmap", None, [list, Expr::Lambda { parameter, body }]) => {
                let list = self.expr(list)?;
                let name = naming::variable(parameter);
                let item = Value::new(&name, Ty::Int, Form::Owned);
                let outside = self.scope.clone();
                self.scope.insert(parameter, item);
                let body = self.expr(body);
                self.scope = outside;
                self.variables.remove(parameter);
                let code = format!(
                    "{}.iter().map(|&{name}| {}).collect::<DimVector>()",
                    list.operand(),
                    body?.code
                );
                return simple(code, Ty::Int.list());
            }
            ("sqrt" | "std::sqrt" | "exp" | "std::exp", None, [number]) => {
                let value = self.expr(number)?;
                let function = name.trim_start_matches("std::");
                if value.ty.is_tensor_like() {
                    return self.operator(function, None, &[value]);
                }
                let number = self.number(&value, &Ty::Float)?;
                return simple(format!("{}.{function}()", number.operand()), Ty::Float);
            }
            ("isDifferentiableType", None, [dtype]) => {
                let dtype = self.expr(dtype)?.operand();
                let code = format!("{dtype}.is_floating_type() || {dtype}.is_complex_type()");
                return Ok(Value::compound(code, Ty::Bool, Precedence::Or));
            }
            ("TensorGeometry", None, [tensor]) => {
                let tensor = self.tensor(tensor)?;
                return simple(format!("TensorGeometry::new({tensor})"), Ty::TensorGeometry);
            }
            ("IntArrayRef", None, [Expr::List(items)]) if items.is_empty() => {
                return Ok(Value::new("&[]", Ty::Int.list(), Form::Borrowed));
            }
            ("at::sum_to", None, [tensor, sizes]) => {
                let tensor = self.tensor(tensor)?;
                let sizes = self.expr(sizes)?;
                let sizes = self.parameter(&sizes, &Ty::Int.list())?;
                return simple(format!("sum_to({tensor}, {sizes})?"), Ty::Tensor);
            }
            ("at::sparse_csr::getSymIntBlockSize", None, [tensor]) => {
                let tensor = self.tensor(tensor)?;
                return simple(format!("get_block_size({tensor})?"), Ty::Int.list().optional());
            }
            ("at::native::get_nested_tensor_impl", None, [tensor]) => {
                let tensor = self.tensor(tensor)?;
                return simple(tensor, Ty::Unsupported("NestedTensorImpl".to_owned()));
            }
            ("to_args_sizes" | "to_args_sizes_symint", None, [tensors]) => {
                let tensors = self.expr(tensors)?.borrow();
                return simple(format!("to_args_sizes({tensors})"), Ty::Int.list().list());
            }
            ("to_args_scalartypes", None, [tensors]) => {
                let tensors = self.expr(tensors)?.borrow();
                return simple(format!("to_args_scalartypes({tensors})"), Ty::ScalarType.list());
            }
            ("wrap_opt_if", None, [Expr::Name(tensor), condition]) => {
                let condition = self.expr(condition)?;
                self.optional_variables.insert(tensor.clone());
                let code =
                    format!("{}.as_ref().filter(|_| {})", naming::variable(tensor), condition.code);
                return Ok(Value::new(code, Ty::Tensor.optional(), Form::Borrowed));
            }
            _ => {}
        }
        if let Some(template) = template {
            bail!("{name}<{template}> is not supported");
        }
        let args = args.iter().map(|arg| self.expr(arg)).collect::<Result<Vec<_>>>()?;
        let is_manual =
            !name.contains("::") && self.definitions.manual.iter().any(|f| f.name == name);
        if is_manual {
            return self.manual_function(name, &args);
        }
        let name = name.strip_prefix("at::").unwrap_or(name);
        self.operator(name, Some(Variant::Function), &args)
    }

    /// Translates an expression that must be a tensor, as an argument.
    fn tensor(&mut self, expr: &Expr) -> Result<String> {
        let value = self.expr(expr)?;
        self.parameter(&value, &Ty::Tensor)
    }

    fn method(&mut self, object: &Expr, name: &str, args: &[Expr]) -> Result<Value> {
        // index_fill's scalar tensor gradient sums each indexed slice once.
        // Marking the destination positions avoids sorting or transferring
        // indices to the host. Keep this lowering local to that reduction.
        if name == "sum"
            && args.is_empty()
            && let Expr::Method { name, object: tensor, args: select, .. } = object
            && name == "index_select"
            && let [dim, Expr::Call { name, template, args: get }] = select.as_slice()
            && name == "std::get"
            && template.as_deref() == Some("0")
            && let [Expr::Call { name, args: unique, .. }] = get.as_slice()
            && name == "at::_unique"
            && let [index, Expr::Bool(false)] = unique.as_slice()
        {
            let grad = self.tensor(tensor)?;
            let dim = self.expr(dim)?.code;
            let index = self.tensor(index)?;
            // index_fill accepts negative indices but the backward index_select
            // rejects them. Keep the negative positions in a separate half of
            // the mask so index_select still sees an out-of-bounds index.
            let code = format!(
                "{{ let g = {grad}; let d = {dim}; \
                let n = if g.dim() == 0 {{ 1 }} else {{ g.try_size(d)? }}; \
                let flags = ops::zeros::call(&[n.saturating_mul(2)], Some(ScalarType::Bool), None, Some(g.device()), None)?; \
                ops::index_fill_::call(&flags, 0, {index}, Scalar::Bool(true))?; \
                let unique = ops::reshape::call(&ops::nonzero::call(&flags)?, &[-1])?; \
                ops::sum::call(&ops::index_select::call(g, d, &unique)?, None)? }}"
            );
            return Ok(Value::compound(code, Ty::Tensor, Precedence::Block));
        }
        let object = self.expr(object)?;
        let args = args.iter().map(|arg| self.expr(arg)).collect::<Result<Vec<_>>>()?;
        let this = object.operand();
        let simple = |code: String, ty: Ty| Ok(Value::new(code, ty, Form::Owned));
        match (&object.ty, name, args.as_slice()) {
            (Ty::Tensor, "view_as", [other]) if other.ty == Ty::Tensor => {
                let sizes =
                    Value::new(format!("{}.sizes()", other.operand()), Ty::Int.list(), Form::Owned);
                return self.operator("view", Some(Variant::Method), &[object, sizes]);
            }
            (Ty::Optional(elem), "value_or", [fallback]) if **elem == Ty::Int.list() => {
                let fallback = self.parameter(fallback, elem)?;
                return Ok(Value::new(
                    format!("{this}.unwrap_or({fallback})"),
                    *elem.clone(),
                    Form::Borrowed,
                ));
            }
            (Ty::Optional(_), "defined" | "has_value", []) => {
                return simple(format!("{this}.is_some()"), Ty::Bool);
            }
            (_, "defined" | "has_value", []) => return Ok(Value::constant(true)),
            (Ty::Optional(_), "value", []) => bail!("nothing tells whether {this} is there"),
            // Where the value is known to be there, the variable already stands for it.
            (Ty::Tensor | Ty::Scalar | Ty::Bool | Ty::Str | Ty::Int | Ty::Float, "value", []) => {
                return Ok(object);
            }
            (Ty::List(_), "size", []) => {
                let code = format!("{this}.len() as i64");
                return Ok(Value::compound(code, Ty::Int, Precedence::Cast));
            }
            (Ty::List(elem), "back", []) if **elem == Ty::Int => {
                return simple(format!("{this}[{this}.len() - 1]"), Ty::Int);
            }
            (Ty::TypeAndSize, "zeros", []) => {
                return simple(format!("{this}.zeros()?"), Ty::Tensor);
            }
            (Ty::Unsupported(_), "get_nested_sizes", []) => {
                return simple(format!("get_nested_sizes({this})?"), Ty::Tensor);
            }
            (Ty::Device, "is_cpu", []) => return simple(format!("{this}.is_cpu()"), Ty::Bool),
            (Ty::Device, "is_xpu", []) => {
                let code = format!("{this}.device_type() == DeviceType::XPU");
                return Ok(Value::compound(code, Ty::Bool, Precedence::Comparison));
            }
            (Ty::Scalar, "conj", []) => return simple(format!("{this}.conj()"), Ty::Scalar),
            (Ty::Scalar, "isComplex", []) => {
                return simple(format!("{this}.is_complex()"), Ty::Bool);
            }
            (Ty::Scalar, "toDouble" | "toFloat", []) => {
                return simple(format!("{this}.to::<f64>()?"), Ty::Float);
            }
            (Ty::Scalar, "toComplexDouble", []) => {
                return simple(format!("{this}.to::<Complex<f64>>()?"), Ty::Complex);
            }
            _ => {}
        }
        if !object.ty.is_tensor_like() {
            bail!("{} has no method `{name}`", object.ty);
        }
        let tensor =
            if object.ty == Ty::Tensor { this } else { self.parameter(&object, &Ty::Tensor)? };
        let property = |name: &str, ty: Ty| simple(format!("{tensor}.{name}()"), ty);
        match (name, args.as_slice()) {
            ("sizes" | "sym_sizes", []) => property("sizes", Ty::Int.list()),
            ("sym_strides", []) => property("strides", Ty::Int.list()),
            ("sym_size" | "size", [dim]) => {
                simple(format!("{tensor}.try_size({})?", dim.code), Ty::Int)
            }
            ("options", []) => property("options", Ty::TensorOptions),
            ("scalar_type" | "dtype", []) => property("dtype", Ty::ScalarType),
            ("layout", []) => property("layout", Ty::Layout),
            ("device", []) => property("device", Ty::Device),
            ("dim", []) => property("dim", Ty::Int),
            ("numel" | "sym_numel", []) => property("numel", Ty::Int),
            ("is_complex" | "is_conj" | "requires_grad", []) => property(name, Ty::Bool),
            ("suggest_memory_format", []) => property(name, Ty::MemoryFormat),
            ("is_contiguous", []) => {
                simple(format!("{tensor}.is_contiguous(MemoryFormat::Contiguous)"), Ty::Bool)
            }
            _ => {
                let mut all = vec![object];
                all.extend(args);
                self.operator(name, Some(Variant::Method), &all)
            }
        }
    }

    fn manual_function(&mut self, name: &str, args: &[Value]) -> Result<Value> {
        let definitions = self.definitions;
        let candidates = definitions.manual.iter().enumerate().filter(|(_, f)| f.name == name);
        let costs = candidates.map(|(i, f)| {
            let is_complete = f.parameters.iter().skip(args.len()).all(|p| p.default.is_some());
            let cost = args
                .iter()
                .enumerate()
                .map(|(i, arg)| conversion_cost(&arg.ty, &f.parameters.get(i)?.ty));
            (i, cost.sum::<Option<u32>>().filter(|_| is_complete))
        });
        let index = cheapest(name, args, costs)?;
        let function = &definitions.manual[index];
        let mut codes = Vec::new();
        for (i, p) in function.parameters.iter().enumerate() {
            codes.push(match args.get(i) {
                Some(arg) if arg.ty == Ty::Tensor.optional() && p.ty == Ty::Tensor => {
                    self.undefined_arguments.insert((index, i));
                    arg.borrow()
                }
                Some(arg) => self.parameter(arg, &p.ty)?,
                None if p.ty == Ty::Bool => p.default.clone().unwrap_or_default(),
                // The other defaults in the header are all empty.
                None if p.ty == Ty::Str => "\"\"".to_owned(),
                None => "None".to_owned(),
            });
        }
        self.manual_functions.insert(index);
        let code = format!("functions_manual::{}({})?", function.rust_name, codes.join(", "));
        Ok(Value::new(code, function.result.clone(), Form::Owned))
    }

    /// Calls the overload of an operator that fits the arguments best.
    fn operator(&mut self, name: &str, variant: Option<Variant>, args: &[Value]) -> Result<Value> {
        let name = name.strip_suffix("_symint").unwrap_or(name);
        let definitions = self.definitions;
        let overloads = definitions.operators.get(name).map(Vec::as_slice).unwrap_or_default();
        let overloads = overloads
            .iter()
            .filter(|f| variant.is_none_or(|variant| f.variants.contains(&variant)));
        let candidates: Vec<(&NativeFunction, Vec<Slot>)> = overloads
            .map(|f| {
                let mut parameters = slots(f);
                if f.func.arguments.tensor_options.is_some() && args.len() == parameters.len() + 3 {
                    parameters = f
                        .func
                        .arguments
                        .flat_non_out()
                        .map(|a| Slot::Argument(a, Ty::from_schema(&a.type_)))
                        .collect();
                }
                (*f, parameters)
            })
            .collect();
        if candidates.is_empty() {
            bail!("`{name}` is no operator and no function in FunctionsManual.h");
        }
        let costs = candidates.iter().enumerate().map(|(i, (_, slots))| {
            let is_complete = slots.iter().skip(args.len()).all(Slot::has_default);
            let cost = args.iter().enumerate().map(|(i, arg)| slots.get(i)?.cost(&arg.ty));
            (i, cost.sum::<Option<u32>>().filter(|_| is_complete))
        });
        let index = cheapest(name, args, costs)?;
        let (f, slots) = &candidates[index];
        let mut codes = Vec::new();
        let mut prefix = String::new();
        for (i, slot) in slots.iter().enumerate() {
            match (slot, args.get(i)) {
                (Slot::Argument(_, ty), Some(arg)) => codes.push(self.parameter(arg, ty)?),
                (Slot::Argument(argument, _), None) => codes.push(defaults::parameter(argument)?),
                (Slot::Options, Some(arg)) if arg.ty == Ty::TensorOptions => {
                    let options = if arg.code.contains('(') {
                        prefix = format!("let options = {}; ", arg.code);
                        "options"
                    } else {
                        &arg.code
                    };
                    for field in ["dtype_opt", "layout_opt", "device_opt", "pinned_memory_opt"] {
                        codes.push(format!("{options}.{field}"));
                    }
                }
                (Slot::Options, _) => codes.extend(["None"; 4].map(str::to_owned)),
            }
        }
        let rust_name = &definitions.names[&f.func.name];
        self.operators.insert(f.func.name.clone());
        let code = format!("ops::{rust_name}::call({})?", codes.join(", "));
        let ty = return_type(&f.func);
        if prefix.is_empty() {
            Ok(Value::new(code, ty, Form::Owned))
        } else {
            Ok(Value::compound(format!("{{ {prefix}{code} }}"), ty, Precedence::Block))
        }
    }
}

/// A parameter of an operator in the C++ interface, which has one for all tensor options.
enum Slot<'a> {
    Argument(&'a Argument, Ty),
    Options,
}

impl Slot<'_> {
    fn has_default(&self) -> bool {
        match self {
            Slot::Argument(argument, _) => argument.default.is_some(),
            Slot::Options => true,
        }
    }

    fn cost(&self, from: &Ty) -> Option<u32> {
        match self {
            Slot::Argument(_, ty) => conversion_cost(from, ty),
            Slot::Options if *from == Ty::TensorOptions || *from == nothing() => Some(0),
            Slot::Options => None,
        }
    }
}

fn slots(f: &NativeFunction) -> Vec<Slot<'_>> {
    let arguments = &f.func.arguments;
    fn argument(a: &Argument) -> Slot<'_> {
        Slot::Argument(a, Ty::from_schema(&a.type_))
    }
    arguments
        .flat_positional()
        .chain(&arguments.pre_tensor_options_kwarg_only)
        .map(argument)
        .chain(arguments.tensor_options.iter().map(|_| Slot::Options))
        .chain(arguments.post_tensor_options_kwarg_only.iter().map(argument))
        .collect()
}

fn cheapest(
    name: &str,
    args: &[Value],
    costs: impl Iterator<Item = (usize, Option<u32>)>,
) -> Result<usize> {
    let mut fitting: Vec<(u32, usize)> = costs.filter_map(|(i, cost)| Some((cost?, i))).collect();
    fitting.sort_unstable();
    let types = || args.iter().map(|arg| arg.ty.to_string()).collect::<Vec<_>>().join(", ");
    match fitting.as_slice() {
        [] => bail!("no overload of `{name}` takes ({})", types()),
        [(a, _), (b, _), ..] if a == b => bail!("`{name}({})` is ambiguous", types()),
        [(_, index), ..] => Ok(*index),
    }
}

/// A part of the condition of an `if`.
enum Condition {
    True(Value),
    /// The value is there, and the name stands for it inside.
    Defined {
        name: String,
        value: Value,
    },
}

fn infix(op: BinaryOp, left: &Value, right: &Value, ty: Ty) -> Value {
    let (precedence, right_minimum) = match op {
        BinaryOp::Or => (Precedence::Or, Precedence::And),
        BinaryOp::And => (Precedence::And, Precedence::Comparison),
        BinaryOp::Add | BinaryOp::Subtract => (Precedence::Sum, Precedence::Product),
        BinaryOp::Multiply | BinaryOp::Divide => (Precedence::Product, Precedence::Cast),
        _ => (Precedence::Comparison, Precedence::Sum),
    };
    let left_minimum =
        if precedence == Precedence::Comparison { right_minimum } else { precedence };
    let (left, right) = (left.operand_of(left_minimum), right.operand_of(right_minimum));
    Value::compound(format!("{left} {} {right}", op.symbol()), ty, precedence)
}

/// Puts braces around code that has none.
fn block(code: String) -> String {
    if code.starts_with("{ ") { code } else { format!("{{ {code} }}") }
}

fn flatten_and<'e>(expr: &'e Expr, result: &mut Vec<&'e Expr>) {
    match expr {
        Expr::Binary(BinaryOp::And, left, right) => {
            flatten_and(left, result);
            flatten_and(right, result);
        }
        other => result.push(other),
    }
}

fn constant(name: &str) -> Result<Value> {
    Ok(match name {
        "at::Reduction::None" => Value::new("0", Ty::Int, Form::Owned),
        "std::nullopt" => Value::new("None", nothing(), Form::Owned),
        "M_PI" => Value::new("std::f64::consts::PI", Ty::Float, Form::Owned),
        "M_LN2" => Value::new("std::f64::consts::LN_2", Ty::Float, Form::Owned),
        "c10::kJagged" => Value::new("Layout::Jagged", Ty::Layout, Form::Owned),
        "kCudnnDoubleBackwardMsg" => {
            Value::new("functions_manual::CUDNN_DOUBLE_BACKWARD_MSG", Ty::Str, Form::Borrowed)
        }
        _ => match name.split_once("MemoryFormat::") {
            Some(("at::" | "c10::", format)) => {
                Value::new(format!("MemoryFormat::{format}"), Ty::MemoryFormat, Form::Owned)
            }
            _ => bail!("unknown name `{name}`"),
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{FUNCTIONS_MANUAL, Model};

    /// Translates with the variables of an imagined node and compares the code and its type.
    fn check(formulas: &[(&str, &str, &str)]) {
        let model = Model::load().unwrap();
        let manual = ManualFunction::parse_header(FUNCTIONS_MANUAL).unwrap();
        let definitions = Definitions::new(&model.parsed.native_functions, &model.names, manual);
        let mut scope = Scope::default();
        for (name, ty) in [("grad", Ty::Tensor), ("x", Ty::Tensor), ("i", Ty::Int)] {
            scope.insert(name, Value::new(name, ty, Form::Borrowed));
        }
        for (name, ty) in [
            ("grads", Ty::Tensor.optional().list()),
            ("weight", Ty::Tensor.optional()),
            ("dims", Ty::Int.list()),
            ("shape", Ty::Int.list().optional()),
            ("mode", Ty::Str.optional()),
            ("alpha", Ty::Scalar),
            ("p", Ty::Float),
            ("flag", Ty::Bool),
            ("dtype", Ty::ScalarType.optional()),
            ("train", Ty::Bool.optional()),
            ("options", Ty::TensorOptions),
            ("x_info", Ty::TypeAndSize),
        ] {
            scope.insert(name, Value::new(name, ty, Form::Place));
        }
        for (formula, ty, expected) in formulas {
            let value = Translator::new(&definitions, scope.clone()).translate(formula).unwrap();
            assert_eq!((value.code.as_str(), value.ty.to_string().as_str()), (*expected, *ty));
        }
    }

    #[test]
    fn operators_become_calls() {
        check(&[
            ("grad * x", "Tensor", "ops::mul::call(grad, x)?"),
            ("-grad", "Tensor", "ops::neg::call(grad)?"),
            ("grad * alpha", "Tensor", "ops::mul_scalar::call(grad, alpha)?"),
            ("2 * grad", "Tensor", "ops::mul_scalar::call(grad, Scalar::Long(2))?"),
            ("grad / 0.5", "Tensor", "ops::div_scalar::call(grad, Scalar::Double(0.5))?"),
            ("grad + x", "Tensor", "ops::add::call(grad, x, Scalar::Long(1))?"),
            ("0 < x", "Tensor", "ops::gt_scalar::call(x, Scalar::Long(0))?"),
            (
                "1 - x",
                "Tensor",
                "ops::sub_::call(&ops::fill__scalar::call(&ops::empty_like::call(x, None, None, \
                 None, None, Some(MemoryFormat::Preserve))?, Scalar::Long(1))?, x, \
                 Scalar::Long(1))?",
            ),
            ("1.0 / (1 - p)", "Float", "1.0 / (1.0 - p)"),
            ("p * (p + i)", "Float", "p * (p + i as f64)"),
            ("p == 1", "Bool", "p == 1.0"),
            ("!flag || i > 2 && flag", "Bool", "!flag || i > 2 && flag"),
        ]);
    }

    #[test]
    fn calls_choose_the_overload_by_type() {
        check(&[
            ("grad.sum()", "Tensor", "ops::sum::call(grad, None)?"),
            ("grad.sum(0)", "Tensor", "ops::sum_dim_intlist::call(grad, Some(&[0]), false, None)?"),
            ("grad.pow(x)", "Tensor", "ops::pow_tensor_tensor::call(grad, x)?"),
            ("grad.pow(2)", "Tensor", "ops::pow::call(grad, Scalar::Long(2))?"),
            ("grad.sum_symint()", "Tensor", "ops::sum::call(grad, None)?"),
            ("at::where(x > 0, grad, 0)", "Tensor", {
                "ops::where_scalarother::call(&ops::gt_scalar::call(x, Scalar::Long(0))?, grad, \
                 Scalar::Long(0))?"
            }),
            ("pow_backward(grad, x, alpha)", "Tensor", {
                "functions_manual::pow_backward(grad, x, alpha)?"
            }),
            ("mul_tensor_backward(grad, alpha, x.scalar_type())", "Tensor", {
                "functions_manual::mul_tensor_backward_scalar(grad, alpha, x.dtype())?"
            }),
            ("unsqueeze_to(grad, i, dims)", "Tensor", {
                "functions_manual::unsqueeze_to_dim(grad, i, &dims)?"
            }),
            ("not_implemented(\"f\")", "Tensor", "functions_manual::not_implemented(\"f\", \"\")?"),
        ]);
    }

    #[test]
    fn properties_and_lists_keep_their_types() {
        check(&[
            ("x.sym_sizes()", "Int[]", "x.sizes()"),
            ("x.sizes()", "Int[]", "x.sizes()"),
            ("x.sym_size(-1)", "Int", "x.try_size(-1)?"),
            (
                "grad.reshape_symint(x.sym_sizes())",
                "Tensor",
                "ops::reshape::call(grad, &x.sizes())?",
            ),
            ("grad.expand_symint({x.sym_size(0), 1})", "Tensor", {
                "ops::expand::call(grad, &[x.try_size(0)?, 1], false)?"
            }),
            ("grad.flip({{0, 1}})", "Tensor", "ops::flip::call(grad, &[0, 1])?"),
            ("std::vector<c10::SymInt>(dims.size(), 0)", "Int[]", "&vec![0; dims.len()]"),
            ("dims.back()", "Int", "dims[dims.len() - 1]"),
            ("fmap(dims, [](c10::SymInt d){return -d;})", "Int[]", {
                "dims.iter().map(|&d| -d).collect::<DimVector>()"
            }),
            ("x_info.zeros()", "Tensor", "x_info.zeros()?"),
            ("at::zeros({}, options)", "Tensor", {
                "ops::zeros::call(&[], options.dtype_opt, options.layout_opt, options.device_opt, \
                 options.pinned_memory_opt)?"
            }),
            ("at::zeros({}, grad.options())", "Tensor", {
                "{ let options = grad.options(); ops::zeros::call(&[], options.dtype_opt, \
                 options.layout_opt, options.device_opt, options.pinned_memory_opt)? }"
            }),
            (
                "std::get<0>(at::_unique(x, false))",
                "Tensor",
                "ops::_unique::call(x, false, false)?.0",
            ),
            ("TensorGeometry(x)", "TensorGeometry", "TensorGeometry::new(x)"),
        ]);
    }

    #[test]
    fn conditions_know_what_is_defined() {
        check(&[
            ("flag ? grad : x", "Tensor", {
                "if flag { Clone::clone(grad) } else { Clone::clone(x) }"
            }),
            ("grad.defined() ? grad.neg() : Tensor()", "Tensor", "ops::neg::call(grad)?"),
            ("grads[1].defined() ? grads[1] : x", "Tensor", {
                "if let Some(grads_1) = grads[1].as_ref() { Clone::clone(grads_1) } else { \
                 Clone::clone(x) }"
            }),
            ("flag && weight.defined() ? weight.neg() : grad", "Tensor", {
                "if flag && let Some(weight) = weight.as_ref() { ops::neg::call(weight)? } else { \
                 Clone::clone(grad) }"
            }),
            ("weight.defined() ? x : weight", "Tensor?", {
                "if weight.is_some() { Some(Clone::clone(x)) } else { Clone::clone(&weight) }"
            }),
            ("weight.neg()", "Tensor", "ops::neg::call(defined(weight.as_ref())?)?"),
            (
                "weight.has_value() ? std::optional<T>(weight->sym_sizes()) : std::nullopt",
                "Int[]?",
                { "weight.as_ref().map(|weight| weight.sizes())" },
            ),
            ("mode.has_value() ? std::optional<T>(mode.value()) : std::nullopt", "Str?", "mode"),
            ("mode.has_value() ? 1 : 0", "Int", "if mode.is_some() { 1 } else { 0 }"),
            ("!dtype || isDifferentiableType(*dtype)", "Bool", {
                "dtype.is_none_or(|dtype| dtype.is_floating_type() || dtype.is_complex_type())"
            }),
            ("!train.has_value() || !train.value() ? 1 : 0.5", "Float", {
                "if train.is_none_or(|train| !train) { 1.0 } else { 0.5 }"
            }),
        ]);
    }

    #[test]
    fn mistakes_name_the_formula() {
        let model = Model::load().unwrap();
        let definitions = Definitions::new(&model.parsed.native_functions, &model.names, vec![]);
        let mut scope = Scope::default();
        scope.insert("x", Value::new("x", Ty::Tensor, Form::Borrowed));
        scope.insert("p", Value::new("p", Ty::Float, Form::Owned));
        for (formula, expected) in [
            ("y * 2", "unknown name `y`"),
            ("x.fly()", "`fly` is no operator"),
            ("x.transpose(p, 0)", "no overload of `transpose` takes (Tensor, Float, Int)"),
            ("p ? x : x", "Float is not a condition"),
            ("p.sin()", "Float has no method `sin`"),
        ] {
            let mut translator = Translator::new(&definitions, scope.clone());
            let error = translator.translate(formula).unwrap_err().to_string();
            assert!(error.contains(expected) && error.contains(formula), "{error}");
        }
    }
}
