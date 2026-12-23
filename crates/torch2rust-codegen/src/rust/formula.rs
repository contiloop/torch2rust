// SPDX-License-Identifier: BSD-3-Clause

//! The subset of C++ in which `derivatives.yaml` states its formulas: calls, methods, operators,
//! the conditional operator, literals, initializer lists and one form of lambda.

use crate::{Error, Result, bail, ensure};
use std::fmt;

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// A name with its namespaces, such as `at::where` or `M_PI`.
    Name(String),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    /// `name<template>(args)`. The template arguments stay text.
    Call {
        name: String,
        template: Option<String>,
        args: Vec<Expr>,
    },
    /// `object.name(args)` or `object->name(args)`.
    Method {
        object: Box<Expr>,
        is_arrow: bool,
        name: String,
        args: Vec<Expr>,
    },
    Index(Box<Expr>, Box<Expr>),
    Unary(UnaryOp, Box<Expr>),
    Binary(BinaryOp, Box<Expr>, Box<Expr>),
    Conditional(Box<Expr>, Box<Expr>, Box<Expr>),
    /// `{a, b}`.
    List(Vec<Expr>),
    /// `[](Type name){return body;}`.
    Lambda {
        parameter: String,
        body: Box<Expr>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Minus,
    Not,
    Dereference,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Or,
    And,
    BitAnd,
    Equal,
    NotEqual,
    Less,
    LessEqual,
    Greater,
    GreaterEqual,
    Add,
    Subtract,
    Multiply,
    Divide,
}

impl BinaryOp {
    const ALL: [BinaryOp; 13] = [
        BinaryOp::Or,
        BinaryOp::And,
        BinaryOp::BitAnd,
        BinaryOp::Equal,
        BinaryOp::NotEqual,
        BinaryOp::Less,
        BinaryOp::LessEqual,
        BinaryOp::Greater,
        BinaryOp::GreaterEqual,
        BinaryOp::Add,
        BinaryOp::Subtract,
        BinaryOp::Multiply,
        BinaryOp::Divide,
    ];

    pub fn symbol(self) -> &'static str {
        match self {
            BinaryOp::Or => "||",
            BinaryOp::And => "&&",
            BinaryOp::BitAnd => "&",
            BinaryOp::Equal => "==",
            BinaryOp::NotEqual => "!=",
            BinaryOp::Less => "<",
            BinaryOp::LessEqual => "<=",
            BinaryOp::Greater => ">",
            BinaryOp::GreaterEqual => ">=",
            BinaryOp::Add => "+",
            BinaryOp::Subtract => "-",
            BinaryOp::Multiply => "*",
            BinaryOp::Divide => "/",
        }
    }

    /// Binds more tightly when larger.
    fn precedence(self) -> u8 {
        match self {
            BinaryOp::Or => 1,
            BinaryOp::And => 2,
            BinaryOp::BitAnd => 3,
            BinaryOp::Equal | BinaryOp::NotEqual => 4,
            BinaryOp::Less | BinaryOp::LessEqual | BinaryOp::Greater | BinaryOp::GreaterEqual => 5,
            BinaryOp::Add | BinaryOp::Subtract => 6,
            BinaryOp::Multiply | BinaryOp::Divide => 7,
        }
    }
}

impl Expr {
    pub fn parse(text: &str) -> Result<Expr> {
        let parse = || {
            let mut parser = Parser { tokens: tokenize(text)?, position: 0 };
            let expr = parser.conditional()?;
            match parser.peek() {
                None => Ok(expr),
                Some(token) => bail!("unexpected `{token}`"),
            }
        };
        parse().map_err(|e: Error| Error::new(format!("cannot parse the formula `{text}`: {e}")))
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Token {
    Name(String),
    Int(i64),
    Float(f64),
    Str(String),
    Symbol(&'static str),
}

impl fmt::Display for Token {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Token::Name(name) => f.write_str(name),
            Token::Int(value) => write!(f, "{value}"),
            Token::Float(value) => write!(f, "{value:?}"),
            Token::Str(value) => write!(f, "{value:?}"),
            Token::Symbol(symbol) => f.write_str(symbol),
        }
    }
}

/// Longer symbols come first.
const SYMBOLS: &[&str] = &[
    "->", "==", "!=", "<=", ">=", "&&", "||", "+", "-", "*", "/", "<", ">", "!", "?", ":", "(",
    ")", "[", "]", "{", "}", ",", ";", ".", "&",
];

fn tokenize(text: &str) -> Result<Vec<Token>> {
    let mut tokens = Vec::new();
    let mut rest = text.trim_start();
    while let Some(first) = rest.bytes().next() {
        let length =
            |is_part: fn(u8) -> bool| rest.bytes().position(|b| !is_part(b)).unwrap_or(rest.len());
        let used = if let Some(comment) = rest.strip_prefix("/*") {
            let end = comment.find("*/").ok_or_else(|| Error::new("a comment has no end"))?;
            end + 4
        } else if first == b'"' {
            let end = rest[1..].find('"').ok_or_else(|| Error::new("a string has no end"))?;
            ensure!(!rest[1..=end].contains('\\'), "escapes in strings are not supported");
            tokens.push(Token::Str(rest[1..=end].to_owned()));
            end + 2
        } else if first.is_ascii_digit() {
            let end = length(|b| b.is_ascii_digit() || b == b'.');
            let number = &rest[..end];
            let token = if number.contains('.') {
                number.parse().map(Token::Float).ok()
            } else {
                number.parse().map(Token::Int).ok()
            };
            tokens.push(token.ok_or_else(|| Error::new(format!("illegal number {number}")))?);
            end
        } else if first.is_ascii_alphabetic() || first == b'_' || rest.starts_with("::") {
            // Namespaces are part of the name. A leading `::` says nothing new.
            let mut end = 0;
            loop {
                end += rest[end..]
                    .bytes()
                    .take_while(|b| b.is_ascii_alphanumeric() || *b == b'_')
                    .count();
                if !rest[end..].starts_with("::") {
                    break;
                }
                end += 2;
            }
            tokens.push(Token::Name(rest[..end].trim_start_matches("::").to_owned()));
            end
        } else {
            let symbol = SYMBOLS.iter().find(|symbol| rest.starts_with(**symbol));
            let symbol = symbol.ok_or_else(|| Error::new(format!("unexpected `{rest}`")))?;
            tokens.push(Token::Symbol(symbol));
            symbol.len()
        };
        rest = rest[used..].trim_start();
    }
    Ok(tokens)
}

/// The names after which `<` opens template arguments instead of comparing.
const TEMPLATES: &[&str] = &[
    "std::tuple",
    "std::vector",
    "std::optional",
    "std::get",
    "at::OptionalArrayRef",
    "c10::OptionalArrayRef",
];

struct Parser {
    tokens: Vec<Token>,
    position: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.position)
    }

    fn next(&mut self) -> Result<Token> {
        let token = self.peek().cloned().ok_or_else(|| Error::new("it ends too early"))?;
        self.position += 1;
        Ok(token)
    }

    fn accept(&mut self, symbol: &str) -> bool {
        let is_next = matches!(self.peek(), Some(Token::Symbol(s)) if *s == symbol);
        self.position += usize::from(is_next);
        is_next
    }

    fn expect(&mut self, symbol: &str) -> Result<()> {
        if self.accept(symbol) {
            return Ok(());
        }
        let found = self.peek().map_or("the end".to_owned(), |token| format!("`{token}`"));
        bail!("expected `{symbol}`, found {found}")
    }

    fn expect_name(&mut self) -> Result<String> {
        match self.next()? {
            Token::Name(name) => Ok(name),
            other => bail!("expected a name, found `{other}`"),
        }
    }

    fn conditional(&mut self) -> Result<Expr> {
        let condition = self.binary(0)?;
        if !self.accept("?") {
            return Ok(condition);
        }
        let then = self.conditional()?;
        self.expect(":")?;
        let otherwise = self.conditional()?;
        Ok(Expr::Conditional(Box::new(condition), Box::new(then), Box::new(otherwise)))
    }

    /// Reads operators that bind more tightly than `minimum`.
    fn binary(&mut self, minimum: u8) -> Result<Expr> {
        let mut left = self.unary()?;
        while let Some(Token::Symbol(symbol)) = self.peek() {
            let op = BinaryOp::ALL.into_iter().find(|op| op.symbol() == *symbol);
            let Some(op) = op.filter(|op| op.precedence() > minimum) else { break };
            self.position += 1;
            let right = self.binary(op.precedence())?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn unary(&mut self) -> Result<Expr> {
        for (symbol, op) in
            [("-", UnaryOp::Minus), ("!", UnaryOp::Not), ("*", UnaryOp::Dereference)]
        {
            if self.accept(symbol) {
                return Ok(match (op, self.unary()?) {
                    (UnaryOp::Minus, Expr::Int(value)) => Expr::Int(-value),
                    (UnaryOp::Minus, Expr::Float(value)) => Expr::Float(-value),
                    (op, operand) => Expr::Unary(op, Box::new(operand)),
                });
            }
        }
        self.postfix()
    }

    fn postfix(&mut self) -> Result<Expr> {
        let mut expr = self.primary()?;
        loop {
            let is_arrow = self.accept("->");
            expr = if is_arrow || self.accept(".") {
                let name = self.expect_name()?;
                self.expect("(")?;
                let args = self.list(")")?;
                Expr::Method { object: Box::new(expr), is_arrow, name, args }
            } else if self.accept("[") {
                let index = self.conditional()?;
                self.expect("]")?;
                Expr::Index(Box::new(expr), Box::new(index))
            } else {
                return Ok(expr);
            };
        }
    }

    fn primary(&mut self) -> Result<Expr> {
        Ok(match self.next()? {
            Token::Int(value) => Expr::Int(value),
            Token::Float(value) => Expr::Float(value),
            Token::Str(value) => Expr::Str(value),
            Token::Symbol("(") => {
                let inner = self.conditional()?;
                self.expect(")")?;
                inner
            }
            Token::Symbol("{") => Expr::List(self.list("}")?),
            Token::Symbol("[") => self.lambda()?,
            Token::Name(name) => {
                let template = if TEMPLATES.contains(&name.as_str()) && self.accept("<") {
                    Some(self.template()?)
                } else {
                    None
                };
                if self.accept("(") {
                    Expr::Call { name, template, args: self.list(")")? }
                } else {
                    match name.as_str() {
                        "true" => Expr::Bool(true),
                        "false" => Expr::Bool(false),
                        _ => Expr::Name(name),
                    }
                }
            }
            other => bail!("unexpected `{other}`"),
        })
    }

    fn list(&mut self, end: &str) -> Result<Vec<Expr>> {
        let mut items = Vec::new();
        if self.accept(end) {
            return Ok(items);
        }
        loop {
            items.push(self.conditional()?);
            if self.accept(end) {
                return Ok(items);
            }
            self.expect(",")?;
        }
    }

    fn template(&mut self) -> Result<String> {
        let mut text = String::new();
        while !self.accept(">") {
            text += &self.next()?.to_string();
        }
        Ok(text)
    }

    fn lambda(&mut self) -> Result<Expr> {
        self.expect("]")?;
        self.expect("(")?;
        self.expect_name()?;
        let parameter = self.expect_name()?;
        self.expect(")")?;
        self.expect("{")?;
        ensure!(self.expect_name()? == "return", "a lambda must be a single return");
        let body = Box::new(self.conditional()?);
        self.expect(";")?;
        self.expect("}")?;
        Ok(Expr::Lambda { parameter, body })
    }
}

/// Prints the expression with a parenthesis around every operator, which shows how it was read.
impl fmt::Display for Expr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let join =
            |items: &[Expr]| items.iter().map(Expr::to_string).collect::<Vec<_>>().join(", ");
        match self {
            Expr::Name(name) => f.write_str(name),
            Expr::Int(value) => write!(f, "{value}"),
            Expr::Float(value) => write!(f, "{value:?}"),
            Expr::Bool(value) => write!(f, "{value}"),
            Expr::Str(value) => write!(f, "\"{value}\""),
            Expr::Call { name, template: None, args } => write!(f, "{name}({})", join(args)),
            Expr::Call { name, template: Some(template), args } => {
                write!(f, "{name}<{template}>({})", join(args))
            }
            Expr::Method { object, is_arrow, name, args } => {
                write!(f, "{object}{}{name}({})", if *is_arrow { "->" } else { "." }, join(args))
            }
            Expr::Index(object, index) => write!(f, "{object}[{index}]"),
            Expr::Unary(op, operand) => {
                let symbol = match op {
                    UnaryOp::Minus => "-",
                    UnaryOp::Not => "!",
                    UnaryOp::Dereference => "*",
                };
                write!(f, "({symbol}{operand})")
            }
            Expr::Binary(op, left, right) => write!(f, "({left} {} {right})", op.symbol()),
            Expr::Conditional(condition, then, otherwise) => {
                write!(f, "({condition} ? {then} : {otherwise})")
            }
            Expr::List(items) => write!(f, "{{{}}}", join(items)),
            Expr::Lambda { parameter, body } => write!(f, "[]({parameter}){{return {body};}}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formulas_are_read_with_the_precedence_of_cpp() {
        for (text, expected) in [
            ("grad * other.conj()", "(grad * other.conj())"),
            ("-grad * self / 2", "(((-grad) * self) / 2)"),
            ("a - b - c * d + e", "(((a - b) - (c * d)) + e)"),
            ("grad * -self.sin()", "(grad * (-self.sin()))"),
            ("a ? b : c ? d : e", "(a ? b : (c ? d : e))"),
            ("a || b && !c", "(a || (b && (!c)))"),
            ("(self == 0.) & (other <= -1.)", "((self == 0.0) & (other <= -1.0))"),
            ("f(/*x=*/ {{0, 0}}, g[1])", "f({{0, 0}}, g[1])"),
            ("std::tuple<Tensor, Tensor>()", "std::tuple<Tensor,Tensor>()"),
            ("std::get<0>(at::_unique(index))", "std::get<0>(at::_unique(index))"),
            ("a < b", "(a < b)"),
            ("bias->sym_sizes()", "bias->sym_sizes()"),
            ("!dtype || f(*dtype)", "((!dtype) || f((*dtype)))"),
            ("fmap(x, [](c10::SymInt i){return -i;})", "fmap(x, [](i){return (-i);})"),
            ("f(::std::nullopt, \"trunc\")", "f(std::nullopt, \"trunc\")"),
        ] {
            assert_eq!(Expr::parse(text).unwrap().to_string(), expected);
        }
    }

    #[test]
    fn mistakes_are_explained() {
        for (text, expected) in [
            ("f(a", "expected `,`, found the end"),
            ("a b", "unexpected `b`"),
            ("a ? b", "expected `:`"),
            ("f(#)", "unexpected `#)`"),
            ("\"a", "a string has no end"),
        ] {
            let error = Expr::parse(text).unwrap_err().to_string();
            assert!(error.contains(expected) && error.contains(text), "{error}");
        }
    }
}
