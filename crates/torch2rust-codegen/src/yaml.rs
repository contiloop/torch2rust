// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced torchgen/yaml_utils.py

//! A YAML document as the definitions need it: strings, booleans, lists and mappings with the line
//! on which each mapping starts.

use crate::{Error, Result, bail, ensure};
use saphyr_parser::{Event, Parser, ScalarStyle};
use std::borrow::Cow;

#[derive(Debug, Clone, PartialEq)]
pub enum Yaml<'a> {
    Null,
    Bool(bool),
    String(Cow<'a, str>),
    List(Vec<Yaml<'a>>),
    Map(Map<'a>),
}

/// The entries in the order of the file.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Map<'a> {
    pub line: usize,
    pub entries: Vec<(Cow<'a, str>, Yaml<'a>)>,
}

impl<'a> Map<'a> {
    pub fn get(&self, key: &str) -> Option<&Yaml<'a>> {
        self.entries.iter().find(|(name, _)| name == key).map(|(_, value)| value)
    }

    /// Removes an entry, so that the caller can check that nothing is left over.
    pub fn pop(&mut self, key: &str) -> Option<Yaml<'a>> {
        let index = self.entries.iter().position(|(name, _)| name == key)?;
        Some(self.entries.remove(index).1)
    }
}

impl<'a> Yaml<'a> {
    pub fn parse(text: &'a str) -> Result<Yaml<'a>> {
        let mut parser = Parser::new_from_str(text);
        let mut open: Vec<(Yaml<'a>, Option<Cow<'a, str>>)> = Vec::new();
        let mut root = None;
        while let Some(event) = parser.next_event() {
            let (event, span) = event.map_err(|e| Error::new(format!("invalid YAML: {e}")))?;
            let done = match event {
                Event::SequenceStart(..) => {
                    open.push((Yaml::List(Vec::new()), None));
                    continue;
                }
                Event::MappingStart(..) => {
                    let line = span.start.line();
                    open.push((Yaml::Map(Map { line, entries: Vec::new() }), None));
                    continue;
                }
                Event::Scalar(value, style, ..) => scalar(value, style),
                Event::SequenceEnd | Event::MappingEnd => {
                    open.pop().expect("the parser balances start and end").0
                }
                Event::Alias(_) => bail!("line {}: aliases are not used here", span.start.line()),
                _ => continue,
            };
            match open.last_mut() {
                None => root = Some(done),
                Some((Yaml::List(items), _)) => items.push(done),
                Some((Yaml::Map(map), key)) => match key.take() {
                    Some(key) => {
                        ensure!(
                            map.get(&key).is_none(),
                            "line {}: the key `{key}` is there twice",
                            span.start.line()
                        );
                        map.entries.push((key, done));
                    }
                    None => match done {
                        Yaml::String(name) => *key = Some(name),
                        other => bail!("line {}: {other:?} is no key", span.start.line()),
                    },
                },
                Some(_) => unreachable!("only lists and mappings are open"),
            }
        }
        root.ok_or_else(|| Error::new("the YAML document is empty"))
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Yaml::String(value) => Some(value),
            _ => None,
        }
    }

    pub fn into_list(self) -> Result<Vec<Yaml<'a>>> {
        match self {
            Yaml::List(items) => Ok(items),
            other => bail!("expected a list, but got {other:?}"),
        }
    }

    pub fn into_map(self) -> Result<Map<'a>> {
        match self {
            Yaml::Map(map) => Ok(map),
            other => bail!("expected a mapping, but got {other:?}"),
        }
    }
}

/// Resolves a scalar like PyYAML, which reads the definitions in the original. Numbers stay
/// strings, because no entry of the definitions is a number.
fn scalar<'a>(value: Cow<'a, str>, style: ScalarStyle) -> Yaml<'a> {
    if style != ScalarStyle::Plain {
        return Yaml::String(value);
    }
    match value.as_ref() {
        "" | "~" | "null" | "Null" | "NULL" => Yaml::Null,
        "true" | "True" | "TRUE" | "yes" | "Yes" | "YES" | "on" | "On" | "ON" => Yaml::Bool(true),
        "false" | "False" | "FALSE" | "no" | "No" | "NO" | "off" | "Off" | "OFF" => {
            Yaml::Bool(false)
        }
        _ => Yaml::String(value),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalars_have_the_types_of_pyyaml() {
        let text =
            "- name: f(int x=1) -> Tensor\n  on: [True, False, 'True', no]\n  x: \"a ? b : c\"\n";
        let document = Yaml::parse(text);
        // PyYAML reads the key `on` as a boolean too, so such a key is a mistake.
        assert!(document.unwrap_err().to_string().contains("is no key"));
        let text = text.replace("on:", "flags:");
        let entries = Yaml::parse(&text).unwrap().into_list().unwrap();
        let mut entry = entries.into_iter().next().unwrap().into_map().unwrap();
        assert_eq!(entry.line, 1);
        assert_eq!(entry.get("name").unwrap().as_str(), Some("f(int x=1) -> Tensor"));
        assert_eq!(entry.pop("x").unwrap().as_str(), Some("a ? b : c"));
        let flags = entry.pop("flags").unwrap().into_list().unwrap();
        let string = Yaml::String("True".into());
        assert_eq!(flags, [Yaml::Bool(true), Yaml::Bool(false), string, Yaml::Bool(false)]);
        assert!(entry.pop("flags").is_none());
    }

    #[test]
    fn mistakes_are_reported_with_their_line() {
        for (text, expected) in [
            ("a: 1\nb: 2\na: 3\n", "line 3: the key `a` is there twice"),
            ("a: &x 1\nb: *x\n", "line 2: aliases"),
            ("a: [1", "invalid YAML"),
            ("", "empty"),
        ] {
            let error = Yaml::parse(text).unwrap_err().to_string();
            assert!(error.contains(expected), "{error}");
        }
    }
}
