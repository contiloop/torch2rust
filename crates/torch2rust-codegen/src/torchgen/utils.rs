// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torchgen/utils.py (missing: Target, mapMaybe, concatMap, FileManager, make_file_manager, dataclass_repr)

//! Helpers for the text of schemas and formulas.

use crate::{Error, Result, ensure};
use std::collections::HashMap;
use std::hash::Hash;

/// Splits `ns::name` into the namespace, if there is one, and the name (`NamespaceHelper`).
pub fn split_namespace(entity: &str, max_level: usize) -> Result<(Option<&str>, &str)> {
    let Some((namespace, name)) = entity.rsplit_once("::") else { return Ok((None, entity)) };
    ensure!(
        namespace.split("::").count() <= max_level,
        "`{entity}` has more than {max_level} levels of namespaces"
    );
    Ok((Some(namespace), name))
}

/// Splits `name.overload(params) -> returns` into the name and the parameters.
pub fn split_name_params(schema: &str) -> Result<(&str, &str)> {
    let parts = || {
        let (name, rest) = schema.split_once('(')?;
        let (params, _) = rest.rsplit_once(')')?;
        let name = name.split_once('.').map_or(name, |(base, _)| base);
        (!name.is_empty() && name.bytes().all(is_word)).then_some((name, params))
    };
    parts().ok_or_else(|| Error::new(format!("unsupported function schema: {schema}")))
}

/// Whether the byte belongs to an identifier (`\w`). The definitions are ASCII.
pub fn is_word(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_'
}

/// The places where `ident` stands as a whole word (`IDENT_REGEX`).
pub fn find_ident<'a>(text: &'a str, ident: &'a str) -> impl Iterator<Item = usize> + 'a {
    let bytes = text.as_bytes();
    text.match_indices(ident).map(|(start, _)| start).filter(move |&start| {
        let end = start + ident.len();
        (start == 0 || !is_word(bytes[start - 1])) && bytes.get(end).is_none_or(|b| !is_word(*b))
    })
}

pub fn has_ident(text: &str, ident: &str) -> bool {
    find_ident(text, ident).next().is_some()
}

pub fn replace_ident(text: &str, ident: &str, replacement: &str) -> String {
    let mut result = String::with_capacity(text.len());
    let mut done = 0;
    for start in find_ident(text, ident) {
        result.push_str(&text[done..start]);
        result.push_str(replacement);
        done = start + ident.len();
    }
    result.push_str(&text[done..]);
    result
}

/// A map that keeps the order of insertion, like the dictionaries that the original relies on.
#[derive(Debug, Clone)]
pub struct OrderedMap<K, V> {
    entries: Vec<(K, V)>,
    index: HashMap<K, usize>,
}

impl<K, V> Default for OrderedMap<K, V> {
    fn default() -> Self {
        OrderedMap { entries: Vec::new(), index: HashMap::new() }
    }
}

impl<K: Hash + Eq + Clone, V> OrderedMap<K, V> {
    pub fn get(&self, key: &K) -> Option<&V> {
        self.index.get(key).map(|&i| &self.entries[i].1)
    }

    pub fn contains_key(&self, key: &K) -> bool {
        self.index.contains_key(key)
    }

    /// Replaces the value of a key that is there already, at its old place.
    pub fn insert(&mut self, key: K, value: V) {
        match self.index.get(&key) {
            Some(&i) => self.entries[i].1 = value,
            None => {
                self.index.insert(key.clone(), self.entries.len());
                self.entries.push((key, value));
            }
        }
    }

    pub fn get_or_default(&mut self, key: K) -> &mut V
    where
        V: Default,
    {
        let i = *self.index.entry(key).or_insert_with_key(|key| {
            self.entries.push((key.clone(), V::default()));
            self.entries.len() - 1
        });
        &mut self.entries[i].1
    }

    pub fn iter(&self) -> impl Iterator<Item = (&K, &V)> {
        self.entries.iter().map(|(key, value)| (key, value))
    }

    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.entries.iter().map(|(_, value)| value)
    }

    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut V> {
        self.entries.iter_mut().map(|(_, value)| value)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identifiers_are_whole_words() {
        let formula = "grad * grads[0] + grad_x - my.grad(grad)";
        assert_eq!(find_ident(formula, "grad").collect::<Vec<_>>(), [0, 30, 35]);
        assert_eq!(replace_ident(formula, "grad", "g"), "g * grads[0] + grad_x - my.g(g)");
        assert!(!has_ident("self_t.conj()", "self"));
    }

    #[test]
    fn schemas_split() {
        assert_eq!(
            split_name_params("add.Tensor(Tensor self) -> Tensor"),
            Ok(("add", "Tensor self"))
        );
        assert!(split_name_params("add -> Tensor").is_err());
        assert_eq!(split_namespace("aten::add", 1), Ok((Some("aten"), "add")));
        assert!(split_namespace("a::b::add", 1).is_err());
    }
}
