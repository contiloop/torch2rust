// SPDX-License-Identifier: BSD-3-Clause

//! Every operator of the CPU has a kernel.

use std::collections::BTreeSet;
use torch2rust_aten::native::registration::INCOMPLETE;
use torch2rust_aten::{Tensor, ops};
use torch2rust_c10::ErrorKind;
use torch2rust_codegen::{Codegen, Model, Selection};

/// The names of the fields in the lines from `start` to the first one that is `end`.
fn fields(text: &str, start: &str, end: &str) -> BTreeSet<String> {
    let start = text.find(start).unwrap_or_else(|| panic!("no {start}")) + start.len();
    let lines = text[start..].lines().skip(1).take_while(|line| line.trim() != end);
    let name = |line: &str| {
        let line = line.trim().trim_start_matches("pub ");
        // The value of a field with a long name is in the next line.
        let name = line.strip_suffix(':').or_else(|| Some(line.split_once(": ")?.0))?;
        let is_name = name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        is_name.then(|| name.to_owned())
    };
    lines.filter_map(name).collect()
}

/// The structure takes the functions that are missing from `CpuKernels::incomplete()`, so the compiler
/// does not notice them.
#[test]
fn only_operators_of_later_tasks_are_missing() {
    let model = Model::load().unwrap();
    let generated = Codegen::new(&model, &Selection::stage1()).unwrap();
    let all = fields(&generated.aten().unwrap(), "pub struct CpuKernels {", "}");
    let source = include_str!("../src/native/registration.rs");
    let own = fields(source, "-> CpuKernels {", "..CpuKernels::incomplete()");
    assert!(all.len() > 150 && own.is_subset(&all), "{:?}", own.difference(&all));
    let missing: Vec<&String> = all.difference(&own).collect();
    let unexpected: Vec<_> =
        missing.iter().filter(|name| !INCOMPLETE.contains(&name.as_str())).collect();
    assert!(unexpected.is_empty(), "no kernel for {unexpected:?}");
}

#[test]
fn registering_twice_does_no_harm() {
    torch2rust_cpu::register();
    torch2rust_cpu::register();
    let x = Tensor::from_slice(&[1f32, 2.0], [2]);
    assert_eq!((&x + &x).to_vec::<f32>(), [2.0, 4.0]);
}

#[test]
fn a_missing_operator_says_so() {
    torch2rust_cpu::register();
    let x = Tensor::from_slice(&[1f32; 16], [1, 1, 4, 4]);
    let error = ops::avg_pool2d::call(&x, &[2, 2], &[], &[0, 0], false, true, None).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::NotImplemented);
}
