// SPDX-License-Identifier: BSD-3-Clause

//! Ask the same code generator as the build, including operators needed by gradients.

use torch2rust_codegen::{Codegen, Model, Selection};

pub fn selected() -> Result<(), String> {
    let model = Model::load().map_err(|e| e.to_string())?;
    let codegen = Codegen::new(&model, &Selection::stage1()).map_err(|e| e.to_string())?;
    for operator in codegen.operators {
        if !operator.is_unsupported() {
            println!("{}", operator.name());
        }
    }
    Ok(())
}

pub fn inventory(args: &[&str]) -> Result<(), String> {
    crate::util::run(".venv/bin/python", &[&["port/inventory.py"][..], args].concat())
}

pub fn run(args: &[&str]) -> Result<(), String> {
    let command = [&["python/tools/missing_names.py"][..], args].concat();
    let status = crate::python::command(true, &command).status().map_err(|e| e.to_string())?;
    if status.success() { Ok(()) } else { Err(format!("name coverage failed ({status})")) }
}
