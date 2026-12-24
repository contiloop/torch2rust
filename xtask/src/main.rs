// SPDX-License-Identifier: BSD-3-Clause

//! Development commands. Run `cargo xtask` to list them.

mod bench;
mod capi;
mod data;
mod deps;
mod header;
mod linking;
mod portmap;
mod python;
mod setup;
mod test;
mod training;
mod upstream;
mod util;
mod verify;

use std::process::ExitCode;

const USAGE: &str = "\
cargo xtask <command>

  setup              check tool versions, install the Python environment, fetch the PyTorch source
  data               download the example datasets and check their SHA-256
  portmap [--check]  write port/map.csv from the headers of the ported files, or check that it is current
  python [--debug] [--cuda]
                     build the Python package into target/python, for PYTHONPATH
  deps               check that the core crates depend on no outside tool
  header [--check]   write the header of the C interface, or check that it is current
  capi [--cuda]      build the libraries for programs in C, with their header, into target/capi
  verify             run every check but the next two
  linking            check that programs with fat LTO and shared libraries register the backends
  training           train two of the examples, one of them in C, and compare the accuracy with PyTorch
  bench [name...]    measure speed next to the reference PyTorch";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest: Vec<&str> = args.iter().skip(1).map(String::as_str).collect();
    let result = match args.first().map(String::as_str) {
        Some("setup") => setup::run(),
        Some("data") => data::run(),
        Some("portmap") => portmap::run(rest.contains(&"--check")),
        Some("python") => python::run(&rest),
        Some("deps") => deps::run(),
        Some("header") => header::run(rest.contains(&"--check")),
        Some("capi") => capi::run(&rest),
        Some("verify") => verify::run(),
        Some("linking") => linking::run(),
        Some("training") => training::run(),
        Some("bench") => bench::run(&rest),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}
