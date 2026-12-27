// SPDX-License-Identifier: BSD-3-Clause

//! Development commands. Run `cargo xtask` to list them.

mod bench;
mod capi;
mod crates;
mod data;
mod deps;
mod header;
mod licences;
mod linking;
mod names;
mod notices;
mod portmap;
mod python;
mod setup;
mod speed;
mod test;
mod training;
mod upstream;
mod util;
mod verify;
mod version;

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
  licences [--check] write the licences of the dependencies in the binaries, or check that they are current
  capi [--cuda] [--archive]
                     build the libraries for programs in C into target/capi, and pack them for a release
  crates             make the packages for crates.io and train an example with them, without an upload
  version [new]      print the version of the project, or change it in every place
  inventory [--check] write or check port/inventory.txt from PyTorch alone
  selected           print every supported operator overload from codegen
  names [--check]    check coverage and write or check the Python error table
  verify [checks|rust|python]
                     run every check or just one part
  linking            check that programs with fat LTO and shared libraries register the backends
  training [rust|c|python]
                     train the examples and compare their accuracy with PyTorch
  bench [name...]    measure speed next to the reference PyTorch
  speed [--check]    write the table of the README from the measurements, or check that it is current";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let rest: Vec<&str> = args.iter().skip(1).map(String::as_str).collect();
    let result = match args.first().map(String::as_str) {
        Some("setup") => setup::run(),
        Some("selected") => names::selected(),
        Some("data") => data::run(),
        Some("portmap") => portmap::run(rest.contains(&"--check")),
        Some("python") => python::run(&rest),
        Some("deps") => deps::run(),
        Some("header") => header::run(rest.contains(&"--check")),
        Some("licences") => {
            licences::run(rest.contains(&"--check")).and_then(|()| notices::check())
        }
        Some("capi") => capi::run(&rest),
        Some("crates") => crates::run(),
        Some("version") => version::run(&rest),
        Some("verify") => verify::run(&rest),
        Some("inventory") => names::inventory(&rest),
        Some("names") => python::run(&["--debug"]).and_then(|()| names::run(&rest)),
        Some("linking") => linking::run(),
        Some("training") => training::run(&rest),
        Some("bench") => bench::run(&rest),
        Some("speed") => speed::run(rest.contains(&"--check")),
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
