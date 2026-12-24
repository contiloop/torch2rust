// SPDX-License-Identifier: BSD-3-Clause

//! Runs the tests of a program again for every kind of vector instructions.

use std::process::Command;
use torch2rust_cpu::engine::capability::{CAPABILITY_VARIABLE, CpuCapability, get_cpu_capability};

/// The name of the test that calls [`run_on_every_level`]. The programs that it starts leave it out.
pub const TEST: &str = "the_other_tests_pass_on_every_level";

/// The level belongs to the process, so each one gets a process of its own. What the processor lacks is
/// skipped, and the output says so.
pub fn run_on_every_level() {
    for capability in CpuCapability::ALL {
        if !capability.is_available() {
            println!("skipped {}: this processor does not have it", capability.name());
            continue;
        }
        if capability == get_cpu_capability() {
            continue; // The other tests of this program run on it.
        }
        let program = std::env::current_exe().unwrap();
        let output = Command::new(program)
            .env(CAPABILITY_VARIABLE, capability.name())
            .args(["--skip", TEST])
            .output()
            .unwrap();
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success(), "{} fails:\n{text}", capability.name());
        let result = text.lines().find(|line| line.starts_with("test result: "));
        println!("{}: {}", capability.name(), result.expect("the program ran its tests"));
    }
}
