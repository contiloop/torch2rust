// SPDX-License-Identifier: BSD-3-Clause

//! Our side of `cargo xtask bench`: measures benchmarks when asked for them by name.
//!
//! A benchmark program includes this file and calls [`serve`]. The reference side has the same
//! rules in `benches/reference/harness.py`; change both together.
//!
//! With the argument `list` the program prints the names. With `serve` it reads names from the
//! standard input, one per line, and answers each with the seconds per call. Without either it does
//! nothing, because `cargo test --all-targets` starts benchmark programs too.

use std::io::{BufRead, Write};
use std::time::{Duration, Instant};

/// How long a benchmark runs before the measurement, so that caches, threads and clock speeds
/// settle.
const WARM_UP: Duration = Duration::from_millis(20);
const MEASURE: Duration = Duration::from_millis(60);

/// One benchmark: a name and a function that makes a call, prepared by the first use.
pub struct Benchmark {
    pub name: String,
    pub prepare: Box<dyn Fn() -> Box<dyn FnMut()>>,
}

impl Benchmark {
    pub fn new<F: FnMut() + 'static>(
        name: impl Into<String>,
        prepare: impl Fn() -> F + 'static,
    ) -> Benchmark {
        Benchmark { name: name.into(), prepare: Box::new(move || Box::new(prepare())) }
    }
}

/// Calls the function for a while and returns the mean seconds per call.
fn measure(call: &mut dyn FnMut()) -> f64 {
    let run = |duration: Duration, call: &mut dyn FnMut()| {
        let start = Instant::now();
        // A call may take longer than all of `duration`.
        call();
        let mut calls = 1u32;
        // Looking at the clock costs little next to eight calls.
        while start.elapsed() < duration {
            (0..8).for_each(|_| call());
            calls += 8;
        }
        start.elapsed().as_secs_f64() / f64::from(calls)
    };
    run(WARM_UP, call);
    run(MEASURE, call)
}

pub fn serve(benchmarks: &[Benchmark]) {
    let arguments: Vec<String> = std::env::args().skip(1).collect();
    match arguments.first().map(String::as_str) {
        Some("list") => {
            return benchmarks.iter().for_each(|benchmark| println!("{}", benchmark.name));
        }
        Some("serve") => {}
        _ => return eprintln!("this program belongs to `cargo xtask bench`"),
    }
    let mut prepared: Vec<Option<Box<dyn FnMut()>>> = benchmarks.iter().map(|_| None).collect();
    for name in std::io::stdin().lock().lines() {
        let name = name.expect("the names are text");
        let index = benchmarks
            .iter()
            .position(|benchmark| benchmark.name == name)
            .unwrap_or_else(|| panic!("there is no benchmark `{name}`"));
        let call = prepared[index].get_or_insert_with(|| (benchmarks[index].prepare)());
        println!("{:e}", measure(call));
        std::io::stdout().flush().expect("the reader is there");
    }
}
