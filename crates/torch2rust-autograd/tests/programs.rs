// SPDX-License-Identifier: BSD-3-Clause

//! Compares programs that make views, change tensors in place, use hooks and compute gradients with
//! the reference PyTorch. See `tests/parity/suites/autograd_programs.py`.

mod common;

use torch2rust_parity::Suite;

macro_rules! families {
    ($($name:ident)*) => {
        $(#[test]
        fn $name() {
            common::register();
            let suite = Suite::load("autograd_programs");
            let case = suite.cases.iter().find(|case| case.name == stringify!($name)).unwrap();
            common::program::compare(case);
        })*

        #[test]
        fn every_family_has_a_test() {
            let names = [$(stringify!($name)),*];
            let suite = Suite::load("autograd_programs");
            assert!(suite.cases.iter().all(|case| names.contains(&case.name.as_str())));
        }
    };
}

families! { views errors hooks graphs short long }
