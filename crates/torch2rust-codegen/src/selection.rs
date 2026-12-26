// SPDX-License-Identifier: BSD-3-Clause

//! Names selected from the YAML definitions. Each family lists its public and internal
//! operators and the exceptions for kernel registration and hand-written methods.
//! Operators needed by derivatives are added automatically.

// Concatenate at compile time to preserve the public string and slice constants.
const fn join<T: Copy, const N: usize>(mut output: [T; N], parts: &[&[T]]) -> [T; N] {
    let mut rest = output.as_mut_slice();
    let mut i = 0;
    while i < parts.len() {
        let (part, tail) = rest.split_at_mut(parts[i].len());
        part.copy_from_slice(parts[i]);
        rest = tail;
        i += 1;
    }
    output
}

macro_rules! names_of {
    ($list:ident, $($family:ident),*) => {{
        const SIZE: usize = 0 $(+ $family::$list.len() + 1)*;
        const BYTES: [u8; SIZE] = join([0; SIZE], &[$($family::$list.as_bytes(), b" ",)*]);
        match str::from_utf8(&BYTES) { Ok(s) => s, Err(_) => unreachable!() }
    }};
}

macro_rules! exceptions {
    ($list:ident, $($family:ident),*) => {{
        const SIZE: usize = 0 $(+ $family::$list.len())*;
        const NAMES: [&str; SIZE] = join([""; SIZE], &[$($family::$list),*]);
        &NAMES
    }};
}

macro_rules! families {
    ($($family:ident),*) => {
        $(mod $family;)*

        #[test]
        fn every_family_has_the_expected_names_and_overloads() {
            use crate::rust::naming::takes_dimname;
            let model = crate::Model::load().unwrap();
            for (family, list, expected) in [$( (stringify!($family), $family::OPERATORS, $family::COUNTS) ),*] {
                let names: Vec<_> = names(list).collect();
                let variants: Vec<_> = model.functions()
                    .filter(|f| names.contains(&f.func.name.name.to_string().as_str()))
                    .collect();
                let named = variants.iter().filter(|f| takes_dimname(&f.func)).count();
                assert_eq!((names.len(), variants.len(), named), expected, "{family}");
            }
        }

        /// Public operators, including all overloads.
        pub const OPERATORS: &str = names_of!(OPERATORS, $($family),*);
        /// Operators called by kernels, optimizers and manual gradients.
        pub const INTERNAL_OPERATORS: &str = names_of!(INTERNAL_OPERATORS, $($family),*);
        /// Operators for which GPU support is optional.
        pub const WITHOUT_GPU_KERNEL: &[&str] = exceptions!(WITHOUT_GPU_KERNEL, $($family),*);
        /// Operators for which each backend provides its own implementation.
        pub const FROM_EVERY_BACKEND: &[&str] = exceptions!(FROM_EVERY_BACKEND, $($family),*);
        /// Methods that handle all overloads by hand.
        pub const HAND_WRITTEN_METHODS: &[&str] = exceptions!(HAND_WRITTEN_METHODS, $($family),*);
    };
}

families!(
    pointwise,
    reductions,
    shapes,
    random,
    linalg,
    fft,
    convolution,
    layers,
    optim,
    sparse,
    amp,
    core
);

pub fn names(list: &str) -> impl Iterator<Item = &str> {
    list.split_whitespace()
}
