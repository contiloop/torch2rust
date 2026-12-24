// SPDX-License-Identifier: BSD-3-Clause

//! Uses the crate without a word about registration, and then a shared library that does the same.

use std::ffi::{CString, c_char, c_int, c_void};
use torch2rust as torch;

unsafe extern "C" {
    fn dlopen(path: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
}

const RTLD_NOW: c_int = 2;

fn main() {
    let layer = torch::nn::Linear::new(4, 2);
    let output = torch::nn::Forward::forward(&layer, &torch::ones([3, 4]));
    output.sum().backward();
    assert_eq!(layer.weight.grad().expect("autograd works").to_vec::<f32>(), [3.0; 8]);
    println!("the program works");

    let folder = std::env::current_exe().expect("the program has a path");
    let name = format!("{}plugin{}", std::env::consts::DLL_PREFIX, std::env::consts::DLL_SUFFIX);
    let path = folder.with_file_name(name);
    let path = CString::new(path.to_str().expect("the path is text")).expect("it has no zeros");
    // SAFETY: the library was built with this program, and `derivative` has this type there.
    let derivative = unsafe {
        let library = dlopen(path.as_ptr(), RTLD_NOW);
        assert!(!library.is_null(), "cannot load {path:?}");
        let function = dlsym(library, c"derivative".as_ptr());
        assert!(!function.is_null(), "the library has no function");
        std::mem::transmute::<*mut c_void, extern "C" fn() -> f64>(function)()
    };
    assert_eq!(derivative, 12.0);
    println!("the shared library works");
}
