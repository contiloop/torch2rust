// SPDX-License-Identifier: BSD-3-Clause

//! Compiles the programs in `tests/programs` with the header, and runs them with the libraries.
//!
//! They run with AddressSanitizer and UndefinedBehaviorSanitizer if clang has them. On Linux, that includes
//! the search for leaks. On macOS, `leaks` does that in a second run.

mod support;

use std::collections::BTreeSet;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;
use support::{CRATE, Folder, WARNINGS, dynamic_library, include, libraries, run, source};

const SANITIZERS: &[&str] = &["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-g"];

/// Whether clang is there and has the sanitizers, which it compiles into a program and which then runs.
fn has_sanitizers() -> bool {
    static HAS_SANITIZERS: OnceLock<bool> = OnceLock::new();
    *HAS_SANITIZERS.get_or_init(|| {
        let folder = Folder::new("sanitizers");
        let (code, program) = (folder.path("empty.c"), folder.path("empty"));
        std::fs::write(&code, "int main(void) { return 0; }\n").unwrap();
        let mut compiler = Command::new("clang");
        let is_compiled = compiler.args(SANITIZERS).arg(&code).arg("-o").arg(&program).output();
        let works = is_compiled.is_ok_and(|output| output.status.success())
            && Command::new(&program).output().is_ok_and(|output| output.status.success());
        if !works {
            println!("skipped the sanitizers, because clang does not have them here");
        }
        works
    })
}

/// Compiles a program for the dynamic library in the folder of the tests.
fn compile(compiler: &str, options: &[&str], source: &Path, program: &Path) {
    let folder = libraries();
    let folder = folder.to_str().unwrap();
    let mut command = Command::new(compiler);
    command.args(options).args(WARNINGS).arg(include()).arg(source);
    command.arg(format!("-L{folder}")).args(["-ltorch2rust_c", "-lm", "-pthread"]);
    command.arg(format!("-Wl,-rpath,{folder}")).arg("-o").arg(program);
    run(&mut command);
}

/// Runs a program in all the ways that this system has, and returns what it printed first.
fn check(name: &str, arguments: &[&str]) -> String {
    let folder = Folder::new(name);
    let program = folder.path(name);
    let files = folder.path("").to_str().unwrap().to_owned();
    let command = |start: &[&str]| {
        let start = [start, &[program.to_str().unwrap()]].concat();
        let mut command = Command::new(start[0]);
        command.args(&start[1..]).env_remove("TORCH2RUST_EXPERIMENTAL_CUDA");
        command.args(arguments.iter().map(|argument| argument.replace("FOLDER", &files)));
        command
    };
    let is_linux = cfg!(target_os = "linux");
    let mut printed = Vec::new();
    if has_sanitizers() {
        let options = [&["-std=c11"], SANITIZERS].concat();
        compile("clang", &options, &source(&format!("{name}.c")), &program);
        let suppressions = format!("suppressions={CRATE}/tests/programs/leaks.txt");
        // A program asks for more memory than there is, and wants NULL as from the system.
        let options = format!("allocator_may_return_null=1:detect_leaks={}", u8::from(is_linux));
        let output =
            run(command(&[]).env("ASAN_OPTIONS", options).env("LSAN_OPTIONS", suppressions));
        printed.push(output);
    }
    compile("cc", &["-std=c11"], &source(&format!("{name}.c")), &program);
    printed.push(run(&mut command(&[])));
    if cfg!(target_os = "macos") {
        let output = command(&["leaks", "--atExit", "--"]).output().unwrap();
        check_leaks(&String::from_utf8_lossy(&output.stdout));
    }
    let output = printed.remove(0);
    // The library prints nothing, not even for an error. The sanitizer warns of the memory that is not there.
    let text = String::from_utf8_lossy(&output.stderr);
    let mut lines = text.lines().filter(|line| !line.contains("Sanitizer failed to allocate"));
    assert_eq!(lines.next(), None, "{name}");
    let text = String::from_utf8(output.stdout).unwrap();
    println!("{name}: {text}");
    text
}

/// Fails if `leaks` has found any memory that is lost.
///
/// It reports the hash table of a static in a library of CubeCL now and then, which is made once and stays until
/// the program ends. Such a table has only a pointer to its middle, and `leaks` misses a pointer into a block of
/// more than a page if it points behind the first one: `static char* p = (char*)malloc(425984) + 16384;` is a leak
/// for it as well.
fn check_leaks(report: &str) {
    if report.contains(" 0 leaks for 0 total leaked bytes") {
        return;
    }
    assert!(report.contains(" total leaked bytes"), "`leaks` did not work: {report}");
    let stacks: Vec<&str> = report.split("\nSTACK OF ").skip(1).collect();
    assert!(!stacks.is_empty(), "{report}");
    for stack in stacks {
        let belongs_to_static = stack.contains("ROOT LEAK") && stack.contains("4sync9lazy_lock");
        assert!(belongs_to_static, "{stack}");
    }
}

#[test]
fn a_session() {
    assert!(check("session", &["FOLDER"]).ends_with("the session is over\n"));
}

#[test]
fn every_mistake_is_an_error() {
    check("errors", &["FOLDER"]);
}

#[test]
fn threads_share_handles() {
    check("threads", &[]);
}

#[test]
fn cuda_has_to_be_switched_on() {
    let is_compiled = cfg!(feature = "cuda");
    let text = check("cuda", &[if is_compiled { "with" } else { "without" }]);
    assert_eq!(text.contains("is not in this library"), !is_compiled, "{text}");
}

#[test]
fn the_header_is_also_one_of_cpp() {
    let folder = Folder::new("plus");
    let program = folder.path("plus");
    compile("c++", &["-std=c++14"], &source("plus.cpp"), &program);
    run(&mut Command::new(program));
}

/// The first program that somebody sees, and the commands next to it, with both libraries.
#[test]
fn the_beginning_of_the_header_works() {
    let header = std::fs::read_to_string(format!("{CRATE}/include/torch2rust.h")).unwrap();
    let lines = header.lines().skip_while(|line| !line.starts_with("/*==")).skip(1);
    let lines = lines.take_while(|line| !line.ends_with("==*/"));
    let code: Vec<&str> = lines.filter_map(|line| line.strip_prefix(" *     ")).collect();
    let end = code.iter().position(|line| *line == "}").unwrap();
    let (program, commands) = code.split_at(end + 1);

    let folder = Folder::new("beginning");
    std::fs::write(folder.path("program.c"), program.join("\n") + "\n").unwrap();
    // The folder that `cargo xtask capi` makes, with the libraries of this test.
    for name in ["include", "lib"] {
        std::fs::create_dir(folder.path(name)).unwrap();
    }
    std::fs::copy(format!("{CRATE}/include/torch2rust.h"), folder.path("include/torch2rust.h"))
        .unwrap();
    let (dynamic, moved) = (folder.path("lib").join(dynamic_library()), folder.path("moved"));
    std::fs::copy(libraries().join(dynamic_library()), dynamic).unwrap();
    std::os::unix::fs::symlink(
        libraries().join("libtorch2rust_c.a"),
        folder.path("lib/libtorch2rust_c.a"),
    )
    .unwrap();

    let system = if cfg!(target_os = "macos") { "macOS: " } else { "Linux: " };
    let commands = commands.join("\n").replace("\\\n", " ");
    let with = |command: &str, folder: &Path| {
        let command = command.replace("DIR", folder.to_str().unwrap());
        let mut words = command.split_whitespace();
        let mut command = Command::new(words.next().unwrap());
        command.args(words).current_dir(folder);
        command
    };
    let mut commands_here = commands.lines().filter_map(|line| {
        let line = line.trim_start();
        line.strip_prefix(system).or_else(|| line.starts_with("cc ").then_some(line))
    });
    let (dynamic, static_) = (commands_here.next().unwrap(), commands_here.next().unwrap());
    let run_program = |folder: &Path| {
        let output = run(&mut Command::new(folder.join("program")));
        assert_eq!(String::from_utf8_lossy(&output.stdout), "7 10\n15 22\n");
    };
    run(&mut with(static_, &folder.path("")));
    run_program(&folder.path(""));
    run(&mut with(dynamic, &folder.path("")));
    run_program(&folder.path(""));

    // With the library next to the program, both can go to another place.
    let next_to_it = if cfg!(target_os = "macos") { "@executable_path/lib" } else { "$ORIGIN/lib" };
    let dynamic = dynamic.replace("-rpath,DIR/lib", &format!("-rpath,{next_to_it}"));
    run(&mut with(&dynamic, &folder.path("")));
    std::fs::create_dir(&moved).unwrap();
    for name in ["program", "lib"] {
        std::fs::rename(folder.path(name), moved.join(name)).unwrap();
    }
    run_program(&moved);
}

/// The dynamic library has the functions of the header and nothing else.
#[test]
fn only_the_functions_of_the_header_are_exported() {
    let library = libraries().join(dynamic_library());
    let options: &[&str] =
        if cfg!(target_os = "macos") { &["-gU"] } else { &["-D", "--defined-only"] };
    let output = run(Command::new("nm").args(options).arg(library));
    let output = String::from_utf8(output.stdout).unwrap();
    let symbol = |line: &str| line.split_whitespace().last().unwrap().to_owned();
    let exported: BTreeSet<String> = output.lines().map(symbol).collect();

    let abi = std::fs::read_to_string(format!("{CRATE}/abi.txt")).unwrap();
    let functions = abi.lines().filter(|line| !line.starts_with("typedef ")).filter_map(|line| {
        let (start, _) = line.split_once('(')?;
        let name = start.rsplit([' ', '*']).next()?;
        Some(if cfg!(target_os = "macos") { format!("_{name}") } else { name.to_owned() })
    });
    let declared: BTreeSet<String> = functions.collect();
    assert_eq!(declared.symmetric_difference(&exported).collect::<Vec<_>>(), Vec::<&String>::new());
    println!("{} functions", declared.len());
}

mod layouts {
    use torch2rust_c::{layers::*, optim::*, types::*};

    include!(concat!(env!("OUT_DIR"), "/layouts.rs"));
}

/// The structures have the same layout in C and in Rust.
#[test]
fn structures_are_the_same_on_both_sides() {
    let mut code = String::from("#include <stddef.h>\n#include \"torch2rust.h\"\n");
    for (name, size, fields) in layouts::LAYOUTS {
        code += &format!("_Static_assert(sizeof({name}) == {size}, \"size of {name}\");\n");
        for (field, offset) in *fields {
            code += &format!(
                "_Static_assert(offsetof({name}, {field}) == {offset}, \"{name}.{field}\");\n"
            );
        }
    }
    let folder = Folder::new("layouts");
    std::fs::write(folder.path("layouts.c"), code).unwrap();
    let mut command = Command::new("cc");
    command.args(["-std=c11", "-fsyntax-only"]).args(WARNINGS).arg(include());
    run(command.arg(folder.path("layouts.c")));
    assert!(layouts::LAYOUTS.len() > 10);
}
