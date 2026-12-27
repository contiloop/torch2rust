// SPDX-License-Identifier: BSD-3-Clause

//! Compiles the programs in `tests/programs` with the header, and runs them with the dynamic library.
//!
//! They run with AddressSanitizer and UndefinedBehaviorSanitizer if clang has them. On Linux, that includes
//! the search for leaks. On macOS, `leaks` does that in another run.

use super::{Folder, WARNINGS, include, libraries, run, source};
use std::fs::File;
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::OnceLock;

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
pub fn compile(compiler: &str, options: &[&str], source: &Path, program: &Path) {
    if let Some(folder) = std::env::var_os("TORCH2RUST_TEST_BIN") {
        std::fs::copy(
            Path::new(&folder).join(source.file_stem().unwrap()).with_extension("exe"),
            program,
        )
        .unwrap();
        return;
    }
    let folder = libraries();
    let folder = folder.to_str().unwrap();
    let mut command = Command::new(compiler);
    command.args(options).args(WARNINGS).arg(include()).arg(source);
    command.arg(format!("-L{folder}")).args(["-ltorch2rust_c", "-lm", "-pthread"]);
    command.arg(format!("-Wl,-rpath,{folder}")).arg("-o").arg(program);
    run(&mut command);
}

pub fn check(name: &str, arguments: &[&str]) -> String {
    check_with(name, arguments, |_| ())
}

/// Runs a program of `tests/programs` in all the ways that this system has, and returns what it printed first.
/// `FOLDER` in an argument is a folder for its files, which `look` can see after each run.
pub fn check_with(name: &str, arguments: &[&str], look: impl Fn(&Folder)) -> String {
    let folder = Folder::new(name);
    let program = folder.path(name);
    let files = folder.path("").to_str().unwrap().to_owned();
    let command = |start: &[&str]| {
        let start = [start, &[program.to_str().unwrap()]].concat();
        let mut command = Command::new(start[0]);
        command.args(&start[1..]);
        if !arguments.contains(&"cuda") {
            command.env_remove("TORCH2RUST_EXPERIMENTAL_CUDA");
        }
        command.args(arguments.iter().map(|argument| argument.replace("FOLDER", &files)));
        command
    };
    let is_linux = cfg!(target_os = "linux");
    let mut printed = Vec::new();
    // With AddressSanitizer, Metal needs seconds for each kernel. The code in C is the same on both devices.
    if !arguments.contains(&"cuda") && has_sanitizers() && !arguments.contains(&"mps") {
        let options = [&["-std=c11"], SANITIZERS].concat();
        compile("clang", &options, &source(&format!("{name}.c")), &program);
        // A program asks for more memory than there is, and wants NULL as from the system.
        let options = format!("allocator_may_return_null=1:detect_leaks={}", u8::from(is_linux));
        let output = run(command(&[]).env("ASAN_OPTIONS", options));
        look(&folder);
        printed.push(output);
    }
    compile("cc", &["-std=c11"], &source(&format!("{name}.c")), &program);
    printed.push(run(&mut command(&[])));
    look(&folder);
    if cfg!(target_os = "macos") {
        let report = folder.path("leaks.txt");
        check_leaks(&search_leaks(&|| command(&["leaks", "--atExit", "--"]), &report));
    }
    let output = printed.remove(0);
    // The default handler writes to stderr. Starting CUDA also announces its experimental status.
    let text = String::from_utf8_lossy(&output.stderr);
    let mut lines = text.lines().filter(|line| !line.contains("Sanitizer failed to allocate"));
    if name == "mnist_steps" && arguments.first() == Some(&"cuda") {
        let warning = concat!(
            "warning: The device 'cuda' of torch2rust is an experiment. Its hardware tests are incomplete on NVIDIA ",
            "GPUs, so results can be wrong. Please report what you find: ",
            env!("CARGO_PKG_REPOSITORY"),
            "/issues"
        );
        assert_eq!(lines.next(), Some(warning), "{name}");
    }
    if name == "warnings" {
        assert!(lines.next().unwrap().starts_with("UserWarning: std(): degrees of freedom"));
    }
    assert_eq!(lines.next(), None, "{name}");
    let text = String::from_utf8(output.stdout).unwrap();
    println!("{name}: {text}");
    text
}

/// Returns what `leaks` says about a program.
///
/// It stops the program where it ends and then looks at its memory. If another thread is in the middle of an
/// allocation just then, as one that compiles a kernel for the GPU can be, `leaks` gives up without a report
/// and leaves the program standing. So this tries again.
fn search_leaks(command: &dyn Fn() -> Command, report: &Path) -> String {
    for _ in 0..5 {
        let mut command = command();
        // A program that is left would keep a pipe open.
        command.stdout(File::create(report).unwrap()).stderr(Stdio::null()).process_group(0);
        let mut leaks = command.spawn().unwrap();
        leaks.wait().unwrap();
        // SAFETY: this only ends what `leaks` has started.
        unsafe { libc::kill(-(leaks.id() as i32), libc::SIGKILL) };
        let text = String::from_utf8_lossy(&std::fs::read(report).unwrap()).into_owned();
        if text.contains(" total leaked bytes") {
            return text;
        }
        println!("`leaks` gave up; trying again");
    }
    panic!("`leaks` gave up five times");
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
    let stacks: Vec<&str> = report.split("\nSTACK OF ").skip(1).collect();
    assert!(!stacks.is_empty(), "{report}");
    for stack in stacks {
        let belongs_to_static = stack.contains("ROOT LEAK") && stack.contains("4sync9lazy_lock");
        assert!(belongs_to_static, "{stack}");
    }
}
