# Rules for the code

Each rule has a check, or says what breaks.

## Port

- A file of PyTorch becomes one Rust file with its name, in the folder that corresponds to its own. Files that differ only
  in the extension (`.h`, `.cpp`, `.cu`, `.mm`, `.metal`, `.py`) become one.
- The first lines name each original with its state: `ported`, `partial … (missing: …)`, `merged`, `generated` or
  `replaced`. `cargo xtask portmap` makes `port/map.csv` from them, and `verify` fails when the map is not current. Never
  edit the map by hand.
- Names of functions stay those of the original in snake_case, because people compare the two.
- PyTorch has layers, optimizers and loaders twice, in Python and in C++. Ours follow the Python side. The C++ files are
  `merged`.
- Copyright notices of PyTorch stay. If an original contains code of others with a notice, that goes into our file and into
  `NOTICE`, because binaries need it as well. `verify` compares the originals with `NOTICE`. Both files in the crates are
  links to those at the top.

## Tests

- The test comes before the code. A Python program in `tests/parity/suites` makes calls with the real PyTorch, and Rust
  makes the same ones. No test has a number that a person has typed.
- Tolerance for a result `a` and the expected `e`. `|a-e| <= atol + rtol*|e|`, with
  1e-5 and 1.3e-6 for `float32` on the CPU, 1e-4 and 1e-4 on a GPU, 1e-7 and 1e-7 for `float64` (`Tolerance` in
  `crates/torch2rust-parity/src/lib.rs`). The operator tests ask for a little more (`cpu_tolerance` in `calls.rs`). Integers and `bool` are equal. A wider one needs an error analysis in the test.
- An intended difference from PyTorch is in one of the lists of known differences with its reason. A call that is left out
  without a reason hides mistakes.
- A test that uses a tensor registers the backends itself (`common::reference::register()` and the like in the inner
  crates). Otherwise it passes only after another test of the same program.
- A test that draws from the default generator must not run at the same time as another one.
- A stand-in backend that lets a test pass is no evidence for a real device.
- A test that cannot run on a machine prints that it was skipped.

## Crates

- c10, aten, autograd, nn and optim use only each other, codegen and macros while compiling, and `half`, `parking_lot`,
  `smallvec` and `bitflags`. No `std::fs`, `std::net`, `std::process` or `std::env`. `cargo xtask deps` checks it.
- Only c10, cpu, gpu, capi and `python/` contain `unsafe`, each block with a true `// SAFETY:`. Clippy checks that the
  comment exists.
- CubeCL appears only in gpu, PyO3 only in `python/`.
- A kernel calls no operator. It would take a lock while it holds one.
- An operator, its arguments, its defaults and its gradient are defined only by the yaml files in
  `crates/torch2rust-codegen/upstream`, which are unchanged copies. A change there would make them differ from PyTorch.

## Names and errors

- Every public function that can fail exists as `f`, which panics, and `try_f`, which returns `Result`. Inside the crates,
  everything returns `Result`.
- Optional arguments are in a structure `…Opts` of the function `f_opts`.
- The kinds of errors are defined once, in `ErrorKind` of c10. A new kind gets a new number; a number never changes its
  meaning, because C programs contain them.
- Messages follow PyTorch's text. Tests compare the kind, and the text only where a program depends on it.

- Use `torch2rust_c10::torch_warn!("…")` or `torch_warn_once!("…")` at the original condition. For a c10
  deprecation use `torch_warn!(DeprecationWarning, "…")`. Copy the message without internal paths. Operators
  already defer delivery in generated `call` functions. Outside dispatch, bind `let _warnings = torch2rust_c10::warnings::defer();`
  before taking any lock that could span a warning. A new worker must collect warnings and submit them on its caller.

## One place for each value

| value | defined in |
| --- | --- |
| version of all packages | `[workspace.package]` of `Cargo.toml` |
| version of Rust for work on the repository | `rust-toolchain.toml` |
| oldest Rust for users | `rust-version` in `Cargo.toml` |
| version and commit of PyTorch, and which files count | `xtask/src/upstream.rs` |
| operators that exist | `OPERATORS` in each family file under `crates/torch2rust-codegen/src/selection/` |
| selected overloads | `Codegen::new` and `Operator::is_unsupported` in `torch2rust-codegen`, printed by `cargo xtask selected` |
| names deferred beyond 0.2.0 and reasons for users | `port/later.txt`. Each addition needs the maintainer’s consent |
| work outstanding for 0.2.0 | one file per group in `port/pending/`. Remove entries as the package or codegen gains them |
| declarations of the C interface | the Rust functions; `torch2rust.h` and `abi.txt` in `crates/torch2rust-capi` are written from them |
| numbers in the README | `benches/RESULTS.md` |

A copy that cannot be avoided has a check in `verify` that compares it.

## Generated files

`port/map.csv`, `port/inventory.txt`, `torch2rust.h`, `abi.txt`, `THIRD_PARTY_LICENSES`, `python/src/missing_names.txt`, the `.pyi` files
and the speed table of the README are written by commands. Change their source and run the command.

`cargo xtask inventory` reads PyTorch alone. `cargo xtask names` checks that every entry belongs to exactly one of
supported, deferred or pending. A definition covers aliases and inherited members until implemented. The command checks
each expanded path against the package, then derives `missing_names.txt` for the wheel. Both have `--check` in `verify`.

## Changes

- `cargo xtask verify` has exit code 0 before a commit reaches `main`: format, clippy without warnings, all tests, and that
  the generated files are current.
- Read the result of a check before the next step that depends on it. A push to `main` cancels the check of the commit
  before it on GitHub.
- A commit has a plain sentence as its title. No task numbers and no history of the work in code or comments.
- Speed numbers in a text come from `cargo xtask bench` and name the machine, the load and the date. Numbers from a busy
  machine are called preliminary.
- Dependencies of released crates need a licence from the list in `deny.toml`. `cubecl` stays pinned with `=`, because its
  interface changes between small versions.
