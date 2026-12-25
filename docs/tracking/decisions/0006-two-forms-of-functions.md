# Two forms of each function in Rust

**Situation.** Programs that train read like formulas, `&x * 2.0 + y`, and shapes that do not fit are mistakes in the
program. A service must not stop because of one.

**Decision.** `x.matmul(&y)` panics with PyTorch's message, and `x.try_matmul(&y)` returns `Result`. Both are generated.

**Alternatives.** Only `Result` puts a `?` behind each step of a formula and rules out operators such as `+`. Only panics
leave no way to handle an error, and Python and C need one.

**Consequences.** Each public function that is written by hand needs both forms as well. Crates among themselves use only
`Result`.
