# xtask

**Owns:** the commands of `cargo xtask`: setup, data, checks, measurements, generated files, release files.

**Does not own:** steps that only GitHub does. A check in a workflow calls a command from here, so that everybody can run it.

**Must hold**
- `verify` runs all checks, also after one has failed, and names those that failed. It writes no file that git knows.
- `verify checks`, `verify rust` and `verify python` divide the same checks between jobs. Keep every check in the full run.
- `inventory` reads the reference alone. `names` asks `selected` for the actual codegen output and probes the built package.
  The refusal tests are in `port/test_names.py`.
- A command that generates a file has `--check`, which `verify` uses.
- No command installs anything outside of the project folder, publishes, or needs a token.
- The pinned PyTorch and the rule for files to port are only in `upstream.rs`.
- `deps` lists what the inner crates may use. A longer list needs a reason that holds for all systems.
- `bench` lets both sides take turns, and compares medians.

**Tests:** `cargo test -p xtask`. A check needs a test with something that it has to refuse, or it can turn green for ever.
`deps` has none yet.
