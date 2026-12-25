# Copy the process only while nobody is inside

**Situation.** `DataLoader` starts workers with `fork` where Python's default says so. The copy has one thread, but all locks
in the state of that moment. A test with threads that compute meanwhile hung in 3 of 3 runs.

**Decision.** Python and C count threads that are inside torch2rust. Before a copy, new threads wait and the copy waits for
those inside, 10 seconds at most (`src/util/fork.rs` of c10, registered in `src/engine/fork.rs` of cpu).

**Alternatives.** Taking or releasing each lock is impossible: every tensor and storage has some, and `parking_lot` has a
hidden table. Using only `spawn` differs from PyTorch and starts slowly.

**Consequences.** Each new language has to enter for each call. A Rust program that computes in threads and forks itself has
to do it by hand. After 10 seconds the copy is made anyway, because most copies only start another program.
