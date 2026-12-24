// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   replaced torch/utils/data/_utils/__init__.py

//! What the loader does with its indices, on the main thread or on others.

#[path = "collate.rs"]
pub mod collate;
#[path = "fetch.rs"]
pub mod fetch;
#[path = "worker.rs"]
pub mod worker;
