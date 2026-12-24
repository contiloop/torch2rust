// SPDX-License-Identifier: BSD-3-Clause

//! Compares thousands of operator calls with the reference PyTorch: the size, stride, offset and type
//! of every result, whether it shares memory with an argument, the kind of the error, and on the CPU
//! also the elements. See `tests/parity/suites/aten_ops.py`.

use torch2rust_parity::{aten_ops_tests, calls::AtenOps, reference};

aten_ops_tests!(reference::register, AtenOps { has_all_types: true });
