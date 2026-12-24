// SPDX-License-Identifier: BSD-3-Clause

//! `aten/src/ATen/core`.

#[path = "DistributionsHelper.rs"]
pub mod distributions_helper;
#[path = "Generator.rs"]
pub mod generator;
pub mod ivalue;
#[path = "MT19937RNGEngine.rs"]
pub mod mt19937_rng_engine;
#[path = "dispatch/OperatorEntry.rs"]
pub mod operator_entry;
#[path = "Reduction.rs"]
pub mod reduction;
#[path = "Tensor.rs"]
pub mod tensor;
#[path = "VariableHooksInterface.rs"]
pub mod variable_hooks_interface;
