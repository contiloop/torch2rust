// SPDX-License-Identifier: BSD-3-Clause

#[path = "../ForeachUtils.rs"]
pub mod foreach_utils;
#[path = "../FusedAdam.rs"]
#[allow(non_snake_case, reason = "the functions have the names of the operators")]
pub mod fused_adam;
#[path = "../FusedSGD.rs"]
#[allow(non_snake_case, reason = "the functions have the names of the operators")]
pub mod fused_sgd;
