// SPDX-License-Identifier: BSD-3-Clause

#[path = "../ForeachOpsKernels.rs"]
#[allow(non_snake_case, reason = "the functions have the names of the operators")]
pub mod foreach_ops_kernels;
#[path = "../ForeachUtils.rs"]
pub mod foreach_utils;
#[path = "../FusedAdagrad.rs"]
#[allow(non_snake_case, reason = "the functions have the names of the operators")]
pub mod fused_adagrad;
#[path = "../FusedAdam.rs"]
#[allow(non_snake_case, reason = "the functions have the names of the operators")]
pub mod fused_adam;
#[path = "../FusedSGD.rs"]
#[allow(non_snake_case, reason = "the functions have the names of the operators")]
pub mod fused_sgd;
