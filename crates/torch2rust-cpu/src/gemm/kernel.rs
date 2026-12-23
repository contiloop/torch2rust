// SPDX-License-Identifier: BSD-3-Clause
#[repr(C)]
pub struct Block<T> {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub a: *const T,
    pub a_k: isize,
    pub a_panel: isize,
    pub b: *const T,
    pub b_k: isize,
    pub b_panel: isize,
    pub c: *mut T,
    pub c_row: isize,
    pub accumulate: usize,
    pub scale: usize,
    pub alpha: T,
}
#[repr(C)]
pub struct Pack<T> {
    pub src: *const T,
    pub src_lane: isize,
    pub lanes: usize,
    pub k: usize,
    pub dst: *mut T,
    pub dst_k: usize,
    pub dst_group: usize,
}
