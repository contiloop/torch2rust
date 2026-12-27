// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/cuda/SortUtils.cuh (missing: warp merge sort)

use super::{Elem, Kernel, Target, buffer, load, precedes};
use cubecl::prelude::*;

// SortUtils.cuh compares even the equal keys in a fixed 32-slot network.
// One lane owns each pair during a compare-exchange. Every lane reaches
// every barrier, including the padding lanes of a short row.
#[cube(launch_unchecked)]
fn small_sort<E: Numeric>(
    keys: &[E],
    values: &mut [E],
    indices: &mut [i64],
    length: u32,
    #[comptime] descending: bool,
    #[comptime] boolean: bool,
    #[define(E)] _elem: ElemType,
) {
    let lane = UNIT_POS_X;
    let base = CUBE_POS_X * length;
    let mut data = Shared::<[E]>::new_slice(32usize);
    let mut places = Shared::<[u32]>::new_slice(32usize);
    places[lane as usize] = lane;
    if lane < length {
        data[lane as usize] = load::<E, E>(keys, base + lane, boolean);
    } else {
        data[lane as usize] = E::from_int(0);
    }
    sync_cube();
    let mut size = 2u32;
    while size <= 32u32 {
        let mut stride = size / 2u32;
        while stride > 0u32 {
            let partner = lane ^ stride;
            if lane < partner {
                let a = data[lane as usize];
                let b = data[partner as usize];
                let i = places[lane as usize];
                let j = places[partner as usize];
                let before = (i < length && precedes::<E>(a, b, descending)) || j >= length;
                let reverse = (lane & size) != 0u32;
                if before == reverse {
                    data[lane as usize] = b;
                    data[partner as usize] = a;
                    places[lane as usize] = j;
                    places[partner as usize] = i;
                }
            }
            sync_cube();
            stride /= 2u32;
        }
        size *= 2u32;
    }
    if lane < length {
        values[(base + lane) as usize] = data[lane as usize];
        indices[(base + lane) as usize] = i64::cast_from(places[lane as usize]);
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(super) struct SmallSort(pub(super) Elem, pub(super) bool);

impl Kernel for SmallSort {
    fn build(&self, target: &Target) -> Box<dyn CubeKernel> {
        let (device, properties) = target.properties();
        Box::new(small_sort::SmallSort::new(
            target.settings([32, 1, 1]),
            device,
            properties,
            buffer(),
            buffer(),
            buffer(),
            (),
            self.1,
            self.0 == Elem::Bool,
            self.0.ty(),
        ))
    }
}
