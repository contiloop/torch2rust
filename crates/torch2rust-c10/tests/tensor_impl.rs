// SPDX-License-Identifier: BSD-3-Clause

//! Compares the geometry of tensors with the reference PyTorch and checks sharing.

mod common;

use common::{case, int64s, within};
use std::any::Any;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use torch2rust_c10::{
    AutogradMetaInterface, DeviceType, DispatchKey, DispatchKeySet, ErrorKind, InferenceMode,
    MemoryFormat, Result, ScalarType, Storage, TensorImpl, VariableVersion, get_cpu_allocator,
    maybe_wrap_dim,
};
use torch2rust_parity::Suite;

const LIMIT: Duration = Duration::from_secs(20);
/// Stands for an `IndexError` in the reference tables.
const RAISES: i64 = -100;

fn cpu_tensor(sizes: &[i64]) -> TensorImpl {
    let nbytes = sizes.iter().product::<i64>() as usize * 4;
    let storage = Storage::allocate(nbytes, get_cpu_allocator(), true).unwrap();
    let mut tensor =
        TensorImpl::new(storage, DispatchKeySet::from(DispatchKey::CPU), ScalarType::Float);
    tensor.get_mut().set_sizes_contiguous(sizes).unwrap();
    tensor
}

#[test]
fn geometry_matches_pytorch() {
    let suite = Suite::load("c10_tensor_impl");
    let mut count = 0;
    for case in suite.cases.iter().filter(|case| case.op == "geometry") {
        let shape = &case.inputs["sizes"].shape;
        let (views, rank) = (shape[0], shape[1]);
        let [sizes, strides] = ["sizes", "strides"].map(|name| int64s(&case.inputs[name]));
        let [flags, restrided, contiguous, numel] =
            [0, 1, 2, 3].map(|output| int64s(&case.outputs[output]));
        let row = |table: &[i64], i: usize| table[i * rank..(i + 1) * rank].to_vec();
        let key_set = DispatchKeySet::from(DispatchKey::Meta);
        let mut tensor =
            TensorImpl::without_storage(key_set, ScalarType::Float, DeviceType::Meta.into());
        let meta = tensor.get_mut();
        for i in 0..views {
            let (sizes, strides) = (row(&sizes, i), row(&strides, i));
            let label = format!("sizes {sizes:?} with strides {strides:?}");
            meta.set_sizes_and_strides(&sizes, &strides, None).unwrap();
            assert_eq!((meta.sizes(), meta.strides()), (&*sizes, &*strides));
            assert_eq!(meta.numel(), numel[i], "{label}");
            let actual = [
                meta.is_contiguous(MemoryFormat::Contiguous),
                meta.is_contiguous(MemoryFormat::ChannelsLast),
                meta.is_contiguous(MemoryFormat::ChannelsLast3d),
                meta.is_non_overlapping_and_dense(),
            ];
            assert_eq!(actual.map(i64::from), flags[4 * i..4 * i + 4], "{label}");

            let suggested = if meta.is_strides_like(MemoryFormat::ChannelsLast) {
                MemoryFormat::ChannelsLast
            } else if meta.is_strides_like(MemoryFormat::ChannelsLast3d) {
                MemoryFormat::ChannelsLast3d
            } else {
                MemoryFormat::Contiguous
            };
            meta.empty_tensor_restride(suggested).unwrap();
            assert_eq!(meta.strides(), row(&restrided, i), "{label}");

            meta.set_sizes_contiguous(&sizes).unwrap();
            assert_eq!(meta.strides(), row(&contiguous, i), "{label}");
            count += 1;
        }
    }
    assert!(count > 1000, "only {count} views were compared");
}

#[test]
fn dimensions_wrap_as_in_pytorch() {
    let suite = Suite::load("c10_tensor_impl");
    let table = case(&suite, "size");
    let dims: Vec<i64> =
        table.args["dims"].as_array().unwrap().iter().map(|dim| dim.as_i64().unwrap()).collect();
    let encode = |result: Result<i64>| match result {
        Ok(value) => value,
        Err(error) => {
            assert_eq!(error.kind(), ErrorKind::Index);
            RAISES
        }
    };
    for (rank, expected) in int64s(&table.outputs[0]).chunks(dims.len()).enumerate() {
        let sizes: Vec<i64> = (2..2 + rank as i64).collect();
        let meta = cpu_tensor(&sizes).meta();
        let actual: Vec<i64> = dims.iter().map(|dim| encode(meta.size(*dim))).collect();
        assert_eq!(actual, expected, "rank {rank}");
    }
    let expected = int64s(&case(&suite, "wrap_scalar").outputs[0]);
    for (dim, expected) in dims.iter().zip(expected) {
        assert_eq!(maybe_wrap_dim(*dim, 0, true).is_ok(), expected != RAISES, "{dim}");
    }
}

#[test]
fn sizes_overflow_as_in_pytorch() {
    let suite = Suite::load("c10_tensor_impl");
    let cases: Vec<_> = suite.cases.iter().filter(|case| case.op == "huge").collect();
    assert!(cases.iter().any(|case| case.error.is_some()));
    assert!(cases.iter().any(|case| case.error.is_none()));
    for case in cases {
        let sizes: Vec<i64> =
            case.args["sizes"].as_array().unwrap().iter().map(|n| n.as_i64().unwrap()).collect();
        let result = cpu_tensor(&[0]).get_mut().set_sizes_contiguous(&sizes);
        assert_eq!(result.is_err(), case.error.is_some(), "{sizes:?}");
    }
}

#[test]
fn a_new_tensor_is_empty_and_one_dimensional() {
    let storage = Storage::allocate(0, get_cpu_allocator(), true).unwrap();
    let tensor = TensorImpl::new(storage, DispatchKey::CPU.into(), ScalarType::Float);
    assert_eq!(
        (&tensor.sizes()[..], &tensor.strides()[..], tensor.numel()),
        (&[0][..], &[1][..], 0)
    );
    assert!(tensor.is_contiguous(MemoryFormat::Contiguous));
    assert_eq!(tensor.device().device_type(), DeviceType::CPU);
}

#[test]
fn a_failed_change_leaves_the_tensor_as_it_was() {
    let tensor = cpu_tensor(&[2, 3]);
    let before = tensor.meta();
    let huge = [i64::MAX, 4];
    for result in [
        tensor.update_meta(|meta| meta.set_sizes_contiguous(&huge)),
        tensor.update_meta(|meta| meta.set_sizes_and_strides(&huge, &[1, 1], None)),
        tensor.update_meta(|meta| meta.set_sizes_and_strides(&[2, 3], &[1], Some(4))),
        tensor.update_meta(|meta| meta.empty_tensor_restride(MemoryFormat::ChannelsLast)),
        tensor.update_meta(|meta| meta.empty_tensor_restride(MemoryFormat::Preserve)),
    ] {
        assert_eq!(result.unwrap_err().kind(), ErrorKind::Runtime);
    }
    let after = tensor.meta();
    assert_eq!((before.sizes(), before.strides()), (after.sizes(), after.strides()));
    assert_eq!((before.numel(), before.storage_offset()), (after.numel(), after.storage_offset()));
}

#[test]
fn negative_strides_become_contiguous_ones() {
    let mut tensor = cpu_tensor(&[2, 3, 4]);
    tensor.get_mut().set_sizes_and_strides(&[2, 3, 4], &[-1, -1, -1], None).unwrap();
    assert_eq!(tensor.strides()[..], [12, 4, 1]);
}

#[test]
fn bounds_cover_exactly_the_elements_of_a_view() {
    let tensor = cpu_tensor(&[4, 6]);
    let mut meta = tensor.meta();
    assert!(meta.check_storage_bounds(96).is_ok());
    assert_eq!(meta.check_storage_bounds(95).unwrap_err().kind(), ErrorKind::Runtime);
    meta.set_sizes_and_strides(&[2, 2], &[12, 3], Some(2)).unwrap();
    // The last element is at 2 + 12 + 3.
    assert!(meta.check_storage_bounds(18 * 4).is_ok());
    assert!(meta.check_storage_bounds(18 * 4 - 1).is_err());
    meta.set_sizes_and_strides(&[0, 2], &[12, 3], Some(1000)).unwrap();
    assert!(meta.check_storage_bounds(0).is_ok());
    meta.set_sizes_and_strides(&[2], &[i64::MAX], Some(2)).unwrap();
    assert!(meta.check_storage_bounds(usize::MAX).is_err());
    meta.set_storage_offset(-1);
    assert!(meta.check_storage_bounds(usize::MAX).is_err());
}

#[test]
fn versions_are_shared_as_in_pytorch() {
    let version = |tensor: &TensorImpl| i64::from(tensor.current_version().unwrap());
    let view = |base: &TensorImpl| {
        let view = TensorImpl::new_view(
            base.meta().storage().unwrap().clone(),
            base.key_set(),
            base.dtype(),
        );
        view.set_version_counter(base.version_counter()).unwrap();
        view
    };
    let x = cpu_tensor(&[4]);
    let others = [
        view(&x),
        x.shallow_copy_and_detach(x.version_counter()),
        x.shallow_copy_and_detach(VariableVersion::new(0)),
        view(&x),
    ];
    let rows = || -> Vec<i64> { std::iter::once(&x).chain(&others).map(version).collect() };
    let mut actual = Vec::new();
    x.bump_version().unwrap();
    actual.extend(rows());
    others[1].bump_version().unwrap();
    actual.extend(rows());
    others[2].bump_version().unwrap();
    actual.extend(rows());
    assert!(!x.unique_version() && others[2].unique_version());
    x.shallow_copy_from(&cpu_tensor(&[4])).unwrap();
    x.bump_version().unwrap();
    actual.extend(rows());

    let suite = Suite::load("c10_tensor_impl");
    assert_eq!(actual, int64s(&case(&suite, "versions").outputs[0]));
    assert!(!x.meta().storage().unwrap().is_alias_of(others[0].meta().storage().unwrap()));
}

#[test]
fn replacing_the_data_releases_the_old_storage() {
    let x = cpu_tensor(&[4]);
    x.bump_version().unwrap();
    let old = Arc::downgrade(x.meta().storage().unwrap().as_arc());
    x.shallow_copy_from(&cpu_tensor(&[8])).unwrap();
    assert!(old.upgrade().is_none());
    assert_eq!(x.sizes()[..], [8]);
}

#[test]
fn inference_tensors_have_no_version() {
    let inference = {
        let _mode = InferenceMode::new(true);
        cpu_tensor(&[2])
    };
    assert!(inference.is_inference());
    assert_eq!(inference.current_version().unwrap_err().kind(), ErrorKind::Runtime);
    assert_eq!(inference.bump_version().unwrap_err().kind(), ErrorKind::Runtime);
    assert!(inference.set_version_counter(VariableVersion::new(0)).is_err());
    assert!(inference.set_requires_grad(true).is_err());
    let _mode = InferenceMode::new(true);
    assert!(inference.bump_version().is_ok());
}

#[test]
fn versions_count_changes_from_many_threads() {
    let tensor = Arc::new(cpu_tensor(&[1]));
    within(LIMIT, move || {
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| (0..1000).for_each(|_| tensor.bump_version().unwrap()));
            }
        });
        assert_eq!(tensor.current_version().unwrap(), 8000);
    });
}

#[test]
fn readers_see_whole_changes_of_the_geometry() {
    let tensor = Arc::new(cpu_tensor(&[2, 3]));
    within(LIMIT, move || {
        let done = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                scope.spawn(|| {
                    while !done.load(Ordering::Relaxed) {
                        let meta = tensor.meta();
                        assert_eq!(meta.numel(), meta.sizes().iter().product::<i64>());
                        assert_eq!(meta.strides().len(), meta.dim());
                        assert!(meta.is_contiguous(MemoryFormat::Contiguous));
                    }
                });
            }
            for i in 0..20_000 {
                let sizes = &[4, 3, 2, 1, 5, 2, 3][..1 + i % 7];
                tensor.update_meta(|meta| meta.set_sizes_contiguous(sizes)).unwrap();
            }
            done.store(true, Ordering::Relaxed);
        });
    });
}

struct FakeMeta {
    requires_grad: AtomicBool,
}

impl AutogradMetaInterface for FakeMeta {
    fn set_requires_grad(&self, requires_grad: bool, _self_impl: &TensorImpl) -> Result<()> {
        self.requires_grad.store(requires_grad, Ordering::Relaxed);
        Ok(())
    }
    fn requires_grad(&self) -> bool {
        self.requires_grad.load(Ordering::Relaxed)
    }
    fn grad(&self) -> Option<Arc<TensorImpl>> {
        None
    }
    fn set_grad(&self, _grad: Option<Arc<TensorImpl>>) {}
}

#[test]
fn autograd_metadata_is_attached_once_and_downcasts() {
    let tensor = cpu_tensor(&[1]);
    assert!(!tensor.requires_grad());
    assert!(tensor.autograd_meta().is_none());
    // Without an autograd crate nothing can create the metadata.
    assert_eq!(tensor.set_requires_grad(true).unwrap_err().kind(), ErrorKind::Runtime);
    assert!(tensor.set_requires_grad(false).is_ok());

    let meta = Arc::new(FakeMeta { requires_grad: AtomicBool::new(false) });
    tensor.set_autograd_meta(meta.clone()).unwrap();
    assert!(tensor.set_autograd_meta(meta.clone()).is_err());
    tensor.set_requires_grad(true).unwrap();
    assert!(tensor.requires_grad() && meta.requires_grad());

    let any: Arc<dyn Any + Send + Sync> = tensor.autograd_meta().unwrap().clone();
    assert!(Arc::ptr_eq(&any.downcast::<FakeMeta>().unwrap(), &meta));
    let borrowed: &dyn Any = &**tensor.autograd_meta().unwrap();
    assert!(borrowed.downcast_ref::<FakeMeta>().is_some());
    assert!(tensor.shallow_copy_and_detach(VariableVersion::new(0)).autograd_meta().is_none());
}

#[test]
fn tensors_can_be_sent_and_shared() {
    fn check<T: Send + Sync>() {}
    check::<TensorImpl>();
    check::<Storage>();
    check::<VariableVersion>();
}
