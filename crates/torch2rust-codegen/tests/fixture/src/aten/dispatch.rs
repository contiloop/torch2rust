// SPDX-License-Identifier: BSD-3-Clause

//! The dispatcher: for every operator a table that says which kernel a set of keys calls.

use super::ops::OperatorInfo;
use parking_lot::Mutex;
use std::sync::OnceLock;
use torch2rust_c10::dispatch_key::{NUM_BACKENDS, NUM_RUNTIME_ENTRIES, to_functionality_key};
use torch2rust_c10::dispatch_key_set::{
    AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW, get_backend_key_set_from_autograd,
    highest_priority_backend_type_id, is_included_in_alias,
};
use torch2rust_c10::local_dispatch_key_set::tls_local_dispatch_key_set;
use torch2rust_c10::tensor_options::dispatch_key_to_device_type;
use torch2rust_c10::{BackendComponent, DispatchKey, DispatchKeySet, Error, Result, torch_error};

/// A kernel. The autograd kernels also get the keys with which they were called.
#[derive(Debug, Clone, Copy)]
pub enum KernelFunction<K, KK> {
    Unkeyed(K),
    Keyed(KK),
}

/// The kernels of one operator. Registering ends with the first call.
pub struct OperatorHandle<K: 'static, KK: 'static> {
    info: &'static OperatorInfo,
    registered: Mutex<Vec<(DispatchKey, KernelFunction<K, KK>)>>,
    table: OnceLock<Table<K, KK>>,
}

struct Table<K, KK> {
    kernels: Box<[Option<KernelFunction<K, KK>>]>,
    /// The keys that have a kernel or belong to a backend, for each backend. The others are
    /// skipped.
    considered: [DispatchKeySet; NUM_BACKENDS as usize],
}

impl<K: Copy, KK: Copy> OperatorHandle<K, KK> {
    pub const fn new(info: &'static OperatorInfo) -> Self {
        OperatorHandle { info, registered: Mutex::new(Vec::new()), table: OnceLock::new() }
    }

    /// Adds a kernel for a key or for all keys of an alias.
    pub fn register(&self, key: DispatchKey, kernel: KernelFunction<K, KK>) {
        assert!(self.table.get().is_none(), "{} was called before {key}", self.info.name);
        self.registered.lock().push((key, kernel));
    }

    /// The keys that decide about a call: those of the tensors and of the thread.
    #[inline]
    pub fn key_set(&self, tensors: DispatchKeySet) -> DispatchKeySet {
        let local = tls_local_dispatch_key_set();
        let keys = (tensors | local.included) - local.excluded;
        keys & self.table().considered[keys.get_backend_index().min(NUM_BACKENDS as usize - 1)]
    }

    #[inline]
    pub fn lookup(&self, keys: DispatchKeySet) -> Result<KernelFunction<K, KK>> {
        self.table().kernels[keys.get_dispatch_table_index_for_dispatch_key_set()]
            .ok_or_else(|| missing_kernel(self.info, keys))
    }

    #[inline]
    fn table(&self) -> &Table<K, KK> {
        self.table.get_or_init(|| self.compute_table())
    }

    fn compute_table(&self) -> Table<K, KK> {
        let registered = self.registered.lock();
        let mut kernels = vec![None; usize::from(NUM_RUNTIME_ENTRIES)].into_boxed_slice();
        let mut considered = [DispatchKeySet::FULL; NUM_BACKENDS as usize];
        for key in DispatchKeySet::FULL.iter() {
            let keys = DispatchKeySet::from(key);
            let kernel = find_kernel(&registered, key);
            kernels[keys.get_dispatch_table_index_for_dispatch_key_set()] = kernel;
            let is_optional = key == DispatchKey::BackendSelect
                || AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW.has(to_functionality_key(key));
            if kernel.is_none() && is_optional {
                let has_backend = keys.highest_backend_key() != BackendComponent::InvalidBit;
                for (backend, considered) in considered.iter_mut().enumerate() {
                    if !has_backend || backend == keys.get_backend_index() {
                        *considered = considered.remove(key);
                    }
                }
            }
        }
        Table { kernels, considered }
    }
}

/// `OperatorEntry::computeDispatchTableEntryWithDebug`: a kernel for exactly this key comes first,
/// then those for aliases.
fn find_kernel<T: Copy>(registered: &[(DispatchKey, T)], key: DispatchKey) -> Option<T> {
    let find = |key| registered.iter().rev().find(|(k, _)| *k == key).map(|(_, kernel)| *kernel);
    let find_alias = |alias| find(alias).filter(|_| is_included_in_alias(key, alias));
    let has_explicit = find(DispatchKey::CompositeExplicitAutograd).is_some()
        || find(DispatchKey::CompositeExplicitAutogradNonFunctional).is_some();
    // Autograd wraps a composite operator only if a backend has a kernel for the whole.
    let backends = get_backend_key_set_from_autograd(key);
    let has_backend_kernel =
        has_explicit || registered.iter().any(|(k, _)| !k.is_alias() && backends.has(*k));
    find(key)
        .or_else(|| find_alias(DispatchKey::CompositeExplicitAutogradNonFunctional))
        .or_else(|| find_alias(DispatchKey::CompositeExplicitAutograd))
        .or_else(|| {
            find_alias(DispatchKey::CompositeImplicitAutograd)
                .filter(|_| backends.is_empty() || !has_backend_kernel)
        })
        .or_else(|| find_alias(DispatchKey::Autograd))
}

/// The two halves of a structured operator.
pub struct StructuredHandle<M: 'static, I: 'static> {
    info: &'static OperatorInfo,
    meta: OnceLock<M>,
    kernels: [OnceLock<I>; NUM_BACKENDS as usize],
}

impl<M: Copy, I: Copy> StructuredHandle<M, I> {
    pub const fn new(info: &'static OperatorInfo) -> Self {
        StructuredHandle {
            info,
            meta: OnceLock::new(),
            kernels: [const { OnceLock::new() }; NUM_BACKENDS as usize],
        }
    }

    pub fn register_meta(&self, meta: M) {
        assert!(self.meta.set(meta).is_ok(), "{} has a shape function already", self.info.name);
    }

    /// Adds the kernel of the backend to which the key belongs.
    pub fn register(&self, key: DispatchKey, kernel: I) {
        let backend = DispatchKeySet::from(key).get_backend_index();
        assert!(
            self.kernels[backend].set(kernel).is_ok(),
            "{} has a kernel for {key} already",
            self.info.name
        );
    }

    pub fn lookup(&self, keys: DispatchKeySet) -> Result<(M, I)> {
        let kernel = self.kernels.get(keys.get_backend_index()).and_then(OnceLock::get);
        match (self.meta.get(), kernel) {
            (Some(meta), Some(kernel)) => Ok((*meta, *kernel)),
            _ => Err(missing_kernel(self.info, keys)),
        }
    }
}

#[cold]
fn missing_kernel(info: &OperatorInfo, keys: DispatchKeySet) -> Error {
    let key = highest_priority_backend_type_id(keys);
    let device = dispatch_key_to_device_type(key).map(|device| device.to_string());
    let device = device.unwrap_or_else(|_| "unknown".to_owned());
    torch_error!(
        NotImplemented,
        "Could not run 'aten::{}' on the device '{device}' (dispatch key {}), because there is no \
         kernel for it.",
        info.name,
        keys.highest_priority_type_id()
    )
}
