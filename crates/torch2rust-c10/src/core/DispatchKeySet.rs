// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/DispatchKeySet.h (missing: remove_DispatchKeySet_arg_from_func, C10_MOBILE_TRIM_DISPATCH_KEYS)
//   ported  c10/core/DispatchKeySet.cpp

//! Sets of dispatch keys, from which the dispatcher picks the kernel to call.
//!
//! The low 16 bits of a set hold backends and the bits above them functionalities. A key such as
//! `AutogradCPU` sets one bit of each, so a set cannot tell `{CPU, AutogradCUDA}` from
//! `{CUDA, AutogradCPU}`; Note \[DispatchKeySet Internal Representation\] in the original explains
//! why that is enough.

use crate::dispatch_key::{
    FULL_BACKEND_MASK, NUM_BACKENDS, NUM_FUNCTIONALITY_KEYS, NUM_RUNTIME_ENTRIES,
    to_backend_component, to_functionality_key, to_runtime_per_backend_functionality_key,
};
use crate::{BackendComponent, DispatchKey};
use std::fmt;
use std::ops::{BitAnd, BitOr, BitXor, Sub};

/// A set of dispatch keys. Combine the sets of several tensors with `|`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct DispatchKeySet(u64);

impl DispatchKeySet {
    pub const EMPTY: DispatchKeySet = DispatchKeySet(0);

    /// Every functionality and every backend.
    pub const FULL: DispatchKeySet =
        DispatchKeySet((1 << (NUM_BACKENDS + NUM_FUNCTIONALITY_KEYS - 1)) - 1);

    /// The keys that are handled after `key`, and `PythonDispatcher`.
    pub const fn full_after(key: DispatchKey) -> DispatchKeySet {
        let bit = NUM_BACKENDS + to_functionality_key(key) as u8 - 1;
        DispatchKeySet((1 << bit) - 1).add(DispatchKey::PythonDispatcher)
    }

    pub const fn from_raw_repr(bits: u64) -> DispatchKeySet {
        DispatchKeySet(bits)
    }

    pub const fn raw_repr(self) -> u64 {
        self.0
    }

    pub const fn from_backend(backend: BackendComponent) -> DispatchKeySet {
        match backend {
            BackendComponent::InvalidBit => Self::EMPTY,
            _ => DispatchKeySet(1 << (backend as u8 - 1)),
        }
    }

    /// `Undefined` and aliases give the empty set.
    pub const fn from_key(key: DispatchKey) -> DispatchKeySet {
        match to_functionality_key(key) {
            DispatchKey::Undefined => Self::EMPTY,
            functionality => {
                let bit = 1 << (NUM_BACKENDS + functionality as u8 - 1);
                DispatchKeySet(bit | Self::from_backend(to_backend_component(key)).0)
            }
        }
    }

    pub const fn from_keys(keys: &[DispatchKey]) -> DispatchKeySet {
        let (mut set, mut i) = (Self::EMPTY, 0);
        while i < keys.len() {
            set = set.add(keys[i]);
            i += 1;
        }
        set
    }

    /// Whether the set has the key. For `AutogradCPU`, that is any autograd key together with any
    /// `CPU` key.
    pub const fn has(self, key: DispatchKey) -> bool {
        self.has_all(Self::from_key(key))
    }

    pub const fn has_backend(self, backend: BackendComponent) -> bool {
        self.has_all(Self::from_backend(backend))
    }

    /// Whether the set has every key of `other`.
    pub const fn has_all(self, other: DispatchKeySet) -> bool {
        self.0 & other.0 == other.0
    }

    /// Whether the set has some key of `other`, which must not mix backends with per-backend
    /// functionalities.
    pub fn has_any(self, other: DispatchKeySet) -> bool {
        debug_assert!(
            other.0 & FULL_BACKEND_MASK == 0 || (other & PER_BACKEND_FUNCTIONALITIES).is_empty()
        );
        self.0 & other.0 != 0
    }

    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    /// The set with one more key.
    #[must_use]
    #[allow(clippy::should_implement_trait, reason = "the original calls it add")]
    pub const fn add(self, key: DispatchKey) -> DispatchKeySet {
        DispatchKeySet(self.0 | Self::from_key(key).0)
    }

    /// The set without the functionality of the key. The backend stays, because other keys in the
    /// set may need it.
    #[must_use]
    pub const fn remove(self, key: DispatchKey) -> DispatchKeySet {
        DispatchKeySet(self.0 & (FULL_BACKEND_MASK | !Self::from_key(key).0))
    }

    #[must_use]
    pub const fn remove_backend(self, backend: BackendComponent) -> DispatchKeySet {
        DispatchKeySet(self.0 & !Self::from_backend(backend).0)
    }

    pub const fn highest_functionality_key(self) -> DispatchKey {
        DispatchKey::ALL[index_of_highest_bit(self.0 >> NUM_BACKENDS)]
    }

    pub const fn highest_backend_key(self) -> BackendComponent {
        BackendComponent::ALL[index_of_highest_bit(self.0 & FULL_BACKEND_MASK)]
    }

    /// The key that is handled first, or `Undefined` for the empty set.
    pub const fn highest_priority_type_id(self) -> DispatchKey {
        let functionality = self.highest_functionality_key();
        if functionality.is_per_backend_functionality() {
            to_runtime_per_backend_functionality_key(functionality, self.highest_backend_key())
        } else {
            functionality
        }
    }

    /// The place of the highest key in the kernel table of an operator, which has
    /// `NUM_RUNTIME_ENTRIES` entries. Every dispatch calls this.
    #[inline]
    pub const fn get_dispatch_table_index_for_dispatch_key_set(self) -> usize {
        let entry = OFFSETS_AND_MASKS[index_of_highest_bit(self.0 >> NUM_BACKENDS)];
        // The table has no entry for `InvalidBit`, so the first backend has index 0.
        entry.offset as usize + index_of_highest_bit((self.0 & entry.mask as u64) >> 1)
    }

    /// The place of the highest backend among the entries of one functionality.
    #[inline]
    pub const fn get_backend_index(self) -> usize {
        index_of_highest_bit((self.0 & FULL_BACKEND_MASK) >> 1)
    }

    /// The runtime keys in the set, from the lowest to the highest. A per-backend functionality
    /// yields one key for each backend in the set and nothing by itself.
    pub fn iter(self) -> impl Iterator<Item = DispatchKey> {
        let backends = BackendComponent::ALL[1..].iter().filter(move |b| self.has_backend(**b));
        DispatchKey::ALL[1..usize::from(NUM_FUNCTIONALITY_KEYS)]
            .iter()
            .filter(move |key| self.has(**key))
            .flat_map(move |key| {
                let is_per_backend = key.is_per_backend_functionality();
                let combined = backends
                    .clone()
                    .filter(move |_| is_per_backend)
                    .map(|backend| to_runtime_per_backend_functionality_key(*key, *backend));
                combined.chain((!is_per_backend).then_some(*key))
            })
    }
}

/// 0 for no bit, otherwise the number of the highest bit counted from 1.
const fn index_of_highest_bit(bits: u64) -> usize {
    (u64::BITS - bits.leading_zeros()) as usize
}

/// For a functionality, its first entry in the kernel table and the backends that have one each.
#[derive(Clone, Copy)]
struct FunctionalityOffsetAndMask {
    offset: u16,
    mask: u16,
}

const _: () = assert!(NUM_BACKENDS <= 16, "the mask has 16 bits");

const OFFSETS_AND_MASKS: [FunctionalityOffsetAndMask; NUM_FUNCTIONALITY_KEYS as usize] = {
    let mut table =
        [FunctionalityOffsetAndMask { offset: 0, mask: 0 }; NUM_FUNCTIONALITY_KEYS as usize];
    let mut i = 1;
    while i < table.len() {
        let previous = table[i - 1];
        table[i].offset =
            previous.offset + if previous.mask == 0 { 1 } else { NUM_BACKENDS as u16 };
        if DispatchKey::ALL[i].is_per_backend_functionality() {
            table[i].mask = FULL_BACKEND_MASK as u16;
        }
        i += 1;
    }
    assert!(table[table.len() - 1].offset == NUM_RUNTIME_ENTRIES - 1);
    table
};

impl From<DispatchKey> for DispatchKeySet {
    fn from(key: DispatchKey) -> DispatchKeySet {
        DispatchKeySet::from_key(key)
    }
}

impl From<BackendComponent> for DispatchKeySet {
    fn from(backend: BackendComponent) -> DispatchKeySet {
        DispatchKeySet::from_backend(backend)
    }
}

impl BitOr for DispatchKeySet {
    type Output = DispatchKeySet;
    fn bitor(self, other: DispatchKeySet) -> DispatchKeySet {
        DispatchKeySet(self.0 | other.0)
    }
}

impl BitAnd for DispatchKeySet {
    type Output = DispatchKeySet;
    fn bitand(self, other: DispatchKeySet) -> DispatchKeySet {
        DispatchKeySet(self.0 & other.0)
    }
}

impl BitXor for DispatchKeySet {
    type Output = DispatchKeySet;
    fn bitxor(self, other: DispatchKeySet) -> DispatchKeySet {
        DispatchKeySet(self.0 ^ other.0)
    }
}

/// Removes functionalities only; see [`DispatchKeySet::remove`].
impl Sub for DispatchKeySet {
    type Output = DispatchKeySet;
    fn sub(self, other: DispatchKeySet) -> DispatchKeySet {
        DispatchKeySet(self.0 & (FULL_BACKEND_MASK | !other.0))
    }
}

impl fmt::Display for DispatchKeySet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("DispatchKeySet(")?;
        for (i, key) in self.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            write!(f, "{key}")?;
        }
        f.write_str(")")
    }
}

impl fmt::Debug for DispatchKeySet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

const fn union(a: DispatchKeySet, b: DispatchKeySet) -> DispatchKeySet {
    DispatchKeySet(a.0 | b.0)
}

const PER_BACKEND_FUNCTIONALITIES: DispatchKeySet = DispatchKeySet::from_keys(&[
    DispatchKey::Dense,
    DispatchKey::Quantized,
    DispatchKey::Sparse,
    DispatchKey::SparseCsr,
    DispatchKey::AutogradFunctionality,
]);

/// The bits of every backend, without a functionality.
pub const BACKEND_BITSET_MASK: DispatchKeySet = DispatchKeySet(FULL_BACKEND_MASK);

/// The autograd keys without a backend, so that they can be removed from a set.
pub const AUTOGRAD_DISPATCH_KEYSET: DispatchKeySet = DispatchKeySet::from_keys(&[
    DispatchKey::AutogradFunctionality,
    DispatchKey::AutogradOther,
    DispatchKey::AutogradNestedTensor,
]);

pub const AUTOCAST_DISPATCH_KEYSET: DispatchKeySet = DispatchKeySet::from_keys(&[
    DispatchKey::AutocastCPU,
    DispatchKey::AutocastMPS,
    DispatchKey::AutocastCUDA,
    DispatchKey::AutocastXPU,
    DispatchKey::AutocastIPU,
    DispatchKey::AutocastHPU,
    DispatchKey::AutocastXLA,
    DispatchKey::AutocastPrivateUse1,
    DispatchKey::AutocastMTIA,
    DispatchKey::AutocastMAIA,
]);

/// The keys that a thread includes at first.
pub const DEFAULT_INCLUDED_SET: DispatchKeySet =
    DispatchKeySet::from_keys(&[DispatchKey::BackendSelect, DispatchKey::ADInplaceOrView]);

/// The keys that a thread excludes at first.
pub const DEFAULT_EXCLUDED_SET: DispatchKeySet = AUTOCAST_DISPATCH_KEYSET;

pub const AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW: DispatchKeySet =
    AUTOGRAD_DISPATCH_KEYSET.add(DispatchKey::ADInplaceOrView);

pub const PYTHON_KS: DispatchKeySet =
    DispatchKeySet::from_keys(&[DispatchKey::Python, DispatchKey::PythonTLSSnapshot]);
pub const SPARSE_KS: DispatchKeySet = DispatchKeySet::from_key(DispatchKey::Sparse);
pub const SPARSE_CSR_KS: DispatchKeySet = DispatchKeySet::from_key(DispatchKey::SparseCsr);
pub const MKLDNN_KS: DispatchKeySet = DispatchKeySet::from_key(DispatchKey::MkldnnCPU);

/// The backends whose autograd key is `AutogradOther`.
pub const AUTOGRADOTHER_BACKENDS: DispatchKeySet = union(
    BACKEND_BITSET_MASK,
    DispatchKeySet::from_keys(&[
        DispatchKey::FPGA,
        DispatchKey::Vulkan,
        DispatchKey::Metal,
        DispatchKey::CustomRNGKeyId,
        DispatchKey::MkldnnCPU,
        DispatchKey::Sparse,
        DispatchKey::SparseCsr,
        DispatchKey::Quantized,
    ]),
);

/// The keys that remain after autograd.
pub const AFTER_AUTOGRAD_KEYSET: DispatchKeySet =
    DispatchKeySet::full_after(DispatchKey::AutogradOther);

/// The keys that remain after the version is raised and the view is recorded.
pub const AFTER_AD_INPLACE_OR_VIEW_KEYSET: DispatchKeySet =
    DispatchKeySet::full_after(DispatchKey::ADInplaceOrView);

/// The keys that remain after functionalization. It calls another operator than the one that was
/// dispatched, so `ADInplaceOrView` must not run either.
pub const AFTER_FUNC_KEYSET: DispatchKeySet =
    DispatchKeySet::full_after(DispatchKey::Functionalize).remove(DispatchKey::ADInplaceOrView);

/// The functionalities that belong to a backend, with every backend.
pub const BACKEND_FUNCTIONALITY_KEYS: DispatchKeySet = union(
    BACKEND_BITSET_MASK,
    DispatchKeySet::from_keys(&[
        DispatchKey::Dense,
        DispatchKey::Quantized,
        DispatchKey::Sparse,
        DispatchKey::SparseCsr,
    ]),
);

/// The keys for which `CompositeExplicitAutograd` registers a kernel.
const BACKEND_DISPATCH_KEYSET: DispatchKeySet = AUTOGRADOTHER_BACKENDS.add(DispatchKey::Dense);

/// Leaves out sparse tensors as well as XLA and Lazy, which want no kernels that alias or mutate.
const NON_FUNCTIONAL_BACKEND_DISPATCH_KEYSET: DispatchKeySet = BACKEND_DISPATCH_KEYSET
    .remove(DispatchKey::Sparse)
    .remove_backend(BackendComponent::XLABit)
    .remove_backend(BackendComponent::LazyBit);

/// The keys for which `CompositeImplicitAutograd` registers a kernel.
const MATH_DISPATCH_KEYSET: DispatchKeySet =
    union(BACKEND_DISPATCH_KEYSET, AUTOGRAD_DISPATCH_KEYSET).add(DispatchKey::NestedTensor);

const NESTED_DISPATCH_KEYSET: DispatchKeySet =
    BACKEND_BITSET_MASK.add(DispatchKey::AutogradNestedTensor).add(DispatchKey::NestedTensor);

/// Whether the key belongs to a backend. `NestedTensor` does not, because kernels for
/// `CompositeExplicitAutograd` do not work with it.
pub fn is_backend_dispatch_key(key: DispatchKey) -> bool {
    key != DispatchKey::Undefined
        && !key.is_alias()
        && key != DispatchKey::NestedTensor
        && BACKEND_DISPATCH_KEYSET.has(key)
}

/// The runtime keys that an alias stands for. Any other key stands for itself.
pub fn get_runtime_dispatch_key_set(key: DispatchKey) -> DispatchKeySet {
    match key {
        DispatchKey::Autograd => AUTOGRAD_DISPATCH_KEYSET | BACKEND_BITSET_MASK,
        DispatchKey::CompositeImplicitAutograd => MATH_DISPATCH_KEYSET,
        DispatchKey::CompositeImplicitAutogradNestedTensor => NESTED_DISPATCH_KEYSET,
        DispatchKey::CompositeExplicitAutograd => BACKEND_DISPATCH_KEYSET,
        DispatchKey::CompositeExplicitAutogradNonFunctional => {
            NON_FUNCTIONAL_BACKEND_DISPATCH_KEYSET
        }
        DispatchKey::FuncTorchBatchedDecomposition => DispatchKey::FuncTorchBatched.into(),
        key => key.into(),
    }
}

/// Whether `key` is among the runtime keys that `alias` stands for.
pub fn runtime_dispatch_key_set_has(alias: DispatchKey, key: DispatchKey) -> bool {
    match alias {
        DispatchKey::Autograd => AUTOGRAD_DISPATCH_KEYSET.has(to_functionality_key(key)),
        DispatchKey::CompositeExplicitAutograd
        | DispatchKey::CompositeExplicitAutogradNonFunctional => {
            key != DispatchKey::NestedTensor && get_runtime_dispatch_key_set(alias).has(key)
        }
        alias if alias.is_alias() => get_runtime_dispatch_key_set(alias).has(key),
        alias => alias == key,
    }
}

/// Like [`runtime_dispatch_key_set_has`], and false for `Undefined`.
pub fn is_included_in_alias(key: DispatchKey, alias: DispatchKey) -> bool {
    key != DispatchKey::Undefined && runtime_dispatch_key_set_has(alias, key)
}

/// The backend keys whose autograd key is `key`; empty for a key that is not an autograd key.
pub fn get_backend_key_set_from_autograd(key: DispatchKey) -> DispatchKeySet {
    match key {
        // The original lacks this backend here.
        DispatchKey::AutogradHIP | DispatchKey::AutogradVE | DispatchKey::AutogradMTIA => {
            DispatchKeySet::EMPTY
        }
        DispatchKey::AutogradNestedTensor => BACKEND_BITSET_MASK.add(DispatchKey::NestedTensor),
        DispatchKey::AutogradOther => AUTOGRADOTHER_BACKENDS,
        key => match (to_functionality_key(key), to_backend_component(key)) {
            (_, BackendComponent::InvalidBit) => DispatchKeySet::EMPTY,
            (DispatchKey::AutogradFunctionality, backend) => {
                to_runtime_per_backend_functionality_key(DispatchKey::Dense, backend).into()
            }
            _ => DispatchKeySet::EMPTY,
        },
    }
}

/// `ADInplaceOrView` and the autograd key of the backend. Every tensor that is not an inference
/// tensor has them.
pub const fn get_autograd_related_key_set_from_backend(
    backend: BackendComponent,
) -> DispatchKeySet {
    let autograd = match backend {
        // The original gives these two no autograd key of their own.
        BackendComponent::InvalidBit | BackendComponent::HIPBit | BackendComponent::VEBit => {
            DispatchKey::AutogradOther
        }
        backend => {
            to_runtime_per_backend_functionality_key(DispatchKey::AutogradFunctionality, backend)
        }
    };
    DispatchKeySet::from_keys(&[DispatchKey::ADInplaceOrView, autograd])
}

/// The autocast key of the backend, if it has one.
pub const fn get_autocast_related_key_set_from_backend(
    backend: BackendComponent,
) -> DispatchKeySet {
    DispatchKeySet::from_key(match backend {
        BackendComponent::CPUBit => DispatchKey::AutocastCPU,
        BackendComponent::MTIABit => DispatchKey::AutocastMTIA,
        BackendComponent::MAIABit => DispatchKey::AutocastMAIA,
        BackendComponent::XPUBit => DispatchKey::AutocastXPU,
        BackendComponent::IPUBit => DispatchKey::AutocastIPU,
        BackendComponent::HPUBit => DispatchKey::AutocastHPU,
        BackendComponent::CUDABit => DispatchKey::AutocastCUDA,
        BackendComponent::XLABit => DispatchKey::AutocastXLA,
        BackendComponent::PrivateUse1Bit => DispatchKey::AutocastPrivateUse1,
        BackendComponent::MPSBit => DispatchKey::AutocastMPS,
        _ => DispatchKey::Undefined,
    })
}

/// The highest key that belongs to a backend, including keys such as `SparseCPU`.
pub fn highest_priority_backend_type_id(set: DispatchKeySet) -> DispatchKey {
    (set & BACKEND_FUNCTIONALITY_KEYS).highest_priority_type_id()
}

/// The one key that says what kind of tensor a set belongs to, for code that asks for it.
pub fn legacy_extract_dispatch_key(set: DispatchKeySet) -> DispatchKey {
    const IGNORED: DispatchKeySet = DispatchKeySet::from_keys(&[
        DispatchKey::Functionalize,
        DispatchKey::PythonTLSSnapshot,
        DispatchKey::FuncTorchGradWrapper,
        DispatchKey::FuncTorchVmapMode,
        DispatchKey::FuncTorchBatched,
        DispatchKey::Python,
    ]);
    let kept =
        set - AUTOGRAD_DISPATCH_KEYSET_WITH_AD_INPLACE_OR_VIEW - AUTOCAST_DISPATCH_KEYSET - IGNORED;
    kept.highest_priority_type_id()
}
