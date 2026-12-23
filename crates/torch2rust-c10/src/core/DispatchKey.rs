// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial c10/core/DispatchKey.h (missing: C10_MOBILE_TRIM_DISPATCH_KEYS)
//   partial c10/core/DispatchKey.cpp (missing: parseDispatchKey for a renamed PrivateUse1 backend)

//! The levels at which a kernel can be registered for an operator.
//!
//! A key is one of five sorts; the notes in the original explain them at length.
//!
//! - Functionalities, such as `Functionalize`, that have one kernel each.
//! - Backends without variants, such as `FPGA`, that also have one kernel each.
//! - Functionalities with one kernel per backend, such as `Dense` and `AutogradFunctionality`.
//! - The combinations of those with a backend, such as `CPU`, `SparseCPU` and `AutogradCPU`.
//! - Aliases, such as `CompositeImplicitAutograd`, that stand for several of the above when a
//!   kernel is registered.
//!
//! A key with a larger number is handled first.

use crate::dispatch_key_set::get_autograd_related_key_set_from_backend;
use crate::{DeviceType, Error, Result, torch_error};
use std::fmt;
use std::str::FromStr;

macro_rules! backend_components {
    ($($name:ident = $printed:literal,)*) => {
        /// The backends that can have kernels of their own for each per-backend functionality.
        ///
        /// When tensors of several backends meet, the one with the largest number wins, so `Meta`
        /// must stay last.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(u8)]
        pub enum BackendComponent {
            InvalidBit,
            $($name,)*
        }

        impl BackendComponent {
            /// Every backend, starting with `InvalidBit`, at the index of its number.
            pub const ALL: &'static [BackendComponent] =
                &[BackendComponent::InvalidBit, $(BackendComponent::$name),*];

            pub const END_OF_BACKEND_KEYS: BackendComponent = BackendComponent::MetaBit;
        }

        impl fmt::Display for BackendComponent {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(match self {
                    BackendComponent::InvalidBit => "InvalidBit",
                    $(BackendComponent::$name => $printed,)*
                })
            }
        }
    };
}

backend_components! {
    CPUBit = "CPUBit",
    CUDABit = "CUDABit",
    HIPBit = "HIPBit",
    XLABit = "XLABit",
    MPSBit = "MPSBit",
    IPUBit = "IPUBit",
    XPUBit = "XPUBit",
    HPUBit = "HPUBit",
    VEBit = "VEBit",
    LazyBit = "LazyBit",
    MTIABit = "MTIA",
    MAIABit = "MAIA",
    PrivateUse1Bit = "PrivateUse1Bit",
    PrivateUse2Bit = "PrivateUse2Bit",
    PrivateUse3Bit = "PrivateUse3Bit",
    MetaBit = "MetaBit",
}

macro_rules! dispatch_keys {
    ($($(#[$doc:meta])* $name:ident,)*) => {
        /// A level at which a kernel can be registered. The numbers are those of the original.
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[repr(u16)]
        pub enum DispatchKey {
            $($(#[$doc])* $name,)*
        }

        impl DispatchKey {
            /// Every key at the index of its number.
            pub const ALL: &'static [DispatchKey] = &[$(DispatchKey::$name),*];
        }
    };
}

dispatch_keys! {
    /// No key: the result of asking an empty set for its highest key.
    Undefined,

    // Functionalities, each with one bit in a `DispatchKeySet`.
    /// Per backend.
    Dense,
    FPGA,
    Vulkan,
    Metal,
    /// Per backend.
    Quantized,
    CustomRNGKeyId,
    MkldnnCPU,
    /// Per backend.
    Sparse,
    /// Per backend.
    SparseCsr,
    /// Per backend.
    NestedTensor,
    /// Chooses the backend for operators without a tensor argument.
    BackendSelect,
    Python,
    Fake,
    FuncTorchDynamicLayerBackMode,
    Functionalize,
    Named,
    Conjugate,
    Negative,
    ZeroTensor,
    /// In-place operators raise the version here, and view operators record their base.
    ADInplaceOrView,
    AutogradOther,
    /// Per backend.
    AutogradFunctionality,
    AutogradNestedTensor,
    Tracer,
    AutocastCPU,
    AutocastMTIA,
    AutocastMAIA,
    AutocastXPU,
    AutocastIPU,
    AutocastHPU,
    AutocastXLA,
    AutocastMPS,
    AutocastCUDA,
    AutocastPrivateUse1,
    FuncTorchBatched,
    BatchedNestedTensor,
    FuncTorchVmapMode,
    Batched,
    VmapMode,
    FuncTorchGradWrapper,
    DeferredInit,
    PythonTLSSnapshot,
    FuncTorchDynamicLayerFrontMode,
    TESTING_ONLY_GenericWrapper,
    TESTING_ONLY_GenericMode,
    PreDispatch,
    PythonDispatcher,
    /// Not a key; the number of functionalities.
    EndOfFunctionalityKeys,

    // The per-backend functionalities combined with every backend, in the order of
    // `BackendComponent`.
    StartOfDenseBackends,
    CPU,
    CUDA,
    HIP,
    XLA,
    MPS,
    IPU,
    XPU,
    HPU,
    VE,
    Lazy,
    MTIA,
    MAIA,
    PrivateUse1,
    PrivateUse2,
    PrivateUse3,
    Meta,
    StartOfQuantizedBackends,
    QuantizedCPU,
    QuantizedCUDA,
    QuantizedHIP,
    QuantizedXLA,
    QuantizedMPS,
    QuantizedIPU,
    QuantizedXPU,
    QuantizedHPU,
    QuantizedVE,
    QuantizedLazy,
    QuantizedMTIA,
    QuantizedMAIA,
    QuantizedPrivateUse1,
    QuantizedPrivateUse2,
    QuantizedPrivateUse3,
    QuantizedMeta,
    StartOfSparseBackends,
    SparseCPU,
    SparseCUDA,
    SparseHIP,
    SparseXLA,
    SparseMPS,
    SparseIPU,
    SparseXPU,
    SparseHPU,
    SparseVE,
    SparseLazy,
    SparseMTIA,
    SparseMAIA,
    SparsePrivateUse1,
    SparsePrivateUse2,
    SparsePrivateUse3,
    SparseMeta,
    StartOfSparseCsrBackends,
    SparseCsrCPU,
    SparseCsrCUDA,
    SparseCsrHIP,
    SparseCsrXLA,
    SparseCsrMPS,
    SparseCsrIPU,
    SparseCsrXPU,
    SparseCsrHPU,
    SparseCsrVE,
    SparseCsrLazy,
    SparseCsrMTIA,
    SparseCsrMAIA,
    SparseCsrPrivateUse1,
    SparseCsrPrivateUse2,
    SparseCsrPrivateUse3,
    SparseCsrMeta,
    StartOfNestedTensorBackends,
    NestedTensorCPU,
    NestedTensorCUDA,
    NestedTensorHIP,
    NestedTensorXLA,
    NestedTensorMPS,
    NestedTensorIPU,
    NestedTensorXPU,
    NestedTensorHPU,
    NestedTensorVE,
    NestedTensorLazy,
    NestedTensorMTIA,
    NestedTensorMAIA,
    NestedTensorPrivateUse1,
    NestedTensorPrivateUse2,
    NestedTensorPrivateUse3,
    NestedTensorMeta,
    StartOfAutogradFunctionalityBackends,
    AutogradCPU,
    AutogradCUDA,
    AutogradHIP,
    AutogradXLA,
    AutogradMPS,
    AutogradIPU,
    AutogradXPU,
    AutogradHPU,
    AutogradVE,
    AutogradLazy,
    AutogradMTIA,
    AutogradMAIA,
    AutogradPrivateUse1,
    AutogradPrivateUse2,
    AutogradPrivateUse3,
    AutogradMeta,

    // Aliases, which only registration knows. A later alias takes precedence.
    /// Every autograd key.
    Autograd,
    /// Kernels made of other operators, for which autograd needs no formula.
    CompositeImplicitAutograd,
    FuncTorchBatchedDecomposition,
    CompositeImplicitAutogradNestedTensor,
    /// Kernels made of other operators that have a formula of their own.
    CompositeExplicitAutograd,
    CompositeExplicitAutogradNonFunctional,
}

/// `Undefined` counts as a functionality.
pub const NUM_FUNCTIONALITY_KEYS: u8 = DispatchKey::EndOfFunctionalityKeys as u8;

pub const NUM_BACKENDS: u8 = BackendComponent::END_OF_BACKEND_KEYS as u8;

/// The bits of the backends in a `DispatchKeySet`.
pub const FULL_BACKEND_MASK: u64 = (1 << NUM_BACKENDS) - 1;

/// The number of entries in the kernel table of an operator.
pub const NUM_RUNTIME_ENTRIES: u16 = NUM_FUNCTIONALITY_KEYS as u16
    + num_per_backend_functionality_keys() as u16 * (NUM_BACKENDS as u16 - 1);

const _: () = assert!(NUM_BACKENDS + NUM_FUNCTIONALITY_KEYS <= 64, "a key set has 64 bits");

const fn num_per_backend_functionality_keys() -> u8 {
    let (mut count, mut i) = (0, 0);
    while i < NUM_FUNCTIONALITY_KEYS as usize {
        if DispatchKey::ALL[i].is_per_backend_functionality() {
            count += 1;
        }
        i += 1;
    }
    count
}

/// The first keys of the ranges with one key per backend. A range starts with a marker and has a
/// key for each backend after it.
const PER_BACKEND_RANGES: [(DispatchKey, DispatchKey); 6] = [
    (DispatchKey::Dense, DispatchKey::StartOfDenseBackends),
    (DispatchKey::Quantized, DispatchKey::StartOfQuantizedBackends),
    (DispatchKey::Sparse, DispatchKey::StartOfSparseBackends),
    (DispatchKey::SparseCsr, DispatchKey::StartOfSparseCsrBackends),
    (DispatchKey::NestedTensor, DispatchKey::StartOfNestedTensorBackends),
    (DispatchKey::AutogradFunctionality, DispatchKey::StartOfAutogradFunctionalityBackends),
];

impl DispatchKey {
    pub const END_OF_RUNTIME_BACKEND_KEYS: DispatchKey = DispatchKey::AutogradMeta;
    pub const START_OF_ALIAS_KEYS: DispatchKey = DispatchKey::Autograd;
    pub const END_OF_ALIAS_KEYS: DispatchKey = DispatchKey::CompositeExplicitAutogradNonFunctional;

    pub fn from_u16(number: u16) -> Option<DispatchKey> {
        Self::ALL.get(usize::from(number)).copied()
    }

    /// Whether the key stands for several others when a kernel is registered.
    pub const fn is_alias(self) -> bool {
        self as u16 >= Self::START_OF_ALIAS_KEYS as u16
    }

    /// Whether the key has a kernel for each backend.
    pub const fn is_per_backend_functionality(self) -> bool {
        matches!(
            self,
            DispatchKey::Dense
                | DispatchKey::Quantized
                | DispatchKey::Sparse
                | DispatchKey::SparseCsr
                | DispatchKey::NestedTensor
                | DispatchKey::AutogradFunctionality
        )
    }

    /// The range that the key is in, if it combines a functionality with a backend.
    const fn per_backend_range(self) -> Option<(DispatchKey, DispatchKey)> {
        let mut i = PER_BACKEND_RANGES.len();
        while i > 0 && !self.is_alias() {
            i -= 1;
            if self as u16 >= PER_BACKEND_RANGES[i].1 as u16 {
                return Some(PER_BACKEND_RANGES[i]);
            }
        }
        None
    }
}

/// The backend in a key such as `SparseCPU`, or `InvalidBit` for a key without one.
pub const fn to_backend_component(key: DispatchKey) -> BackendComponent {
    match key.per_backend_range() {
        Some((_, start)) => BackendComponent::ALL[(key as u16 - start as u16) as usize],
        None => BackendComponent::InvalidBit,
    }
}

/// The backend of a device, or `InvalidBit` for a device without per-backend kernels.
pub fn device_type_to_backend_component(device_type: DeviceType) -> BackendComponent {
    use BackendComponent::*;
    match device_type {
        DeviceType::CPU => CPUBit,
        DeviceType::CUDA => CUDABit,
        DeviceType::HIP => HIPBit,
        DeviceType::XLA => XLABit,
        DeviceType::MPS => MPSBit,
        DeviceType::IPU => IPUBit,
        DeviceType::XPU => XPUBit,
        DeviceType::HPU => HPUBit,
        DeviceType::VE => VEBit,
        DeviceType::Lazy => LazyBit,
        DeviceType::Meta => MetaBit,
        DeviceType::MTIA => MTIABit,
        DeviceType::PrivateUse1 => PrivateUse1Bit,
        _ => InvalidBit,
    }
}

/// The functionality in a key: `Sparse` for `SparseCPU`, and the key itself for `Functionalize`.
/// An alias has none.
pub const fn to_functionality_key(key: DispatchKey) -> DispatchKey {
    if key as u16 <= DispatchKey::EndOfFunctionalityKeys as u16 {
        return key;
    }
    match key.per_backend_range() {
        Some((functionality, _)) => functionality,
        None => DispatchKey::Undefined,
    }
}

/// Combines a per-backend functionality with a backend: `Dense` and `CUDABit` give `CUDA`. Any
/// other functionality gives `Undefined`.
pub const fn to_runtime_per_backend_functionality_key(
    functionality: DispatchKey,
    backend: BackendComponent,
) -> DispatchKey {
    let mut i = 0;
    while i < PER_BACKEND_RANGES.len() {
        if PER_BACKEND_RANGES[i].0 as u16 == functionality as u16 {
            return DispatchKey::ALL[PER_BACKEND_RANGES[i].1 as usize + backend as usize];
        }
        i += 1;
    }
    DispatchKey::Undefined
}

/// The autograd key of a backend, which is `AutogradOther` for those without one.
pub fn get_autograd_key_from_backend(backend: BackendComponent) -> DispatchKey {
    get_autograd_related_key_set_from_backend(backend).highest_priority_type_id()
}

/// Prints like the original. The markers in the enumeration get the names that the original
/// happens to give them.
impl fmt::Display for DispatchKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            DispatchKey::EndOfFunctionalityKeys => f.write_str("UnknownUnknown"),
            DispatchKey::StartOfDenseBackends => f.write_str("Undefined"),
            DispatchKey::StartOfQuantizedBackends => f.write_str("QuantizedUndefined"),
            DispatchKey::StartOfSparseBackends => f.write_str("SparseUndefined"),
            DispatchKey::StartOfSparseCsrBackends => f.write_str("SparseCsrUndefined"),
            DispatchKey::StartOfNestedTensorBackends => f.write_str("NestedTensorUndefined"),
            DispatchKey::StartOfAutogradFunctionalityBackends => f.write_str("AutogradUndefined"),
            key => fmt::Debug::fmt(key, f),
        }
    }
}

/// The combinations that the original does not parse although they exist, by functionality.
const NOT_PARSED: [(DispatchKey, &[BackendComponent]); 5] = {
    use BackendComponent::*;
    [
        (
            DispatchKey::Quantized,
            &[
                HIPBit,
                XLABit,
                MPSBit,
                IPUBit,
                HPUBit,
                VEBit,
                LazyBit,
                MTIABit,
                MAIABit,
                PrivateUse2Bit,
                PrivateUse3Bit,
                MetaBit,
            ],
        ),
        (
            DispatchKey::Sparse,
            &[XLABit, IPUBit, HPUBit, LazyBit, MTIABit, MAIABit, PrivateUse2Bit, PrivateUse3Bit],
        ),
        (
            DispatchKey::SparseCsr,
            &[XLABit, IPUBit, HPUBit, LazyBit, MTIABit, MAIABit, PrivateUse2Bit, PrivateUse3Bit],
        ),
        (
            DispatchKey::NestedTensor,
            &[
                HIPBit,
                XLABit,
                MPSBit,
                IPUBit,
                VEBit,
                LazyBit,
                MTIABit,
                MAIABit,
                PrivateUse2Bit,
                PrivateUse3Bit,
            ],
        ),
        (DispatchKey::AutogradFunctionality, &[HIPBit, VEBit, MTIABit, MAIABit]),
    ]
};

/// `parseDispatchKey`.
impl FromStr for DispatchKey {
    type Err = Error;

    fn from_str(name: &str) -> Result<DispatchKey> {
        let is_parsed = |key: DispatchKey| {
            let (functionality, backend) = (to_functionality_key(key), to_backend_component(key));
            !NOT_PARSED
                .iter()
                .any(|(f, backends)| *f == functionality && backends.contains(&backend))
        };
        // The markers have names that no key has, except the first, which prints as `Undefined`
        // like the key 0 that is found before it.
        let is_marker = |key: DispatchKey| format!("{key:?}") != key.to_string();
        Self::ALL
            .iter()
            .copied()
            .find(|key| !is_marker(*key) && key.to_string() == name && is_parsed(*key))
            .ok_or_else(|| torch_error!(Runtime, "could not parse dispatch key: {name}"))
    }
}
