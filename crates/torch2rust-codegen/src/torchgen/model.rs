// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torchgen/model.py (missing: _TorchDispatchModeKey, codegen_per_backend_entries, FRAGMENT_NAMESPACES, is_cuda_dispatch_key, is_xpu_dispatch_key, is_ufunc_dispatch_key, dispatch_device_map, validate_unstructured, get_view_copy_name, BackendIndex.external, BackendIndex.device_guard, BackendIndex.native_function_class_name, ignore_keys)

//! The data model of `native_functions.yaml`.
//!
//! As in the original, the structures represent the text without loss: every `parse` prints its
//! result and compares it with the input. Nothing changes a structure after it was built.

use crate::torchgen::api::cpp;
use crate::torchgen::utils::split_namespace;
use crate::yaml::{Map, Yaml};
use crate::{Error, Result, bail, ensure};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

/// Where an entry stands, for error messages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Location {
    pub file: &'static str,
    pub line: usize,
}

impl fmt::Display for Location {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.file, self.line)
    }
}

macro_rules! named_enum {
    ($(#[$meta:meta])* $name:ident, $what:literal { $($variant:ident $(= $text:literal)?,)* }) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
        #[allow(non_camel_case_types, clippy::upper_case_acronyms)]
        pub enum $name { $($variant,)* }

        impl $name {
            pub const ALL: &'static [$name] = &[$($name::$variant),*];

            pub fn name(self) -> &'static str {
                match self { $($name::$variant => named_enum!(@text $variant $($text)?),)* }
            }

            pub fn parse(value: &str) -> Result<$name> {
                Self::ALL
                    .iter()
                    .copied()
                    .find(|v| v.name() == value)
                    .ok_or_else(|| Error::new(format!(concat!("unknown ", $what, " `{}`"), value)))
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(self.name())
            }
        }
    };
    (@text $variant:ident) => { stringify!($variant) };
    (@text $variant:ident $text:literal) => { $text };
}

named_enum! {
    Variant, "variant" { Function = "function", Method = "method", }
}

/// The namespace of kernels that name none.
pub const DEFAULT_KERNEL_NAMESPACE: &str = "at::native";

named_enum! {
    /// The keys that the definitions use. `c10` has all of them under the same names; a test
    /// compares the two lists.
    DispatchKey, "dispatch key" {
        Undefined, FPGA, MAIA, Vulkan, Metal, CustomRNGKeyId, MkldnnCPU, Sparse, SparseCsr,
        NestedTensor, Dense, PythonTLSSnapshot, PreDispatch, PythonDispatcher, Python,
        FuncTorchDynamicLayerBackMode, ZeroTensor, Conjugate, Negative, BackendSelect, Named,
        AutogradOther, AutogradFunctionality, AutogradNestedTensor, Tracer, AutocastCPU,
        AutocastCUDA, Batched, VmapMode, FuncTorchGradWrapper, FuncTorchBatched,
        BatchedNestedTensor, FuncTorchVmapMode, FuncTorchDynamicLayerFrontMode, Functionalize,
        TESTING_ONLY_GenericWrapper, TESTING_ONLY_GenericMode, ADInplaceOrView, Autograd,
        CompositeImplicitAutograd, CompositeImplicitAutogradNestedTensor,
        CompositeExplicitAutograd, CompositeExplicitAutogradNonFunctional,
        FuncTorchBatchedDecomposition,
        CPU, CUDA, HIP, XLA, MTIA, MPS, IPU, XPU, HPU, VE, Lazy, Meta, PrivateUse1, PrivateUse2,
        PrivateUse3,
        QuantizedCPU, QuantizedCUDA, QuantizedHIP, QuantizedXLA, QuantizedMTIA, QuantizedMPS,
        QuantizedIPU, QuantizedXPU, QuantizedHPU, QuantizedVE, QuantizedLazy, QuantizedMeta,
        QuantizedPrivateUse1, QuantizedPrivateUse2, QuantizedPrivateUse3,
        SparseCPU, SparseCUDA, SparseHIP, SparseXLA, SparseMTIA, SparseMPS, SparseIPU, SparseXPU,
        SparseHPU, SparseVE, SparseLazy, SparseMeta, SparsePrivateUse1, SparsePrivateUse2,
        SparsePrivateUse3,
        SparseCsrCPU, SparseCsrCUDA, SparseCsrHIP, SparseCsrXLA, SparseCsrMTIA, SparseCsrMPS,
        SparseCsrIPU, SparseCsrXPU, SparseCsrHPU, SparseCsrVE, SparseCsrLazy, SparseCsrMeta,
        SparseCsrPrivateUse1, SparseCsrPrivateUse2, SparseCsrPrivateUse3,
        NestedTensorCPU, NestedTensorCUDA, NestedTensorHIP, NestedTensorXLA, NestedTensorMTIA,
        NestedTensorMPS, NestedTensorIPU, NestedTensorXPU, NestedTensorHPU, NestedTensorVE,
        NestedTensorLazy, NestedTensorMeta, NestedTensorPrivateUse1, NestedTensorPrivateUse2,
        NestedTensorPrivateUse3,
        AutogradCPU, AutogradCUDA, AutogradHIP, AutogradXLA, AutogradMTIA, AutogradMPS,
        AutogradIPU, AutogradXPU, AutogradHPU, AutogradVE, AutogradLazy, AutogradMeta,
        AutogradPrivateUse1, AutogradPrivateUse2, AutogradPrivateUse3,
    }
}

/// The keys for which an operator can have a structured kernel.
pub const STRUCTURED_DISPATCH_KEYS: &[DispatchKey] =
    &[DispatchKey::MPS, DispatchKey::CUDA, DispatchKey::CPU, DispatchKey::XPU, DispatchKey::MTIA];

pub const UFUNC_DISPATCH_KEYS: &[DispatchKey] = &[DispatchKey::CUDA, DispatchKey::CPU];

/// The keys that a dispatch table may name.
const SUPPORTED_DISPATCH_KEYS: &[DispatchKey] = &[
    DispatchKey::CPU,
    DispatchKey::SparseCPU,
    DispatchKey::SparseCsrCPU,
    DispatchKey::MkldnnCPU,
    DispatchKey::CUDA,
    DispatchKey::MPS,
    DispatchKey::XPU,
    DispatchKey::SparseXPU,
    DispatchKey::SparseCsrXPU,
    DispatchKey::SparseCUDA,
    DispatchKey::SparseCsrCUDA,
    DispatchKey::SparseMPS,
    DispatchKey::SparseCsrMPS,
    DispatchKey::QuantizedCPU,
    DispatchKey::QuantizedCUDA,
    DispatchKey::CompositeImplicitAutograd,
    DispatchKey::CompositeImplicitAutogradNestedTensor,
    DispatchKey::CompositeExplicitAutograd,
    DispatchKey::CompositeExplicitAutogradNonFunctional,
    DispatchKey::NestedTensorCPU,
    DispatchKey::NestedTensorCUDA,
    DispatchKey::NestedTensorXPU,
    DispatchKey::NestedTensorHPU,
    DispatchKey::Meta,
    DispatchKey::SparseMeta,
    DispatchKey::SparseCsrMeta,
    DispatchKey::QuantizedMeta,
    DispatchKey::NestedTensorMeta,
    DispatchKey::ZeroTensor,
    DispatchKey::MTIA,
];

impl DispatchKey {
    /// Whether a kernel for this key serves every backend.
    pub fn is_generic(self) -> bool {
        use DispatchKey::*;
        matches!(
            self,
            CompositeExplicitAutograd
                | CompositeExplicitAutogradNonFunctional
                | CompositeImplicitAutograd
                | CompositeImplicitAutogradNestedTensor
        )
    }

    pub fn is_structured(self) -> bool {
        STRUCTURED_DISPATCH_KEYS.contains(&self)
    }

    /// Whether `derivatives.yaml` may give formulas for this key (`AUTOGRAD_KEYS`).
    pub fn is_autograd_key_for_derivatives(self) -> bool {
        use DispatchKey::*;
        self.name().starts_with("Autograd")
            && !matches!(self, Autograd | AutogradOther | AutogradFunctionality)
    }
}

named_enum! {
    ScalarType, "dtype" {
        Byte, Char, Short, Int, Long, Half, Float, Double, ComplexHalf, ComplexFloat,
        ComplexDouble, Bool, BFloat16, Float8_e5m2, Float8_e5m2fnuz, Float8_e4m3fn,
        Float8_e4m3fnuz, Float8_e8m0fnu,
    }
}

impl ScalarType {
    /// Reads names of types and of classes of types such as `AllAndComplex`.
    pub fn parse_set(values: &str) -> Result<Vec<ScalarType>> {
        use ScalarType::*;
        const INTEGRAL: &[ScalarType] = &[Byte, Char, Int, Long, Short];
        const FLOATING: &[ScalarType] = &[Float, Double];
        const COMPLEX: &[ScalarType] = &[ComplexFloat, ComplexDouble];
        let mut result: Vec<ScalarType> = Vec::new();
        for value in values.split(", ") {
            let types = match value {
                "Integral" => INTEGRAL.to_vec(),
                "Floating" => FLOATING.to_vec(),
                "Complex" => COMPLEX.to_vec(),
                "All" => [INTEGRAL, FLOATING].concat(),
                "AllAndComplex" => [INTEGRAL, FLOATING, COMPLEX].concat(),
                "FloatingAndComplex" => [FLOATING, COMPLEX].concat(),
                name => vec![ScalarType::parse(name)?],
            };
            for ty in types {
                if !result.contains(&ty) {
                    result.push(ty);
                }
            }
        }
        Ok(result)
    }
}

named_enum! {
    UfuncKey, "ufunc key" {
        CUDAFunctor, CUDAFunctorOnOther, CUDAFunctorOnSelf, CPUScalar, CPUVector, ScalarOnly,
        Generic,
    }
}

named_enum! {
    DeviceCheckType, "device_check" { NoCheck, ExactSame, }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ViewSchemaKind {
    Aliasing,
    AliasingInplace,
    NonAliasing,
}

/// One entry of `native_functions.yaml`, or an operator derived from one.
#[derive(Debug, Clone, PartialEq)]
pub struct NativeFunction {
    pub namespace: String,
    pub func: FunctionSchema,
    pub use_const_ref_for_mutable_tensors: bool,
    pub device_guard: bool,
    pub device_check: DeviceCheckType,
    pub python_module: Option<String>,
    pub category_override: Option<String>,
    pub variants: BTreeSet<Variant>,
    pub manual_kernel_registration: bool,
    pub manual_cpp_binding: bool,
    pub loc: Location,
    /// The operators that the original generates from this one. They serve only to check that the
    /// yaml mentions each.
    pub autogen: Vec<OperatorName>,
    pub ufunc_inner_loop: BTreeMap<UfuncKey, UfuncInnerLoop>,
    /// Whether this is an `out` function whose shape check is separate from its kernel. The other
    /// variants of the function then delegate to it.
    pub structured: bool,
    pub structured_delegate: Option<OperatorName>,
    pub structured_inherits: Option<String>,
    pub precomputed: Option<Precompute>,
    pub cpp_no_default_args: BTreeSet<String>,
    /// Whether the dispatch differs between backends.
    pub is_abstract: bool,
    pub has_composite_implicit_autograd_kernel: bool,
    pub has_composite_implicit_autograd_nested_tensor_kernel: bool,
    pub has_composite_explicit_autograd_kernel: bool,
    pub has_composite_explicit_autograd_non_functional_kernel: bool,
    pub tags: BTreeSet<String>,
}

fn pop_string(e: &mut Map, key: &str) -> Result<Option<String>> {
    match e.pop(key) {
        None | Some(Yaml::Null) => Ok(None),
        Some(Yaml::String(value)) => Ok(Some(value.into_owned())),
        Some(other) => bail!("{key} is not a string: {other:?}"),
    }
}

fn pop_bool(e: &mut Map, key: &str, default: bool) -> Result<bool> {
    match e.pop(key) {
        None => Ok(default),
        Some(Yaml::Bool(value)) => Ok(value),
        Some(other) => bail!("{key} is not a boolean: {other:?}"),
    }
}

fn into_strings(value: Yaml, key: &str) -> Result<Vec<String>> {
    let strings = value.into_list()?.into_iter().map(|item| match item {
        Yaml::String(item) => Ok(item.into_owned()),
        other => bail!("{key} has an entry that is not a string: {other:?}"),
    });
    strings.collect()
}

impl NativeFunction {
    /// Reads an entry together with the kernels that its dispatch table names.
    pub fn from_yaml(
        mut e: Map,
        file: &'static str,
        valid_tags: &BTreeSet<String>,
    ) -> Result<(NativeFunction, BTreeMap<DispatchKey, BackendMetadata>)> {
        let loc = Location { file, line: e.line };
        let funcs = pop_string(&mut e, "func")?.ok_or_else(|| Error::new("no `func`"))?;
        let (namespace, entity) = split_namespace(&funcs, 1)?;
        let namespace = namespace.unwrap_or("aten").to_owned();
        let func = FunctionSchema::parse(entity)?;

        let cpp_no_default_args = match e.pop("cpp_no_default_args") {
            Some(list) => into_strings(list, "cpp_no_default_args")?.into_iter().collect(),
            None => BTreeSet::new(),
        };
        let use_const_ref_for_mutable_tensors =
            pop_bool(&mut e, "use_const_ref_for_mutable_tensors", false)?;
        ensure!(
            !(use_const_ref_for_mutable_tensors && func.is_out_fn()),
            "see https://github.com/pytorch/pytorch/issues/145522"
        );
        let variants = pop_string(&mut e, "variants")?.unwrap_or_else(|| "function".to_owned());
        let variants =
            variants.split(", ").map(Variant::parse).collect::<Result<BTreeSet<Variant>>>()?;
        let manual_kernel_registration = pop_bool(&mut e, "manual_kernel_registration", false)?;
        let manual_cpp_binding = pop_bool(&mut e, "manual_cpp_binding", false)?;
        let device_guard = pop_bool(&mut e, "device_guard", true)?;
        let device_check = match pop_string(&mut e, "device_check")? {
            Some(value) => DeviceCheckType::parse(&value)?,
            None => DeviceCheckType::ExactSame,
        };
        let structured = pop_bool(&mut e, "structured", false)?;
        let structured_delegate = pop_string(&mut e, "structured_delegate")?
            .map(|name| OperatorName::parse(&name))
            .transpose()?;
        let structured_inherits = pop_string(&mut e, "structured_inherits")?;
        let python_module = pop_string(&mut e, "python_module")?;
        ensure!(
            python_module.is_none() || !variants.contains(&Variant::Method),
            "functions in modules cannot be methods"
        );
        let category_override = pop_string(&mut e, "category_override")?;
        let precomputed = match e.pop("precomputed") {
            Some(lines) => {
                ensure!(structured, "precomputed requires structured");
                Some(Precompute::parse(&into_strings(lines, "precomputed")?)?)
            }
            None => None,
        };

        let mut tags: BTreeSet<String> = match e.pop("tags") {
            None => BTreeSet::new(),
            Some(Yaml::String(tag)) => [tag.into_owned()].into(),
            Some(list) => into_strings(list, "tags")?.into_iter().collect(),
        };
        if namespace == "aten" && valid_tags.contains("pt2_compliant_tag") {
            tags.insert("pt2_compliant_tag".to_owned());
        }
        for tag in &tags {
            ensure!(valid_tags.contains(tag), "illegal tag {tag}");
        }

        let mut dispatch: BTreeMap<DispatchKey, BackendMetadata> = BTreeMap::new();
        if let Some(raw_dispatch) = e.pop("dispatch") {
            ensure!(
                !manual_kernel_registration,
                "a dispatch table has no effect with manual_kernel_registration"
            );
            let mut num_dispatch_keys = 0;
            for (keys, kernel) in &raw_dispatch.into_map()?.entries {
                let kernel = kernel
                    .as_str()
                    .ok_or_else(|| Error::new(format!("kernel of {keys} is not a string")))?;
                let (kernel_namespace, kernel_name) = split_namespace(kernel, 3)?;
                for key in keys.split(',') {
                    let key = DispatchKey::parse(key.trim())?;
                    num_dispatch_keys += 1;
                    ensure!(
                        SUPPORTED_DISPATCH_KEYS.contains(&key),
                        "dispatch key {key} of kernel {kernel} is not supported"
                    );
                    let metadata = BackendMetadata {
                        kernel: kernel_name.to_owned(),
                        structured: structured && key.is_structured(),
                        cpp_namespace: format!("{}::native", kernel_namespace.unwrap_or("at")),
                    };
                    dispatch.insert(key, metadata);
                }
            }
            if let (1, Some(only)) =
                (num_dispatch_keys, dispatch.get(&DispatchKey::CompositeImplicitAutograd))
            {
                let expected = cpp::name(&func);
                ensure!(only.kernel != expected, "unnecessary dispatch table; just delete it");
                ensure!(
                    structured_delegate.is_some() || only.supports_symint(),
                    "the only kernel must be named {expected}, not {}; then delete the table",
                    only.kernel
                );
            }
        } else if !structured && structured_delegate.is_none() {
            let name = func.name.name.to_string();
            ensure!(
                !(name.starts_with("new_")
                    || name.ends_with("_like")
                    || (func.arguments.tensor_options.is_some()
                        && !func.arguments.has_tensor_arg())),
                "expected {name} to have a CompositeExplicitAutograd dispatch entry, because \
                 factory functions should not be decomposed"
            );
            let metadata = BackendMetadata {
                kernel: cpp::name(&func),
                structured: false,
                cpp_namespace: DEFAULT_KERNEL_NAMESPACE.to_owned(),
            };
            dispatch.insert(DispatchKey::CompositeImplicitAutograd, metadata);
        }

        let composites: Vec<_> = dispatch.keys().filter(|key| key.is_generic()).collect();
        ensure!(
            composites.len() <= 1
                || (composites.len() == 2
                    && !composites.contains(&&DispatchKey::CompositeExplicitAutogradNonFunctional)
                    && composites.contains(&&DispatchKey::CompositeImplicitAutogradNestedTensor)),
            "cannot specify more than one kind of composite kernel: {composites:?}"
        );

        let autogen = match pop_string(&mut e, "autogen")? {
            Some(names) => names.split(", ").map(OperatorName::parse).collect::<Result<_>>()?,
            None => Vec::new(),
        };

        let mut ufunc_inner_loop = BTreeMap::new();
        match e.pop("ufunc_inner_loop") {
            None => {}
            Some(Yaml::String(value)) => {
                let inner_loop = UfuncInnerLoop::parse(&value, UfuncKey::Generic)?;
                ufunc_inner_loop.insert(UfuncKey::Generic, inner_loop);
            }
            Some(map) => {
                for (key, value) in &map.into_map()?.entries {
                    let value = value.as_str().ok_or_else(|| Error::new("ufunc is no string"))?;
                    let key = UfuncKey::parse(key)?;
                    ufunc_inner_loop.insert(key, UfuncInnerLoop::parse(value, key)?);
                }
            }
        }
        if !ufunc_inner_loop.is_empty() {
            ensure!(structured, "ufunc must be structured");
            for key in UFUNC_DISPATCH_KEYS {
                let metadata = BackendMetadata {
                    kernel: format!("ufunc_{}_{key}", func.name.name),
                    structured: true,
                    cpp_namespace: DEFAULT_KERNEL_NAMESPACE.to_owned(),
                };
                ensure!(
                    dispatch.insert(*key, metadata).is_none(),
                    "ufunc should not have an explicit dispatch entry for {key}"
                );
            }
        }

        if let Some((key, _)) = e.entries.first() {
            bail!("leftover entry `{key}`");
        }
        if structured_delegate.is_some()
            && let Some(key) = STRUCTURED_DISPATCH_KEYS.iter().find(|k| dispatch.contains_key(k))
        {
            bail!("a function with structured_delegate must not have a kernel for {key}");
        }

        let has = |key: DispatchKey| dispatch.contains_key(&key);
        let function = NativeFunction {
            namespace,
            use_const_ref_for_mutable_tensors,
            device_guard,
            device_check,
            python_module,
            category_override,
            variants,
            manual_kernel_registration,
            manual_cpp_binding,
            loc,
            autogen,
            ufunc_inner_loop,
            structured,
            is_abstract: structured_delegate.is_some()
                || dispatch.is_empty()
                || !dispatch.keys().all(|key| {
                    use DispatchKey::*;
                    matches!(key, CompositeImplicitAutograd | CompositeImplicitAutogradNestedTensor)
                }),
            structured_delegate,
            structured_inherits,
            precomputed,
            cpp_no_default_args,
            has_composite_implicit_autograd_kernel: has(DispatchKey::CompositeImplicitAutograd),
            has_composite_implicit_autograd_nested_tensor_kernel: has(
                DispatchKey::CompositeImplicitAutogradNestedTensor,
            ),
            has_composite_explicit_autograd_kernel: has(DispatchKey::CompositeExplicitAutograd),
            has_composite_explicit_autograd_non_functional_kernel: has(
                DispatchKey::CompositeExplicitAutogradNonFunctional,
            ),
            tags,
            func,
        };
        function.check()?;
        Ok((function, dispatch))
    }

    /// The conditions that the original checks in `__post_init__`.
    fn check(&self) -> Result<()> {
        let kind = self.func.kind();
        if self.func.is_out_fn() {
            ensure!(
                !self.variants.contains(&Variant::Method),
                "functions with out arguments must have only the function variant"
            );
        }
        if self.structured {
            ensure!(kind == SchemaKind::Out, "put `structured` on the out= variant");
            ensure!(self.device_guard, "structured kernels ignore `device_guard: False`");
            ensure!(self.structured_delegate.is_none(), "both structured and structured_delegate");
        }
        if self.structured_delegate.is_some() {
            ensure!(kind != SchemaKind::Out, "structured_delegate is not for out= functions");
            ensure!(self.device_guard, "structured kernels ignore `device_guard: False`");
        }
        for name in &self.cpp_no_default_args {
            let has_default =
                self.func.schema_order_arguments().any(|a| a.name == *name && a.default.is_some());
            ensure!(has_default, "cpp_no_default_args names `{name}`, which has no default");
        }
        ensure!(
            self.structured_inherits.is_none() || self.structured,
            "structured_inherits requires structured"
        );
        let name = self.func.name.to_string();
        if name.starts_with("_foreach") {
            ensure!(self.device_check == DeviceCheckType::NoCheck, "foreach needs no device check");
        }
        let mentions_dropout = name.contains("dropout")
            || self.func.arguments.flat_all().any(|a| a.name.contains("dropout"));
        let is_random = name.contains("rand")
            || (mentions_dropout
                && !name.contains("backward")
                && self.func.name.name.to_string() != "_cudnn_init_dropout_state")
            || self.func.arguments.has_generator_arg();
        ensure!(
            !is_random || self.tags.contains("nondeterministic_seeded"),
            "the tag nondeterministic_seeded is missing"
        );
        Ok(())
    }

    pub fn has_composite_kernel(&self) -> bool {
        self.has_composite_implicit_autograd_kernel
            || self.has_composite_explicit_autograd_kernel
            || self.has_composite_explicit_autograd_non_functional_kernel
    }

    /// Whether the result may share the storage of an input.
    pub fn is_view_op(&self) -> bool {
        let is_non_mutating_view =
            self.func.returns.iter().any(|r| r.annotation.as_ref().is_some_and(|a| !a.is_write));
        // Functionalization treats these two like ordinary in-place operators.
        let is_inplace_view = self.tags.contains("inplace_view")
            && !["resize_", "resize_as_"].contains(&self.func.name.to_string().as_str());
        let is_wildcard_view = self.func.schema_order_arguments().any(|a| {
            a.annotation.as_ref().is_some_and(|a| a.alias_set_after.iter().any(|s| s == "*"))
        });
        is_non_mutating_view || is_inplace_view || is_wildcard_view
    }

    pub fn view_schema_kind(&self) -> Result<ViewSchemaKind> {
        if !self.is_view_op() {
            return Ok(ViewSchemaKind::NonAliasing);
        }
        if !self.func.name.name.inplace {
            return Ok(ViewSchemaKind::Aliasing);
        }
        ensure!(self.tags.contains("inplace_view"), "{} lacks inplace_view", self.func.name);
        Ok(ViewSchemaKind::AliasingInplace)
    }

    pub fn root_name(&self) -> &str {
        &self.func.name.name.base
    }

    pub fn part_of_structured_group(&self) -> bool {
        self.structured || self.structured_delegate.is_some()
    }

    pub fn is_generated(&self) -> bool {
        self.tags.contains("generated")
    }
}

named_enum! {
    SchemaKind, "schema kind" {
        Functional = "functional", Inplace = "inplace", Out = "out", Mutable = "mutable",
        Scratch = "scratch",
    }
}

/// The variants of one function. The functional and the `out` variant always exist. A group need
/// not be structured.
#[derive(Debug, Clone, PartialEq)]
pub struct NativeFunctionsGroup<'a> {
    pub functional: &'a NativeFunction,
    pub inplace: Option<&'a NativeFunction>,
    pub mutable: Option<&'a NativeFunction>,
    pub out: &'a NativeFunction,
}

impl<'a> NativeFunctionsGroup<'a> {
    /// Returns `None` when the functions do not form a group.
    pub fn from_dict(d: &BTreeMap<SchemaKind, &'a NativeFunction>) -> Result<Option<Self>> {
        ensure!(!d.is_empty(), "a group needs a function");
        if d.len() == 1 {
            return Ok(None);
        }
        ensure!(!d.contains_key(&SchemaKind::Scratch), "a group has no scratch variant");
        let functional = d
            .get(&SchemaKind::Functional)
            .ok_or_else(|| Error::new("a group needs a functional variant"))?;
        let Some(out) = d.get(&SchemaKind::Out) else { return Ok(None) };
        let group = NativeFunctionsGroup {
            functional,
            inplace: d.get(&SchemaKind::Inplace).copied(),
            mutable: d.get(&SchemaKind::Mutable).copied(),
            out,
        };
        group.check()?;
        Ok(Some(group))
    }

    pub fn structured(&self) -> bool {
        self.out.structured
    }

    pub fn functions(&self) -> impl Iterator<Item = &'a NativeFunction> + use<'a> {
        [self.functional, self.out].into_iter().chain(self.inplace).chain(self.mutable)
    }

    pub fn signature(&self) -> FunctionSchema {
        self.out.func.signature()
    }

    pub fn root_name(&self) -> &str {
        self.functional.root_name()
    }

    fn check(&self) -> Result<()> {
        let signature = self.functional.func.signature();
        for f in self.functions() {
            let other = f.func.signature();
            ensure!(signature == other, "signatures do not match: {signature} != {other}");
            ensure!(
                self.structured() == f.part_of_structured_group(),
                "structured and unstructured functions in a group: {} and {}",
                self.out.func.name,
                f.func.name
            );
            ensure!(f.namespace == self.functional.namespace, "{} changes namespace", f.func.name);
        }
        if self.mutable.is_some() {
            ensure!(
                self.functional.func.name.name.functional_overload,
                "{} needs the suffix _functional",
                self.functional.func.name
            );
        }
        if self.structured() {
            ensure!(
                !self.out.has_composite_implicit_autograd_kernel
                    && !self.out.has_composite_implicit_autograd_nested_tensor_kernel,
                "structured composite kernels are not supported"
            );
            for f in [self.functional].into_iter().chain(self.inplace) {
                ensure!(
                    f.structured_delegate.as_ref() == Some(&self.out.func.name),
                    "{} does not delegate to {}",
                    f.func.name,
                    self.out.func.name
                );
            }
        }
        let generated: BTreeSet<String> = self
            .functions()
            .filter(|f| f.is_generated())
            .map(|f| f.func.name.to_string())
            .collect();
        let expected: BTreeSet<String> =
            self.functions().flat_map(|f| f.autogen.iter().map(OperatorName::to_string)).collect();
        ensure!(
            generated == expected,
            "{}: `autogen` lists {expected:?}, but {generated:?} can be generated",
            self.functional.func.name
        );
        Ok(())
    }
}

/// The kernel of an operator for one dispatch key.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendMetadata {
    pub kernel: String,
    pub structured: bool,
    pub cpp_namespace: String,
}

impl BackendMetadata {
    pub fn supports_symint(&self) -> bool {
        self.kernel.contains("_symint")
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UfuncInnerLoop {
    pub name: String,
    pub supported_dtypes: Vec<ScalarType>,
    pub ufunc_key: UfuncKey,
}

impl UfuncInnerLoop {
    fn parse(value: &str, ufunc_key: UfuncKey) -> Result<UfuncInnerLoop> {
        let parts = value
            .split_once(' ')
            .and_then(|(name, types)| Some((name, types.strip_prefix('(')?.strip_suffix(')')?)));
        let Some((name, types)) = parts else { bail!("expected `name (types)`, got `{value}`") };
        let supported_dtypes = ScalarType::parse_set(types)?;
        Ok(UfuncInnerLoop { name: name.to_owned(), supported_dtypes, ufunc_key })
    }
}

/// The kernels that the definitions name for one dispatch key.
#[derive(Debug, Clone, PartialEq)]
pub struct BackendIndex {
    pub dispatch_key: DispatchKey,
    /// Whether the kernel of the `out` variant implements the others. It does for every backend
    /// in the original.
    pub use_out_as_primary: bool,
    pub index: BTreeMap<OperatorName, BackendMetadata>,
}

impl BackendIndex {
    pub fn primary<'a>(&self, g: &NativeFunctionsGroup<'a>) -> &'a NativeFunction {
        if self.use_out_as_primary { g.out } else { g.functional }
    }

    pub fn get_kernel(&self, f: &NativeFunction) -> Option<&BackendMetadata> {
        self.index.get(&f.func.name)
    }

    pub fn has_kernel(&self, f: &NativeFunction) -> bool {
        self.get_kernel(f).is_some()
    }

    pub fn get_group_kernel(&self, g: &NativeFunctionsGroup) -> Option<&BackendMetadata> {
        self.get_kernel(self.primary(g))
    }
}

/// The type of an operator, such as `add.Tensor(Tensor self, Tensor other, *, Scalar alpha=1) ->
/// Tensor`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct FunctionSchema {
    pub name: OperatorName,
    pub arguments: Arguments,
    pub returns: Vec<Return>,
}

impl FunctionSchema {
    pub fn parse(func: &str) -> Result<FunctionSchema> {
        let parts = || {
            let (declaration, returns) = func.rsplit_once(") -> ")?;
            let (name, arguments) = declaration.split_once('(')?;
            Some((name, arguments, returns))
        };
        let Some((name, arguments, returns)) = parts() else {
            bail!("invalid function schema: {func}");
        };
        let schema = FunctionSchema {
            name: OperatorName::parse(name)?,
            arguments: Arguments::parse(arguments)?,
            returns: parse_returns(returns)?,
        };
        check_round_trip(&schema, func)?;
        schema.check()?;
        Ok(schema)
    }

    /// The conditions that the original checks in `__post_init__`.
    fn check(&self) -> Result<()> {
        let arguments = &self.arguments;
        for (arg, ret) in arguments.out.iter().zip(&self.returns) {
            ensure!(arg.annotation == ret.annotation, "out argument {} is not returned", arg.name);
        }
        for a in arguments.post_self_positional.iter().filter(|a| a.is_write()) {
            ensure!(
                self.returns.iter().all(|r| r.annotation != a.annotation),
                "the mutable argument {} must not be returned",
                a.name
            );
        }
        let mutable = self.returns.iter().filter(|r| r.is_write()).count();
        ensure!(
            mutable == 0 || mutable == self.returns.len(),
            "either all or no returns must be mutable: {self}"
        );
        for ret in self.returns.iter().filter(|r| r.is_write()) {
            let self_arg = arguments.flat_positional().filter(|a| a.name == "self");
            ensure!(
                arguments.out.iter().chain(self_arg).any(|a| a.annotation == ret.annotation),
                "a mutable return must alias self or a keyword argument: {self}"
            );
        }
        if self.is_out_fn() {
            if arguments.out.iter().any(|a| a.type_ != Type::TENSOR) {
                ensure!(self.returns.is_empty(), "out= with a list must return nothing: {self}");
            } else {
                let expected =
                    arguments.out.iter().filter(|a| !a.name.starts_with("_scratch_")).count();
                ensure!(expected == self.returns.len(), "out= must return its outputs: {self}");
            }
        }
        if self.name.name.inplace {
            let self_arg = arguments.self_arg.as_ref().filter(|a| a.is_write());
            let Some(self_arg) = self_arg else { bail!("{} must modify self", self.name) };
            if self_arg.type_ == Type::TENSOR {
                ensure!(
                    self.returns.len() == 1 && self.returns[0].annotation == self_arg.annotation,
                    "{} must return self",
                    self.name
                );
            } else {
                ensure!(self.returns.is_empty(), "{} must return nothing", self.name);
            }
        }
        let is_functional = self.kind() == SchemaKind::Functional;
        ensure!(
            arguments.tensor_options.is_none() || is_functional,
            "only factory functions have tensor options: {self}"
        );
        ensure!(
            !self.is_functional_fn() || is_functional,
            "`functional` is reserved for generated overloads: {self}"
        );
        Ok(())
    }

    pub fn is_mutable(&self) -> bool {
        self.arguments.flat_all().any(Argument::is_write)
    }

    /// The arguments in the order in which the schema prints them.
    pub fn schema_order_arguments(&self) -> impl Iterator<Item = &Argument> {
        self.arguments.flat_all()
    }

    pub fn is_functional_fn(&self) -> bool {
        self.name.overload_name.contains("functional")
    }

    /// Whether the function writes its result into an argument (Note \[is_out_fn\]).
    pub fn is_out_fn(&self) -> bool {
        !self.arguments.out.is_empty()
    }

    pub fn kind(&self) -> SchemaKind {
        if self.name.name.inplace {
            SchemaKind::Inplace
        } else if self.arguments.out.iter().any(|a| a.name.starts_with("_scratch_")) {
            SchemaKind::Scratch
        } else if self.is_out_fn() {
            SchemaKind::Out
        } else if self.arguments.post_self_positional.iter().any(Argument::is_write) {
            SchemaKind::Mutable
        } else {
            SchemaKind::Functional
        }
    }

    /// For every return the name of the input that it aliases.
    pub fn aliased_return_names(&self) -> Result<Vec<Option<&str>>> {
        let alias = |r: &Return| {
            let mut aliased = self
                .arguments
                .flat_all()
                .filter(|a| a.annotation.is_some() && a.annotation == r.annotation);
            let name = aliased.next().map(|a| a.name.as_str());
            ensure!(aliased.next().is_none(), "a return aliases several inputs: {self}");
            Ok(name)
        };
        self.returns.iter().map(alias).collect()
    }

    /// The part of the schema that the in-place, `out` and functional variants of a function have
    /// in common.
    pub fn signature(&self) -> FunctionSchema {
        self.signature_with(SignatureOptions::default())
    }

    pub fn view_signature(&self) -> FunctionSchema {
        self.signature_with(SignatureOptions { strip_view_copy_name: true, ..Default::default() })
    }

    pub fn signature_with(&self, options: SignatureOptions) -> FunctionSchema {
        let strip = |r: &Return| Return {
            name: r.name.clone().filter(|_| options.keep_return_names),
            type_: r.type_.clone(),
            annotation: None,
        };
        let mut base = self.name.name.base.clone();
        if options.strip_view_copy_name {
            if base.ends_with("_copy") {
                base = base.replace("_copy", "");
            } else if base.ends_with("_scatter") {
                base = base.replace("scatter", "inverse");
            }
        }
        // Inputs that are changed but not returned become returns.
        let arguments = &self.arguments;
        let changed = arguments
            .self_arg
            .iter()
            .chain(&arguments.out)
            .chain(&arguments.post_self_positional)
            .filter(|a| a.is_write() && self.returns.iter().all(|r| r.annotation != a.annotation))
            .map(|a| Return {
                name: options.keep_return_names.then(|| format!("{}_out", a.name)),
                type_: a.type_.clone(),
                annotation: None,
            });
        let returns = self.returns.iter().map(strip).chain(changed).collect();
        let mut arguments = arguments.signature(options.strip_default);
        // `bernoulli.p` lacks the default that its other variants have (Note [bernoulli.p schema]).
        if self.name.to_string() == "bernoulli.p" {
            for a in arguments.post_self_positional.iter_mut().filter(|a| a.name == "p") {
                a.default = Some("0.5".to_owned());
            }
        }
        FunctionSchema {
            name: OperatorName {
                name: BaseOperatorName {
                    base,
                    inplace: false,
                    dunder_method: self.name.name.dunder_method,
                    functional_overload: false,
                },
                overload_name: String::new(),
            },
            arguments,
            returns,
        }
    }

    pub fn with_name(self, name: OperatorName) -> FunctionSchema {
        FunctionSchema { name, ..self }
    }

    pub fn modifies_arguments(&self) -> bool {
        matches!(self.kind(), SchemaKind::Inplace | SchemaKind::Out | SchemaKind::Mutable)
    }

    pub fn has_symint(&self) -> bool {
        self.arguments.has_symint_arg()
    }
}

impl fmt::Display for FunctionSchema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}({}) -> ", self.name, self.arguments)?;
        match self.returns.as_slice() {
            [only] => write!(f, "{only}"),
            returns => write!(f, "({})", join(returns)),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct SignatureOptions {
    pub strip_default: bool,
    /// Gives `x_copy` the signature of the view `x`.
    pub strip_view_copy_name: bool,
    pub keep_return_names: bool,
}

fn join<T: fmt::Display>(items: &[T]) -> String {
    items.iter().map(T::to_string).collect::<Vec<_>>().join(", ")
}

/// Guards the promise that the model loses nothing.
fn check_round_trip(parsed: &impl fmt::Display, text: &str) -> Result<()> {
    let printed = parsed.to_string();
    ensure!(printed == text, "`{text}` was read as `{printed}`");
    Ok(())
}

/// What a tensor aliases, such as `a!` in `Tensor(a!)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Annotation {
    pub alias_set: Vec<String>,
    pub is_write: bool,
    pub alias_set_after: Vec<String>,
}

impl Annotation {
    pub fn parse(ann: &str) -> Result<Annotation> {
        let (before, after) = match ann.split_once(" -> ") {
            Some((before, after)) => (before, Some(after)),
            None => (ann, None),
        };
        let (before, is_write) = match before.strip_suffix('!') {
            Some(before) => (before, true),
            None => (before, false),
        };
        let split = |set: &str| set.split('|').map(str::to_owned).collect::<Vec<_>>();
        let is_valid =
            |set: &[String]| set.iter().all(|name| matches!(name.as_bytes(), [b'a'..=b'z']));
        let alias_set = split(before);
        let alias_set_after = after.map_or_else(Vec::new, split);
        ensure!(
            is_valid(&alias_set) && (after == Some("*") || is_valid(&alias_set_after)),
            "unrecognized alias annotation {ann}"
        );
        ensure!(!is_write || alias_set.len() == 1, "a set of aliases is not mutable: {ann}");
        ensure!(alias_set.len() == 1 || alias_set_after.len() <= 1, "too many aliases: {ann}");
        let annotation = Annotation { alias_set, is_write, alias_set_after };
        check_round_trip(&annotation, ann)?;
        Ok(annotation)
    }
}

impl fmt::Display for Annotation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}{}", self.alias_set.join("|"), if self.is_write { "!" } else { "" })?;
        if !self.alias_set_after.is_empty() {
            write!(f, " -> {}", self.alias_set_after.join("|"))?;
        }
        Ok(())
    }
}

named_enum! {
    BaseTy, "type" {
        Generator, ScalarType, Tensor, Int = "int", Dimname, DimVector, Float = "float",
        Str = "str", Bool = "bool", Layout, Device, DeviceIndex, Scalar, MemoryFormat, QScheme,
        Storage, Stream, SymInt, SymBool, GraphModule,
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Type {
    Base(BaseTy),
    Optional(Box<Type>),
    /// A class of TorchScript, without the prefix `__torch__.torch.classes.`.
    CustomClass(String),
    /// A list, whose length the definition may state.
    List(Box<Type>, Option<usize>),
}

const CUSTOM_CLASS_PREFIX: &str = "__torch__.torch.classes.";

impl Type {
    pub const TENSOR: Type = Type::Base(BaseTy::Tensor);

    pub fn parse(t: &str) -> Result<Type> {
        let parsed = if let Some(elem) = t.strip_suffix('?') {
            Type::Optional(Box::new(Type::parse(elem)?))
        } else if let Some((elem, size)) = t.strip_suffix(']').and_then(|t| t.rsplit_once('[')) {
            let size = match size {
                "" => None,
                size => Some(
                    size.parse().map_err(|_| Error::new(format!("illegal size of list in {t}")))?,
                ),
            };
            Type::List(Box::new(Type::parse(elem)?), size)
        } else if let Some(name) = t.strip_prefix(CUSTOM_CLASS_PREFIX) {
            Type::CustomClass(name.to_owned())
        } else {
            Type::Base(BaseTy::parse(t)?)
        };
        check_round_trip(&parsed, t)?;
        Ok(parsed)
    }

    /// The type without optional and list markers.
    fn base(&self) -> Option<BaseTy> {
        match self {
            Type::Base(base) => Some(*base),
            Type::Optional(elem) | Type::List(elem, _) => elem.base(),
            Type::CustomClass(_) => None,
        }
    }

    pub fn is_base_ty_like(&self, base_ty: BaseTy) -> bool {
        self.base() == Some(base_ty)
    }

    pub fn is_tensor_like(&self) -> bool {
        self.is_base_ty_like(BaseTy::Tensor)
    }

    pub fn is_generator_like(&self) -> bool {
        self.is_base_ty_like(BaseTy::Generator)
    }

    pub fn is_symint_like(&self) -> bool {
        self.is_base_ty_like(BaseTy::SymInt)
    }

    /// Whether an element may be missing. This holds for `int?[]` as well as `int?`.
    pub fn is_nullable(&self) -> bool {
        match self {
            Type::Base(_) | Type::CustomClass(_) => false,
            Type::Optional(_) => true,
            Type::List(elem, _) => elem.is_nullable(),
        }
    }

    pub fn is_list_like(&self) -> bool {
        match self {
            Type::Base(_) | Type::CustomClass(_) => false,
            Type::Optional(elem) => elem.is_list_like(),
            Type::List(..) => true,
        }
    }
}

impl fmt::Display for Type {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Type::Base(base) => write!(f, "{base}"),
            Type::Optional(elem) => write!(f, "{elem}?"),
            Type::CustomClass(name) => write!(f, "{CUSTOM_CLASS_PREFIX}{name}"),
            Type::List(elem, Some(size)) => write!(f, "{elem}[{size}]"),
            Type::List(elem, None) => write!(f, "{elem}[]"),
        }
    }
}

/// Separates `Tensor(a!)?` into the type `Tensor?` and the annotation `a!`.
fn parse_annotated_type(text: &str) -> Result<(Type, Option<Annotation>)> {
    let annotated = text.strip_prefix("Tensor(").and_then(|rest| rest.rsplit_once(')'));
    let Some((annotation, suffix)) = annotated else { return Ok((Type::parse(text)?, None)) };
    ensure!(matches!(suffix, "" | "?" | "[]"), "unrecognized alias analysis form: {text}");
    Ok((Type::parse(&format!("Tensor{suffix}"))?, Some(Annotation::parse(annotation)?)))
}

fn fmt_annotated_type(
    f: &mut fmt::Formatter<'_>,
    type_: &Type,
    annotation: Option<&Annotation>,
) -> fmt::Result {
    let text = type_.to_string();
    match (annotation, text.strip_prefix("Tensor")) {
        (Some(annotation), Some(suffix)) => write!(f, "Tensor({annotation}){suffix}"),
        _ => f.write_str(&text),
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Argument {
    pub name: String,
    pub type_: Type,
    pub default: Option<String>,
    /// Describes the tensor even when the argument is optional or a list.
    pub annotation: Option<Annotation>,
}

impl Argument {
    pub fn parse(arg: &str) -> Result<Argument> {
        let (declaration, default) = match arg.split_once('=') {
            Some((declaration, default)) => (declaration, Some(default)),
            None => (arg, None),
        };
        let parts =
            declaration.rsplit_once(' ').filter(|_| default.is_none_or(|d| !d.contains('=')));
        let Some((type_, name)) = parts else { bail!("illegal argument `{arg}`") };
        let (type_, annotation) = parse_annotated_type(type_)?;
        let name = name.to_owned();
        let argument = Argument { name, type_, default: default.map(str::to_owned), annotation };
        check_round_trip(&argument, arg)?;
        Ok(argument)
    }

    pub fn is_write(&self) -> bool {
        self.annotation.as_ref().is_some_and(|a| a.is_write)
    }
}

impl fmt::Display for Argument {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_annotated_type(f, &self.type_, self.annotation.as_ref())?;
        write!(f, " {}", self.name)?;
        match &self.default {
            Some(default) => write!(f, "={default}"),
            None => Ok(()),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct Return {
    pub name: Option<String>,
    pub type_: Type,
    pub annotation: Option<Annotation>,
}

impl Return {
    pub fn parse(arg: &str) -> Result<Return> {
        // The space in `Tensor(a -> *)` does not separate a name.
        let (type_, name) = match arg.rsplit_once(' ') {
            Some((type_, name)) if !name.contains(')') => (type_, Some(name.to_owned())),
            _ => (arg, None),
        };
        let (type_, annotation) = parse_annotated_type(type_)?;
        let result = Return { name, type_, annotation };
        check_round_trip(&result, arg)?;
        Ok(result)
    }

    pub fn is_write(&self) -> bool {
        self.annotation.as_ref().is_some_and(|a| a.is_write)
    }
}

impl fmt::Display for Return {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt_annotated_type(f, &self.type_, self.annotation.as_ref())?;
        match &self.name {
            Some(name) => write!(f, " {name}"),
            None => Ok(()),
        }
    }
}

fn parse_returns(text: &str) -> Result<Vec<Return>> {
    if text == "()" {
        return Ok(Vec::new());
    }
    let inner = text.strip_prefix('(').and_then(|text| text.strip_suffix(')')).unwrap_or(text);
    inner.split(", ").map(Return::parse).collect()
}

/// The four arguments that say what kind of tensor to create.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct TensorOptionsArguments {
    pub dtype: Argument,
    pub layout: Argument,
    pub device: Argument,
    pub pin_memory: Argument,
}

impl TensorOptionsArguments {
    pub fn all(&self) -> [&Argument; 4] {
        [&self.dtype, &self.layout, &self.device, &self.pin_memory]
    }

    fn from_slice(arguments: &[Argument]) -> Option<TensorOptionsArguments> {
        const EXPECTED: [(&str, BaseTy); 4] = [
            ("dtype", BaseTy::ScalarType),
            ("layout", BaseTy::Layout),
            ("device", BaseTy::Device),
            ("pin_memory", BaseTy::Bool),
        ];
        let [dtype, layout, device, pin_memory] = arguments.first_chunk()?;
        let is_expected = |(a, (name, ty)): (&Argument, (&str, BaseTy))| {
            let base = match &a.type_ {
                Type::Optional(elem) => elem,
                other => other,
            };
            a.name == name && *base == Type::Base(ty)
        };
        arguments.iter().zip(EXPECTED).all(is_expected).then(|| TensorOptionsArguments {
            dtype: dtype.clone(),
            layout: layout.clone(),
            device: device.clone(),
            pin_memory: pin_memory.clone(),
        })
    }
}

/// The arguments of a function by their role.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct Arguments {
    /// Not empty only for `where.self` and the like, whose condition comes before `self`.
    pub pre_self_positional: Vec<Argument>,
    pub self_arg: Option<Argument>,
    pub post_self_positional: Vec<Argument>,
    pub pre_tensor_options_kwarg_only: Vec<Argument>,
    pub tensor_options: Option<TensorOptionsArguments>,
    /// Typically the memory format.
    pub post_tensor_options_kwarg_only: Vec<Argument>,
    /// The mutable keyword arguments, into which the function writes.
    pub out: Vec<Argument>,
}

impl Arguments {
    pub fn parse(args: &str) -> Result<Arguments> {
        let mut result = Arguments::default();
        let mut positional = Vec::new();
        let mut kwarg_only = None;
        for arg in args.split(", ").filter(|arg| !arg.is_empty()) {
            if arg == "*" {
                ensure!(kwarg_only.is_none(), "`*` can only occur once");
                kwarg_only = Some(Vec::new());
                continue;
            }
            let arg = Argument::parse(arg)?;
            match &mut kwarg_only {
                None => positional.push(arg),
                Some(_) if arg.is_write() => result.out.push(arg),
                Some(kwarg_only) => {
                    ensure!(result.out.is_empty(), "`{}` follows an out argument", arg.name);
                    kwarg_only.push(arg);
                }
            }
        }

        match positional.iter().position(|a| a.name == "self") {
            Some(index) => {
                result.post_self_positional = positional.split_off(index + 1);
                result.self_arg = positional.pop();
                result.pre_self_positional = positional;
            }
            None => result.post_self_positional = positional,
        }
        ensure!(
            result.pre_self_positional.iter().all(|a| !a.is_write()),
            "arguments before self must not be mutable"
        );

        let mut rest = kwarg_only.unwrap_or_default();
        let start = (0..rest.len()).find_map(|i| {
            TensorOptionsArguments::from_slice(&rest[i..]).map(|options| (i, options))
        });
        if let Some((i, options)) = start {
            result.post_tensor_options_kwarg_only = rest.split_off(i + options.all().len());
            rest.truncate(i);
            result.tensor_options = Some(options);
        }
        result.pre_tensor_options_kwarg_only = rest;
        Ok(result)
    }

    pub fn flat_positional(&self) -> impl Iterator<Item = &Argument> {
        self.pre_self_positional.iter().chain(&self.self_arg).chain(&self.post_self_positional)
    }

    pub fn flat_kwarg_only(&self) -> impl Iterator<Item = &Argument> {
        self.pre_tensor_options_kwarg_only
            .iter()
            .chain(self.tensor_options.iter().flat_map(TensorOptionsArguments::all))
            .chain(&self.post_tensor_options_kwarg_only)
    }

    pub fn flat_non_out(&self) -> impl Iterator<Item = &Argument> {
        self.flat_positional().chain(self.flat_kwarg_only())
    }

    pub fn flat_all(&self) -> impl Iterator<Item = &Argument> {
        self.flat_non_out().chain(&self.out)
    }

    pub fn mutable_arg_names(&self) -> Vec<&str> {
        self.flat_all().filter(|a| a.is_write()).map(|a| a.name.as_str()).collect()
    }

    pub fn has_tensor_arg(&self) -> bool {
        self.flat_non_out().any(|a| a.type_.is_tensor_like())
    }

    pub fn has_symint_arg(&self) -> bool {
        self.flat_non_out().any(|a| a.type_.is_symint_like())
    }

    pub fn has_generator_arg(&self) -> bool {
        self.flat_non_out().any(|a| a.type_.is_generator_like())
    }

    /// See [`FunctionSchema::signature`].
    fn signature(&self, strip_default: bool) -> Arguments {
        let strip = |a: &Argument| Argument {
            default: a.default.clone().filter(|_| !strip_default),
            annotation: None,
            ..a.clone()
        };
        let strip_all = |arguments: &[Argument]| arguments.iter().map(strip).collect::<Vec<_>>();
        let mut kwarg_only = strip_all(&self.pre_tensor_options_kwarg_only);
        kwarg_only.extend(strip_all(&self.post_tensor_options_kwarg_only));
        Arguments {
            pre_self_positional: strip_all(&self.pre_self_positional),
            self_arg: self.self_arg.as_ref().map(strip),
            post_self_positional: strip_all(&self.post_self_positional),
            pre_tensor_options_kwarg_only: kwarg_only,
            ..Default::default()
        }
    }

    pub fn remove_self_annotation(&self) -> Arguments {
        let mut result = self.clone();
        if let Some(self_arg) = &mut result.self_arg {
            self_arg.annotation = None;
        }
        result
    }

    pub fn with_out_args(self, out: Vec<Argument>) -> Arguments {
        debug_assert!(self.out.is_empty());
        Arguments { out, ..self }
    }
}

impl fmt::Display for Arguments {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut all: Vec<String> = self.flat_positional().map(Argument::to_string).collect();
        let mut keywords = self.flat_kwarg_only().chain(&self.out).peekable();
        if keywords.peek().is_some() {
            all.push("*".to_owned());
        }
        all.extend(keywords.map(Argument::to_string));
        f.write_str(&all.join(", "))
    }
}

/// The names `n` for which Python calls `__in__` in `a n= b`.
const AUGMENTED_ASSIGNMENT_NAMES: &[&str] =
    &["add", "sub", "mul", "div", "mod", "pow", "lshift", "rshift", "and", "xor", "or"];

/// The name of an operator without its overload.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BaseOperatorName {
    pub base: String,
    pub inplace: bool,
    pub dunder_method: bool,
    /// Marks `native_batch_norm_functional`, whose sibling without the suffix changes arguments
    /// (Note \[Overload Ambiguity With Functional Variants\]).
    pub functional_overload: bool,
}

impl BaseOperatorName {
    pub fn parse(op: &str) -> Result<BaseOperatorName> {
        ensure!(!op.is_empty(), "an operator needs a name");
        ensure!(!op.ends_with("_out"), "the suffix _out of {op} is reserved for overloads");
        let dunder = op
            .strip_prefix("__")
            .and_then(|op| op.strip_suffix("__"))
            .filter(|base| !base.is_empty() && !base.contains('_'));
        let mut result = BaseOperatorName {
            base: dunder.unwrap_or(op).to_owned(),
            inplace: false,
            dunder_method: dunder.is_some(),
            functional_overload: false,
        };
        if let Some(base) = dunder {
            if let Some(name) = base.strip_prefix('i') {
                ensure!(AUGMENTED_ASSIGNMENT_NAMES.contains(&name), "unexpected method {op}");
                result.inplace = true;
                result.base = name.to_owned();
            }
        } else if let Some(base) = op.strip_suffix('_') {
            result.inplace = true;
            result.base = base.to_owned();
        }
        if let Some(base) = result.base.strip_suffix("_functional") {
            ensure!(!result.dunder_method && !result.inplace, "{op} cannot be functional");
            result.functional_overload = true;
            result.base = base.to_owned();
        }
        check_round_trip(&result, op)?;
        Ok(result)
    }
}

impl fmt::Display for BaseOperatorName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.dunder_method {
            return write!(f, "__{}{}__", if self.inplace { "i" } else { "" }, self.base);
        }
        let suffix = match (self.inplace, self.functional_overload) {
            (true, _) => "_",
            (false, true) => "_functional",
            (false, false) => "",
        };
        write!(f, "{}{suffix}", self.base)
    }
}

/// The name of an operator with its overload, such as `add.Tensor`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct OperatorName {
    pub name: BaseOperatorName,
    pub overload_name: String,
}

impl OperatorName {
    pub fn parse(op_name: &str) -> Result<OperatorName> {
        let (name, overload_name) = op_name.split_once('.').unwrap_or((op_name, ""));
        let result = OperatorName {
            name: BaseOperatorName::parse(name)?,
            overload_name: overload_name.to_owned(),
        };
        check_round_trip(&result, op_name)?;
        Ok(result)
    }

    /// The name as an identifier: `add_Tensor` for `add.Tensor`.
    pub fn unambiguous_name(&self) -> String {
        match self.overload_name.as_str() {
            "" => self.name.to_string(),
            overload => format!("{}_{overload}", self.name),
        }
    }

    pub fn remove_inplace(&self) -> OperatorName {
        self.with_overload(&self.overload_name)
    }

    /// The same operator, but not in place, with another overload name.
    pub fn with_overload(&self, overload: &str) -> OperatorName {
        OperatorName {
            name: BaseOperatorName {
                base: self.name.base.clone(),
                inplace: false,
                dunder_method: self.name.dunder_method,
                functional_overload: false,
            },
            overload_name: overload.to_owned(),
        }
    }
}

impl fmt::Display for OperatorName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.name)?;
        if self.overload_name.is_empty() { Ok(()) } else { write!(f, ".{}", self.overload_name) }
    }
}

/// Whether the original writes the kernel of an in-place or `out` function itself, in terms of the
/// functional one.
pub fn gets_generated_out_inplace_wrapper(
    f: &NativeFunction,
    g: &NativeFunctionsGroup,
    b: &BackendIndex,
) -> bool {
    f.func.kind() != SchemaKind::Functional && !b.has_kernel(f) && b.has_kernel(g.functional)
}

/// A view together with its in-place variant and its variant that copies.
#[derive(Debug, Clone, PartialEq)]
pub struct NativeFunctionsViewGroup<'a> {
    pub view: &'a NativeFunction,
    pub view_copy: Option<&'a NativeFunction>,
    pub view_inplace: Option<&'a NativeFunction>,
}

impl<'a> NativeFunctionsViewGroup<'a> {
    pub fn new(
        view: &'a NativeFunction,
        view_copy: Option<&'a NativeFunction>,
        view_inplace: Option<&'a NativeFunction>,
    ) -> Result<NativeFunctionsViewGroup<'a>> {
        let name = &view.func.name;
        ensure!(view.is_view_op(), "{name} is not a view");
        let signature = view.func.signature();
        match &view_copy {
            None => ensure!(
                !gets_generated_view_copy(view),
                "{name} is a view and needs an operator that copies in native_functions.yaml"
            ),
            Some(copy) => {
                let base = &copy.func.name.name.base;
                ensure!(
                    base.ends_with("_copy") || base.ends_with("_scatter"),
                    "{base} must end with _copy or _scatter"
                );
                ensure!(
                    signature == copy.func.view_signature(),
                    "{name} and {base} do not have the same signature"
                );
                ensure!(copy.tags.contains("view_copy"), "{base} lacks the tag view_copy");
            }
        }
        if let Some(inplace) = &view_inplace {
            ensure!(
                signature == inplace.func.signature(),
                "{name} and {} do not have the same signature",
                inplace.func.name
            );
            let is_consistent = (!view.has_composite_implicit_autograd_kernel
                || inplace.has_composite_implicit_autograd_kernel)
                && (!view.has_composite_implicit_autograd_nested_tensor_kernel
                    || inplace.has_composite_implicit_autograd_nested_tensor_kernel);
            ensure!(is_consistent, "{name} and its in-place variant must both be composite");
        }
        Ok(NativeFunctionsViewGroup { view, view_copy, view_inplace })
    }

    pub fn functions(&self) -> impl Iterator<Item = &'a NativeFunction> + use<'a> {
        [self.view].into_iter().chain(self.view_inplace).chain(self.view_copy)
    }
}

/// Whether the original generates the variant of a view that copies.
pub fn gets_generated_view_copy(f: &NativeFunction) -> bool {
    f.is_view_op()
        && !f.has_composite_implicit_autograd_kernel
        && !f.tags.contains("inplace_view")
        && !f.func.name.name.base.ends_with("_inverse")
}

/// Values that the shape check of a structured operator hands to its kernel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Precompute {
    /// Arguments of the kernel and what it gets instead of each.
    pub replace: Vec<(String, Vec<Argument>)>,
    /// What the kernel gets in addition.
    pub add: Vec<Argument>,
}

impl Precompute {
    /// Reads lines such as `dim -> int dim, int valid`. The last one may have no arrow; it lists
    /// the additional values.
    fn parse(lines: &[String]) -> Result<Precompute> {
        let parse_list = |text: &str| {
            text.split(',').map(|a| Argument::parse(a.trim())).collect::<Result<Vec<_>>>()
        };
        let (lines, add) = match lines.split_last() {
            Some((last, rest)) if !last.contains(" -> ") => (rest, parse_list(last)?),
            _ => (lines, Vec::new()),
        };
        let mut replace = Vec::new();
        for line in lines {
            let parts = line.split_once(" -> ").filter(|(name, _)| !name.contains(' '));
            let Some((name, list)) = parts else { bail!("illegal precomputed value `{line}`") };
            replace.push((name.to_owned(), parse_list(list)?));
            check_round_trip(&format!("{name} -> {}", join(&replace[replace.len() - 1].1)), line)?;
        }
        let result = Precompute { replace, add };
        for a in result.values() {
            ensure!(a.name != a.name.to_uppercase(), "{} is ambiguous in capitals", a.name);
        }
        Ok(result)
    }

    /// Everything that is computed, in the order of the definition.
    pub fn values(&self) -> impl Iterator<Item = &Argument> {
        self.replace.iter().flat_map(|(_, list)| list).chain(&self.add)
    }
}
