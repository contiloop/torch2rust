# SPDX-License-Identifier: BSD-3-Clause
"""Compares the public names of the crate ``torch2rust`` with those of ``torch``.

The names of the crate come from its documentation, so they are what a user finds. The script checks that

- everything that the first stage of the port promises is where Python has it,
- everything else in the crate has the name and the place that it has in Python, except what only Rust
  needs, which is listed here with the reason, and
- the documentation has no broken links.

With ``--missing`` it also prints what Python has and the crate has not.
"""

import html
import os
import re
import subprocess
import sys
from pathlib import Path

import safetensors.torch
import torch
import torch.utils.data

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / (os.environ.get("CARGO_TARGET_DIR") or "target") / "doc/torch2rust"

PROMISED = {
    "": "lobpcg svd_lowrank pca_lowrank stft istft Tensor Generator manual_seed seed initial_seed get_rng_state set_rng_state default_generator device "
    "set_warn_always is_warn_always_enabled "
    "no_grad enable_grad set_grad_enabled inference_mode is_grad_enabled is_inference_mode_enabled "
    "save load set_printoptions set_num_threads get_num_threads get_default_dtype set_default_dtype promote_types can_cast "
    "float16 bfloat16 float32 float64 uint8 int32 int64 bool",
    "Tensor": "stft istft backward grad register_hook retain_grad requires_grad requires_grad_ is_leaf grad_fn detach data "
    "shape size dim numel dtype device layout stride storage_offset is_contiguous item to cpu "
    "is_floating_point is_complex itemsize",
    "Generator": "manual_seed seed initial_seed get_state set_state device clone_state",
    "autograd": "backward grad no_grad enable_grad set_grad_enabled inference_mode",
    "fft": "fft ifft rfft irfft hfft ihfft fft2 ifft2 rfft2 irfft2 hfft2 ihfft2 fftn ifftn rfftn irfftn hfftn ihfftn fftshift ifftshift fftfreq rfftfreq",
    "nn": "Module Parameter Buffer Sequential ModuleList ModuleDict Identity Flatten ChannelShuffle PixelShuffle PixelUnshuffle Linear Dropout ReLU GELU "
    "SiLU Sigmoid Tanh LeakyReLU Softmax LogSoftmax CrossEntropyLoss NLLLoss MSELoss BCEWithLogitsLoss L1Loss "
    "LayerNorm GroupNorm Embedding MultiheadAttention TransformerEncoderLayer TransformerEncoder "
    "Conv1d Conv2d MaxPool2d AvgPool2d AdaptiveAvgPool2d BatchNorm1d BatchNorm2d",
    "nn.Module": "parameters named_parameters buffers named_buffers children named_children modules "
    "named_modules train eval to zero_grad requires_grad_ state_dict load_state_dict apply",
    "nn.functional": "pixel_shuffle pixel_unshuffle channel_shuffle native_channel_shuffle conv_tbc linear dropout relu gelu silu sigmoid tanh leaky_relu softmax log_softmax cross_entropy "
    "nll_loss mse_loss binary_cross_entropy_with_logits l1_loss one_hot layer_norm group_norm embedding "
    "scaled_dot_product_attention conv1d conv2d max_pool2d avg_pool2d adaptive_avg_pool2d batch_norm",
    "nn.init": "uniform_ normal_ zeros_ ones_ constant_ kaiming_uniform_ kaiming_normal_ xavier_uniform_ "
    "xavier_normal_ orthogonal_ orthogonal calculate_gain",
    "nn.utils": "clip_grad_norm_",
    "optim": "Optimizer SGD Adam AdamW Adadelta Adagrad RMSprop",
    "optim.Optimizer": "param_groups add_param_group step zero_grad state_dict load_state_dict",
    "utils.data": "Dataset TensorDataset Subset random_split Sampler SequentialSampler RandomSampler "
    "BatchSampler SubsetRandomSampler WeightedRandomSampler default_collate DataLoader get_worker_info",
    "mps": "is_available device_count synchronize empty_cache manual_seed seed get_rng_state set_rng_state "
    "current_allocated_memory driver_allocated_memory recommended_max_memory",
    "backends.mps": "is_available is_built",
    "cuda": "is_available device_count init is_initialized current_device set_device get_device_name synchronize "
    "empty_cache memory_allocated max_memory_allocated reset_peak_memory_stats memory_reserved manual_seed "
    "manual_seed_all seed seed_all initial_seed get_rng_state set_rng_state",
    "backends.cuda": "is_built",
}

# Promised as well, but the crates below do not have them yet. Remove a name when it is there.
NOT_YET = {
}

# Types whose name in Python is a word in lower case.
RENAMED = {
    # Rust distinguishes overloads by the type or name of the argument.
    "linalg.matrix_norm_scalar": "linalg.matrix_norm",
    "linalg.norm_str": "linalg.norm",
    "nn.ASMOutput": "nn.modules.adaptive._ASMoutput",
    "nn.apply_permutation": "nn.modules.rnn.apply_permutation",
    "nn.modules.bilinear.Bilinear": "nn.modules.linear.Bilinear",
    "nn.modules.cross_map.CrossMapLRN2d": "nn.modules.normalization.CrossMapLRN2d",
    "nn.modules.adaptive.ASMOutput": "nn.modules.adaptive._ASMoutput",
    "nn.modules.embedding_bag.EmbeddingBag": "nn.modules.sparse.EmbeddingBag",
    "optim.adam": "optim._functional.adam",
    "optim.adamw": "optim._functional.adamw",
    "optim.sgd": "optim._functional.sgd",
    "nn.functional.normalize_str": "nn.functional.normalize",
    "linalg.cond_str": "linalg.cond",
    "linalg.pinv_rcond": "linalg.pinv",
    "linalg.matrix_rank_tol": "linalg.matrix_rank",
    "mps.allocator_stats": "accelerator.memory_stats",
    "mps.reset_accumulated_memory_stats": "accelerator.reset_accumulated_memory_stats",
    "mps.reset_peak_memory_stats": "accelerator.reset_peak_memory_stats",
    "mps.get_name": "backends.mps.get_name",
    "mps.get_core_count": "backends.mps.get_core_count",
    "mps.is_macos_or_newer": "backends.mps.is_macos_or_newer",
    "Device": "device",
    "ScalarType": "dtype",
    "MemoryFormat": "memory_format",
    "Layout": "layout",
}

# What Python does without, by the reason why Rust needs it.
ONLY_IN_RUST = {
    "LOBPCG trackers receive an iteration snapshot": "LobpcgStep",
    "optimizer arguments group related tensors in Rust": "optim.AdamBuffers optim.GradScale",
    "one const-generic helper serves the dimension-specific pooling functions": (
        "nn.functional.max_unpool nn.functional.fractional_max_pool nn.functional.lp_pool"
    ),
    "interpolation uses typed size, mode and scale options": (
        "nn.functional.InterpolateMode nn.functional.InterpolateSize nn.functional.ScaleFactor"
    ),
    "triplet loss accepts a Rust function pointer": "nn.DistanceFunction nn.modules.loss.DistanceFunction",
    "a guard owns the forward level": "autograd.forward_ad.DualLevel",
    "custom functions use a trait and a separate context": "autograd.FunctionCtx autograd.apply",
    "Rust recurrent layers share their options and grouped parameters": "nn.RecurrentBase nn.RecurrentWeights",
    "a module wrapper owns hook registrations": "nn.Hooked nn.HookHandle",
    "Rust callbacks receive warnings": "Warning WarningHandler WarningCategory set_warning_handler "
    "set_thread_warning_handler torch_warn torch_warn_once",
    "errors are values": "Error ErrorKind Result",
    "exceptions, numbers and values from files have one type for each kind": "Scalar IValue Dict DictKey "
    "DeviceType Element Complex f16 bf16",
    "x[...] is a method": "Ellipsis NewAxis Slice TensorIndex IntoTensorIndices",
    "arguments of several types": "IntArrayRef OptionalIntArrayRef ExpandingArray OptionalExpandingArray "
    "ToOptions MapLocation TensorHook nn.IntoLayer nn.IntoLayers nn.layer nn.Reduction nn.init.FanMode "
    "nn.init.Nonlinearity nn.TransformerActivation nn.Size nn.OutputSize nn.Padding nn.PaddingMode "
    "optim.IntoParamGroups utils.data.SplitLengths",
    "streams instead of files": "load_from save_to",
    "structures and traits take the place of classes": "nn.Forward nn.Layer nn.Member nn.ModuleField "
    "nn.Training nn.IncompatibleKeys optim.ParamGroup optim.Algorithm utils.data.List utils.data.Collate "
    "utils.data.CollateFn utils.data.DefaultCollate utils.data.WorkerInfo utils.data.SamplerIter "
    "utils.data.draw_seed mps.MPS cuda.CUDA",
    "iterators have types": "utils.data.dataloader.Iter utils.data.dataloader.TryIter",
    "a dictionary for the header of a file": "safetensors.Metadata safetensors.load_metadata",
    "for bindings of other languages": "register",
    "the return type of get_device_properties is private in Python": "cuda.DeviceProperties",
    "an experiment that the program has to switch on": "cuda.enable_experimental",
}


# What an object of Python gets when it is made, so that the class does not have it.
ATTRIBUTES = {"optim.Optimizer.param_groups"}


def words(names):
    return names.split()


def build():
    environment = {**os.environ, "RUSTDOCFLAGS": "-D warnings"}
    command = ["cargo", "doc", "--quiet", "--package", "torch2rust", "--no-deps"]
    subprocess.run(command, cwd=ROOT, env=environment, check=True)


def own_items():
    """The path of every item with its kind, such as ``("nn.Linear", "structs")``."""
    page = (DOCS / "all.html").read_text()
    items = {}
    for kind, block in re.findall(r'<h3 id="([a-z-]+)">.*?</h3><ul class="all-items">(.*?)</ul>', page, re.S):
        for name in re.findall(r">([^<>]+)</a>", block):
            items[html.unescape(name).replace("::", ".")] = kind
    return items


def methods(page):
    found = re.findall(r'id="(?:ty)?method\.(\w+)"', (DOCS / page).read_text())
    return set(found)


def operator_of(name):
    """The operator whose schema documents a function of the module ``torch``."""
    page = (DOCS / f"fn.{name}.html").read_text()
    schema = re.search(r"<p>(?:Like .*?</p>|<code>(\w+)[.(])", page, re.S)
    return schema and schema.group(1)


def in_python(path):
    # A package of its own, whose functions for PyTorch are in a module of it.
    value, path = (safetensors.torch, path[12:]) if path.startswith("safetensors.") else (torch, path)
    for part in path.split("."):
        if not hasattr(value, part):
            return False
        value = getattr(value, part)
    return True


def plain(name):
    """The name without the parts that say how the function takes arguments and reports errors."""
    head, _, last = name.rpartition(".")
    last = re.sub(r"_opts$", "", re.sub(r"^try_", "", last))
    return f"{head}.{last}" if head else last


def promised_operators():
    """The operators of the first stage, with where Python has each."""
    folder = ROOT / "crates/torch2rust-codegen/src/selection"
    names = []
    for path in sorted(folder.glob("*.rs")):
        names.extend(re.search(r'pub const OPERATORS: &str = "(.*?)";', path.read_text(), re.S).group(1).split())
    for name in names:
        if name.startswith("linalg_"):
            yield "linalg", name.removeprefix("linalg_"), True
            continue
        if name.startswith("special_"):
            yield "special", name.removeprefix("special_"), True
            continue
        public = not name.startswith("_")
        yield "", name, public and hasattr(torch, name) and hasattr(torch._C._VariableFunctions, name)
        yield "Tensor", name, public and hasattr(torch.Tensor, name)


def main():
    build()
    items = own_items()
    of_type = {
        "Tensor": methods("struct.Tensor.html"),
        "Generator": methods("struct.Generator.html"),
        "nn.Module": methods("nn/trait.Module.html"),
        "optim.Optimizer": methods("optim/struct.Optimizer.html"),
    }

    def has(place, name):
        if place in of_type:
            return name in of_type[place]
        return (f"{place}.{name}" if place else name) in items

    # `where` is a word of the language, and `where_self` its form for tensors.
    renamed = {"where": "where_self"}
    problems = []
    promises = [(place, name) for place, names in PROMISED.items() for name in words(names)]
    promises += [(place, name) for place, name, is_there in promised_operators() if is_there]
    for place, name in promises:
        path = f"{place}.{name}" if place else name
        if not in_python(path) and path not in ATTRIBUTES:
            problems.append(f"torch.{path} is promised, but Python does not have it")
        if not has(place, renamed.get(name, name)):
            problems.append(f"torch.{path} is promised and missing")
    for place, names in NOT_YET.items():
        problems += [f"{place}.{name} is there; remove it from NOT_YET" for name in words(names) if has(place, name)]

    only_in_rust = {name for names in ONLY_IN_RUST.values() for name in words(names)}
    for path, kind in sorted(items.items()):
        name = plain(path)
        # `nn.modules` and the like repeat what is one level higher, as in Python.
        place, _, last = name.rpartition(".")
        parents = [".".join([*place.split(".")[:depth], last]) for depth in range(place.count(".") + 1)]
        known = (
            in_python(RENAMED.get(name, name))
            or name in only_in_rust
            or last.endswith("Opts")
            or any(parent in only_in_rust for parent in parents)
        )
        if not known and kind == "functions" and not place:
            operator = operator_of(path if path == name else name)
            known = operator is not None and in_python(operator)
        if not known:
            problems.append(f"{path} ({kind}) is not in Python")

    num_operators = sum(is_there for _, _, is_there in promised_operators())
    print(f"{len(items)} items; {len(promises)} promised names, {num_operators} of them operators")
    if "--missing" in sys.argv:
        for place in ["", "nn", "nn.functional", "nn.init", "nn.utils", "optim", "utils.data", "autograd", "mps"]:
            module = torch
            for part in filter(None, place.split(".")):
                module = getattr(module, part)
            public = getattr(module, "__all__", None) or [n for n in dir(module) if not n.startswith("_")]
            missing = [name for name in public if not has(place, renamed.get(name, name))]
            print(f"\ntorch.{place} has {len(missing)} more names: {' '.join(missing)}")
    if problems:
        sys.exit("\n".join(problems))


if __name__ == "__main__":
    main()
