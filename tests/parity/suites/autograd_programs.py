# SPDX-License-Identifier: BSD-3-Clause
"""Short programs that make views, change tensors in place, use hooks and compute gradients.

A program is a list of statements about named tensors. After each statement, or only at the end if
``"watch"`` says so, both sides describe every tensor: whether it requires a gradient and is a leaf,
the name of its node, its number there, its version, whether it is a view and of which tensor, and
whether it retains its gradient. Asking a view for its node can give it a new one, which is why some
programs ask only once. A statement that fails is recorded with its kind of error, and the program
goes on.

The statements:

- ``{"op": "mul.Tensor", "args": {"self": "$x", ...}, "to": "y"}`` calls an operator. ``to`` is a list
  for an operator that returns one.
- ``{"mode": "no_grad", "body": [...]}`` runs statements under a guard.
- ``{"do": ...}`` is everything else; see ``Machine``.
"""

import itertools
import json
import random
import warnings

import torch
from parity import Case
from suites import aten_ops
from suites.aten_ops import T


def value_list(tensor):
    return [aten_ops.json_number(v) for v in tensor.detach().reshape(-1).tolist()]


class Machine:
    """Runs a program. The Rust side is ``crates/torch2rust-autograd/tests/common/program.rs``."""

    MODES = {
        "no_grad": torch.no_grad,
        "enable_grad": torch.enable_grad,
        "inference_mode": torch.inference_mode,
        "normal_mode": lambda: torch.inference_mode(False),
    }

    def __init__(self, watch):
        self.watch, self.names, self.hooks, self.log, self.records = watch, {}, {}, [], []

    def tensor(self, value):
        if value is None:
            return None
        return self.names[value[1:]] if isinstance(value, str) else aten_ops.make(value, "cpu")

    def tensors(self, values):
        return None if values is None else [self.tensor(value) for value in values]

    def argument(self, value):
        if isinstance(value, str) and value.startswith("$") or aten_ops.is_tensor(value):
            return self.tensor(value)
        if isinstance(value, list):
            return [self.argument(item) for item in value]
        return aten_ops.convert(value, "cpu")

    def assign(self, names, result):
        if isinstance(names, list):
            for name, item in zip(names, result, strict=True):
                if name is not None and item is not None:
                    self.names[name] = item
        elif names is not None:
            self.names[names] = result

    def missing(self, statement):
        """A tensor that an earlier error kept from being made."""
        text = json.dumps({key: value for key, value in statement.items() if key != "body"})
        used = [part.split('"')[0] for part in text.split('"$')[1:]]
        return any(name not in self.names for name in used)

    def hook(self, name, action):
        def run(grad):
            if grad is None:  # A hook in Rust gets a tensor, so it is not called at all.
                return None
            self.log.append([name, value_list(grad)])
            if action == "double":
                return grad * 2
            if action == "other size":
                return torch.zeros(7, dtype=grad.dtype)
            if action == "other type":
                return grad.to(torch.float32)
            if action == "fail":
                raise IndexError("the hook fails")
            if action.startswith("backward $"):
                self.names[action.split("$")[1]].backward()
            return None

        return run

    def execute(self, s):
        if "op" in s:
            name, _, overload = s["op"].partition(".")
            function = getattr(getattr(torch.ops.aten, name), overload or "default")
            result = function(**{n: self.argument(value) for n, value in s["args"].items()})
            return self.assign(s.get("to"), result)
        subject = self.tensor(s["of"]) if isinstance(s.get("of"), str) else None
        match s["do"]:
            case "leaf":
                self.names[s["to"]] = aten_ops.make(s["value"], "cpu").requires_grad_(s["requires_grad"])
            case "backward":
                options = dict(retain_graph=s.get("retain"), create_graph=s.get("create", False))
                torch.autograd.backward(
                    self.tensors(s["of"]), self.tensors(s.get("with")), inputs=self.tensors(s.get("inputs")), **options
                )
            case "grad":
                options = dict(retain_graph=s.get("retain"), create_graph=s.get("create", False))
                options |= dict(allow_unused=s.get("allow_unused"), materialize_grads=s.get("materialize", False))
                outputs, inputs = self.tensors(s["of"]), self.tensors(s["inputs"])
                self.assign(s["to"], torch.autograd.grad(outputs, inputs, self.tensors(s.get("with")), **options))
            case "hook":
                # `register_hook` of this version sometimes crashes unless somebody holds the node.
                node = subject.grad_fn  # noqa: F841
                self.hooks[s["id"]] = subject.register_hook(self.hook(s["id"], s["action"]))
            case "remove hook":
                self.hooks[s["id"]].remove()
            case "retain_grad":
                subject.retain_grad()
            case "requires_grad_":
                subject.requires_grad_(s["value"])
            case "data":
                self.names[s["to"]] = subject.data
            case "set_data":
                subject.data = self.tensor(s["from"])
            case "set_grad":
                subject.grad = self.tensor(s["value"])
            case "get_grad":
                self.names[s["to"]] = subject.grad
            case "drop":
                del self.names[s["of"][1:]], subject
            case "look":
                pass
            case other:
                raise AssertionError(other)

    def describe(self, tensor):
        def ask(question):
            try:
                return question()
            except RuntimeError:
                return "error"

        base = tensor._base if tensor._is_view() else None
        return [
            tensor.requires_grad,
            ask(lambda: tensor.is_leaf),
            ask(lambda: type(tensor.grad_fn).__name__ if tensor.grad_fn is not None else None),
            tensor.output_nr,
            ask(lambda: tensor._version),
            tensor._is_view(),
            next((name for name, other in sorted(self.names.items()) if other is base), None),
            tensor.retains_grad,
        ]

    def look(self):
        return {name: self.describe(tensor) for name, tensor in sorted(self.names.items())}

    def grads(self):
        grads = {name: tensor.grad for name, tensor in sorted(self.names.items()) if ask_grad(tensor)}
        return {name: [list(grad.stride()), value_list(grad), grad.requires_grad] for name, grad in grads.items()}

    def run(self, program):
        for s in program:
            if "mode" in s:
                with self.MODES[s["mode"]]():
                    self.run(s["body"])
                continue
            record = {}
            if self.missing(s):
                record["skipped"] = True
            else:
                try:
                    self.execute(s)
                except Exception as error:  # noqa: BLE001
                    record["error"] = type(error).__name__
                    record["message"] = str(error).split("\n")[0][:120]
            if self.watch == "each" or s.get("do") == "look":
                record["state"] = self.look()
            if s.get("do") == "backward":
                record["grads"] = self.grads()
            self.records.append(record)

    def finish(self):
        values = {name: value_list(tensor) for name, tensor in sorted(self.names.items())}
        return {"steps": self.records, "state": self.look(), "grads": self.grads(), "values": values, "log": self.log}


def ask_grad(tensor):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # Asking a tensor that is no leaf warns.
        return tensor.grad is not None


# --- Statements


def leaf(name, size=(2, 3), requires_grad=True, start=0, layout="contiguous"):
    count = torch.Size(size).numel()
    values = [round(0.3 + 0.17 * ((i * 5 + start) % 11), 2) for i in range(2 * count + 8)]
    spec = T(size, "float64", layout) | {"value": values}
    return {"do": "leaf", "to": name, "value": spec, "requires_grad": requires_grad}


def op(name, to=None, /, **arguments):
    return {"op": name, "args": {n.removesuffix("_"): value for n, value in arguments.items()}, "to": to}


def do(what, of=None, **more):
    return {"do": what} | ({"of": of} if of is not None else {}) | {n.removesuffix("_"): v for n, v in more.items()}


def under(mode, *body):
    return [{"mode": mode, "body": list(body)}] if mode else list(body)


def total(name, to):
    return op("sum", to, self=name)


def program(name, *statements, watch="each"):
    """Checks a program while it is defined and keeps what PyTorch says about it."""
    flat = list(itertools.chain.from_iterable(s if isinstance(s, list) else [s] for s in statements))
    machine = Machine(watch)
    machine.run(flat)
    return {"name": name, "watch": watch, "body": flat}, machine.finish()


# --- Views and changes in place


VIEWS = {
    "view": lambda x, to: op("view", to, self=x, size=[3, 2]),
    "select": lambda x, to: op("select.int", to, self=x, dim=0, index=1),
    "split": lambda x, to: op("split.Tensor", [to, f"{to}2"], self=x, split_size=1, dim=0),
    "unbind": lambda x, to: op("unbind.int", [to, f"{to}2"], self=x, dim=0),
    "chunk": lambda x, to: op("chunk", [to, f"{to}2"], self=x, chunks=2, dim=1),
    "detach": lambda x, to: op("detach", to, self=x),
}

BASES = {
    "plain": [leaf("x", requires_grad=False)],
    "leaf": [leaf("x")],
    "computed": [leaf("a"), op("mul.Scalar", "x", self="$a", other=2)],
}

CHANGES = {
    "scale": lambda x: op("mul_.Scalar", self=x, other=3),
    "add w": lambda x: op("add_.Tensor", self=x, other="$w"),
    "copy w": lambda x: op("copy_", self=x, src="$w"),
}


def views():
    """Every way in which a view, its base and another view can be made and changed."""
    modes = [None, "no_grad", "inference_mode"]
    for base, view, made, nested in itertools.product(BASES, VIEWS, modes, [False, True]):
        make = [VIEWS[view]("$x", "v")]
        if nested:
            make.append(op("unsqueeze", "v", self="$v", dim=0) | {"to": "u"})
        subject = "$u" if nested else "$v"
        for target, changed, (change, act) in itertools.product([subject, "$x"], modes, CHANGES.items()):
            yield program(
                f"{view} of {base} made in {made}, {'nested, ' if nested else ''}{change} on {target} in {changed}",
                BASES[base],
                leaf("w", (1,), start=3),
                under(made, *make),
                op("alias", "other", self="$x"),
                under(changed, act(target)),
                op("mul.Tensor", "y", self="$v", other="$v"),
                op("mul.Tensor", "z", self="$x", other="$other"),
                total("$y", "sy"),
                total("$z", "sz"),
                do("backward", ["$sz"], retain=True),
                do("backward", ["$sy", "$sz"]),
                watch="each" if (len(change) + len(view)) % 2 else "end",
            )


def errors():
    """Each situation in which the requirements want an error, next to its neighbours that work."""
    x, w = leaf("x"), leaf("w", start=4)
    square = [x, op("mul.Tensor", "y", self="$x", other="$x"), total("$y", "s")]
    yield program("twice", square, do("backward", ["$s"]), do("backward", ["$s"]))
    yield program("twice with retain", square, do("backward", ["$s"], retain=True), do("backward", ["$s"]), do("backward", ["$s"]))
    yield program("twice through a sum", x, total("$x", "s"), do("backward", ["$s"]), do("backward", ["$s"]))
    yield program("shared part", square, op("exp", "z", self="$y"), total("$z", "t"), do("backward", ["$s"]), do("backward", ["$t"]))
    yield program("grad frees", square, do("grad", ["$s"], inputs=["$x"], to=["g"]), do("backward", ["$s"]))
    yield program("no gradient wanted", leaf("x", requires_grad=False), total("$x", "s"), do("backward", ["$s"]))
    yield program("not a scalar", square, do("backward", ["$y"]), do("backward", ["$y"], with_=[T([2, 3], "float64")]))
    yield program("one element", leaf("x", (1, 1)), op("exp", "y", self="$x"), do("backward", ["$y"]))
    for size, kind in [([3, 2], "float64"), ([3], "float64"), ([1, 2, 3], "float64"), ([2, 3], "float32"), ([2, 3], "int64")]:
        yield program(f"gradient {size} {kind}", square, do("backward", ["$y"], with_=[T(size, kind)]))
    yield program("number of gradients", square, do("backward", ["$s", "$y"], with_=[None]))
    yield program("a gradient is missing", square, do("backward", ["$s", "$y"], with_=[None, None]))
    yield program("leaf as root", leaf("x", ()), do("backward", ["$x"]), do("backward", ["$x"]))
    for change in ["mul_.Scalar", "add_.Scalar", "fill_.Scalar"]:
        value = {"value": 2} if change.startswith("fill") else {"other": 2}
        yield program(f"{change} on a leaf", x, op(change, self="$x", **value))
        yield program(f"{change} on a leaf without recording", x, under("no_grad", op(change, self="$x", **value)))
        yield program(
            f"{change} on a view of a leaf", x, op("select.int", "v", self="$x", dim=0, index=0), op(change, self="$v", **value)
        )
    for saved, change in itertools.product(["mul.Tensor", "exp", "add.Tensor", "sigmoid", "sin"], ["a", "y", "view", "detached", "data"]):
        two = {"other": "$a"} if "." in saved else {}
        subject = {"a": "$a", "y": "$y", "view": "$v", "detached": "$d", "data": "$e"}[change]
        yield program(
            f"{saved}, then a change of {change}",
            x,
            op("mul.Scalar", "a", self="$x", other=2),
            op("select.int", "v", self="$a", dim=0, index=0),
            op("detach", "d", self="$a"),
            do("data", "$a", to="e"),
            op(saved, "y", self="$a", **two),
            under("no_grad", op("mul_.Scalar", self=subject, other=3)),
            total("$y", "s"),
            do("backward", ["$s"]),
        )
    step = under("no_grad", op("add_.Tensor", self="$x", other="$x"))
    yield program("backward after a step", square, do("backward", ["$s"], retain=True), step, do("backward", ["$s"]))
    integers = {"do": "leaf", "to": "i", "value": T([2], "int64"), "requires_grad": True}
    yield program("integers have no gradient", integers)
    yield program("requires_grad_ off", square, do("requires_grad_", "$y", value=False), do("requires_grad_", "$y", value=True))
    yield program("requires_grad_ of a leaf", square, do("requires_grad_", "$x", value=False), do("backward", ["$s"]))
    yield program("retain_grad", square, leaf("p", requires_grad=False), do("retain_grad", "$p"), do("retain_grad", "$x"), do("retain_grad", "$y"))
    yield program("hook without gradient", leaf("p", requires_grad=False), do("hook", "$p", id="h", action="see"))
    yield program("unused", x, w, total("$x", "s"), do("grad", ["$s"], inputs=["$x", "$w"], to=["g", "h"]))
    for allow, materialize in itertools.product([None, True, False], [False, True]):
        options = dict(allow_unused=allow, materialize=materialize, to=["g", "h"])
        yield program(f"unused {allow} {materialize}", x, w, total("$x", "s"), do("grad", ["$s"], inputs=["$x", "$w"], **options))
    yield program("grad without inputs", square, do("grad", ["$s"], inputs=[], to=[]))
    yield program("backward without inputs", square, do("backward", ["$s"], inputs=[]))
    yield program("grad of a constant", square, leaf("p", requires_grad=False), do("grad", ["$s"], inputs=["$p"], to=["g"]))
    yield program("backward to a constant", square, leaf("p", requires_grad=False), do("backward", ["$s"], inputs=["$p"]))
    yield program("nothing to start from", x, do("backward", []), do("grad", [], inputs=["$x"], to=["g"], allow_unused=True))
    yield program("inference tensor", x, under("inference_mode", op("mul.Scalar", "i", self="$x", other=2)),
                  op("mul.Tensor", "y", self="$x", other="$i"), op("add.Tensor", "z", self="$x", other="$i"),
                  op("mul_.Scalar", self="$i", other=2), op("select.int", "v", self="$i", dim=0, index=0),
                  do("requires_grad_", "$i", value=True), op("clone", "c", self="$i"), op("mul.Tensor", "y", self="$x", other="$c"))  # fmt: skip
    yield program("leaf inside the graph", leaf("x", requires_grad=False), w, op("mul.Tensor", "y", self="$x", other="$w"),
                  op("add_.Tensor", self="$x", other="$y"), total("$x", "s"), do("backward", ["$s"]))  # fmt: skip
    yield program("detach_ of a view", x, op("mul.Scalar", "y", self="$x", other=2), op("select.int", "v", self="$y", dim=0, index=0),
                  op("detach_", self="$v"), op("detach_", self="$y"), op("detach_", self="$x"))  # fmt: skip
    yield program("resize_", x, op("resize_", self="$x", size=[3]), leaf("p", requires_grad=False), op("resize_", self="$p", size=[3]), op("resize_", self="$p", size=[3]))
    yield program("into a leaf without a gradient", leaf("p", requires_grad=False), w, op("copy_", self="$p", src="$w"), total("$p", "s"), do("backward", ["$s"]))
    yield program("out", x, w, op("mul.out", self="$x", other="$w", out=T([2, 3], "float64")), under("no_grad", op("mul.out", "o", self="$x", other="$w", out=T([2, 3], "float64"))))
    yield program("set_grad", x, do("set_grad", "$x", value=T([2, 3], "float64")), do("set_grad", "$x", value=T([3], "float64")),
                  do("set_grad", "$x", value=T([2, 3], "float32")), do("set_grad", "$x", value="$x"), do("set_grad", "$x", value=None))  # fmt: skip
    yield program("set_data", square, leaf("p", requires_grad=False, start=2), do("set_data", "$x", from_="$p"), op("mul_.Scalar", self="$p", other=2),
                  total("$x", "t"), do("backward", ["$t"]), do("backward", ["$s"]), do("set_data", "$x", from_=T([2], "int64")),
                  do("set_data", "$x", from_=T([5], "float32")), total("$x", "u"), do("backward", ["$u"]))  # fmt: skip


    # What a node sees of a tensor that it saved as an input, or as an output, and that gets other
    # numbers or loses its history afterwards.
    makes = {
        "leaf": ("$x", []),
        "computed": ("$u", [op("mul.Scalar", "u", self="$x", other=2)]),
        "plain": ("$u", [leaf("u", requires_grad=False)]),
        "view": ("$u", [op("mul.Scalar", "z", self="$x", other=2), op("alias", "u", self="$z")]),
    }
    acts = ["data of an input", "data of a result", "detach_ of an input", "detach_ of a result"]
    for (kind, (name, make)), saved, act in itertools.product(makes.items(), ["mul.Tensor", "sin", "exp"], acts):
        two = {"other": "$w"} if saved == "mul.Tensor" else {}
        target = name if "input" in act else "$y"
        change = do("set_data", target, from_="$p") if "data" in act else op("detach_", self=target)
        for forgets in [False, True]:
            yield program(
                f"{act}, {saved} of {kind}{', which is dropped' if forgets else ''}",
                [x, w, leaf("p", requires_grad=False, start=7), *make],
                op(saved, "y", self=name, **two),
                op("mul.Tensor", "o", self="$y", other="$w"),
                total("$o", "s"),
                change,
                *([do("drop", target)] if forgets else []),
                do("backward", ["$s"], retain=True),
                do("grad", ["$s"], inputs=["$w"], create=True, to=["g"]),
            )


def hooks():
    """What hooks see, change and break, and in which order."""
    start = [leaf("x"), op("mul.Scalar", "y", self="$x", other=2), op("mul.Tensor", "z", self="$y", other="$x")]
    end = [total("$z", "s"), do("backward", ["$s"])]
    hook = lambda name, id, action="see": do("hook", f"${name}", id=id, action=action)
    for name in "xyz":
        for action in ["see", "double", "other size", "other type", "fail"]:
            yield program(f"{action} on {name}", start, hook(name, "h", action), end)
        yield program(f"several on {name}", start, *[hook(name, i, a) for i, a in [("a", "see"), ("b", "double"), ("c", "see"), ("d", "double"), ("e", "see")]], end)
        yield program(f"removed on {name}", start, hook(name, "a"), hook(name, "b"), do("remove hook", f"${name}", id="a"), end, do("remove hook", f"${name}", id="b"))
        yield program(f"retain first on {name}", start, do("retain_grad", f"${name}"), hook(name, "a", "double"), end)
        yield program(f"retain last on {name}", start, hook(name, "a", "double"), do("retain_grad", f"${name}"), do("retain_grad", f"${name}"), end)
    yield program("all", start, hook("x", "x"), hook("y", "y"), hook("z", "z"), total("$z", "s"), hook("s", "s"), do("backward", ["$s"]))
    two = [leaf("x"), op("unbind.int", ["a", "b"], self="$x", dim=0), hook("b", "b"), hook("a", "a", "double")]
    yield program("second output", two, op("mul.Tensor", "y", self="$a", other="$b"), total("$y", "s"), do("backward", ["$s"]))
    for change in ["before", "after", "both"]:
        yield program(
            f"in place, hook {change}",
            leaf("x"),
            op("mul.Scalar", "y", self="$x", other=2),
            *([hook("y", "old", "double"), do("retain_grad", "$y")] if change != "after" else []),
            op("mul_.Scalar", self="$y", other=3),
            *([hook("y", "new", "double")] if change != "before" else []),
            total("$y", "s"),
            do("backward", ["$s"]),
        )
        yield program(
            f"in place through a view, hook {change}",
            leaf("x"),
            op("mul.Scalar", "y", self="$x", other=2),
            op("select.int", "v", self="$y", dim=0, index=0),
            *([hook("y", "old", "double"), hook("v", "old v"), do("retain_grad", "$y"), do("retain_grad", "$v")] if change != "after" else []),
            op("mul_.Scalar", self="$v", other=3),
            *([hook("y", "new", "double"), hook("v", "new v")] if change != "before" else []),
            total("$y", "s"),
            total("$v", "t"),
            do("backward", ["$s", "$t"]),
        )
    graph = [leaf("p", start=5), op("sigmoid", "q", self="$p"), total("$q", "r")]
    yield program("backward inside", start, graph, hook("y", "h", "backward $r"), end)
    yield program("backward inside of the same graph", start, op("sin", "q", self="$y"), total("$q", "r"), hook("z", "h", "backward $r"), end)
    yield program("backward inside with an error", start, hook("y", "h", "backward $y"), end)
    for inputs in ["x", "y", "z", "xy", "yz", "xyz"]:
        names = [f"${name}" for name in inputs]
        watched = [hook("x", "x", "double"), hook("y", "y", "double"), hook("z", "z", "double"), do("retain_grad", "$y"), total("$z", "s")]
        yield program(f"grad to {inputs}", start, watched, do("grad", ["$s"], inputs=names, to=[f"g{n}" for n in inputs]))
        yield program(f"backward to {inputs}", start, watched, do("backward", ["$s"], inputs=names))
        yield program(f"grad to {inputs} with a graph", start, watched, do("grad", ["$s"], inputs=names, create=True, to=[f"g{n}" for n in inputs]))


def graphs():
    """Accumulation, several roots, parts of a graph and derivatives of derivatives."""
    x, w = leaf("x"), leaf("w", start=4)
    diamond = [x, w, op("mul.Tensor", "a", self="$x", other="$w"), op("sin", "b", self="$a"), op("mul.Tensor", "c", self="$a", other="$b"), op("add.Tensor", "d", self="$c", other="$x"), total("$d", "s")]
    yield program("diamond", diamond, do("backward", ["$s"], retain=True), do("backward", ["$s"]))
    yield program("two roots", diamond, total("$a", "t"), do("backward", ["$s", "$t"]))
    yield program("one root twice", diamond, do("backward", ["$s", "$s"]))
    yield program("a root below another", diamond, do("backward", ["$s", "$a"], with_=[None, T([2, 3], "float64")]))
    yield program("a root without gradient", diamond, leaf("p", (), requires_grad=False), do("backward", ["$s", "$p"]))
    for inputs in itertools.chain.from_iterable(itertools.combinations("xwabc", n) for n in range(1, 4)):
        names = [f"${name}" for name in inputs]
        yield program(f"part {inputs}", diamond, do("grad", ["$s"], inputs=names, retain=True, to=[f"g{n}" for n in inputs]), do("backward", ["$s"], inputs=names))
    yield program("the output itself", diamond, do("grad", ["$s"], inputs=["$s"], to=["g"]))
    yield program("above the root", diamond, do("grad", ["$a"], inputs=["$c"], with_=[T([2, 3], "float64")], allow_unused=True, to=["g"]))
    yield program("one input twice", diamond, do("grad", ["$s"], inputs=["$x", "$x"], to=["g", "h"]))
    yield program("second derivative", diamond, do("grad", ["$s"], inputs=["$x", "$w"], create=True, to=["g", "h"]),
                  op("mul.Tensor", "p", self="$g", other="$h"), total("$p", "t"), do("backward", ["$t"]))  # fmt: skip
    yield program("third derivative", x, op("pow.Tensor_Scalar", "y", self="$x", exponent=4), total("$y", "s"), do("grad", ["$s"], inputs=["$x"], create=True, to=["g"]), total("$g", "t"),
                  do("grad", ["$t"], inputs=["$x"], create=True, to=["h"]), total("$h", "u"), do("grad", ["$u"], inputs=["$x"], to=["i"]))  # fmt: skip
    yield program("backward with a graph", diamond, do("backward", ["$s"], create=True), do("get_grad", "$x", to="g"), total("$g", "t"), do("set_grad", "$x", value=None),
                  do("backward", ["$t"], create=True), do("backward", ["$t"]))  # fmt: skip
    yield program("create, but do not retain", diamond, do("grad", ["$s"], inputs=["$x"], create=True, retain=False, to=["g"]), total("$g", "t"), do("backward", ["$t"]))
    for layout in ["contiguous", "permuted", "stepped", "expanded"]:
        for size in [(2, 3), (3, 1, 2), (1, 4)]:
            y = leaf("x", size, layout=layout)
            yield program(f"strides of the gradient of {layout} {size}", y, op("mul.Tensor", "y", self="$x", other="$x"), total("$y", "s"), do("backward", ["$s"], retain=True), do("backward", ["$s"]))
            yield program(f"strides of an expanded gradient for {layout} {size}", y, total("$x", "s"), do("backward", ["$s"], retain=True), do("backward", ["$s"]))
    yield program("gradients that are not shared", x, w, op("add.Tensor", "y", self="$x", other="$w"), total("$y", "s"), do("backward", ["$s"]), do("get_grad", "$x", to="g"),
                  op("mul_.Scalar", self="$g", other=5), do("backward", ["$s"]))  # fmt: skip
    yield program("own gradient given", x, leaf("g", requires_grad=False), op("add.Scalar", "y", self="$x", other=1), do("backward", ["$y"], with_=["$g"]), op("mul_.Scalar", self="$g", other=5), do("look"))
    for mode in ["no_grad", "enable_grad", "inference_mode"]:
        yield program(f"backward in {mode}", diamond, under(mode, do("backward", ["$s"])))
        yield program(f"modes around {mode}", x, under(mode, op("mul.Scalar", "a", self="$x", other=2), *under("enable_grad", op("mul.Scalar", "b", self="$x", other=2)),
                      *under("no_grad", op("mul.Scalar", "c", self="$x", other=2)), *under("normal_mode", op("mul.Scalar", "d", self="$x", other=2)),
                      op("select.int", "e", self="$x", dim=0, index=0), op("detach", "f", self="$x"), do("data", "$x", to="g"), leaf("h")))  # fmt: skip


# --- Random programs


class Author:
    """Writes a program step by step, looking at the shapes of the tensors that are there."""

    def __init__(self, seed):
        self.random, self.machine = random.Random(seed), Machine("end")
        self.count, self.body = 0, []

    def new(self):
        self.count += 1
        return f"t{self.count:02}"

    def pick(self, condition=lambda tensor: True):
        def holds(tensor):
            try:
                return condition(tensor)
            except RuntimeError:  # A view without a history cannot tell whether it is a leaf.
                return False

        names = [name for name, tensor in self.machine.names.items() if holds(tensor)]
        return self.random.choice(names) if names else None

    def fits(self, name, is_written=False):
        """A tensor that broadcasts to the shape of another one."""
        target = self.machine.names[name]

        def place(tensor):
            return tensor.shape, tensor.stride(), tensor.storage_offset()

        def fits(tensor):
            # What an operator reads from memory that it writes to depends on the order of its loops.
            if is_written and aten_ops.shares(target, tensor) and place(target) != place(tensor):
                return False
            try:
                return torch.broadcast_shapes(target.shape, tensor.shape) == target.shape
            except RuntimeError:
                return False

        return self.pick(fits)

    def view(self):
        name = self.pick(lambda x: x.dim() > 0)
        x, rank = f"${name}", self.machine.names[name].dim()
        size = self.machine.names[name].shape
        dim, to = self.random.randrange(rank), self.new()
        long = [d for d in range(rank) if size[d] > 1]
        choices = [
            op("transpose.int", to, self=x, dim0=dim, dim1=0),
            op("unsqueeze", to, self=x, dim=dim),
            op("select.int", to, self=x, dim=dim, index=self.random.randrange(size[dim])),
            op("slice.Tensor", to, self=x, dim=dim, start=0, end=max(size[dim] - 1, 1)),
            op("view", to, self=x, size=[-1]),
            op("reshape", to, self=x, shape=[-1]),
            op("expand", to, self=x, size=[2, *size]),
            op("detach", to, self=x),
            op("alias", to, self=x),
            op("squeeze", to, self=x),
            do("data", x, to=to),
        ]
        if long:
            dim = self.random.choice(long)
            other = self.new()
            choices += [
                op("split.Tensor", [to, other], self=x, split_size=(size[dim] + 1) // 2, dim=dim),
                op("tensor_split.sections", [to, other], self=x, sections=2, dim=dim),
            ]
            if size[dim] == 2:
                choices.append(op("unbind.int", [to, other], self=x, dim=dim))
        return self.random.choice(choices)

    def usually(self, condition):
        """A tensor for which a statement probably works."""
        return self.random.random() < 0.85 and self.pick(condition) or self.pick()

    def change(self):
        name = self.usually(lambda x: not x.is_leaf or not x.requires_grad)
        x, other = f"${name}", f"${self.fits(name, is_written=True)}"
        choices = [
            op("mul_.Scalar", self=x, other=self.random.choice([0.5, -1.5])),
            op("add_.Tensor", self=x, other=other),
            op("mul_.Tensor", self=x, other=other),
            op("copy_", self=x, src=other),
            op("sigmoid_", self=x),
            op("zero_", self=x),
            op("unsqueeze_", self=x, dim=0),
            op("squeeze_", self=x),
            op("detach_", self=x),
        ]
        weights = [4, 5, 4, 4, 3, 1, 1, 1, 1]
        return self.random.choices(choices, weights)[0]

    def compute(self):
        name = self.pick()
        x, other, to = f"${name}", f"${self.fits(name)}", self.new()
        choices = [
            op("mul.Tensor", to, self=x, other=other),
            op("sub.Tensor", to, self=x, other=other),
            op("sin", to, self=x),
            op("sigmoid", to, self=x),
            op("clone", to, self=x),
            op("mean", to, self=x),
            op("contiguous", to, self=x),
        ]
        return self.random.choice(choices)

    def differentiate(self):
        name = self.pick(lambda x: x.requires_grad) or self.pick()
        size = list(self.machine.names[name].shape)
        given = [T(size, "float64") | {"value": [0.1 * (i % 7) + 0.2 for i in range(64)]}]
        retain, create = self.random.random() < 0.7, self.random.random() < 0.25
        options = {"with": given, "retain": retain, "create": create}
        kind = self.random.random()
        if kind < 0.6:
            return {"do": "backward", "of": [f"${name}"]} | options
        inputs = [f"${self.pick(lambda x: x.requires_grad) or name}" for _ in range(self.random.randrange(1, 3))]
        if kind < 0.7:
            return {"do": "backward", "of": [f"${name}"], "inputs": inputs} | options
        to = [self.new() for _ in inputs]
        return {"do": "grad", "of": [f"${name}"], "inputs": inputs, "allow_unused": True, "to": to} | options

    def other(self):
        name = f"${self.usually(lambda x: x.requires_grad)}"
        subject = self.machine.names[name[1:]]

        def is_source(tensor):
            # An inference tensor that gets the data of a normal one says that it is normal, but every
            # view of it fails, because it has no version. The other way round it is as odd.
            return tensor.shape == subject.shape and tensor.is_inference() == subject.is_inference()

        return self.random.choice([
            do("hook", name, id=self.new(), action=self.random.choice(["see", "double"])),
            do("retain_grad", name),
            do("requires_grad_", name, value=self.random.random() < 0.7),
            do("set_data", name, from_=f"${self.pick(is_source)}"),
            op("detach_", self=name),
            do("look"),
        ])  # fmt: skip

    def step(self):
        kinds = [self.view, self.change, self.compute, self.differentiate, self.other]
        return self.random.choices(kinds, [5, 5, 4, 2, 2])[0]()

    def write(self, length):
        for i, name in enumerate(["x", "y", "p"]):
            size = self.random.choice([(2, 3), (4,), (2, 2), (1, 3)])
            self.add(leaf(name, size, requires_grad=name != "p", start=i))
        self.add(op("mul.Scalar", "z", self="$x", other=2))
        while len(self.body) < length:
            mode = self.random.choices([None, "no_grad", "inference_mode"], [12, 2, 1])[0]
            if mode is None:
                self.add(self.step())
                continue
            # The statements depend on what the ones before them did under the guard.
            body = []
            with Machine.MODES[mode]():
                for _ in range(self.random.randrange(1, 3)):
                    body.append(self.step())
                    self.machine.run(body[-1:])
            self.body.append({"mode": mode, "body": body})
        return self.body

    def add(self, statement):
        self.machine.run([statement])
        self.body.append(statement)


def random_programs(count, length, start):
    for seed in range(start, start + count):
        body = Author(seed).write(length)
        yield program(f"random {seed}", body, watch="end" if seed % 3 else "each")


FAMILIES = {
    "views": views,
    "errors": errors,
    "hooks": hooks,
    "graphs": graphs,
    "short": lambda: random_programs(1500, 11, 0),
    "long": lambda: random_programs(700, 24, 10_000),
}


def cases():
    for name, family in FAMILIES.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            programs, results = zip(*family())
        text = json.dumps(results).encode()
        result = torch.frombuffer(bytearray(text), dtype=torch.uint8)
        yield Case(name, "programs", lambda result=result: result, args={"programs": programs})
