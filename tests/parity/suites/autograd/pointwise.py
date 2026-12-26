# SPDX-License-Identifier: BSD-3-Clause

from suites.aten_ops import T, call


def for_pair(a, b, rng):
    yield call("addcdiv_", self=a, tensor1=b, tensor2=T(rng.choice([a["size"], []]), a["dtype"]), value=0.5)


# Exercise both the missing derivative of the shape argument and the
# available derivative of the second argument.
WITHOUT_FORMULA = {name: ["self"] for name in (
    "igamma", "igamma_", "igammac", "igammac_", "special_zeta",
    "special_gammainc", "special_gammaincc",
)}
