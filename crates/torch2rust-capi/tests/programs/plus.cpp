// SPDX-License-Identifier: BSD-3-Clause

// The header in C++, which needs variables where C has values in place.

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <vector>

#include "torch2rust.h"

struct Free {
    void operator()(t2r_tensor* tensor) const { t2r_tensor_free(tensor); }
};
using Tensor = std::unique_ptr<t2r_tensor, Free>;

static void check(t2r_status status) {
    if (status != T2R_OK) {
        std::fprintf(stderr, "error %d: %s\n", static_cast<int>(status), t2r_last_error());
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    const std::vector<float> numbers = {1, 2, 3, 4};
    const std::vector<int64_t> sizes = {2, 2};
    t2r_tensor* x = nullptr;
    check(t2r_tensor_from_data(
        numbers.data(), numbers.size() * sizeof(float), sizes.data(), sizes.size(), T2R_FLOAT32, &x));
    const Tensor first(x);
    t2r_tensor* y = nullptr;
    check(t2r_add_scalar(first.get(), t2r_scalar_float(0.5), t2r_scalar_int(2), &y));
    const Tensor second(y);
    t2r_tensor* both[] = {first.get(), second.get()};
    check(t2r_stack(both, 2, 0, &y));
    const Tensor stacked(y);
    std::vector<float> result(8);
    check(t2r_tensor_to_data(stacked.get(), T2R_FLOAT32, result.data(), result.size() * sizeof(float)));
    return result[3] == 4 && result[7] == 5 ? EXIT_SUCCESS : EXIT_FAILURE;
}
