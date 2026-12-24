/* SPDX-License-Identifier: BSD-3-Clause */

/* The device cuda before and after a program switches the experiment on. The argument says whether the library
 * was compiled with it ("with" or "without"). */

#include "check.h"

static void expect_unavailable(t2r_status status, const char* text) {
    t2r_bool is_available = 1;
    OK(t2r_cuda_is_available(&is_available));
    EXPECT(is_available == 0);

    t2r_device cuda;
    OK(t2r_device_from_name("cuda", &cuda));
    EXPECT(cuda.type == T2R_DEVICE_CUDA);
    t2r_tensor *x = floats((const float[]){1, 2}, 1, 2), *there = NULL;
    FAILS(status, text, t2r_to(x, &cuda, NULL, 0, 0, NULL, &there));
    EXPECT(there == NULL);
    FAILS(status, text, t2r_zeros((int64_t[]){2}, 1, NULL, NULL, &cuda, NULL, &there));
    t2r_module* layer = NULL;
    OK(t2r_linear_new(2, 2, 1, NULL, NULL, &layer));
    FAILS(status, text, t2r_module_to(layer, &cuda, NULL, 0, NULL));
    t2r_module_free(layer);
    t2r_tensor_free(x);
}

int main(int argc, char** argv) {
    EXPECT(argc == 2);
    t2r_bool is_compiled = strcmp(argv[1], "with") == 0;
    expect_unavailable(T2R_ERROR_ASSERTION, is_compiled ? "TORCH2RUST_EXPERIMENTAL_CUDA=1" : "Cargo feature `cuda`");
    if (!is_compiled) {
        FAILS(T2R_ERROR_ASSERTION, "not compiled with CUDA", t2r_cuda_enable_experimental());
        expect_unavailable(T2R_ERROR_ASSERTION, "Cargo feature `cuda`");
        printf("cuda is not in this library\n");
        return EXIT_SUCCESS;
    }
    OK(t2r_cuda_enable_experimental());
    t2r_bool is_available = 0;
    OK(t2r_cuda_is_available(&is_available));
    if (is_available) {
        printf("skipped the rest, because this machine has a GPU of NVIDIA\n");
        return EXIT_SUCCESS;
    }
    expect_unavailable(T2R_ERROR_RUNTIME, "Found no NVIDIA driver");
    printf("cuda is switched on, and there is no driver\n");
    return EXIT_SUCCESS;
}
