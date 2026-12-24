/* SPDX-License-Identifier: BSD-3-Clause */

/* What the programs share. */

#ifndef CHECK_H
#define CHECK_H

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "torch2rust.h"

static inline void fail(const char* file, int line, const char* what) {
    fprintf(stderr, "%s:%d: %s\nlast error: %s\n", file, line, what, t2r_last_error());
    exit(EXIT_FAILURE);
}

/* Ends the program unless the condition holds. */
#define EXPECT(condition) ((condition) ? (void)0 : fail(__FILE__, __LINE__, #condition))

/* Ends the program unless the function succeeds. */
#define OK(call) EXPECT((call) == T2R_OK)

/* Ends the program unless the function fails with this status and a message that has this text. */
#define FAILS(status, text, call) \
    do { \
        EXPECT((call) == (status)); \
        EXPECT(strstr(t2r_last_error(), text) != NULL); \
    } while (0)

/* Returns a tensor that a function writes to its last argument, and which the caller frees. */
static inline t2r_tensor* floats(const float* numbers, int64_t rows, int64_t columns) {
    int64_t sizes[] = {rows, columns};
    t2r_tensor* result = NULL;
    size_t size = (size_t)(rows * columns) * sizeof *numbers;
    OK(t2r_tensor_from_data(numbers, size, sizes, 2, T2R_FLOAT32, &result));
    return result;
}

/* Whether the tensor has exactly these numbers. */
static inline int has_floats(const t2r_tensor* tensor, const float* expected, size_t count) {
    float numbers[64];
    size_t size = 0;
    OK(t2r_tensor_nbytes(tensor, &size));
    if (size != count * sizeof *numbers || size > sizeof numbers) return 0;
    OK(t2r_tensor_to_data(tensor, T2R_FLOAT32, numbers, size));
    for (size_t i = 0; i < count; ++i) {
        if (fabsf(numbers[i] - expected[i]) > 1e-5f) {
            fprintf(stderr, "element %zu is %g and not %g\n", i, numbers[i], expected[i]);
            return 0;
        }
    }
    return 1;
}

/* Whether the tensor has these numbers: HAS(x, 1, 2, 3). */
#define HAS(tensor, ...) \
    EXPECT(has_floats(tensor, (const float[]){__VA_ARGS__}, sizeof((const float[]){__VA_ARGS__}) / sizeof(float)))

#endif
