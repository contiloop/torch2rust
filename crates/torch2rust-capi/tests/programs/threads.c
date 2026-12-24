/* SPDX-License-Identifier: BSD-3-Clause */

/* Several threads use the same handles at the same time. */

#include <pthread.h>

#include "check.h"

enum { NUM_THREADS = 8, ROUNDS = 60 };

typedef struct shared {
    t2r_tensor* total;
    t2r_tensor* input;
    t2r_module* model;
    t2r_optimizer* optimizer;
} shared;

static void release(void* context) {
    free(context);
}

static void* work(void* argument) {
    shared* s = argument;
    /* Every thread has its own message and its own switch. */
    EXPECT(strcmp(t2r_last_error(), "") == 0);
    t2r_bool enabled = 0;
    OK(t2r_is_grad_enabled(&enabled));
    EXPECT(enabled == 1);
    char expected[64];
    snprintf(expected, sizeof expected, "thread%p", (void*)&enabled);
    for (int round = 0; round < ROUNDS; ++round) {
        t2r_device device;
        EXPECT(t2r_device_from_name(expected, &device) == T2R_ERROR_RUNTIME);
        EXPECT(strstr(t2r_last_error(), expected) != NULL);

        /* No addition gets lost. */
        OK(t2r_add__scalar(s->total, t2r_scalar_int(1), t2r_scalar_int(1)));

        /* One thread without gradients does not disturb another with them. */
        t2r_tensor *output = NULL, *sum = NULL;
        t2r_bool has_grad = round % 2, needs_grad = -1;
        OK(t2r_set_grad_enabled(has_grad, NULL));
        OK(t2r_module_forward(s->model, s->input, &output));
        OK(t2r_tensor_requires_grad(output, &needs_grad));
        EXPECT(needs_grad == has_grad);
        OK(t2r_set_grad_enabled(1, NULL));
        OK(t2r_sum(output, NULL, &sum));
        if (has_grad) OK(t2r_tensor_backward(sum, NULL, NULL, 0));
        if (round % 10 == 9) {
            OK(t2r_optimizer_step(s->optimizer));
            OK(t2r_optimizer_zero_grad(s->optimizer, 1));
        }

        /* Memory that one thread lends can be given back by another. */
        float* memory = malloc(4 * sizeof *memory);
        EXPECT(memory != NULL);
        for (int i = 0; i < 4; ++i) memory[i] = (float)round;
        t2r_tensor* blob = NULL;
        OK(t2r_tensor_from_blob(memory, 16, (int64_t[]){4}, 1, T2R_FLOAT32, release, memory, &blob));
        t2r_tensor* copy = NULL;
        OK(t2r_tensor_shallow_clone(blob, &copy));
        t2r_tensor_free(blob);
        t2r_tensor_free(copy);
        t2r_tensor_free(sum);
        t2r_tensor_free(output);
    }
    return NULL;
}

int main(void) {
    shared s = {NULL, NULL, NULL, NULL};
    OK(t2r_zeros((int64_t[]){3}, 1, NULL, NULL, NULL, NULL, &s.total));
    OK(t2r_randn((int64_t[]){16, 32}, 2, NULL, NULL, NULL, NULL, &s.input));
    OK(t2r_linear_new(32, 8, 1, NULL, NULL, &s.model));
    t2r_tensor** parameters = NULL;
    size_t len = 0;
    OK(t2r_module_parameters(s.model, &parameters, &len));
    OK(t2r_adam_new(parameters, len, NULL, &s.optimizer));
    t2r_tensor_list_free(parameters);

    pthread_t threads[NUM_THREADS];
    for (int i = 0; i < NUM_THREADS; ++i) EXPECT(pthread_create(&threads[i], NULL, work, &s) == 0);
    for (int i = 0; i < NUM_THREADS; ++i) EXPECT(pthread_join(threads[i], NULL) == 0);

    float count = NUM_THREADS * ROUNDS;
    HAS(s.total, count, count, count);
    EXPECT(strcmp(t2r_last_error(), "") == 0);
    t2r_optimizer_free(s.optimizer);
    t2r_module_free(s.model);
    t2r_tensor_free(s.input);
    t2r_tensor_free(s.total);
    printf("%d threads are done\n", NUM_THREADS);
    return EXIT_SUCCESS;
}
