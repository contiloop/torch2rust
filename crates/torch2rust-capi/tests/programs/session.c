/* SPDX-License-Identifier: BSD-3-Clause */

/* What a program does with torch2rust, from the first tensor to a model in a file. The argument is a folder for
 * the file. */

#include "check.h"

static int num_released = 0;

static void release(void* context) {
    EXPECT(context == &num_released);
    ++num_released;
}

static void tensors(void) {
    t2r_complex64 z = {1.25f, -2.5f};
    t2r_tensor *complex_number = NULL;
    OK(t2r_tensor_from_data(&z, sizeof z, NULL, 0, T2R_COMPLEX64, &complex_number));
    t2r_scalar packed;
    OK(t2r_item(complex_number, &packed));
    t2r_complex128 components = t2r_scalar_as_complex(packed);
    EXPECT(components.re == z.re && components.im == z.im);
    OK(t2r_fill__scalar(complex_number, t2r_scalar_complex(components.im, components.re)));
    t2r_complex64 swapped;
    OK(t2r_tensor_to_data(complex_number, T2R_COMPLEX64, &swapped, sizeof swapped));
    EXPECT(swapped.re == z.im && swapped.im == z.re);
    t2r_tensor_free(complex_number);
    t2r_tensor* x = floats((const float[]){1, 2, 3, 4, 5, 6}, 2, 3);
    int64_t dim = 0, numel = 0, rows = 0, sizes[4] = {9, 9, 9, 9};
    t2r_dtype dtype = -1;
    t2r_device device = {-1, -9};
    OK(t2r_tensor_dim(x, &dim));
    OK(t2r_tensor_numel(x, &numel));
    OK(t2r_tensor_size(x, -2, &rows));
    OK(t2r_tensor_sizes(x, sizes, 4));
    OK(t2r_tensor_dtype(x, &dtype));
    OK(t2r_tensor_device(x, &device));
    EXPECT(dim == 2 && numel == 6 && rows == 2);
    EXPECT(sizes[0] == 2 && sizes[1] == 3 && sizes[2] == 0 && sizes[3] == 0);
    EXPECT(dtype == T2R_FLOAT32 && device.type == T2R_DEVICE_CPU);

    /* A view shares memory, and outlives the tensor that it comes from. */
    t2r_tensor *columns = NULL, *copy = NULL, *same = NULL;
    OK(t2r_t(x, &columns));
    OK(t2r_clone(x, NULL, &copy));
    OK(t2r_tensor_shallow_clone(x, &same));
    OK(t2r_mul__scalar(x, t2r_scalar_int(10)));
    HAS(columns, 10, 40, 20, 50, 30, 60);
    HAS(copy, 1, 2, 3, 4, 5, 6);
    t2r_tensor_free(x);
    HAS(same, 10, 20, 30, 40, 50, 60);
    HAS(columns, 10, 40, 20, 50, 30, 60);
    t2r_tensor_free(same);
    t2r_tensor_free(columns);

    /* Keep the bits of wide integers and of the two 16-bit floating types. */
    const t2r_dtype types[] = {T2R_INT8, T2R_INT16, T2R_UINT16, T2R_UINT32, T2R_UINT64, T2R_FLOAT16, T2R_BFLOAT16};
    const size_t widths[] = {1, 2, 2, 4, 8, 2, 2};
    for (size_t i = 0; i < sizeof(types) / sizeof(*types); ++i) {
        t2r_tensor* scalar = NULL;
        uint64_t bits = UINT64_MAX, data = 0;
        OK(t2r_tensor_from_data(&bits, widths[i], NULL, 0, types[i], &scalar));
        OK(t2r_tensor_to_data(scalar, types[i], &data, widths[i]));
        EXPECT(memcmp(&bits, &data, widths[i]) == 0);
        if (types[i] == T2R_UINT64) {
            t2r_scalar value;
            OK(t2r_item(scalar, &value));
            EXPECT(value.dtype == T2R_UINT64 && (uint64_t)value.as_int == bits);
        }
        t2r_tensor_free(scalar);
    }

    /* Other types. */
    t2r_tensor *integers = NULL, *truth = NULL, *half = NULL, *back = NULL;
    OK(t2r_to(copy, NULL, &(t2r_dtype){T2R_INT64}, 0, 0, NULL, &integers));
    int64_t numbers[6] = {0};
    OK(t2r_tensor_to_data(integers, T2R_INT64, numbers, sizeof numbers));
    EXPECT(numbers[0] == 1 && numbers[5] == 6);
    OK(t2r_gt_scalar(copy, t2r_scalar_float(3.5), &truth));
    unsigned char bytes[6] = {9, 9, 9, 9, 9, 9};
    OK(t2r_tensor_to_data(truth, T2R_BOOL, bytes, sizeof bytes));
    EXPECT(memcmp(bytes, "\0\0\0\1\1\1", 6) == 0);
    OK(t2r_to(copy, NULL, &(t2r_dtype){T2R_FLOAT16}, 0, 0, NULL, &half));
    OK(t2r_to(half, NULL, &(t2r_dtype){T2R_FLOAT32}, 0, 0, NULL, &back));
    HAS(back, 1, 2, 3, 4, 5, 6);
    t2r_tensor_free(back);
    t2r_tensor_free(half);
    t2r_tensor_free(truth);
    t2r_tensor_free(integers);

    /* Every byte but 0 is true. */
    OK(t2r_tensor_from_data("\0\1\2", 3, (int64_t[]){3}, 1, T2R_BOOL, &truth));
    OK(t2r_tensor_to_data(truth, T2R_BOOL, bytes, 3));
    EXPECT(memcmp(bytes, "\0\1\1", 3) == 0);
    t2r_tensor_free(truth);

    /* Nothing is a value too. */
    t2r_tensor* empty = NULL;
    OK(t2r_tensor_from_data(NULL, 0, (int64_t[]){0, 3}, 2, T2R_FLOAT32, &empty));
    OK(t2r_tensor_to_data(empty, T2R_FLOAT32, NULL, 0));
    t2r_tensor_free(empty);
    t2r_tensor* number = NULL;
    OK(t2r_tensor_from_data(&(double){2.5}, sizeof(double), NULL, 0, T2R_FLOAT64, &number));
    t2r_scalar item;
    OK(t2r_item(number, &item));
    EXPECT(item.dtype == T2R_FLOAT64 && item.as_float == 2.5 && item.as_int == 2);
    t2r_tensor_free(number);

    /* Lists. An item that is taken out belongs to the program. */
    t2r_tensor** parts = NULL;
    size_t parts_len = 0;
    OK(t2r_split(copy, 2, 1, &parts, &parts_len));
    EXPECT(parts_len == 2);
    HAS(parts[0], 1, 2, 4, 5);
    HAS(parts[1], 3, 6);
    t2r_tensor* joined = NULL;
    OK(t2r_cat((t2r_tensor*[]){parts[1], parts[0]}, 2, 1, &joined));
    HAS(joined, 3, 1, 2, 6, 4, 5);
    t2r_tensor* taken = parts[0];
    parts[0] = NULL;
    t2r_tensor_list_free(parts);
    HAS(taken, 1, 2, 4, 5);
    t2r_tensor_free(taken);

    /* Several results, optional arguments and a list with gaps: joined[:, [2, 0]]. */
    t2r_tensor *values = NULL, *indices = NULL, *means = NULL, *chosen = NULL, *places = NULL;
    OK(t2r_max_dim(joined, 1, 0, &values, &indices));
    HAS(values, 3, 6);
    OK(t2r_mean_dim(joined, NULL, 0, 1, NULL, &means));
    HAS(means, 3.5f);
    OK(t2r_tensor_from_data((int64_t[]){2, 0}, 16, (int64_t[]){2}, 1, T2R_INT64, &places));
    OK(t2r_index(joined, (t2r_tensor*[]){NULL, places}, 2, &chosen));
    HAS(chosen, 2, 3, 5, 6);
    t2r_tensor* all[] = {values, indices, means, chosen, places, joined, copy};
    for (size_t i = 0; i < sizeof all / sizeof *all; ++i) t2r_tensor_free(all[i]);
}

/* The memory of the program is used, and given back when the last tensor is gone. */
static void borrowed_memory(void) {
    float memory[4] = {1, 2, 3, 4};
    t2r_tensor *x = NULL, *row = NULL;
    OK(t2r_tensor_from_blob(
        memory, sizeof memory, (int64_t[]){2, 2}, 2, T2R_FLOAT32, release, &num_released, &x));
    memory[3] = 5;
    HAS(x, 1, 2, 3, 5);
    OK(t2r_add__scalar(x, t2r_scalar_int(1), t2r_scalar_int(1)));
    EXPECT(memory[0] == 2 && memory[3] == 6);
    OK(t2r_select(x, 0, 1, &row));
    t2r_tensor_free(x);
    EXPECT(num_released == 0);
    HAS(row, 4, 6);
    t2r_tensor_free(row);
    EXPECT(num_released == 1);

    /* Without a function, nobody is told. */
    OK(t2r_tensor_from_blob(memory, 8, (int64_t[]){2}, 1, T2R_FLOAT32, NULL, NULL, &x));
    t2r_tensor_free(x);
    /* The memory still has an end if it is empty. */
    OK(t2r_tensor_from_blob(NULL, 0, (int64_t[]){0}, 1, T2R_FLOAT32, release, &num_released, &x));
    t2r_tensor_free(x);
    EXPECT(num_released == 2);
}

static void gradients(void) {
    t2r_tensor *x = floats((const float[]){1, 2, 3}, 1, 3), *y = NULL, *sum = NULL, *grad = NULL;
    t2r_bool needs_grad = 5;
    OK(t2r_tensor_requires_grad(x, &needs_grad));
    EXPECT(needs_grad == 0);
    OK(t2r_requires_grad_(x, 1));
    OK(t2r_tensor_requires_grad(x, &needs_grad));
    EXPECT(needs_grad == 1);
    OK(t2r_tensor_grad(x, &grad));
    EXPECT(grad == NULL);

    OK(t2r_mul(x, x, &y));
    OK(t2r_tensor_retain_grad(y));
    OK(t2r_sum(y, NULL, &sum));
    OK(t2r_tensor_backward(sum, NULL, &(t2r_bool){1}, 0));
    OK(t2r_tensor_backward(sum, NULL, NULL, 0));
    OK(t2r_tensor_grad(x, &grad));
    HAS(grad, 4, 8, 12); /* 2 * x from each pass */
    t2r_tensor_free(grad);
    OK(t2r_tensor_grad(y, &grad));
    HAS(grad, 2, 2, 2);
    t2r_tensor_free(grad);
    OK(t2r_tensor_set_grad(x, NULL));
    OK(t2r_tensor_grad(x, &grad));
    EXPECT(grad == NULL);
    t2r_tensor_free(sum);
    t2r_tensor_free(y);

    /* The derivative of a derivative: x^3, 3x^2, 6x. */
    t2r_tensor *cube = NULL, *weights = floats((const float[]){1, 1, 1}, 1, 3), **first = NULL, **second = NULL;
    t2r_tensor* unused = floats((const float[]){1}, 1, 1);
    OK(t2r_requires_grad_(unused, 1));
    size_t len = 0;
    OK(t2r_pow(x, t2r_scalar_int(3), &cube));
    OK(t2r_autograd_grad(&cube, 1, &x, 1, &weights, NULL, 1, NULL, 0, &first, &len));
    EXPECT(len == 1);
    HAS(first[0], 3, 12, 27);
    t2r_tensor* inputs[] = {x, unused};
    OK(t2r_autograd_grad(first, 1, inputs, 2, &weights, NULL, 0, &(t2r_bool){1}, 0, &second, &len));
    EXPECT(len == 2 && second[1] == NULL);
    HAS(second[0], 6, 12, 18);
    t2r_tensor_list_free(second);
    t2r_tensor_list_free(first);
    t2r_tensor_free(cube);

    /* Several tensors at once, and only some of the leaves. */
    t2r_tensor *a = NULL, *b = NULL;
    OK(t2r_mul(x, unused, &a));
    OK(t2r_mul_scalar(x, t2r_scalar_int(3), &b));
    t2r_tensor *both[] = {a, b}, *grads[] = {weights, weights};
    OK(t2r_autograd_backward(both, 2, grads, NULL, 0, &x, 1));
    OK(t2r_tensor_grad(x, &grad));
    HAS(grad, 4, 4, 4);
    t2r_tensor_free(grad);
    OK(t2r_tensor_grad(unused, &grad));
    EXPECT(grad == NULL);
    t2r_tensor_free(a);
    t2r_tensor_free(b);

    /* Without gradients. */
    t2r_bool previous = 0, enabled = 1;
    OK(t2r_set_grad_enabled(0, &previous));
    OK(t2r_is_grad_enabled(&enabled));
    EXPECT(previous == 1 && enabled == 0);
    OK(t2r_mul(x, x, &y));
    OK(t2r_tensor_requires_grad(y, &needs_grad));
    EXPECT(needs_grad == 0);
    OK(t2r_set_grad_enabled(previous, NULL));
    t2r_tensor_free(y);
    t2r_tensor_free(unused);
    t2r_tensor_free(weights);
    t2r_tensor_free(x);
}

static void random_numbers(void) {
    t2r_tensor *a = NULL, *b = NULL, *state = NULL;
    t2r_bool is_equal = 0;
    uint64_t seed = 0;
    OK(t2r_manual_seed(7));
    OK(t2r_initial_seed(&seed));
    EXPECT(seed == 7);
    OK(t2r_get_rng_state(&state));
    OK(t2r_randn((int64_t[]){5}, 1, NULL, NULL, NULL, NULL, &a));
    OK(t2r_set_rng_state(state));
    OK(t2r_randn((int64_t[]){5}, 1, NULL, NULL, NULL, NULL, &b));
    OK(t2r_equal(a, b, &is_equal));
    EXPECT(is_equal == 1);
    t2r_tensor_free(b);
    t2r_tensor_free(state);

    /* A generator of its own gives the same numbers for the same seed. */
    t2r_generator* generator = NULL;
    OK(t2r_generator_new(NULL, &generator));
    OK(t2r_generator_manual_seed(generator, 7));
    OK(t2r_generator_get_state(generator, &state));
    OK(t2r_randn_generator((int64_t[]){5}, 1, generator, NULL, NULL, NULL, NULL, &b));
    OK(t2r_equal(a, b, &is_equal));
    EXPECT(is_equal == 1);
    OK(t2r_generator_seed(generator, &seed));
    uint64_t again = 0;
    OK(t2r_generator_initial_seed(generator, &again));
    EXPECT(seed == again);
    OK(t2r_generator_set_state(generator, state));
    OK(t2r_generator_initial_seed(generator, &seed));
    EXPECT(seed == 7);
    OK(t2r_seed(&seed));
    t2r_generator_free(generator);
    t2r_tensor_free(state);
    t2r_tensor_free(b);
    t2r_tensor_free(a);
}

static double loss_of(t2r_module* model, t2r_module* loss, const t2r_tensor* x, const t2r_tensor* y) {
    t2r_tensor *output = NULL, *value = NULL;
    t2r_scalar item;
    OK(t2r_module_forward(model, x, &output));
    OK(t2r_loss_forward(loss, output, y, &value));
    OK(t2r_item(value, &item));
    t2r_bool is_training = 0;
    OK(t2r_is_grad_enabled(&is_training));
    if (is_training) OK(t2r_tensor_backward(value, NULL, NULL, 0));
    t2r_tensor_free(value);
    t2r_tensor_free(output);
    return item.as_float;
}

static t2r_module* new_model(void) {
    t2r_module *layers[4] = {NULL}, *model = NULL;
    t2r_batch_norm_options options;
    OK(t2r_batch_norm_options_init(&options));
    EXPECT(options.eps == 1e-5 && *options.momentum == 0.1 && options.device == NULL);
    OK(t2r_linear_new(3, 8, 1, NULL, NULL, &layers[0]));
    OK(t2r_batch_norm1d_new(8, &options, &layers[1]));
    OK(t2r_tanh_new(&layers[2]));
    OK(t2r_linear_new(8, 1, 0, NULL, NULL, &layers[3]));
    OK(t2r_sequential_new((const char*[]){"first", "norm", "act", "last"}, layers, 4, &model));
    for (int i = 0; i < 4; ++i) t2r_module_free(layers[i]);
    return model;
}

static void models(const char* folder) {
    OK(t2r_manual_seed(0));
    t2r_module *model = new_model(), *loss = NULL;
    OK(t2r_mse_loss_new(T2R_REDUCTION_MEAN, &loss));

    const char** names = NULL;
    t2r_tensor** parameters = NULL;
    size_t len = 0;
    OK(t2r_module_named_parameters(model, &names, &parameters, &len));
    EXPECT(len == 5);
    EXPECT(strcmp(names[0], "first.weight") == 0 && strcmp(names[4], "last.weight") == 0);
    t2r_string_list_free(names);

    /* Two groups, of which the second has a rate of its own. */
    t2r_adamw_options options;
    OK(t2r_adamw_options_init(&options));
    EXPECT(options.lr == 1e-3 && options.betas[1] == 0.999 && options.weight_decay == 1e-2);
    options.lr = 0.05;
    t2r_optimizer* optimizer = NULL;
    OK(t2r_adamw_new(parameters, 4, &options, &optimizer));
    options.lr = 0.01;
    OK(t2r_adamw_add_param_group(optimizer, parameters + 4, 1, &options));
    t2r_tensor_list_free(parameters);
    OK(t2r_adamw_get_options(optimizer, 0, &options));
    EXPECT(options.lr == 0.05);

    t2r_tensor *x = NULL, *y = NULL;
    OK(t2r_randn((int64_t[]){32, 3}, 2, NULL, NULL, NULL, NULL, &x));
    OK(t2r_sum_dim_intlist(x, (int64_t[]){1}, 1, 1, NULL, &y));
    double first = 0, last = 0;
    for (int step = 0; step < 60; ++step) {
        OK(t2r_optimizer_zero_grad(optimizer, 1));
        last = loss_of(model, loss, x, y);
        if (step == 0) first = last;
        OK(t2r_optimizer_step(optimizer));
        options.lr *= 0.99;
        OK(t2r_adamw_set_options(optimizer, 0, &options));
    }
    EXPECT(last < 0.2 * first);
    t2r_optimizer_free(optimizer);

    /* Another model gets the state through a file, and computes the same. */
    char path[1024];
    snprintf(path, sizeof path, "%s/model.safetensors", folder);
    t2r_tensor** tensors = NULL;
    OK(t2r_module_state_dict(model, &names, &tensors, &len));
    EXPECT(len == 8); /* The batch norm has three more. */
    OK(t2r_safetensors_save_file(names, tensors, len, path));
    t2r_string_list_free(names);
    t2r_tensor_list_free(tensors);
    t2r_module* other = new_model();
    OK(t2r_safetensors_load_file(path, NULL, &names, &tensors, &len));
    OK(t2r_module_load_state_dict(other, names, tensors, len, 1));
    t2r_string_list_free(names);
    t2r_tensor_list_free(tensors);
    OK(t2r_module_eval(model));
    OK(t2r_module_eval(other));
    OK(t2r_set_grad_enabled(0, NULL));
    EXPECT(loss_of(model, loss, x, y) == loss_of(other, loss, x, y));
    OK(t2r_set_grad_enabled(1, NULL));

    /* Another type for the whole model. */
    t2r_tensor* output = NULL;
    OK(t2r_module_to(other, NULL, &(t2r_dtype){T2R_FLOAT64}, 0, NULL));
    FAILS(T2R_ERROR_RUNTIME, "same dtype", t2r_module_forward(other, x, &output));
    EXPECT(output == NULL);
    OK(t2r_module_requires_grad_(other, 0));
    OK(t2r_module_zero_grad(other, 1));

    t2r_tensor_free(y);
    t2r_tensor_free(x);
    t2r_module_free(other);
    t2r_module_free(loss);
    t2r_module_free(model);
}

/* Parts of a model that the program itself connects. */
static void own_forward(void) {
    t2r_module *embedding = NULL, *attention = NULL, *model = NULL;
    t2r_multihead_attention_options options;
    OK(t2r_multihead_attention_options_init(&options));
    options.batch_first = 1;
    OK(t2r_embedding_new(10, 8, NULL, &embedding));
    OK(t2r_multihead_attention_new(8, 2, &options, &attention));
    OK(t2r_module_dict_new((const char*[]){"words", "attention"}, (t2r_module*[]){embedding, attention}, 2, &model));
    t2r_tensor *words = NULL, *vectors = NULL, *output = NULL, *weights = NULL;
    OK(t2r_randint(10, (int64_t[]){2, 5}, 2, &(t2r_dtype){T2R_INT64}, NULL, NULL, NULL, &words));
    OK(t2r_module_forward(embedding, words, &vectors));
    OK(t2r_multihead_attention_forward(
        attention, vectors, vectors, vectors, NULL, 1, NULL, 1, 0, &output, &weights));
    int64_t sizes[3];
    OK(t2r_tensor_sizes(weights, sizes, 3));
    EXPECT(sizes[0] == 2 && sizes[1] == 5 && sizes[2] == 5);
    t2r_tensor_free(output);
    t2r_tensor_free(weights);
    OK(t2r_multihead_attention_forward(
        attention, vectors, vectors, vectors, NULL, 0, NULL, 1, 0, &output, &weights));
    EXPECT(output != NULL && weights == NULL);

    /* The dictionary keeps the modules, and has the names of both. */
    t2r_module_free(attention);
    t2r_module_free(embedding);
    const char** names = NULL;
    t2r_tensor** parameters = NULL;
    size_t len = 0;
    OK(t2r_module_named_parameters(model, &names, &parameters, &len));
    EXPECT(len == 5 && strcmp(names[0], "words.weight") == 0);
    EXPECT(strcmp(names[1], "attention.in_proj_weight") == 0);
    t2r_string_list_free(names);
    t2r_tensor_list_free(parameters);
    t2r_module_free(model);
    t2r_tensor_free(output);
    t2r_tensor_free(vectors);
    t2r_tensor_free(words);
}

/* The GPU, if this is a Mac that has one. */
static void gpu(void) {
    t2r_bool is_available = 5;
    t2r_device mps;
    OK(t2r_mps_is_available(&is_available));
    OK(t2r_device_from_name("mps", &mps));
    EXPECT(mps.type == T2R_DEVICE_MPS && mps.index == -1);
    if (!is_available) {
        printf("skipped the GPU, because there is none\n");
        return;
    }
    t2r_tensor *x = floats((const float[]){1, 2, 3, 4}, 2, 2), *there = NULL, *product = NULL, *wrong = NULL;
    OK(t2r_to(x, &mps, NULL, 0, 0, NULL, &there));
    t2r_device device;
    OK(t2r_tensor_device(there, &device));
    EXPECT(device.type == T2R_DEVICE_MPS && device.index == 0);
    /* One kernel is enough, because Metal needs seconds for each with AddressSanitizer. */
    OK(t2r_mul(there, there, &product));
    HAS(product, 1, 4, 9, 16);
    FAILS(T2R_ERROR_RUNTIME, "same device", t2r_mul(there, x, &wrong));
    t2r_module* layer = NULL;
    t2r_tensor** parameters = NULL;
    size_t len = 0;
    OK(t2r_linear_new(2, 2, 1, NULL, NULL, &layer));
    OK(t2r_module_parameters(layer, &parameters, &len));
    OK(t2r_module_to(layer, &mps, NULL, 0, NULL));
    OK(t2r_tensor_device(parameters[1], &device));
    EXPECT(len == 2 && device.type == T2R_DEVICE_MPS);
    t2r_tensor_list_free(parameters);
    t2r_module_free(layer);
    t2r_tensor* all[] = {x, there, product};
    for (size_t i = 0; i < sizeof all / sizeof *all; ++i) t2r_tensor_free(all[i]);
}

int main(int argc, char** argv) {
    EXPECT(argc == 2);
    EXPECT(t2r_abi_version() == T2R_ABI_VERSION);
    EXPECT(strlen(t2r_version()) >= 5);
    EXPECT(strcmp(t2r_last_error(), "") == 0);
    int64_t num_threads = 0;
    OK(t2r_get_num_threads(&num_threads));
    EXPECT(num_threads >= 1);
    OK(t2r_set_num_threads(2));
    OK(t2r_get_num_threads(&num_threads));
    EXPECT(num_threads == 2);

    tensors();
    borrowed_memory();
    gradients();
    random_numbers();
    models(argv[1]);
    own_forward();
    gpu();
    printf("the session is over\n");
    return EXIT_SUCCESS;
}
