/* SPDX-License-Identifier: BSD-3-Clause */

/* Everything that a program can do wrong has to be an error, which leaves nothing behind. The argument is a
 * folder for files. */

#include "check.h"

/* A result from before must not survive a failure. */
#define GARBAGE ((void*)&garbage)
static int garbage;

static void release(void* context) {
    ++*(int*)context;
}

static void pointers(void) {
    float numbers[] = {1, 2, 3, 4};
    int64_t sizes[] = {2, 2};
    t2r_tensor *x = floats(numbers, 2, 2), *result = GARBAGE, *other = GARBAGE;

    FAILS(T2R_ERROR_TYPE, "`self` must not be NULL", t2r_add(NULL, x, t2r_scalar_int(1), &result));
    EXPECT(result == NULL);
    FAILS(T2R_ERROR_TYPE, "`other` must not be NULL", t2r_add(x, NULL, t2r_scalar_int(1), &result));
    FAILS(T2R_ERROR_TYPE, "result", t2r_add(x, x, t2r_scalar_int(1), NULL));
    result = other = GARBAGE;
    FAILS(T2R_ERROR_TYPE, "result", t2r_max_dim(x, 0, 0, NULL, &other));
    EXPECT(other == NULL);
    FAILS(T2R_ERROR_TYPE, "`self`", t2r_relu_(NULL));
    FAILS(T2R_ERROR_TYPE, "`tensor`", t2r_tensor_backward(NULL, NULL, NULL, 0));

    /* Lists. */
    t2r_tensor** list = GARBAGE;
    size_t len = 77;
    t2r_tensor* items[] = {x, NULL};
    FAILS(T2R_ERROR_TYPE, "`tensors[1]` must not be NULL", t2r_cat(items, 2, 0, &result));
    FAILS(T2R_ERROR_TYPE, "`tensors` is NULL, but `tensors_len` is 2", t2r_cat(NULL, 2, 0, &result));
    FAILS(T2R_ERROR_VALUE, "`tensors_len` is -1", t2r_cat(items, (size_t)-1, 0, &result));
    FAILS(T2R_ERROR_VALUE, "`size_len` is -3", t2r_view(x, sizes, (size_t)-3, &result));
    FAILS(T2R_ERROR_RUNTIME, "", t2r_split(x, -1, 0, &list, &len));
    EXPECT(list == NULL && len == 0);
    FAILS(T2R_ERROR_TYPE, "result", t2r_split(x, 1, 0, &list, NULL));
    FAILS(T2R_ERROR_TYPE, "`size`", t2r_zeros(NULL, 1, NULL, NULL, NULL, NULL, &result));
    FAILS(T2R_ERROR_TYPE, "`output_mask`",
          t2r_convolution_backward(x, x, x, NULL, 0, sizes, 2, sizes, 2, sizes, 2, 0, sizes, 2, 1, NULL,
                                   &result, &other, &(t2r_tensor*){NULL}));

    /* Texts. */
    FAILS(T2R_ERROR_TYPE, "`equation` must not be NULL", t2r_einsum(NULL, &x, 1, NULL, 0, &result));
    FAILS(T2R_ERROR_VALUE, "UTF-8", t2r_einsum("\xff", &x, 1, NULL, 0, &result));
    FAILS(T2R_ERROR_RUNTIME, "", t2r_gelu(x, "tan", &result));

    /* Data. */
    FAILS(T2R_ERROR_VALUE, "15 bytes", t2r_tensor_from_data(numbers, 15, sizes, 2, T2R_FLOAT32, &result));
    FAILS(T2R_ERROR_VALUE, "32", t2r_tensor_from_data(numbers, 16, sizes, 2, T2R_FLOAT64, &result));
    FAILS(T2R_ERROR_TYPE, "`data` is NULL", t2r_tensor_from_data(NULL, 16, sizes, 2, T2R_FLOAT32, &result));
    FAILS(T2R_ERROR_RUNTIME, "negative",
          t2r_tensor_from_data(numbers, 16, (int64_t[]){-2, -2}, 2, T2R_FLOAT32, &result));
    FAILS(T2R_ERROR_RUNTIME, "overflow",
          t2r_tensor_from_data(numbers, 16, (int64_t[]){INT64_MAX, 4}, 2, T2R_FLOAT32, &result));
    FAILS(T2R_ERROR_TYPE, "found Float", t2r_tensor_to_data(x, T2R_INT32, numbers, 16));
    FAILS(T2R_ERROR_VALUE, "20 bytes", t2r_tensor_to_data(x, T2R_FLOAT32, numbers, 20));
    FAILS(T2R_ERROR_TYPE, "`data` is NULL", t2r_tensor_to_data(x, T2R_FLOAT32, NULL, 16));
    FAILS(T2R_ERROR_VALUE, "room for 1", t2r_tensor_sizes(x, sizes, 1));
    FAILS(T2R_ERROR_INDEX, "", t2r_tensor_size(x, 2, sizes));
    EXPECT(sizes[0] == 0);

    /* Memory that was not taken is not released. */
    int num_released = 0;
    sizes[0] = 2;
    FAILS(T2R_ERROR_VALUE, "bytes",
          t2r_tensor_from_blob(numbers, 12, sizes, 2, T2R_FLOAT32, release, &num_released, &result));
    FAILS(T2R_ERROR_VALUE, "aligned",
          t2r_tensor_from_blob((char*)numbers + 1, 4, NULL, 0, T2R_FLOAT32, release, &num_released, &result));
    FAILS(T2R_ERROR_TYPE, "`data` is NULL",
          t2r_tensor_from_blob(NULL, 16, sizes, 2, T2R_FLOAT32, release, &num_released, &result));
    EXPECT(num_released == 0 && result == NULL);
    /* It cannot become larger. */
    t2r_tensor* blob = NULL;
    OK(t2r_tensor_from_blob(numbers, 16, sizes, 2, T2R_FLOAT32, release, &num_released, &blob));
    FAILS(T2R_ERROR_RUNTIME, "", t2r_resize_(blob, (int64_t[]){100, 100}, 2, NULL));
    t2r_tensor_free(blob);
    EXPECT(num_released == 1);
    t2r_tensor_free(x);
}

static void experimental_type(const char* category, const char* message, void* context) {
    EXPECT(strcmp(category, "UserWarning") == 0);
    EXPECT(strstr(message, "ComplexHalf support is experimental") == message);
    ++*(int*)context;
}

static void numbers(void) {
    int warnings = 0;
    OK(t2r_set_warning_handler(experimental_type, &warnings));
    t2r_tensor *x = floats((const float[]){1, 2, 3, 4}, 2, 2), *result = NULL;
    for (t2r_dtype dtype = -3; dtype < 60; ++dtype) {
        t2r_status status = t2r_to(x, NULL, &dtype, 0, 0, NULL, &result);
        t2r_bool is_there = (dtype >= T2R_UINT8 && dtype <= T2R_COMPLEX128) ||
                            dtype == T2R_BOOL || dtype == T2R_BFLOAT16 ||
                            (dtype >= T2R_UINT16 && dtype <= T2R_UINT64);
        /* A type of PyTorch that torch2rust does not have yet, or none at all. */
        t2r_bool is_known = dtype >= 0 && dtype < 46;
        EXPECT(status == (is_there ? T2R_OK : is_known ? T2R_ERROR_NOT_IMPLEMENTED : T2R_ERROR_TYPE));
        t2r_tensor_free(result);
    }
    OK(t2r_set_warning_handler(NULL, NULL));
    EXPECT(warnings == 1);
    FAILS(T2R_ERROR_TYPE, "no kind of device",
          t2r_to(x, &(t2r_device){99, 0}, NULL, 0, 0, NULL, &result));
    FAILS(T2R_ERROR_RUNTIME, "index 1000",
          t2r_to(x, &(t2r_device){T2R_DEVICE_CPU, 1000}, NULL, 0, 0, NULL, &result));
    FAILS(T2R_ERROR_TYPE, "memory format", t2r_clone(x, &(t2r_memory_format){-1}, &result));
    FAILS(T2R_ERROR_TYPE, "layout",
          t2r_ones((int64_t[]){1}, 1, NULL, &(t2r_layout){8}, NULL, NULL, &result));
    /* The number of torch.sparse_coo in PyTorch. */
    FAILS(T2R_ERROR_NOT_IMPLEMENTED, "no kernel",
          t2r_ones((int64_t[]){1}, 1, NULL, &(t2r_layout){1}, NULL, NULL, &result));
    t2r_scalar scalar = t2r_scalar_int(1);
    scalar.dtype = 1234;
    FAILS(T2R_ERROR_TYPE, "`other` is 1234", t2r_add_scalar(x, scalar, t2r_scalar_int(1), &result));
    FAILS(T2R_ERROR_RUNTIME, "Invalid reduction", t2r_mse_loss_new(3, (t2r_module**)&result));
    t2r_device device = {5, 5};
    FAILS(T2R_ERROR_RUNTIME, "device type", t2r_device_from_name("gpu", &device));
    EXPECT(device.type == 0 && device.index == 0);
    FAILS(T2R_ERROR_RUNTIME, "positive", t2r_set_num_threads(0));
    FAILS(T2R_ERROR_RUNTIME, "positive", t2r_set_num_threads(-4));
    /* There is not that much memory. */
    FAILS(T2R_ERROR_OUT_OF_MEMORY, "", t2r_ones((int64_t[]){1LL << 50}, 1, NULL, NULL, NULL, NULL, &result));
    EXPECT(result == NULL);
    t2r_tensor_free(x);
}

/* The errors of PyTorch. */
static void operators(void) {
    t2r_tensor *x = floats((const float[]){1, 2, 3, 4, 5, 6}, 2, 3), *result = GARBAGE;
    FAILS(T2R_ERROR_RUNTIME, "mat1 and mat2 shapes cannot be multiplied (2x3 and 2x3)", t2r_matmul(x, x, &result));
    EXPECT(result == NULL);
    FAILS(T2R_ERROR_INDEX, "Dimension out of range", t2r_softmax(x, 5, NULL, &result));
    FAILS(T2R_ERROR_RUNTIME, "invalid for input of size 6", t2r_view(x, (int64_t[]){4}, 1, &result));
    FAILS(T2R_ERROR_NOT_IMPLEMENTED, "named dimensions", t2r_squeeze_dimname(x, "N", &result));
    t2r_scalar item;
    FAILS(T2R_ERROR_RUNTIME, "", t2r_item(x, &item));
    EXPECT(item.as_float == 0 && item.as_int == 0);
    FAILS(T2R_ERROR_RUNTIME, "does not require grad", t2r_tensor_backward(x, NULL, NULL, 0));

    /* A graph that is gone, and a value that has changed. */
    t2r_tensor *y = NULL, *sum = NULL;
    OK(t2r_requires_grad_(x, 1));
    OK(t2r_exp(x, &y));
    OK(t2r_sum(y, NULL, &sum));
    FAILS(T2R_ERROR_RUNTIME, "only for scalar outputs", t2r_tensor_backward(y, NULL, NULL, 0));
    FAILS(T2R_ERROR_RUNTIME, "in-place", t2r_mul__scalar(x, t2r_scalar_int(2)));
    OK(t2r_tensor_backward(sum, NULL, NULL, 0));
    FAILS(T2R_ERROR_RUNTIME, "second time", t2r_tensor_backward(sum, NULL, NULL, 0));
    t2r_tensor_free(sum);
    t2r_tensor_free(y);
    OK(t2r_exp(x, &y));
    OK(t2r_sum(y, NULL, &sum));
    OK(t2r_mul__scalar(y, t2r_scalar_int(2)));
    FAILS(T2R_ERROR_RUNTIME, "modified by an inplace operation", t2r_tensor_backward(sum, NULL, NULL, 0));
    t2r_tensor* small = floats((const float[]){1}, 1, 1);
    FAILS(T2R_ERROR_RUNTIME, "different size", t2r_tensor_set_grad(x, small));
    t2r_tensor** grads = GARBAGE;
    size_t len = 9;
    FAILS(T2R_ERROR_RUNTIME, "", t2r_autograd_grad(&small, 1, &x, 1, NULL, NULL, 0, NULL, 0, &grads, &len));
    EXPECT(grads == NULL && len == 0);
    t2r_tensor_free(small);
    t2r_tensor_free(sum);
    t2r_tensor_free(y);
    t2r_tensor_free(x);
}

static void modules(void) {
    t2r_module *linear = NULL, *loss = NULL, *attention = NULL, *list = NULL, *result = GARBAGE;
    t2r_tensor *x = floats((const float[]){1, 2, 3, 4, 5, 6}, 2, 3), *y = GARBAGE, *weights = GARBAGE;
    OK(t2r_linear_new(4, 2, 1, NULL, NULL, &linear));
    OK(t2r_l1_loss_new(T2R_REDUCTION_SUM, &loss));
    OK(t2r_multihead_attention_new(8, 2, NULL, &attention));
    OK(t2r_module_list_new(&linear, 1, &list));

    FAILS(T2R_ERROR_RUNTIME, "shapes cannot be multiplied", t2r_module_forward(linear, x, &y));
    EXPECT(y == NULL);
    FAILS(T2R_ERROR_TYPE, "t2r_loss_forward", t2r_module_forward(loss, x, &y));
    FAILS(T2R_ERROR_TYPE, "t2r_multihead_attention_forward", t2r_module_forward(attention, x, &y));
    FAILS(T2R_ERROR_TYPE, "ModuleList", t2r_module_forward(list, x, &y));
    FAILS(T2R_ERROR_TYPE, "`module`", t2r_module_forward(NULL, x, &y));
    FAILS(T2R_ERROR_TYPE, "`input`", t2r_module_forward(linear, NULL, &y));
    FAILS(T2R_ERROR_TYPE, "Linear is no loss", t2r_loss_forward(linear, x, x, &y));
    FAILS(T2R_ERROR_TYPE, "MultiheadAttention",
          t2r_multihead_attention_forward(linear, x, x, x, NULL, 1, NULL, 1, 0, &y, &weights));
    EXPECT(y == NULL && weights == NULL);
    FAILS(T2R_ERROR_TYPE, "TransformerEncoderLayer",
          t2r_transformer_encoder_new(linear, 2, NULL, 1, 1, &result));
    EXPECT(result == NULL);

    /* Settings that do not fit. */
    FAILS(T2R_ERROR_RUNTIME, "negative", t2r_linear_new(-1, 2, 1, NULL, NULL, &result));
    FAILS(T2R_ERROR_VALUE, "probability", t2r_dropout_new(1.5, 0, &result));
    FAILS(T2R_ERROR_ASSERTION, "divisible", t2r_multihead_attention_new(8, 3, NULL, &result));
    t2r_conv2d_options options;
    OK(t2r_conv2d_options_init(&options));
    options.padding_mode = 9;
    FAILS(T2R_ERROR_VALUE, "padding_mode", t2r_conv2d_new(1, 1, (int64_t[]){3, 3}, &options, &result));
    OK(t2r_conv2d_options_init(&options));
    options.same_padding = 1;
    options.padding[1] = 1;
    FAILS(T2R_ERROR_VALUE, "same_padding", t2r_conv2d_new(1, 1, (int64_t[]){3, 3}, &options, &result));
    options.padding[1] = 0;
    options.stride[0] = 2;
    FAILS(T2R_ERROR_VALUE, "strided", t2r_conv2d_new(1, 1, (int64_t[]){3, 3}, &options, &result));
    FAILS(T2R_ERROR_TYPE, "`kernel_size`", t2r_conv2d_new(1, 1, NULL, NULL, &result));
    FAILS(T2R_ERROR_TYPE, "`options`", t2r_conv2d_options_init(NULL));
    t2r_transformer_encoder_layer_options encoder;
    OK(t2r_transformer_encoder_layer_options_init(&encoder));
    encoder.activation = "tanh";
    FAILS(T2R_ERROR_RUNTIME, "relu/gelu", t2r_transformer_encoder_layer_new(8, 2, &encoder, &result));
    encoder.activation = NULL;
    FAILS(T2R_ERROR_TYPE, "`activation`", t2r_transformer_encoder_layer_new(8, 2, &encoder, &result));

    /* Lists of modules. */
    t2r_module* modules[] = {linear, loss, NULL};
    FAILS(T2R_ERROR_TYPE, "L1Loss is no layer", t2r_sequential_new(NULL, modules, 2, &result));
    FAILS(T2R_ERROR_TYPE, "`modules[2]`", t2r_module_list_new(modules, 3, &result));
    FAILS(T2R_ERROR_TYPE, "`names`", t2r_module_dict_new(NULL, modules, 2, &result));
    FAILS(T2R_ERROR_VALUE, "comes twice",
          t2r_module_dict_new((const char*[]){"a", "a"}, modules, 2, &result));
    FAILS(T2R_ERROR_KEY, "can't contain", t2r_module_dict_new((const char*[]){"a.b"}, modules, 1, &result));
    FAILS(T2R_ERROR_TYPE, "`names[0]`", t2r_module_dict_new((const char*[]){NULL}, modules, 1, &result));

    /* States. */
    const char* names[] = {"weight", "other"};
    t2r_tensor* tensors[] = {x, x};
    FAILS(T2R_ERROR_RUNTIME, "size mismatch for weight", t2r_module_load_state_dict(linear, names, tensors, 2, 1));
    EXPECT(strstr(t2r_last_error(), "Missing key(s) in state_dict: \"bias\"") != NULL);
    EXPECT(strstr(t2r_last_error(), "Unexpected key(s) in state_dict: \"other\"") != NULL);
    names[1] = "weight";
    FAILS(T2R_ERROR_VALUE, "comes twice", t2r_module_load_state_dict(linear, names, tensors, 2, 1));
    FAILS(T2R_ERROR_TYPE, "floating point",
          t2r_module_to(linear, NULL, &(t2r_dtype){T2R_INT64}, 0, NULL));

    t2r_tensor_free(x);
    t2r_module_free(list);
    t2r_module_free(attention);
    t2r_module_free(loss);
    t2r_module_free(linear);
}

static void duplicate_warning(const char* category, const char* message, void* context) {
    EXPECT(strcmp(category, "UserWarning") == 0);
    EXPECT(strstr(message, "duplicate parameters") != NULL);
    ++*(int*)context;
}

static void optimizers(void) {
    t2r_optimizer *adam = NULL, *result = GARBAGE;
    t2r_tensor *x = floats((const float[]){1, 2}, 1, 2), *y = NULL;
    OK(t2r_requires_grad_(x, 1));
    OK(t2r_exp(x, &y));
    FAILS(T2R_ERROR_VALUE, "empty parameter list", t2r_sgd_new(NULL, 0, NULL, &result));
    EXPECT(result == NULL);
    FAILS(T2R_ERROR_VALUE, "non-leaf", t2r_sgd_new(&y, 1, NULL, &result));
    int warnings = 0;
    OK(t2r_set_warning_handler(duplicate_warning, &warnings));
    FAILS(T2R_ERROR_VALUE, "duplicate", t2r_sgd_new((t2r_tensor*[]){x, x}, 2, NULL, &result));
    EXPECT(warnings == 1);
    OK(t2r_set_warning_handler(NULL, NULL));
    t2r_adam_options options;
    OK(t2r_adam_options_init(&options));
    options.betas[1] = 1.0;
    FAILS(T2R_ERROR_VALUE, "Invalid beta parameter at index 1", t2r_adam_new(&x, 1, &options, &result));
    options.betas[1] = 0.9;
    options.capturable = 1;
    FAILS(T2R_ERROR_NOT_IMPLEMENTED, "capturable", t2r_adam_new(&x, 1, &options, &result));
    options.capturable = 0;
    options.foreach = &(t2r_bool){1};
    options.fused = &(t2r_bool){1};
    FAILS(T2R_ERROR_RUNTIME, "cannot be `True` together", t2r_adam_new(&x, 1, &options, &result));
    options.foreach = NULL;
    OK(t2r_adam_new(&x, 1, &options, &adam));

    /* The options of a group that is not there, or of another kind of optimizer. */
    FAILS(T2R_ERROR_INDEX, "1 groups", t2r_adam_get_options(adam, 1, &options));
    OK(t2r_adam_get_options(adam, 0, &options));
    EXPECT(options.fused != NULL && *options.fused == 1 && options.foreach == NULL);
    options.lr = -1;
    FAILS(T2R_ERROR_VALUE, "Invalid learning rate", t2r_adam_set_options(adam, 0, &options));
    FAILS(T2R_ERROR_TYPE, "`options`", t2r_adam_set_options(adam, 0, NULL));
    t2r_sgd_options sgd;
    FAILS(T2R_ERROR_TYPE, "the optimizer is no SGD", t2r_sgd_get_options(adam, 0, &sgd));
    FAILS(T2R_ERROR_VALUE, "more than one parameter group", t2r_adam_add_param_group(adam, &x, 1, NULL));
    FAILS(T2R_ERROR_TYPE, "`optimizer`", t2r_optimizer_step(NULL));
    OK(t2r_optimizer_step(adam)); /* Without a gradient, nothing happens. */
    HAS(x, 1, 2);
    t2r_optimizer_free(adam);
    t2r_tensor_free(y);
    t2r_tensor_free(x);
}

static void files(const char* folder) {
    char path[1024];
    const char** names = GARBAGE;
    t2r_tensor** tensors = GARBAGE;
    size_t len = 3;
    snprintf(path, sizeof path, "%s/missing.safetensors", folder);
    FAILS(T2R_ERROR_IO, "missing.safetensors", t2r_safetensors_load_file(path, NULL, &names, &tensors, &len));
    EXPECT(names == NULL && tensors == NULL && len == 0);
    t2r_string_list_free(names);
    t2r_tensor_list_free(tensors);
    FAILS(T2R_ERROR_TYPE, "`path`", t2r_safetensors_load_file(NULL, NULL, &names, &tensors, &len));

    snprintf(path, sizeof path, "%s/damaged.safetensors", folder);
    FILE* file = fopen(path, "wb");
    EXPECT(file != NULL);
    /* The header claims to be longer than the file. */
    EXPECT(fwrite("\xff\0\0\0\0\0\0\0{}", 1, 10, file) == 10);
    fclose(file);
    FAILS(T2R_ERROR_VALUE, "longer than the file", t2r_safetensors_load_file(path, NULL, &names, &tensors, &len));

    t2r_tensor *x = floats((const float[]){1, 2, 3, 4}, 2, 2), *columns = NULL;
    OK(t2r_t(x, &columns));
    FAILS(T2R_ERROR_VALUE, "not contiguous",
          t2r_safetensors_save_file((const char*[]){"x"}, &columns, 1, path));
    FAILS(T2R_ERROR_RUNTIME, "share elements",
          t2r_safetensors_save_file((const char*[]){"x", "y"}, (t2r_tensor*[]){x, x}, 2, path));
    snprintf(path, sizeof path, "%s/no/such/folder", folder);
    FAILS(T2R_ERROR_IO, "", t2r_safetensors_save_file((const char*[]){"x"}, &x, 1, path));
    t2r_tensor_free(columns);
    t2r_tensor_free(x);
}

static void nothing_to_free(void) {
    t2r_tensor_free(NULL);
    t2r_tensor_list_free(NULL);
    t2r_string_list_free(NULL);
    t2r_generator_free(NULL);
    t2r_module_free(NULL);
    t2r_optimizer_free(NULL);
}

int main(int argc, char** argv) {
    EXPECT(argc == 2);
    nothing_to_free();
    pointers();
    numbers();
    operators();
    modules();
    optimizers();
    files(argv[1]);

    /* Freeing and what succeeds keep the message. */
    t2r_bool is_enabled;
    FAILS(T2R_ERROR_TYPE, "`tensor`", t2r_tensor_grad(NULL, &(t2r_tensor*){NULL}));
    nothing_to_free();
    OK(t2r_is_grad_enabled(&is_enabled));
    EXPECT(strstr(t2r_last_error(), "`tensor`") != NULL);
    printf("every mistake is an error\n");
    return EXIT_SUCCESS;
}
