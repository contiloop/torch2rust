/* SPDX-License-Identifier: BSD-3-Clause */

/*
 * Trains a small network to read the handwritten digits of MNIST.
 *
 *     cargo xtask data     # downloads the images, once
 *     cargo xtask capi     # builds the library, into target/capi
 *     cc -std=c11 -O2 -Itarget/capi/include examples/c/mnist_mlp.c \
 *         -Ltarget/capi/lib -ltorch2rust_c -Wl,-rpath,"$PWD/target/capi/lib" -o mnist_mlp
 *     ./mnist_mlp
 *     ./mnist_mlp --device mps --epochs 5 --save mnist.safetensors
 *
 * examples/rust/mnist_mlp and examples/python/mnist_mlp.py are the same program in Rust and Python.
 */

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "torch2rust.h"

enum { PIXELS = 28 * 28, WIDTH = 128, DIGITS = 10, BATCH_SIZE = 64, TEST_BATCH_SIZE = 1000 };

/* Ends the program with the message of the error if a function of torch2rust has failed. */
#define CHECK(call) check(call, #call)

static void check(t2r_status status, const char* call) {
    if (status != T2R_OK) {
        fprintf(stderr, "error %d: %s\nin %s\n", (int)status, t2r_last_error(), call);
        exit(EXIT_FAILURE);
    }
}

/* ---- The data ---- */

typedef struct dataset {
    /* Rows of 784 numbers from 0 to 1. */
    t2r_tensor* images;
    /* The digit on each image. */
    t2r_tensor* labels;
    int64_t len;
} dataset;

static void end_with_file(const char* path, const char* problem) {
    fprintf(stderr, "cannot read %s: %s; run `cargo xtask data`\n", path, problem);
    exit(EXIT_FAILURE);
}

/*
 * Reads a file in the format IDX: two zeros, the type of the elements, the number of dimensions, the size of
 * each as four bytes, and then the elements.
 */
static t2r_tensor* read_idx(const char* folder, const char* part, const char* name) {
    char path[4096];
    if (snprintf(path, sizeof path, "%s/%s-%s", folder, part, name) >= (int)sizeof path) {
        end_with_file(folder, "the name is too long");
    }
    FILE* file = fopen(path, "rb");
    if (file == NULL) end_with_file(path, strerror(errno));

    unsigned char start[4];
    int64_t sizes[8];
    size_t count = 1;
    /* The type 8 stands for bytes. */
    if (fread(start, 1, 4, file) != 4 || start[0] != 0 || start[1] != 0 || start[2] != 8 || start[3] > 8) {
        end_with_file(path, "it is no IDX file with bytes");
    }
    for (int i = 0; i < start[3]; ++i) {
        unsigned char size[4];
        if (fread(size, 1, 4, file) != 4) end_with_file(path, "it is too short");
        sizes[i] = (int64_t)size[0] << 24 | size[1] << 16 | size[2] << 8 | size[3];
        if (sizes[i] == 0 || count > SIZE_MAX / (size_t)sizes[i]) end_with_file(path, "it has a wrong size");
        count *= (size_t)sizes[i];
    }
    unsigned char* elements = malloc(count);
    if (elements == NULL) end_with_file(path, "there is not enough memory");
    if (fread(elements, 1, count, file) != count) end_with_file(path, "it is too short");
    fclose(file);

    /* The tensor uses the memory itself, and calls free() when nobody needs it any more. */
    t2r_tensor* tensor = NULL;
    CHECK(t2r_tensor_from_blob(elements, count, sizes, start[3], T2R_UINT8, free, elements, &tensor));
    return tensor;
}

/* `part` is "train" or "t10k", which has the images for tests. */
static dataset read_dataset(const char* folder, const char* part) {
    dataset data = {NULL, NULL, 0};
    t2r_tensor* images = read_idx(folder, part, "images-idx3-ubyte");
    t2r_tensor* labels = read_idx(folder, part, "labels-idx1-ubyte");
    t2r_tensor *rows = NULL, *numbers = NULL;
    CHECK(t2r_reshape(images, (int64_t[]){-1, PIXELS}, 2, &rows));
    CHECK(t2r_to(rows, NULL, &(t2r_dtype){T2R_FLOAT32}, 0, 0, NULL, &numbers));
    CHECK(t2r_div_scalar(numbers, t2r_scalar_int(255), &data.images));
    CHECK(t2r_to(labels, NULL, &(t2r_dtype){T2R_INT64}, 0, 0, NULL, &data.labels));
    CHECK(t2r_tensor_size(data.images, 0, &data.len));
    t2r_tensor_free(numbers);
    t2r_tensor_free(rows);
    t2r_tensor_free(labels);
    t2r_tensor_free(images);
    return data;
}

static void free_dataset(dataset data) {
    t2r_tensor_free(data.images);
    t2r_tensor_free(data.labels);
}

/* The rows of a tensor with the numbers from `places`, on the device. */
static t2r_tensor* pick(const t2r_tensor* tensor, const t2r_tensor* places, t2r_device device) {
    t2r_tensor *rows = NULL, *result = NULL;
    CHECK(t2r_index_select(tensor, 0, places, &rows));
    CHECK(t2r_to(rows, &device, NULL, 0, 0, NULL, &result));
    t2r_tensor_free(rows);
    return result;
}

/* ---- The model ---- */

/* Two linear layers with 128 numbers between them. The output has a score for each digit. */
static t2r_module* new_model(void) {
    t2r_module* layers[3] = {NULL, NULL, NULL};
    CHECK(t2r_linear_new(PIXELS, WIDTH, 1, NULL, NULL, &layers[0]));
    CHECK(t2r_relu_new(0, &layers[1]));
    CHECK(t2r_linear_new(WIDTH, DIGITS, 1, NULL, NULL, &layers[2]));
    t2r_module* model = NULL;
    CHECK(t2r_sequential_new((const char*[]){"hidden", "relu", "output"}, layers, 3, &model));
    /* The model has the layers now. */
    for (int i = 0; i < 3; ++i) t2r_module_free(layers[i]);
    return model;
}

static t2r_optimizer* new_optimizer(const t2r_module* model) {
    t2r_sgd_options options;
    CHECK(t2r_sgd_options_init(&options));
    options.lr = 0.1;
    t2r_tensor** parameters = NULL;
    size_t parameters_len = 0;
    CHECK(t2r_module_parameters(model, &parameters, &parameters_len));
    t2r_optimizer* optimizer = NULL;
    CHECK(t2r_sgd_new(parameters, parameters_len, &options, &optimizer));
    t2r_tensor_list_free(parameters);
    return optimizer;
}

static void load(t2r_module* model, const char* path) {
    const char** names = NULL;
    t2r_tensor** tensors = NULL;
    size_t len = 0;
    CHECK(t2r_safetensors_load_file(path, NULL, &names, &tensors, &len));
    CHECK(t2r_module_load_state_dict(model, names, tensors, len, 1));
    t2r_string_list_free(names);
    t2r_tensor_list_free(tensors);
}

static void save(const t2r_module* model, const char* path) {
    const char** names = NULL;
    t2r_tensor** tensors = NULL;
    size_t len = 0;
    CHECK(t2r_module_state_dict(model, &names, &tensors, &len));
    CHECK(t2r_safetensors_save_file(names, tensors, len, path));
    t2r_string_list_free(names);
    t2r_tensor_list_free(tensors);
}

/* ---- Training ---- */

/* Changes the parameters a little, so that the loss for these images gets smaller. Returns the loss. */
static t2r_tensor* train_step(
    t2r_module* model, t2r_optimizer* optimizer, const t2r_tensor* images, const t2r_tensor* labels) {
    t2r_tensor *scores = NULL, *loss = NULL, *result = NULL;
    CHECK(t2r_optimizer_zero_grad(optimizer, 1));
    CHECK(t2r_module_forward(model, images, &scores));
    CHECK(t2r_cross_entropy_loss(scores, labels, NULL, T2R_REDUCTION_MEAN, -100, 0.0, &loss));
    CHECK(t2r_tensor_backward(loss, NULL, NULL, 0));
    CHECK(t2r_optimizer_step(optimizer));
    CHECK(t2r_detach(loss, &result));
    t2r_tensor_free(loss);
    t2r_tensor_free(scores);
    return result;
}

/* A number on the device, to which others are added. */
static t2r_tensor* new_total(t2r_device device) {
    t2r_tensor* total = NULL;
    CHECK(t2r_zeros(NULL, 0, NULL, NULL, &device, NULL, &total));
    return total;
}

static double read_total(t2r_tensor* total) {
    t2r_scalar value;
    CHECK(t2r_item(total, &value));
    t2r_tensor_free(total);
    return value.as_float;
}

/* Trains with every image once, in a random order. Returns the mean of the losses. */
static double train(t2r_module* model, t2r_optimizer* optimizer, dataset data, t2r_device device) {
    CHECK(t2r_module_train(model, 1));
    t2r_tensor* order = NULL;
    CHECK(t2r_randperm(data.len, NULL, NULL, NULL, NULL, &order));
    /* The sum stays on the device, because a GPU has to finish its work before a number can be read. */
    t2r_tensor* total = new_total(device);
    int64_t batches = 0;
    for (int64_t start = 0; start < data.len; start += BATCH_SIZE, ++batches) {
        int64_t end = start + BATCH_SIZE;
        t2r_tensor* places = NULL;
        CHECK(t2r_slice(order, 0, &start, &end, 1, &places));
        t2r_tensor* images = pick(data.images, places, device);
        t2r_tensor* labels = pick(data.labels, places, device);
        t2r_tensor* loss = train_step(model, optimizer, images, labels);
        CHECK(t2r_add_(total, loss, t2r_scalar_int(1)));
        t2r_tensor_free(loss);
        t2r_tensor_free(labels);
        t2r_tensor_free(images);
        t2r_tensor_free(places);
    }
    t2r_tensor_free(order);
    return read_total(total) / (double)batches;
}

/* The part of the images whose digit the model reads correctly. */
static double test(t2r_module* model, dataset data, t2r_device device) {
    t2r_bool previous = 1;
    CHECK(t2r_set_grad_enabled(0, &previous));
    CHECK(t2r_module_eval(model));
    t2r_tensor* correct = new_total(device);
    for (int64_t start = 0; start < data.len; start += TEST_BATCH_SIZE) {
        int64_t end = start + TEST_BATCH_SIZE;
        t2r_tensor *images = NULL, *labels = NULL, *on_device[2] = {NULL, NULL};
        t2r_tensor *scores = NULL, *digits = NULL, *hits = NULL, *count = NULL;
        CHECK(t2r_slice(data.images, 0, &start, &end, 1, &images));
        CHECK(t2r_slice(data.labels, 0, &start, &end, 1, &labels));
        CHECK(t2r_to(images, &device, NULL, 0, 0, NULL, &on_device[0]));
        CHECK(t2r_to(labels, &device, NULL, 0, 0, NULL, &on_device[1]));
        CHECK(t2r_module_forward(model, on_device[0], &scores));
        CHECK(t2r_argmax(scores, &(int64_t){1}, 0, &digits));
        CHECK(t2r_eq(digits, on_device[1], &hits));
        CHECK(t2r_sum(hits, NULL, &count));
        CHECK(t2r_add_(correct, count, t2r_scalar_int(1)));
        t2r_tensor* all[] = {images, labels, on_device[0], on_device[1], scores, digits, hits, count};
        for (size_t i = 0; i < sizeof all / sizeof *all; ++i) t2r_tensor_free(all[i]);
    }
    CHECK(t2r_set_grad_enabled(previous, NULL));
    return read_total(correct) / (double)data.len;
}

/* ---- The command line ---- */

static const char USAGE[] =
    "Usage: mnist_mlp [options]\n"
    "\n"
    "  --device <name>    where to compute: cpu, mps or cuda (default: cpu)\n"
    "  --epochs <number>  how often to train with all images (default: 3)\n"
    "  --seed <number>    the seed of the random numbers (default: 0)\n"
    "  --data <folder>    the folder with the files of MNIST (default: data/mnist)\n"
    "  --load <file>      start with the parameters in this safetensors file\n"
    "  --save <file>      save the parameters at the end, as safetensors\n"
    "  --help             show this text\n";

typedef struct options {
    t2r_device device;
    unsigned long long epochs;
    unsigned long long seed;
    const char* data;
    const char* load;
    const char* save;
} options;

static void end_with_usage(const char* name, const char* value, const char* problem) {
    fprintf(stderr, "%s %s: %s\n\n%s", name, value, problem, USAGE);
    exit(2);
}

static unsigned long long parse_number(const char* name, const char* value) {
    char* end = NULL;
    errno = 0;
    unsigned long long number = strtoull(value, &end, 10);
    if (errno != 0 || *value < '0' || *value > '9' || *end != '\0') {
        end_with_usage(name, value, "this is no number");
    }
    return number;
}

/* Reads the command line, and ends the program if it is wrong. */
static options parse_options(int argc, char** argv) {
    options result = {{T2R_DEVICE_CPU, -1}, 3, 0, "data/mnist", NULL, NULL};
    for (int i = 1; i < argc; i += 2) {
        const char* name = argv[i];
        if (strcmp(name, "--help") == 0) {
            fputs(USAGE, stdout);
            exit(EXIT_SUCCESS);
        }
        const char* value = i + 1 < argc ? argv[i + 1] : "";
        if (*value == '\0') end_with_usage(name, value, "the value is missing");
        if (strcmp(name, "--device") == 0) {
            if (t2r_device_from_name(value, &result.device) != T2R_OK) {
                end_with_usage(name, value, t2r_last_error());
            }
        } else if (strcmp(name, "--epochs") == 0) {
            result.epochs = parse_number(name, value);
        } else if (strcmp(name, "--seed") == 0) {
            result.seed = parse_number(name, value);
        } else if (strcmp(name, "--data") == 0) {
            result.data = value;
        } else if (strcmp(name, "--load") == 0) {
            result.load = value;
        } else if (strcmp(name, "--save") == 0) {
            result.save = value;
        } else {
            end_with_usage(name, value, "there is no such option");
        }
    }
    return result;
}

int main(int argc, char** argv) {
    if (t2r_abi_version() != T2R_ABI_VERSION) {
        fprintf(stderr, "the header and the library belong to different versions of torch2rust\n");
        return EXIT_FAILURE;
    }
    options options = parse_options(argc, argv);
    CHECK(t2r_manual_seed(options.seed));
    dataset train_data = read_dataset(options.data, "train");
    dataset test_data = read_dataset(options.data, "t10k");

    t2r_module* model = new_model();
    if (options.load != NULL) load(model, options.load);
    CHECK(t2r_module_to(model, &options.device, NULL, 0, NULL));
    t2r_optimizer* optimizer = new_optimizer(model);

    for (unsigned long long epoch = 1; epoch <= options.epochs; ++epoch) {
        double loss = train(model, optimizer, train_data, options.device);
        double accuracy = 100.0 * test(model, test_data, options.device);
        printf("epoch %llu: loss %.4f, accuracy %.2f %%\n", epoch, loss, accuracy);
        fflush(stdout);
    }
    if (options.save != NULL) save(model, options.save);

    t2r_optimizer_free(optimizer);
    t2r_module_free(model);
    free_dataset(test_data);
    free_dataset(train_data);
    return EXIT_SUCCESS;
}
