/* SPDX-License-Identifier: BSD-3-Clause */

/*
 * The training of examples/c/mnist_mlp.c with given weights and batches. The arguments are the device, the folder
 * with the data, a file with the weights, a file with the numbers of the images in each batch, and the file
 * for the results: the gradients of the first step under the names of the parameters, and the losses.
 */

#define main example_main
#include "../../../../examples/c/mnist_mlp.c"
#undef main

static t2r_tensor* load_batches(const char* path) {
    const char** names = NULL;
    t2r_tensor** tensors = NULL;
    size_t len = 0;
    CHECK(t2r_safetensors_load_file(path, NULL, &names, &tensors, &len));
    t2r_tensor* batches = tensors[0];
    tensors[0] = NULL;
    t2r_string_list_free(names);
    t2r_tensor_list_free(tensors);
    return batches;
}

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    /* The rest of the example. */
    (void)example_main;
    (void)save;
    t2r_device device;
    CHECK(t2r_device_from_name(argv[1], &device));
    dataset data = read_dataset(argv[2], "train");
    t2r_module* model = new_model();
    load(model, argv[3]);
    CHECK(t2r_module_to(model, &device, NULL, 0, NULL));
    t2r_optimizer* optimizer = new_optimizer(model);
    t2r_tensor* batches = load_batches(argv[4]);
    int64_t steps = 0;
    CHECK(t2r_tensor_size(batches, 0, &steps));

    /* The parameters with their names, and one place more for the losses. */
    const char** names = NULL;
    t2r_tensor** parameters = NULL;
    size_t len = 0;
    CHECK(t2r_module_named_parameters(model, &names, &parameters, &len));
    t2r_tensor* results[8] = {NULL};
    const char* result_names[8] = {NULL};
    if (len > 7) return 2;

    t2r_tensor** losses = calloc((size_t)steps, sizeof *losses);
    if (losses == NULL) return 1;
    for (int64_t step = 0; step < steps; ++step) {
        t2r_tensor* places = NULL;
        CHECK(t2r_select(batches, 0, step, &places));
        t2r_tensor* images = pick(data.images, places, device);
        t2r_tensor* labels = pick(data.labels, places, device);
        losses[step] = train_step(model, optimizer, images, labels);
        for (size_t i = 0; step == 0 && i < len; ++i) {
            t2r_tensor* gradient = NULL;
            CHECK(t2r_tensor_grad(parameters[i], &gradient));
            CHECK(t2r_clone(gradient, NULL, &results[i]));
            t2r_tensor_free(gradient);
            result_names[i] = names[i];
        }
        t2r_tensor_free(labels);
        t2r_tensor_free(images);
        t2r_tensor_free(places);
    }
    CHECK(t2r_stack(losses, (size_t)steps, 0, &results[len]));
    result_names[len] = "losses";
    CHECK(t2r_safetensors_save_file(result_names, results, len + 1, argv[5]));

    for (int64_t step = 0; step < steps; ++step) t2r_tensor_free(losses[step]);
    free(losses);
    for (size_t i = 0; i <= len; ++i) t2r_tensor_free(results[i]);
    t2r_string_list_free(names);
    t2r_tensor_list_free(parameters);
    t2r_tensor_free(batches);
    t2r_optimizer_free(optimizer);
    t2r_module_free(model);
    free_dataset(data);
    return 0;
}
