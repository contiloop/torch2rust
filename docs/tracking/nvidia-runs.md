# Runs on NVIDIA hardware

The kernels ran on an NVIDIA GPU for the first time on 26 December 2026. No result has been compared with PyTorch there yet, so
the device remains off by default. A dry run on GitHub does not count.

| Date (UTC) | GPU | Driver | Commit | What ran | What failed or did not run | Cost (USD, including traffic) |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-12-26 | RTX 3090 | 610.57.04 | `fa39914` | `first_use`; `commands`: 13 of 14; `special_values`: 6 of 6; `gpu_convolutions`: 1 of 2; three epochs of `mnist_mlp` in C (95.70 %) and Python (95.48 %) and of `mnist_cnn` in Python (98.44 %); 500 steps of `char_gpt` in Python (loss 2.41) | `a_seed_gives_the_same_numbers_again`, because the test compares the empty result of `cuda::seed`. `gradients_of_weights_stay_exact_with_many_images`: 2.7e-4 from the exact gradient for 16x40x18x19 to 48, where 1e-4 is allowed; 40 outputs are right. Nothing that needs PyTorch ran, because its download was too slow | 0.14 |
