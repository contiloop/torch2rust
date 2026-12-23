# Speed next to PyTorch

`cargo xtask bench` measures these tables, and `cargo xtask bench --save` replaces them. Both
programs run on the same machine and take turns, and the tables compare medians. A number above 1 in
the last column means that torch2rust is faster.

## Matrix products

<!-- begin matmul -->
<!-- end matmul -->

## Parallel regions

<!-- begin parallel -->
<!-- end parallel -->
