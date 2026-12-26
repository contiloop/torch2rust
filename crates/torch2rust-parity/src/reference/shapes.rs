// SPDX-License-Identifier: BSD-3-Clause

kernel_family! { shapes
    CpuKernels {
        tril_out: |self_, k, out| triangle(self_, out, |diagonal| diagonal <= k),
        triu_out: |self_, k, out| triangle(self_, out, |diagonal| diagonal >= k),
        _index_put_impl_: |self_, indices, values, accumulate, _unsafe| {
            indexing::_index_put_impl_(
                self_,
                indices,
                values,
                accumulate,
                |iter, sizes, strides, accumulate| {
                    let dtype = iter.dtype(0);
                    indexed(iter, 2, sizes, strides, |places, offset| {
                        let place = places[0].wrapping_byte_offset(offset as isize);
                        let value = load(places[1], dtype);
                        store(
                            place,
                            dtype,
                            if accumulate { add(load(place, dtype), value) } else { value },
                        );
                    })
                },
            )
        },
        _reshape_alias: tensor_shape::_reshape_alias,
        arange_start_out: |start, end, step, out| {
            range_factories::arange_start_out(start, end, step, out, |iter| {
                let i = std::cell::Cell::new(0);
                elementwise(iter, |_| add(start, mul(Scalar::Long(i.replace(i.get() + 1)), step)))
            })
        },
        view_as_real: torch2rust_aten::native::complex_helper::view_as_real,
        view_as_complex: torch2rust_aten::native::complex_helper::view_as_complex,
        as_strided: tensor_shape::as_strided,
        cat_out: |tensors, dim, _, _, _, _, _, out| {
            let mut start = 0;
            for tensor in
                tensors.iter().filter(|t| !tensor_shape::cat_should_skip_tensor(&t.meta()))
            {
                let length = tensor.try_size(dim)?;
                write(&tensor_shape::narrow(out, dim, start, length)?, &read(tensor)?)?;
                start += length;
            }
            Ok(())
        },
        empty: tensor_factories::empty,
        empty_strided: tensor_factories::empty_strided,
        eye_m_out: tensor_factories::eye_m_out,
        eye_out: tensor_factories::eye_out,
        fill_: fill::fill_,
        fill__scalar: |self_, value| {
            fill::fill__scalar(self_, value, |iter, value| {
                torch2rust_aten::at_dispatch_stored_and_complex!(iter.dtype(0), "fill_cpu", T => value.to::<T>().map(|_| ()))?;
                elementwise(iter, |_| value)
            })
        },
        flip: |self_, dims| {
            tensor_transformations::flip(self_, dims, |iter| elementwise(iter, |x| x[0]))
        },
        gather_out: |self_, dim, index, _, out| {
            indexing::gather_out(self_, dim, index, out, |x, dim, index, out| {
                let (values, places) = (read(x)?, places_by_index(&nonempty(x), index, dim)?);
                write(out, &places.into_iter().map(|place| values[place]).collect::<Vec<_>>())
            })
        },
        index_add_out: |self_, dim, index, source, alpha, out| {
            indexing::index_add_out(self_, dim, index, out, |out, dim, index| {
                // Every slice of the source goes to the place that its index names.
                let sizes = nonempty(source);
                let mut shape = vec![1; sizes.len()];
                shape[dim as usize] = -1;
                let index = ops::view::call(&ops::reshape::call(index, &[-1])?, &shape)?;
                let index = ops::expand::call(&index, &sizes, false)?;
                let length = nonempty(out)[dim as usize];
                let mut indices = read(&index)?.into_iter().map(i64::from_scalar);
                torch_check_index!(
                    indices.all(|i| (0..length).contains(&i)),
                    "index out of range in self"
                );
                let values = read(source)?;
                scatter(out, dim, &index, |i| mul(alpha, values[i]), add)
            })
        },
        index_select: indexing::index_select,
        index_select_out: |self_, dim, index, out| {
            indexing::index_select_out(self_, dim, index, out, |x, dim, index, out| {
                let (values, sizes) = (read(x)?, nonempty(x));
                let mut target = sizes.clone();
                target[dim as usize] = 1;
                let strides = row_major(&sizes);
                let index: Vec<i64> = read(index)?.into_iter().map(i64::from_scalar).collect();
                for i in &index {
                    torch_check_index!(
                        (0..sizes[dim as usize]).contains(i),
                        "index out of range in self"
                    );
                }
                target[dim as usize] = index.len() as i64;
                let mut own = strides.clone();
                own[dim as usize] = 0;
                let coordinate = row_major(&target)[dim as usize];
                let places = offsets(&target, &own, 1).into_iter().enumerate().map(|(i, base)| {
                    let along = index[(i as i64 / coordinate) as usize % index.len()];
                    values[(base + along * strides[dim as usize]) as usize]
                });
                write(out, &places.collect::<Vec<_>>())
            })
        },
        index_tensor_out: |iter, _, sizes, strides, _| {
            let dtype = iter.dtype(0);
            indexed(iter, 2, sizes, strides, |places, offset| {
                store(
                    places[0],
                    dtype,
                    load(places[1].wrapping_byte_offset(offset as isize), dtype),
                );
            })
        },
        linspace_out: |start, end, steps, out| {
            range_factories::linspace_out(start, end, steps, out, |iter| {
                let i = std::cell::Cell::new(0);
                let [from, to] = [start, end].map(f64::from_scalar);
                let step = (to - from) / (steps - 1) as f64;
                elementwise(iter, |_| Scalar::Double(from + i.replace(i.get() + 1) as f64 * step))
            })
        },
        nonzero: indexing::nonzero,
        nonzero_out: |self_, out| {
            let is_nonzero =
                |x: &Tensor| -> Result<Vec<bool>> { Ok(read(x)?.into_iter().map(truth).collect()) };
            let count = |x: &Tensor| Ok(is_nonzero(x)?.into_iter().filter(|x| *x).count() as i64);
            indexing::nonzero_out(self_, out, count, |x, out| {
                let sizes = x.sizes();
                let strides = row_major(&sizes);
                let found = is_nonzero(x)?.into_iter().enumerate().filter(|(_, x)| *x);
                let coordinates = found.flat_map(|(i, _)| {
                    let dims = sizes.iter().zip(&strides);
                    dims.map(move |(size, stride)| Scalar::Long(i as i64 / stride % size))
                });
                write(out, &coordinates.collect::<Vec<_>>())
            })
        },
        resize_: resize::resize_,
        roll: tensor_transformations::roll,
        scatter_add_out: |self_, dim, index, src, out| {
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                let values = scatter_source(src, index)?;
                scatter(out, dim, index, |i| values[i], add)
            })
        },
        scatter_reduce_out: |self_, dim, index, src, reduce, out| {
            let f = match ReductionType::parse(reduce)? {
                ReductionType::Sum => add,
                ReductionType::Prod => mul,
            };
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                let values = scatter_source(src, index)?;
                scatter(out, dim, index, |i| values[i], f)
            })
        },
        scatter_src_out: |self_, dim, index, src, out| {
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                let values = scatter_source(src, index)?;
                scatter(out, dim, index, |i| values[i], |_, new| new)
            })
        },
        scatter_value_out: |self_, dim, index, value, out| {
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter(out, dim, index, |_| value, |_, new| new)
            })
        },
        scatter_value_reduce_out: |self_, dim, index, value, reduce, out| {
            let f = match ReductionType::parse(reduce)? {
                ReductionType::Sum => add,
                ReductionType::Prod => mul,
            };
            indexing::scatter_out(self_, dim, index, out, |out, dim, index| {
                scatter(out, dim, index, |_| value, f)
            })
        },
        unfold: tensor_shape::unfold,
        unfold_backward: unfold_backward::unfold_backward,
        view: tensor_shape::view,
        zero_: fill::zero_,

    }
}
