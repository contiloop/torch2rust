// SPDX-License-Identifier: BSD-3-Clause

//! The loops of `TensorIterator`, compared with a loop over all indices.

mod common;

use common::random::{Choices, scattered};
use torch2rust_aten::{
    KernelOperands, LoopNest, Tensor, TensorIterator, TensorIteratorConfig, ops,
};
use torch2rust_c10::{Access, ErrorKind, Scalar, ScalarType};

/// The addresses of all operands for one element.
type Place = Vec<usize>;

/// Every element that the loops reach, in their order.
fn visit(nest: &LoopNest, range: std::ops::Range<i64>) -> Vec<Place> {
    let count = nest.ntensors();
    let mut places = Vec::new();
    nest.serial_for_each(range, |ptrs, strides, size0, size1| {
        for j in 0..size1 {
            for i in 0..size0 {
                let offset = |arg: usize| (i * strides[arg] + j * strides[count + arg]) as isize;
                places.push(
                    (0..count).map(|a| ptrs[a].wrapping_byte_offset(offset(a)).addr()).collect(),
                );
            }
        }
    });
    places
}

fn sorted(mut places: Vec<Place>) -> Vec<Place> {
    places.sort();
    places
}

/// The same with an index for each dimension of `shape`, aligned at the last one.
fn expected(shape: &[i64], tensors: &[&Tensor]) -> Vec<Place> {
    let mut places: Vec<Vec<i64>> = vec![vec![0; tensors.len()]];
    for (dim, size) in shape.iter().enumerate() {
        let strides: Vec<i64> = tensors.iter().map(|t| stride_at(t, shape.len() - dim)).collect();
        let steps =
            |place: &Vec<i64>, i: i64| place.iter().zip(&strides).map(|(p, s)| p + i * s).collect();
        places = places
            .iter()
            .flat_map(|p| (0..*size).map(move |i| (p.clone(), i)))
            .map(|(p, i)| steps(&p, i))
            .collect();
    }
    let operands = KernelOperands::new(tensors.iter().map(|tensor| (*tensor, Access::Read)));
    let locked = operands.lock().unwrap();
    let start = |arg: usize| locked.ptr(arg).get().addr();
    places
        .into_iter()
        .map(|place| {
            place
                .iter()
                .enumerate()
                .map(|(a, p)| start(a).wrapping_add_signed(*p as isize))
                .collect()
        })
        .collect()
}

/// The stride in bytes of the dimension that is `from_last` places from the end, or 0 where the
/// tensor is broadcast.
fn stride_at(tensor: &Tensor, from_last: usize) -> i64 {
    let (sizes, strides) = (tensor.sizes(), tensor.strides());
    let is_there = sizes.len() >= from_last && sizes[sizes.len() - from_last] != 1;
    if is_there { strides[sizes.len() - from_last] * tensor.itemsize() as i64 } else { 0 }
}

fn random_shape(choices: &mut Choices) -> Vec<i64> {
    let count = choices.below(5);
    let size =
        |choices: &mut Choices| if choices.chance(4) { 0 } else { 1 + choices.below(4) as i64 };
    (0..count).map(|_| size(choices)).collect()
}

/// A tensor that broadcasts to the shape.
fn random_input(shape: &[i64], choices: &mut Choices) -> Tensor {
    let missing = if choices.chance(20) { choices.below(shape.len() + 1) } else { 0 };
    let mut sizes = shape[missing..].to_vec();
    for size in &mut sizes {
        if choices.chance(20) {
            *size = 1;
        }
    }
    scattered::<f32>(&sizes, choices)
}

/// Inputs, one of which has the shape, and perhaps an output.
fn random_iterator(choices: &mut Choices) -> (Vec<i64>, TensorIterator) {
    let shape = random_shape(choices);
    let mut inputs: Vec<Tensor> =
        (0..1 + choices.below(3)).map(|_| random_input(&shape, choices)).collect();
    inputs.push(scattered::<f32>(&shape, choices));
    choices.shuffle(&mut inputs);
    let output = choices.chance(50).then(|| scattered::<f32>(&shape, choices));
    let config = TensorIteratorConfig::new().add_output(&output);
    let iterator = inputs.iter().fold(config, TensorIteratorConfig::add_const_input).build();
    (shape, iterator.unwrap())
}

fn tensors(iterator: &TensorIterator) -> Vec<&Tensor> {
    (0..iterator.ntensors()).map(|arg| iterator.tensor(arg)).collect()
}

#[test]
fn every_element_is_visited_once() {
    common::reference::register();
    let mut choices = Choices::new(1);
    for round in 0..4000 {
        let (shape, iterator) = random_iterator(&mut choices);
        assert_eq!(&iterator.output(0).sizes()[..], shape);
        let expected = sorted(expected(&shape, &tensors(&iterator)));
        let locked = iterator.lock().unwrap();
        assert_eq!(
            sorted(visit(&locked, 0..locked.numel())),
            expected,
            "round {round}: {iterator:?}"
        );
    }
}

/// Neighbouring dimensions that every operand passes without a jump are one loop.
#[test]
fn dimensions_are_joined_and_ordered() {
    common::reference::register();
    let mut choices = Choices::new(2);
    for _ in 0..4000 {
        let (_, iterator) = random_iterator(&mut choices);
        let (shape, args) = (iterator.shape(), 0..iterator.ntensors());
        for dim in 1..iterator.ndim() {
            let mut strides = args.clone().map(|arg| iterator.strides(arg));
            assert!(shape[dim] != 1 && shape[dim - 1] != 1);
            assert!(!strides.all(|s| shape[dim - 1] * s[dim - 1] == s[dim]), "{iterator:?}");
            // The first operand that has both dimensions runs through memory from small to large.
            let mut steps =
                args.clone().map(|arg| iterator.strides(arg)).map(|s| (s[dim - 1], s[dim]));
            if let Some((inner, outer)) = steps.find(|(inner, outer)| *inner != 0 && *outer != 0) {
                assert!(inner <= outer, "{iterator:?}");
            }
        }
    }
}

#[test]
fn simple_cases_are_one_loop() {
    common::reference::register();
    let x = Tensor::from_slice(&[0f32; 24], [2, 3, 4]);
    let loops = |a: &Tensor, b: &Tensor| {
        TensorIteratorConfig::binary_op(None, a, b).build().unwrap().shape().to_vec()
    };
    assert_eq!(loops(&x, &x), [24]);
    assert_eq!(loops(&x.permute([2, 0, 1]), &x.permute([2, 0, 1])), [24]);
    assert_eq!(loops(&x, &x.select(0, 0)), [12, 2]);
    assert_eq!(loops(&x, &x.narrow(2, 0, 1)), [4, 6]);
    assert_eq!(loops(&x, &x.permute([0, 1, 2]).select(2, 0).unsqueeze(-1)), [4, 6]);
    let number = Tensor::from_slice(&[1f32], []);
    let iterator = TensorIteratorConfig::binary_op(None, &x, &number).build().unwrap();
    assert!(iterator.is_scalar(2) && iterator.is_cpu_scalar(2) && !iterator.is_scalar(1));
    assert!(!iterator.is_contiguous() && iterator.is_trivial_1d());
}

/// Threads that each take a range see together what one alone sees, in the same order.
#[test]
fn ranges_divide_the_elements() {
    common::reference::register();
    let mut choices = Choices::new(3);
    for _ in 0..1000 {
        let (_, iterator) = random_iterator(&mut choices);
        let locked = iterator.lock().unwrap();
        let nest: &LoopNest = &locked;
        let (count, all) = (nest.numel(), visit(nest, 0..nest.numel()));
        let mut starts: Vec<i64> =
            (0..3).map(|_| choices.below(count as usize + 1) as i64).collect();
        starts.extend([0, count]);
        starts.sort_unstable();
        let parts: Vec<Vec<Place>> = std::thread::scope(|scope| {
            let part = |ends: &[i64]| {
                let range = ends[0]..ends[1];
                scope.spawn(move || visit(nest, range))
            };
            let threads: Vec<_> = starts.windows(2).map(part).collect();
            threads.into_iter().map(|thread| thread.join().unwrap()).collect()
        });
        assert_eq!(parts.concat(), all);
    }
}

fn split_fully(mut nest: LoopNest, parts: &mut Vec<LoopNest>) {
    let dim = nest.get_dim_to_split();
    if nest.ndim() == 0 || nest.shape()[dim] < 2 {
        parts.push(nest);
        return;
    }
    split_fully(nest.split(dim), parts);
    split_fully(nest, parts);
}

#[test]
fn splitting_divides_the_elements() {
    common::reference::register();
    let mut choices = Choices::new(4);
    for _ in 0..1000 {
        let (_, iterator) = random_iterator(&mut choices);
        let locked = iterator.lock().unwrap();
        let all = sorted(visit(&locked, 0..locked.numel()));
        let mut parts = Vec::new();
        split_fully((*locked).clone(), &mut parts);
        assert!(parts.iter().all(|part| part.numel() <= 1));
        let visited = parts.iter().flat_map(|part| visit(part, 0..part.numel())).collect();
        assert_eq!(sorted(visited), all);
    }
}

/// The input, and an output with length one in some dimensions.
fn random_reduction(choices: &mut Choices) -> TensorIterator {
    let shape: Vec<i64> = random_shape(choices).into_iter().map(|size| size.max(1)).collect();
    let input = scattered::<f32>(&shape, choices);
    let reduced: Vec<i64> = shape.iter().map(|s| if choices.chance(50) { 1 } else { *s }).collect();
    let output = scattered::<f32>(&reduced, choices);
    TensorIteratorConfig::reduce_op(&[&output], &input).build().unwrap()
}

#[test]
fn reductions_visit_the_elements_of_one_output_together() {
    common::reference::register();
    let mut choices = Choices::new(5);
    for _ in 0..3000 {
        let iterator = random_reduction(&mut choices);
        let shape = iterator.input(0).sizes();
        let expected = sorted(expected(&shape, &tensors(&iterator)));
        let locked = iterator.lock().unwrap();
        assert_eq!(locked.num_output_elements(), iterator.output(0).numel());
        let (mut outputs, mut visited) = (Vec::new(), Vec::new());
        let collect = |nest: &LoopNest| {
            let places = visit(nest, 0..nest.numel());
            let output = nest.data_ptr(0).get().addr();
            assert!(places.iter().all(|place| place[0] == output));
            outputs.push(output);
            visited.extend(places);
            Ok(())
        };
        locked.foreach_reduced_elt(collect).unwrap();
        assert_eq!(sorted(visited), expected);
        outputs.sort_unstable();
        outputs.dedup();
        assert_eq!(outputs.len() as i64, iterator.output(0).numel());
    }
}

/// A kernel that starts when a part does not accumulate, adds, and ends when it is the last part.
#[test]
fn parts_of_a_reduction_know_their_place() {
    common::reference::register();
    let mut choices = Choices::new(6);
    for _ in 0..2000 {
        let iterator = random_reduction(&mut choices);
        let locked = iterator.lock().unwrap();
        let mut parts = Vec::new();
        split_fully((*locked).clone(), &mut parts);
        let mut running: std::collections::BTreeMap<usize, (usize, bool)> = Default::default();
        for part in &parts {
            for place in visit(part, 0..part.numel()) {
                let (count, is_final) = running.entry(place[0]).or_insert((0, false));
                assert!(!*is_final, "a part comes after the final one");
                assert_eq!(part.should_accumulate(), *count > 0);
                *count += 1;
                *is_final = part.is_final_output();
            }
        }
        let each = (locked.numel() / locked.num_output_elements()) as usize;
        assert!(running.values().all(|(count, is_final)| *count == each && *is_final));
    }
}

/// `argmax` in parts finds places in the whole.
#[test]
fn parts_know_their_offset() {
    common::reference::register();
    let input = scattered::<f32>(&[10], &mut Choices::new(7));
    let output = Tensor::from_slice(&[0f32], [1]);
    let mut nest =
        LoopNest::clone(&TensorIteratorConfig::reduce_op(&[&output], &input).build().unwrap());
    let first = nest.split(0);
    let quarter = nest.split(0);
    assert_eq!((first.view_offsets(), first.shape()), (&[0][..], &[5][..]));
    assert_eq!((quarter.view_offsets(), quarter.shape()), (&[5][..], &[2][..]));
    assert_eq!((nest.view_offsets(), nest.shape()), (&[7][..], &[3][..]));
}

#[test]
fn large_iterators_are_divided_for_32_bits() {
    common::reference::register();
    // 5 * 2^30 elements over one byte.
    let byte = Tensor::from_slice(&[1u8], [1]);
    let large = byte.expand([5, 1 << 30]);
    let iterator = TensorIteratorConfig::new()
        .check_mem_overlap(false)
        .resize_outputs(false)
        .add_output(&large)
        .add_const_input(&large)
        .build()
        .unwrap();
    assert!(!iterator.can_use_32bit_indexing());
    let (mut parts, mut total) = (0, 0);
    iterator
        .with_32bit_indexing(|part| {
            assert!(part.can_use_32bit_indexing());
            parts += 1;
            total += part.numel();
            Ok(())
        })
        .unwrap();
    assert_eq!(total, 5 << 30);
    assert!(parts >= 3);
}

// Types, outputs and errors.

#[test]
fn operands_are_converted_to_the_common_type() {
    common::reference::register();
    let integers = Tensor::from_slice(&[1i32, 2, 3], [3]);
    let numbers = Tensor::from_slice(&[0.5f32, 1.5, 2.5], [3]);
    let out = Tensor::from_slice(&[0f64; 3], [3]);
    let mut iterator =
        TensorIteratorConfig::binary_op(Some(&out), &integers, &numbers).build().unwrap();
    assert_eq!(iterator.common_dtype(), ScalarType::Float);
    assert!((0..3).all(|arg| iterator.dtype(arg) == ScalarType::Float));
    assert!(iterator.output(0).is_same(&out) && !iterator.tensor(0).is_alias_of(&out));
    ops::add_out::call(iterator.input(0), iterator.input(1), Scalar::Long(1), iterator.tensor(0))
        .unwrap();
    assert_eq!(out.to_vec::<f64>(), [0.0; 3]);
    iterator.cast_outputs().unwrap();
    assert_eq!(out.to_vec::<f64>(), [1.5, 3.5, 5.5]);
    assert!(iterator.tensor(0).is_same(&out));
}

#[test]
fn iterators_report_what_does_not_fit() {
    common::reference::register();
    let x = Tensor::from_slice(&[0f32; 6], [2, 3]);
    let kind = |config: TensorIteratorConfig| config.build().map(|_| ()).unwrap_err().kind();
    let integers = Tensor::from_slice(&[0i64; 3], [3]);
    let config = TensorIteratorConfig::new;
    assert_eq!(
        kind(config().add_output(None).add_const_input(&x).add_const_input(&integers)),
        ErrorKind::Runtime
    );
    assert_eq!(kind(TensorIteratorConfig::binary_op(Some(&integers), &x, &x)), ErrorKind::Runtime);
    assert_eq!(
        kind(TensorIteratorConfig::binary_op(None, &x, &x.narrow(1, 0, 2))),
        ErrorKind::Runtime
    );
    assert_eq!(
        kind(TensorIteratorConfig::nullary_op(&x.select(0, 0).expand([2, 3]))),
        ErrorKind::Runtime
    );
    let shifted = Tensor::from_slice(&[0f32; 7], [7]);
    let (a, b) = (shifted.narrow(0, 0, 6), shifted.narrow(0, 1, 6));
    assert_eq!(kind(TensorIteratorConfig::unary_op(Some(&a), &b)), ErrorKind::Runtime);
    assert!(TensorIteratorConfig::unary_op(Some(&a), &a).build().is_ok());
    let meta = x.to(torch2rust_c10::DeviceType::Meta);
    assert_eq!(kind(TensorIteratorConfig::binary_op(None, &x, &meta)), ErrorKind::Runtime);
}
