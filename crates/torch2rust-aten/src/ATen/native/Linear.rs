// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial aten/src/ATen/native/Linear.cpp (missing: _trilinear, bilinear, tensordot, sparse weights, MKLDNN and XNNPACK paths)

//! `linear` and `einsum`.

use crate::wrap_dim_utils::dim_list_to_bitset;
use crate::{Tensor, ops};
use std::collections::VecDeque;
use torch2rust_c10::{DimVector, MemoryFormat, Result, Scalar, torch_check};

pub fn linear(input: &Tensor, weight: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    torch_check!(
        input.dim() != 0 && weight.dim() != 0,
        "both arguments to linear need to be at least 1D, but they are {}D and {}D",
        input.dim(),
        weight.dim()
    );
    let one = Scalar::Long(1);
    if let Some(bias) = bias {
        // One kernel for the product and the sum.
        if input.dim() == 2 {
            return ops::addmm::call(bias, input, &ops::t::call(weight)?, one, one);
        }
        let is_vector =
            bias.sizes().iter().filter(|size| **size != 1).count() == 1 || bias.dim() == 1;
        if is_vector
            && bias.is_contiguous(MemoryFormat::Contiguous)
            && input.is_contiguous(MemoryFormat::Contiguous)
        {
            return flatten_nd_linear(input, weight, bias);
        }
    }
    let output = ops::matmul::call(input, &ops::t::call(weight)?)?;
    match bias {
        Some(bias) => ops::add_::call(&output, bias, one),
        None => Ok(output),
    }
}

/// Joins all dimensions of the input except the last.
fn flatten_nd_linear(input: &Tensor, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
    let mut sizes = input.sizes();
    let columns = sizes.pop().unwrap_or(1);
    let rows = sizes.iter().product();
    let flat = ops::view::call(input, &[rows, columns])?;
    let one = Scalar::Long(1);
    let result = ops::addmm::call(bias, &flat, &ops::t::call(weight)?, one, one)?;
    sizes.push(result.try_size(1)?);
    ops::view::call(&result, &sizes)
}

pub fn linear_out(
    input: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    out: &Tensor,
) -> Result<Tensor> {
    let one = Scalar::Long(1);
    match bias {
        Some(bias) if input.dim() == 2 => {
            ops::addmm_out::call(bias, input, &ops::t::call(weight)?, one, one, out)
        }
        Some(bias) => {
            ops::matmul_out::call(input, &ops::t::call(weight)?, out)?;
            ops::add_::call(out, bias, one)
        }
        None => ops::matmul_out::call(input, &ops::t::call(weight)?, out),
    }
}

/// Multiplies two tensors with the same number of dimensions and sums over `sum_dims`, with one
/// product of matrices. The dimensions of the result have the order of the inputs, and the summed
/// ones have length one.
fn sumproduct_pair(left: &Tensor, right: &Tensor, sum_dims: &[i64]) -> Result<Tensor> {
    torch_check!(left.dim() == right.dim(), "number of dimensions must match");
    if sum_dims.is_empty() {
        return ops::mul::call(left, right);
    }
    let rank = left.dim();
    let is_summed = dim_list_to_bitset(sum_dims, rank)?;
    let (mut left, mut right) = (left.shallow_clone(), right.shallow_clone());
    // Dimensions of both, only of the left one, and only of the right one.
    let (mut lro, mut lo, mut ro) = (Vec::new(), Vec::new(), Vec::new());
    let (mut lro_size, mut lo_size, mut ro_size, mut sum_size) = (1, 1, 1, 1);
    for dim in 0..rank {
        let (left_size, right_size) = (left.try_size(dim)?, right.try_size(dim)?);
        let (in_left, in_right) = (left_size != 1, right_size != 1);
        torch_check!(
            !(in_left && in_right) || left_size == right_size,
            "non-broadcast dimensions must match"
        );
        if is_summed.has(dim as usize) {
            match (in_left, in_right) {
                (true, true) => sum_size *= left_size,
                // Only one side has it, so it can be summed before.
                (true, false) => {
                    left = ops::sum_dim_intlist::call(&left, Some(&[dim]), true, None)?
                }
                (false, true) => {
                    right = ops::sum_dim_intlist::call(&right, Some(&[dim]), true, None)?;
                }
                (false, false) => {}
            }
        } else if in_left && in_right {
            lro.push(dim);
            lro_size *= left_size;
        } else if in_left {
            lo.push(dim);
            lo_size *= left_size;
        } else {
            ro.push(dim);
            ro_size *= right_size;
        }
    }
    // The other order needs less permuting of the result.
    if let (Some(first_lo), Some(last_ro)) = (lo.first(), ro.last())
        && last_ro < first_lo
    {
        std::mem::swap(&mut left, &mut right);
        std::mem::swap(&mut lo, &mut ro);
        std::mem::swap(&mut lo_size, &mut ro_size);
    }
    let sizes_of = |tensor: &Tensor, dims: &[i64]| -> Result<Vec<i64>> {
        dims.iter().map(|dim| tensor.try_size(*dim)).collect()
    };
    let out_size = [
        sizes_of(&left, &lro)?,
        sizes_of(&left, &lo)?,
        vec![1; sum_dims.len()],
        sizes_of(&right, &ro)?,
    ]
    .concat();
    let sums = sum_dims.to_vec();
    let left = ops::permute::call(&left, &[&lro[..], &lo, &sums, &ro].concat())?;
    let right = ops::permute::call(&right, &[&lro[..], &sums, &ro, &lo].concat())?;
    let left = ops::reshape::call(&left, &[lro_size, lo_size, sum_size])?;
    let right = ops::reshape::call(&right, &[lro_size, sum_size, ro_size])?;
    let result = ops::view::call(&ops::bmm::call(&left, &right)?, &out_size)?;
    let mut permutation = vec![0; rank as usize];
    for (place, dim) in [&lro[..], &lo, &sums, &ro].concat().into_iter().enumerate() {
        permutation[dim as usize] = place as i64;
    }
    ops::permute::call(&result, &permutation)
}

const LETTERS: usize = 26;
const LABELS: usize = 2 * LETTERS;

/// One symbol of an equation.
#[derive(Clone, Copy, PartialEq)]
enum Subscript {
    /// The number of a letter, first the capital ones.
    Label(usize),
    Ellipsis,
}

fn letter(label: usize) -> char {
    let first = if label < LETTERS { b'A' } else { b'a' };
    char::from(first + (label % LETTERS) as u8)
}

/// Reads the subscripts of one operand or of the output, which `whose` names.
fn parse_subscripts(text: &str, whose: &str) -> Result<Vec<Subscript>> {
    let mut result = Vec::new();
    let mut rest = text;
    while let Some(c) = rest.chars().next() {
        if let Some(after) = rest.strip_prefix("...") {
            torch_check!(
                !result.contains(&Subscript::Ellipsis),
                "einsum(): found '.' for {whose} for which an ellipsis was already found"
            );
            result.push(Subscript::Ellipsis);
            rest = after;
            continue;
        }
        torch_check!(c != '.', "einsum(): found '.' for {whose} that is not part of any ellipsis");
        torch_check!(
            c == ' ' || c.is_ascii_alphabetic(),
            "einsum(): invalid subscript given for {whose} in the equation string, subscripts must \
             be in [a-zA-Z]"
        );
        if c.is_ascii_uppercase() {
            result.push(Subscript::Label((c as u8 - b'A') as usize));
        } else if c != ' ' {
            result.push(Subscript::Label((c as u8 - b'a') as usize + LETTERS));
        }
        rest = &rest[c.len_utf8()..];
    }
    Ok(result)
}

/// The places of the labels among the dimensions during the computation: first those of the output
/// in its order, then those that are summed.
struct EinsumPlaces {
    labels: [Option<usize>; LABELS],
    /// Where the dimensions of the ellipsis begin.
    ellipsis: usize,
    ellipsis_len: usize,
    output_rank: usize,
    total: usize,
}

impl EinsumPlaces {
    fn new(
        inputs: &[Vec<Subscript>],
        output: Option<Vec<Subscript>>,
        ellipsis_len: usize,
    ) -> Result<EinsumPlaces> {
        let mut counts = [0; LABELS];
        for subscript in inputs.iter().flatten() {
            if let Subscript::Label(label) = subscript {
                counts[*label] += 1;
            }
        }
        let mut places = EinsumPlaces {
            labels: [None; LABELS],
            ellipsis: 0,
            ellipsis_len,
            output_rank: 0,
            total: 0,
        };
        let mut has_ellipsis = false;
        // Without an output, it has the labels that appear once, in alphabetical order.
        let output = output.unwrap_or_else(|| {
            let once = (0..LABELS).filter(|label| counts[*label] == 1).map(Subscript::Label);
            std::iter::once(Subscript::Ellipsis).chain(once).collect()
        });
        for subscript in output {
            let Subscript::Label(label) = subscript else {
                places.ellipsis = places.total;
                places.total += ellipsis_len;
                has_ellipsis = true;
                continue;
            };
            torch_check!(
                places.labels[label].is_none(),
                "einsum(): output subscript {} appears more than once in the output",
                letter(label)
            );
            torch_check!(
                counts[label] > 0,
                "einsum(): output subscript {} does not appear in the equation for any input operand",
                letter(label)
            );
            places.labels[label] = Some(places.total);
            places.total += 1;
        }
        places.output_rank = places.total;
        if !has_ellipsis {
            places.ellipsis = places.total;
            places.total += ellipsis_len;
        }
        for (count, place) in counts.iter().zip(&mut places.labels) {
            if *count > 0 && place.is_none() {
                *place = Some(places.total);
                places.total += 1;
            }
        }
        Ok(places)
    }
}

pub fn einsum(equation: &str, tensors: &[Tensor], path: Option<&[i64]>) -> Result<Tensor> {
    torch_check!(!tensors.is_empty(), "einsum(): must provide at least one operand");
    let num_ops = tensors.len();
    if let Some(path) = path {
        let expected = if num_ops == 1 { 1 } else { (num_ops - 1) * 2 };
        torch_check!(
            path.len() == expected,
            "einsum(): expected contraction path given in path parameter to have size {expected} but \
             got {}",
            path.len()
        );
    }
    let (inputs, output) = match equation.split_once("->") {
        Some((inputs, output)) => (inputs, Some(parse_subscripts(output, "output")?)),
        None => (equation, None),
    };
    let subscripts = inputs
        .split(',')
        .enumerate()
        .map(|(i, text)| parse_subscripts(text, &format!("operand {i}")))
        .collect::<Result<Vec<_>>>()?;
    torch_check!(
        subscripts.len() == num_ops,
        "einsum(): {} operands were provided than specified in the equation",
        if subscripts.len() > num_ops { "fewer" } else { "more" }
    );

    let mut ellipsis_len = 0;
    for (i, (subscripts, operand)) in subscripts.iter().zip(tensors).enumerate() {
        let has_ellipsis = subscripts.contains(&Subscript::Ellipsis);
        let labels = subscripts.len() - usize::from(has_ellipsis);
        let rank = operand.dim() as usize;
        torch_check!(
            if has_ellipsis { labels <= rank } else { labels == rank },
            "einsum(): the number of subscripts in the equation ({labels}) does not match the number \
             of dimensions ({rank}) for operand {i}"
        );
        if has_ellipsis {
            ellipsis_len = ellipsis_len.max(rank - labels);
        }
    }
    let places = EinsumPlaces::new(&subscripts, output, ellipsis_len)?;

    // Bring every operand to the same dimensions, with length one where it has none.
    let mut lengths = vec![1; places.total];
    let mut dim_counts = vec![0; places.total];
    let mut operands = VecDeque::new();
    for (i, (subscripts, tensor)) in subscripts.iter().zip(tensors).enumerate() {
        operands.push_back(align_operand(
            tensor,
            subscripts,
            &places,
            i,
            &mut lengths,
            &mut dim_counts,
        )?);
    }

    let mut path = path.unwrap_or(&[]).as_chunks::<2>().0.iter();
    while operands.len() > 1 {
        // Without a path, the first two are next, and their product becomes the first.
        let step = path.next();
        let (i, j) = match step {
            Some([i, j]) => (*i.min(j), *i.max(j)),
            None => (0, 1),
        };
        torch_check!(
            i != j && i >= 0 && (j as usize) < operands.len(),
            "einsum(): invalid contraction ({i}, {j}): the operands must be different and exist"
        );
        let missing = || torch2rust_c10::torch_error!(Runtime, "einsum(): missing operand");
        let mut b = operands.remove(j as usize).ok_or_else(missing)?;
        let mut a = operands.remove(i as usize).ok_or_else(missing)?;
        // A dimension is summed as soon as no other operand has it.
        let (mut both, mut only_a, mut only_b) = (Vec::new(), Vec::new(), Vec::new());
        let summed = &mut dim_counts[places.output_rank..places.total];
        for (dim, count) in (places.output_rank as i64..).zip(summed) {
            let (size_a, size_b) = (a.try_size(dim)?, b.try_size(dim)?);
            if size_a != 1 && size_b != 1 {
                *count -= 1;
                if *count == 1 {
                    both.push(dim);
                    *count = 0;
                }
            } else if *count == 1 && (size_a != 1 || size_b != 1) {
                if size_a != 1 { &mut only_a } else { &mut only_b }.push(dim);
                *count = 0;
            }
        }
        for (tensor, dims) in [(&mut a, only_a), (&mut b, only_b)] {
            if !dims.is_empty() {
                *tensor = ops::sum_dim_intlist::call(tensor, Some(&dims), true, None)?;
            }
        }
        let product = sumproduct_pair(&a, &b, &both)?;
        if step.is_some() {
            operands.push_back(product);
        } else {
            operands.push_front(product);
        }
    }

    let result = operands.pop_front().expect("there is one operand left");
    if places.total == places.output_rank {
        return Ok(result);
    }
    if num_ops > 1 {
        // All of these have length one now.
        let sizes = result.sizes();
        return ops::view::call(&result, &sizes[..places.output_rank]);
    }
    let dims: DimVector = (places.output_rank as i64..places.total as i64).collect();
    ops::sum_dim_intlist::call(&result, Some(&dims), false, None)
}

/// Permutes an operand of `einsum` so that every label has its place, and takes the diagonal for a
/// label that appears twice. `lengths` and `counts` say for each place how long it is and how many
/// operands have it.
fn align_operand(
    tensor: &Tensor,
    subscripts: &[Subscript],
    places: &EinsumPlaces,
    index: usize,
    lengths: &mut [i64],
    counts: &mut [i64],
) -> Result<Tensor> {
    let mut op = tensor.shallow_clone();
    let mut permutation = vec![None; places.total];
    let mut dim = 0i64;
    let mut place_dim = |op: &Tensor, dim: i64, place: usize| -> Result<()> {
        let size = op.try_size(dim)?;
        if size == 1 {
            return Ok(());
        }
        torch_check!(
            lengths[place] == 1 || lengths[place] == size,
            "einsum(): dimension {dim} of operand {index} has size {size}, which does not broadcast \
             with previously seen size {}",
            lengths[place]
        );
        lengths[place] = size;
        counts[place] += 1;
        Ok(())
    };
    for subscript in subscripts {
        match *subscript {
            Subscript::Ellipsis => {
                // A shorter ellipsis lacks the first dimensions.
                let covered = tensor.dim() as usize + 1 - subscripts.len();
                for j in places.ellipsis_len - covered..places.ellipsis_len {
                    place_dim(&op, dim, places.ellipsis + j)?;
                    permutation[places.ellipsis + j] = Some(dim);
                    dim += 1;
                }
            }
            Subscript::Label(label) => {
                let place = places.labels[label].expect("every label of an input has a place");
                if let Some(previous) = permutation[place] {
                    torch_check!(
                        op.try_size(dim)? == op.try_size(previous)?,
                        "einsum(): subscript {} is repeated for operand {index} but the sizes don't \
                         match, {} != {}",
                        letter(label),
                        op.try_size(dim)?,
                        op.try_size(previous)?
                    );
                    let diagonal = ops::diagonal::call(&op, 0, previous, dim)?;
                    op = ops::movedim_int::call(&diagonal, -1, previous)?;
                } else {
                    place_dim(&op, dim, place)?;
                    permutation[place] = Some(dim);
                    dim += 1;
                }
            }
        }
    }
    let mut order = DimVector::new();
    for place in permutation {
        order.push(match place {
            Some(place) => place,
            None => {
                op = ops::unsqueeze::call(&op, dim)?;
                dim += 1;
                dim - 1
            }
        });
    }
    ops::permute::call(&op, &order)
}
