// SPDX-License-Identifier: BSD-3-Clause

use super::*;

const VIEWS: &[Case] = cases! {
    "as_strided_scatter" [M, &[2]], |x| ops::as_strided_scatter::call(&x[0], &x[1], &[2], &[2], Some(1));
    "unsafe_split" [M], |x| ops::unsafe_split::call(&x[0], 1, 1)?[0].try_clone();
    "unsafe_split_with_sizes" [M], |x| ops::unsafe_split_with_sizes::call(&x[0], &[1, 2], 1)?[1].try_clone();
    "slice_inverse" [M, M], |x| ops::slice_inverse::call(&x[0], &x[1], 0, None, None, 1);
    "_unsafe_index" [M], |x| ops::_unsafe_index::call(&x[0], &[Some(index(&[0,1], &[2]))]);
    "_unsafe_index_put" [M, M], |x| ops::_unsafe_index_put::call(&x[0], &[Some(index(&[0,1], &[2]))], &x[1], true);
    "_unsafe_masked_index" [M], |x| ops::_unsafe_masked_index::call(&x[0], &Tensor::from_slice(&[true,false,true],[3]), &[Some(index(&[0,1], &[2]))], 1.into());
    "_unsafe_masked_index_put_accumulate" [M, M], |x| ops::_unsafe_masked_index_put_accumulate::call(&x[0], &Tensor::from_slice(&[true,false,true],[3]), &[Some(index(&[0,1], &[2]))], &x[1]);

    "block_diag" [M, &[3], &[]], |x| ops::block_diag::call(x);
    "view_copy" [M], |x| ops::view_copy::call(&x[0], &[3, 2]);
    "_reshape_copy" [M], |x| ops::_reshape_copy::call(&x[0], &[3, 2]);
    "as_strided_copy" [M], |x| ops::as_strided_copy::call(&x[0], &[2], &[2], Some(1));
    "_neg_view_copy" [M], |x| ops::_neg_view_copy::call(&x[0]);
    "_reshape_alias_copy" [M], |x| ops::_reshape_alias_copy::call(&x[0], &[3, 2], &[2, 1]);
    "diagonal_copy" [M], |x| ops::diagonal_copy::call(&x[0], 0, 0, 1);
    "expand_copy" [M], |x| ops::expand_copy::call(&x[0], &[2, 2, 3], false);
    "permute_copy" [M], |x| ops::permute_copy::call(&x[0], &[1, 0]);
    "select_copy" [M], |x| ops::select_copy::call(&x[0], 1, 1);
    "slice_copy" [M], |x| ops::slice_copy::call(&x[0], 1, None, None, 2);
    "squeeze_copy" [M], |x| ops::squeeze_copy::call(&x[0]);
    "squeeze_copy_dim" [M], |x| ops::squeeze_copy_dim::call(&x[0], 0);
    "squeeze_copy_dims" [M], |x| ops::squeeze_copy_dims::call(&x[0], &[1]);
    "unsqueeze_copy" [M], |x| ops::unsqueeze_copy::call(&x[0], 0);
    "t_copy" [M], |x| ops::t_copy::call(&x[0]);
    "transpose_copy" [M], |x| ops::transpose_copy::call(&x[0], 0, 1);
    "unfold_copy" [M], |x| ops::unfold_copy::call(&x[0], 1, 2, 1);
    "narrow_copy" [M], |x| ops::narrow_copy::call(&x[0], 1, 0, 2);
    "diag_embed" [M], |x| ops::diag_embed::call(&x[0], 1, -2, -1);
    "split_copy" [M], |x| ops::split_copy::call(&x[0], 1, 1)?[0].try_clone();
    "split_with_sizes_copy" [M], |x| ops::split_with_sizes_copy::call(&x[0], &[1,2], 1)?[1].try_clone();
    "unbind_copy" [M], |x| ops::unbind_copy::call(&x[0], 0)?[1].try_clone();
    "complex copies" [&[3, 2]], |x| ops::view_as_real_copy::call(&ops::view_as_complex::call(&x[0])?);

    "rot90" [M], |x| ops::rot90::call(&x[0], 1, &[0, 1]);
    "select_scatter" [M, &[3]], |x| ops::select_scatter::call(&x[0], &x[1], 0, 1);
    "slice_scatter" [M, &[2, 2]], |x| ops::slice_scatter::call(&x[0], &x[1], 1, None, None, 2);
    "diagonal_scatter" [M, &[2]], |x| ops::diagonal_scatter::call(&x[0], &x[1], 0, 0, 1);
    "reflection_pad1d" [&[2, 3]], |x| ops::reflection_pad1d::call(&x[0], &[1; 2]);
    "reflection_pad1d_backward" [&[2, 5], &[2, 3]], |x| ops::reflection_pad1d_backward::call(&x[0], &x[1], &[1; 2]);
    "reflection_pad2d" [&[2, 3, 3]], |x| ops::reflection_pad2d::call(&x[0], &[1; 4]);
    "reflection_pad2d_backward" [&[2, 5, 5], &[2, 3, 3]], |x| ops::reflection_pad2d_backward::call(&x[0], &x[1], &[1; 4]);
    "reflection_pad3d" [&[2, 3, 3, 3]], |x| ops::reflection_pad3d::call(&x[0], &[1; 6]);
    "reflection_pad3d_backward" [&[2, 5, 5, 5], &[2, 3, 3, 3]], |x| ops::reflection_pad3d_backward::call(&x[0], &x[1], &[1; 6]);
    "replication_pad1d" [&[2, 3]], |x| ops::replication_pad1d::call(&x[0], &[1; 2]);
    "replication_pad1d_backward" [&[2, 5], &[2, 3]], |x| ops::replication_pad1d_backward::call(&x[0], &x[1], &[1; 2]);
    "replication_pad2d" [&[2, 3, 3]], |x| ops::replication_pad2d::call(&x[0], &[1; 4]);
    "replication_pad2d_backward" [&[2, 5, 5], &[2, 3, 3]], |x| ops::replication_pad2d_backward::call(&x[0], &x[1], &[1; 4]);
    "replication_pad3d" [&[2, 3, 3, 3]], |x| ops::replication_pad3d::call(&x[0], &[1; 6]);
    "replication_pad3d_backward" [&[2, 5, 5, 5], &[2, 3, 3, 3]], |x| ops::replication_pad3d_backward::call(&x[0], &x[1], &[1; 6]);
    "constant_pad_nd" [M], |x| ops::constant_pad_nd::call(&x[0], &[1,-1], scalar(2.0));
    "clone" [M], |x| ops::clone::call(&x[0], None);
    "fill_" [M, &[]], |x| on_copy(&x[0], |y| ops::fill_::call(y, &x[1]));
    "fill__scalar" [M], |x| on_copy(&x[0], |y| ops::fill__scalar::call(y, scalar(2.0)));
    "zero_" [M], |x| on_copy(&x[0], ops::zero_::call);
    "copy_" [M, &[3]], |x| on_copy(&x[0], |y| ops::copy_::call(y, &x[1], false));
    "fill" [M, &[]], |x| ops::fill::call(&x[0], &x[1]);
    "fill_scalar" [M], |x| ops::fill_scalar::call(&x[0], scalar(2.0));
    "view" [M], |x| ops::view::call(&x[0], &[3, 2]);
    "reshape of a transposed matrix" [M], |x| ops::reshape::call(&x[0].t(), &[-1]);
    "flatten" [&[2, 1, 3]], |x| ops::flatten::call(&x[0], 0, 1);
    "transpose" [&[2, 1, 3]], |x| ops::transpose::call(&x[0], 0, 2);
    "permute" [&[2, 1, 3]], |x| ops::permute::call(&x[0], &[2, 0, 1]);
    "movedim" [&[2, 1, 3]], |x| ops::movedim_int::call(&x[0], 0, 2);
    "t" [M], |x| ops::t::call(&x[0]);
    "squeeze" [&[1, 2, 1]], |x| ops::squeeze::call(&x[0]);
    "squeeze_dim" [&[1, 2, 1]], |x| ops::squeeze_dim::call(&x[0], 0);
    "squeeze_dims" [&[1, 2, 1]], |x| ops::squeeze_dims::call(&x[0], &[0, 2]);
    "unsqueeze" [M], |x| ops::unsqueeze::call(&x[0], 1);
    "expand" [&[2, 1]], |x| ops::expand::call(&x[0], &[2, 2, 3], false);
    "select" [M], |x| ops::select::call(&x[0], 1, -1);
    "slice" [M], |x| ops::slice::call(&x[0], 1, Some(0), None, 2);
    "narrow" [M], |x| ops::narrow::call(&x[0], 1, 1, 2);
    "split" [M], |x| ops::split::call(&x[0], 2, 1)?[0].try_mul(&x[0].select(1, 2).unsqueeze(1));
    "split_with_sizes" [M], |x| {
        let parts = ops::split_with_sizes::call(&x[0], &[1, 2], 1)?;
        parts[0].try_mul(&parts[1])
    };
    "chunk" [M], |x| ops::chunk::call(&x[0], 2, 0)?.remove(1).try_exp();
    "unbind" [M], |x| {
        let rows = ops::unbind::call(&x[0], 0)?;
        rows[0].try_mul(&rows[1])
    };
    "diagonal" [&[3, 3]], |x| ops::diagonal::call(&x[0], 1, 0, 1);
    "unfold" [&[2, 4]], |x| ops::unfold::call(&x[0], 1, 3, 1);
    "as_strided" [&[6]], |x| ops::as_strided::call(&x[0], &[2, 3], &[2, 1], Some(1));
    "alias" [M], |x| ops::alias::call(&x[0]);
    "in-place views" [&[1, 2, 3]], |x| on_copy(&x[0], |y| {
        ops::squeeze__dim::call(y, 0)?;
        ops::t_::call(y)?;
        ops::unsqueeze_::call(y, 0)?;
        ops::transpose_::call(y, 0, 1)?;
        ops::squeeze_::call(y)?;
        ops::unsqueeze_::call(y, 1)?;
        ops::squeeze__dims::call(y, &[1])?;
        ops::as_strided_::call(y, &[2, 2], &[1, 3], Some(1))
    });
    "a changed view" [M, &[3]], |x| on_copy(&x[0], |y| {
        ops::mul_::call(&y.select(0, 1), &x[1])?;
        ops::exp::call(y)
    });
    "a changed base" [M, &[3]], |x| on_copy(&x[0], |y| {
        let row = y.select(0, 1);
        ops::mul_::call(y, &x[1])?;
        ops::exp::call(&row)
    });
};

const PLACES: &[Case] = cases! {
    "scatter_reduce" [M, &[2, 2]], |x| ops::scatter_reduce::call(&x[0], 1, &index(&[1,1,0,1],&[2,2]), &x[1], "mean", true);
    "index_reduce" [M, &[2, 2]], |x| ops::index_reduce::call(&x[0], 1, &index(&[1,1],&[2]), &x[1], "prod", true);
    "index_copy" [M, &[2, 2]], |x| ops::index_copy::call(&x[0], 1, &index(&[2, 0], &[2]), &x[1]);
    "index_fill" [M], |x| ops::index_fill::call(&x[0], 1, &index(&[1, 2], &[2]), scalar(1.0));
    "index_fill tensor" [M, &[]], |x| ops::index_fill_int_tensor::call(&x[0], 1, &index(&[1, 1], &[2]), &x[1]);
    "masked_scatter_backward" [M], |x| ops::masked_scatter_backward::call(&x[0], &Tensor::from_slice(&[true,false,true],[3]), M);
    "take" [M], |x| ops::take::call(&x[0], &index(&[0, -1, 0], &[3]));
    "put" [M, &[2]], |x| ops::put::call(&x[0], &index(&[0, -1], &[2]), &x[1], false);
    "masked_select" [M], |x| ops::masked_select::call(&x[0], &Tensor::from_slice(&[true,false,true],[3]));
    "masked_scatter" [M, &[5]], |x| ops::masked_scatter::call(&x[0], &Tensor::from_slice(&[true,false,true],[3]), &x[1]);
    "cat" [M, &[2, 1]], |x| ops::cat::call(x, 1);
    "stack" [M, M], |x| ops::stack::call(x, 1);
    "repeat" [M], |x| ops::repeat::call(&x[0], &[2, 1, 2]);
    "flip" [M], |x| ops::flip::call(&x[0], &[0, 1]);
    "roll" [M], |x| ops::roll::call(&x[0], &[1], &[1]);
    "tril" [&[3, 3]], |x| ops::tril::call(&x[0], 0);
    "triu" [&[3, 3]], |x| ops::triu::call(&x[0], 1);
    "index" [M], |x| ops::index::call(&x[0], &[None, Some(index(&[2, 0, 2], &[3]))]);
    "index_put" [M, &[2, 2]], |x| {
        ops::index_put::call(&x[0], &[None, Some(index(&[2, 0], &[2]))], &x[1], false)
    };
    "index_put accumulating" [M, &[2, 2]], |x| {
        ops::index_put::call(&x[0], &[None, Some(index(&[2, 2], &[2]))], &x[1], true)
    };
    "index_select" [M], |x| ops::index_select::call(&x[0], 1, &index(&[2, 2], &[2]));
    "index_add" [M, &[2, 2]], |x| {
        ops::index_add::call(&x[0], 1, &index(&[2, 0], &[2]), &x[1], scalar(0.5))
    };
    "gather" [M], |x| ops::gather::call(&x[0], 1, &index(&[0, 0, 2, 1], &[2, 2]), false);
    "scatter" [M, &[2, 2]], |x| {
        ops::scatter::call(&x[0], 1, &index(&[0, 1, 2, 1], &[2, 2]), &x[1])
    };
    "scatter of a number" [M], |x| {
        ops::scatter_value::call(&x[0], 1, &index(&[0, 1, 2, 1], &[2, 2]), scalar(0.5))
    };
    "scatter_add" [M, &[2, 2]], |x| {
        ops::scatter_add::call(&x[0], 1, &index(&[0, 0, 2, 1], &[2, 2]), &x[1])
    };
};

tests! { views VIEWS, places PLACES }

pub(super) const NOT_CHECKED: &[&str] = &[
    // PyTorch rejects reverse mode on complex outputs of this operator. See coverage.rs.
    "ViewAsComplexBackward0_copy",
    // Only the formula of another operator calls these, and `index_put` covers them.
    "IndexPutImplBackward0",
];
