// SPDX-License-Identifier: BSD-3-Clause

use super::*;

const LOSSES: &[Case] = cases! {
    "binary_cross_entropy" [M,M], |x| ops::binary_cross_entropy::call(&x[0].try_mul_scalar(0.4)?,&x[1].try_mul_scalar(0.4)?,None,0);
    "smooth_l1_loss" [M,M], |x| ops::smooth_l1_loss::call(&x[0],&x[1],0,0.823);
    "huber_loss" [M,M], |x| ops::huber_loss::call(&x[0],&x[1],1,0.823);
    "soft_margin_loss" [M], |x| ops::soft_margin_loss::call(&x[0],&Tensor::from_slice(&[1f64,-1.,1.,-1.,1.,-1.],M),1);
    "cosine_similarity" [M,M], |x| ops::cosine_similarity::call(&x[0],&x[1],1,1e-8);
    "cosine_embedding_loss" [M,M], |x| ops::cosine_embedding_loss::call(&x[0],&x[1],&index(&[1,-1],&[2]),0.1,1);
    "margin_ranking_loss" [M,M], |x| ops::margin_ranking_loss::call(&x[0],&x[1],&index(&[1,-1],&[2,1]),0.213,1);
    "hinge_embedding_loss" [M], |x| ops::hinge_embedding_loss::call(&x[0],&index(&[1,-1],&[2,1]),0.817,1);
    "kl_div" [M,M], |x| ops::kl_div::call(&x[0],&x[1],2,false);
    "poisson_nll_loss" [M,M], |x| ops::poisson_nll_loss::call(&x[0],&x[1],true,false,1e-8,1);
    "triplet_margin_loss" [M,M,M], |x| ops::triplet_margin_loss::call(&x[0],&x[1],&x[2],2.0,2.0,1e-6,false,1);
    "mse_loss" [M, M], |x| ops::mse_loss::call(&x[0], &x[1], 1);
    "l1_loss" [M, M], |x| ops::l1_loss::call(&x[0], &x[1], 2);
    "cross_entropy_loss" [M], |x| {
        ops::cross_entropy_loss::call(&x[0], &index(&[2, 0], &[2]), None, 1, -100, 0.1)
    };
    "cross_entropy_loss of images" [&[2, 3, 1, 2]], |x| {
        let target = index(&[2, 0, 1, 1], &[2, 1, 2]);
        ops::cross_entropy_loss::call(&x[0], &target, None, 1, -100, 0.0)
    };
    // `pos_weight` has no formula, also in the original.
    "binary_cross_entropy_with_logits" [M, M], |x| {
        let pos_weight = Tensor::from_slice(&[0.5, 1.0, 2.0], [3]);
        ops::binary_cross_entropy_with_logits::call(&x[0], &x[1], None, Some(&pos_weight), 1)
    };
};

/// Tensors with fixed numbers for the statistics of a batch norm.
fn statistics() -> [Tensor; 2] {
    [[0.9, 1.1], [0.5, 0.3]].map(|values| Tensor::from_slice(&values, [2]))
}

const NORMALIZATIONS: &[Case] = cases! {
    "batch_norm in training" [IMAGE, &[2], &[2]], |x| {
        let (weight, bias) = (Some(&x[1]), Some(&x[2]));
        ops::batch_norm::call(&x[0], weight, bias, None, None, true, 0.1, 1e-3, true)
    };
    "batch_norm in training without a weight" [&[5, 2], &[2]], |x| {
        ops::batch_norm::call(&x[0], None, Some(&x[1]), None, None, true, 0.1, 1e-3, true)
    };
    "batch_norm in evaluation" [IMAGE, &[2], &[2]], |x| {
        let ([mean, var], weight, bias) = (statistics(), Some(&x[1]), Some(&x[2]));
        ops::batch_norm::call(&x[0], weight, bias, Some(&mean), Some(&var), false, 0.1, 0.1, true)
    };
    "layer_norm" [&[2, 4], &[4], &[4]], |x| {
        ops::layer_norm::call(&x[0], &[4], Some(&x[1]), Some(&x[2]), 0.1, false)
    };
    // The second derivative of the original leaves the bias out.
    "layer_norm without a weight" [&[2, 3, 2], &[3, 2]], |x| {
        ops::layer_norm::call(&x[0], &[3, 2], None, Some(&x[1]), 0.1, false)
    };
    "group_norm" [&[2, 4, 3], &[4], &[4]], |x| {
        ops::group_norm::call(&x[0], 2, Some(&x[1]), Some(&x[2]), 0.1, false)
    };
    "the statistics of native_group_norm" [&[2, 4, 3], &[4]], |x| {
        let (y, mean, rstd) =
            ops::native_group_norm::call(&x[0], Some(&x[1]), None, 2, 4, 3, 2, 0.1)?;
        let flat = [y, mean, rstd].map(|x| x.reshape([-1]));
        ops::cat::call(&flat, 0)
    };
};

const TRANSFORMERS: &[Case] = cases! {
    "embedding" [&[4, 3]], |x| {
        ops::embedding::call(&x[0], &index(&[2, 0, 2, 1], &[2, 2]), -1, false, false)
    };
    "attention" [&[2, 2, 3, 2], &[2, 2, 4, 2], &[2, 2, 4, 2], &[3, 4]], |x| {
        ops::scaled_dot_product_attention::call(
            &x[0], &x[1], &x[2], Some(&x[3]), 0.0, false, Some(0.5), false,
        )
    };
};

/// The kernel for the CPU has no second derivative, and neither has that of the original.
#[test]
fn the_kernel_of_attention() {
    register();
    let shapes = [vec![2, 2, 3, 2], vec![2, 1, 4, 2], vec![2, 1, 4, 2]];
    let inputs: Vec<_> = shapes
        .into_iter()
        .enumerate()
        .map(|(seed, shape)| (numbers(shape.iter().product(), seed), shape))
        .collect();
    let mask = &index(&[1, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 1], &[3, 4]).ne_scalar(0);
    for (mask, is_causal) in [(None, false), (None, true), (Some(mask), false)] {
        let f = |x: &[Tensor]| {
            ops::scaled_dot_product_attention::call(
                &x[0], &x[1], &x[2], mask, 0.0, is_causal, None, true,
            )
        };
        gradcheck("attention", &f, &inputs);
        let mut names = BTreeSet::new();
        let leaves: Vec<Tensor> = inputs.iter().map(|(v, s)| leaf(v, s)).collect();
        collect_nodes(&f(&leaves).unwrap(), &mut names);
        assert!(names.contains("ScaledDotProductFlashAttentionForCpuBackward0"));
    }
}

/// The form of the first derivative that a GPU uses while it is recorded.
#[test]
fn the_gradient_of_attention_can_be_differentiated() {
    register();
    let mut names = BTreeSet::new();
    let shape = |len: i64| vec![1, 2, len, 2];
    let inputs = [shape(3), shape(3), shape(4), shape(4)].into_iter().enumerate();
    let inputs = inputs.map(|(seed, shape)| (numbers(shape.iter().product(), seed), shape));
    let inputs: Vec<_> = inputs.collect();
    for is_causal in [false, true] {
        let none = Tensor::from_slice::<f64>(&[], [0]);
        let backward = |x: &[Tensor]| {
            infinitely_differentiable_attention_backward(
                &x[0],
                &x[1],
                &x[2],
                &x[3],
                &none,
                [true, true, true, false],
                is_causal,
                None,
            )
        };
        let flat = |x: &[Tensor]| {
            let (query, key, value, _) = backward(x)?;
            let grads = [query, key, value].map(|grad| grad.unwrap().reshape([-1]));
            ops::cat::call(&grads, 0)
        };
        check("the gradient of attention", &flat, inputs.clone(), &mut names);
        // The same as from the kernel.
        let leaves: Vec<Tensor> = inputs[1..].iter().map(|(v, s)| leaf(v, s)).collect();
        let (q, k, v) = (&leaves[0], &leaves[1], &leaves[2]);
        let y = ops::scaled_dot_product_attention::call(q, k, v, None, 0.0, is_causal, None, false);
        let given = Tensor::from_slice(&inputs[0].0, &inputs[0].1[..]);
        let opts = GradOpts { grad_outputs: Some(&[Some(given.clone())]), ..GradOpts::default() };
        let expected = try_grad_opts(&[y.unwrap()], &leaves, opts).unwrap();
        let expected = expected.into_iter().flatten().map(|grad| grad.reshape([-1]));
        let expected = ops::cat::call(&expected.collect::<Vec<_>>(), 0).unwrap().to_vec::<f64>();
        let actual = flat(&[&[given], &leaves[..]].concat()).unwrap().to_vec::<f64>();
        for (actual, expected) in actual.into_iter().zip(expected) {
            assert!((actual - expected).abs() < 1e-12, "{actual} and {expected}");
        }
    }
}

tests! { losses LOSSES, normalizations NORMALIZATIONS, transformers TRANSFORMERS }

pub(super) const NOT_CHECKED: &[&str] = &[
    // The CUDA-only wrappers save the gradient computed by the checked CTC
    // recurrence. gpu.rs tests both nodes against PyTorch on NVIDIA.
    "CudnnCtcLossBackward0",
    "CudnnCtcLossBackward1",
    // See `the_kernel_of_attention`.
    "ScaledDotProductFlashAttentionForCpuBackward0",
    // Only GPUs use it. `gpu.rs` compares its gradients with PyTorch.
    "ScaledDotProductEfficientAttentionBackward0",
];

/// Differentiate the backward operators themselves. A scalar grad_output
/// must collect contributions from every element when reduction is enabled.
#[test]
fn loss_backward_partials() {
    register();
    let matrix = |seed| (numbers(6, seed), M.to_vec());
    let labels = Tensor::from_slice(&[1f64, -1., 1., -1., 1., -1.], M);
    let weights = Tensor::from_slice(&[0.5f64, 1.25, 0., 1., 0.75, 1.5], M);
    for reduction in 0..=2 {
        let grad = if reduction == 0 { matrix(2) } else { (numbers(1, 2), vec![]) };
        let data = [grad, matrix(0), matrix(1)];
        gradcheck(
            "weighted BCE backward",
            &|x| {
                let input = x[1].try_mul_scalar(0.4)?;
                let target = x[2].try_mul_scalar(0.4)?;
                ops::binary_cross_entropy_backward::call(
                    &x[0],
                    &input,
                    &target,
                    Some(&weights),
                    reduction,
                )
            },
            &data,
        );
        for beta in [0., 0.823] {
            gradcheck(
                "smooth L1 backward",
                &|x| ops::smooth_l1_loss_backward::call(&x[0], &x[1], &x[2], reduction, beta),
                &data,
            );
        }
        gradcheck(
            "Huber backward",
            &|x| ops::huber_loss_backward::call(&x[0], &x[1], &x[2], reduction, 0.823),
            &data,
        );
        gradcheck(
            "soft margin backward",
            &|x| ops::soft_margin_loss_backward::call(&x[0], &x[1], &labels, reduction),
            &data[..2],
        );
    }
}
