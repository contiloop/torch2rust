// SPDX-License-Identifier: BSD-3-Clause

use super::*;

const IMAGES: &[Case] = cases! {
    "im2col" [&[1, 2, 4, 5]], |x| ops::im2col::call(&x[0], &[2, 3], &[2, 1], &[1, 0], &[1, 2]);
    "col2im" [&[1, 12, 8]], |x| ops::col2im::call(&x[0], &[4, 5], &[2, 3], &[2, 1], &[1, 0], &[1, 2]);
    "convolution" [IMAGE, &[4, 1, 2, 2], &[4]], |x| {
        let bias = Some(&x[2]);
        ops::convolution::call(
            &x[0], &x[1], bias, &[2, 1], &[1, 0], &[1, 2], false, &[0], 2,
        )
    };
    "_convolution over one dimension" [&[2, 2, 5], &[3, 2, 2]], |x| ops::_convolution::call(
        &x[0], &x[1], None, &[1], &[1], &[2], false, &[0], 1, false, false, true, true,
    );
    "convolution_overrideable" [&[1, 2, 3, 3], &[1, 2, 2, 2], &[1]], |x| {
        let bias = Some(&x[2]);
        ops::convolution_overrideable::call(
            &x[0], &x[1], bias, &[1, 1], &[0, 0], &[1, 1], false, &[0, 0], 1,
        )
    };
    "conv2d with the same size" [&[1, 1, 3, 4], &[1, 1, 2, 3]], |x| {
        ops::conv2d_padding::call(&x[0], &x[1], None, &[1], "same", &[1], 1)
    };
    "conv3d" [&[1, 1, 3, 2, 2], &[1, 1, 2, 2, 2], &[1]], |x| {
        ops::conv3d::call(&x[0], &x[1], Some(&x[2]), &[1], &[1, 0, 0], &[2, 1, 1], 1)
    };
    "conv_transpose1d" [&[2, 3], &[2, 1, 2]], |x| {
        ops::conv_transpose1d::call(&x[0], &x[1], None, &[1], &[1], &[1], 2, &[2])
    };
    "conv_transpose2d" [&[1, 1, 2, 2], &[1, 2, 2, 2], &[2]], |x| {
        ops::conv_transpose2d::call(&x[0], &x[1], Some(&x[2]), &[2], &[1], &[1], 1, &[1])
    };
    "conv_transpose3d" [&[1, 1, 2, 2, 2], &[1, 1, 2, 2, 2]], |x| {
        ops::conv_transpose3d::call(&x[0], &x[1], None, &[2, 1, 1], &[0], &[1, 0, 0], 1, &[1])
    };
    "fractional_max_pool2d" [&[1, 1, 5, 5]], |x| {
        let samples=Tensor::from_slice(&[0.25f64,0.75],[1,1,2]);
        ops::fractional_max_pool2d::call(&x[0], &[2,2], &[3,3], &samples).map(|p|p.0)
    };
    "fractional_max_pool3d" [&[1, 1, 4, 4, 4]], |x| {
        let samples=Tensor::from_slice(&[0.25f64,0.75,0.5],[1,1,3]);
        ops::fractional_max_pool3d::call(&x[0], &[2,2,2], &[2,2,2], &samples).map(|p|p.0)
    };
    "grid_sampler_2d" [&[1, 2, 3, 4], &[1, 2, 2, 2]], |x| ops::grid_sampler_2d::call(&x[0], &x[1], 0, 0, false);
    "grid_sampler_2d bicubic" [&[1, 1, 3, 4], &[1, 1, 2, 2]], |x| ops::grid_sampler_2d::call(&x[0], &x[1], 2, 1, true);
    "_grid_sampler_2d_cpu_fallback" [&[1, 1, 3, 4], &[1, 1, 2, 2]], |x| ops::_grid_sampler_2d_cpu_fallback::call(&x[0], &x[1], 0, 2, true);
    "grid_sampler_3d" [&[1, 1, 2, 3, 4], &[1, 1, 1, 2, 3]], |x| ops::grid_sampler_3d::call(&x[0], &x[1], 0, 2, false);
    "affine_grid_generator" [&[2, 2, 3]], |x| ops::affine_grid_generator::call(&x[0], &[2, 1, 2, 3], false);
    "affine_grid_generator volume" [&[1, 3, 4]], |x| ops::affine_grid_generator::call(&x[0], &[1, 1, 2, 2, 3], true);
    "max_unpool2d" [&[1, 1, 2]], |x| ops::max_unpool2d::call(&x[0], &index(&[0, 3], &[1, 1, 2]), &[2, 2]);
    "max_unpool3d" [&[1, 1, 1, 2]], |x| ops::max_unpool3d::call(&x[0], &index(&[0, 7], &[1, 1, 1, 2]), &[2, 2, 2], &[2; 3], &[0; 3]);
    "max_pool1d" [&[2, 2, 5]], |x| ops::max_pool1d::call(&x[0], &[2], &[1], &[0], &[1], false);
    "avg_pool1d" [&[2, 2, 5]], |x| ops::avg_pool1d::call(&x[0], &[2], &[1], &[0], false, true);
    "adaptive_max_pool1d" [&[2, 2, 5]], |x| ops::adaptive_max_pool1d::call(&x[0], &[3]).map(|p| p.0);
    "adaptive_max_pool2d" [IMAGE], |x| ops::adaptive_max_pool2d::call(&x[0], &[3,2]).map(|p| p.0);
    "adaptive_max_pool3d" [&[1, 2, 3, 4, 4]], |x| ops::adaptive_max_pool3d::call(&x[0], &[2,2,3]).map(|p| p.0);
    "max_pool3d" [&[1, 2, 3, 4, 4]], |x| ops::max_pool3d::call(&x[0], &[2], &[1], &[0], &[1], false);
    "avg_pool3d" [&[1, 2, 3, 4, 4]], |x| ops::avg_pool3d::call(&x[0], &[2], &[1], &[0], false, true, None);
    "max_pool2d" [IMAGE], |x| ops::max_pool2d::call(&x[0], &[3, 2], &[1], &[1], &[1], false);
    "avg_pool2d" [IMAGE], |x| {
        ops::avg_pool2d::call(&x[0], &[2], &[1, 2], &[1, 0], true, false, None)
    };
    "adaptive_avg_pool2d" [IMAGE], |x| ops::adaptive_avg_pool2d::call(&x[0], &[3, 2]);
    "adaptive_avg_pool1d" [&[2, 2, 5]], |x| ops::adaptive_avg_pool1d::call(&x[0], &[3]);
    "adaptive_avg_pool3d" [&[1, 2, 3, 4, 4]], |x| ops::adaptive_avg_pool3d::call(&x[0], &[2, 2, 3]);
    "upsample_nearest1d" [&[1, 2, 4]], |x| ops::upsample_nearest1d::call(&x[0], &[6], None);
    "_upsample_nearest_exact1d" [&[1, 2, 4]], |x| ops::_upsample_nearest_exact1d::call(&x[0], &[6], None);
    "upsample_linear1d" [&[1, 2, 4]], |x| ops::upsample_linear1d::call(&x[0], &[6], false, None);
    "upsample_nearest2d" [IMAGE], |x| ops::upsample_nearest2d::call(&x[0], &[5, 3], None, None);
    "_upsample_nearest_exact2d" [IMAGE], |x| ops::_upsample_nearest_exact2d::call(&x[0], &[5, 3], None, None);
    "upsample_bilinear2d" [IMAGE], |x| ops::upsample_bilinear2d::call(&x[0], &[5, 3], false, None, None);
    "_upsample_bilinear2d_aa" [IMAGE], |x| ops::_upsample_bilinear2d_aa::call(&x[0], &[5, 3], false, None, None);
    "upsample_bicubic2d" [IMAGE], |x| ops::upsample_bicubic2d::call(&x[0], &[5, 3], false, None, None);
    "_upsample_bicubic2d_aa" [IMAGE], |x| ops::_upsample_bicubic2d_aa::call(&x[0], &[5, 3], false, None, None);
    "_upsample_lanczos2d_aa" [IMAGE], |x| ops::_upsample_lanczos2d_aa::call(&x[0], &[5, 3], false, None, None);
    "upsample_nearest3d" [&[1, 2, 3, 3, 4]], |x| ops::upsample_nearest3d::call(&x[0], &[4, 2, 5], None, None, None);
    "_upsample_nearest_exact3d" [&[1, 2, 3, 3, 4]], |x| ops::_upsample_nearest_exact3d::call(&x[0], &[4, 2, 5], None, None, None);
    "upsample_trilinear3d" [&[1, 2, 3, 3, 4]], |x| ops::upsample_trilinear3d::call(&x[0], &[4, 2, 5], false, None, None, None);
};

pub(super) const NOT_CHECKED: &[&str] = &[
    // CUDA-only. The native_convolutions GPU suite runs the ATen calls on NVIDIA.
    "ConvDepthwise2DBackward0",
    "ConvDepthwise3DBackward0",
];

const REARRANGEMENTS: &[Case] = cases! {
    "pixel_shuffle" [&[1, 4, 2, 2]], |x| ops::pixel_shuffle::call(&x[0], 2);
    "pixel_unshuffle" [&[1, 2, 4, 2]], |x| ops::pixel_unshuffle::call(&x[0], 2);
    "channel_shuffle" [&[1, 6, 2]], |x| ops::channel_shuffle::call(&x[0], 2);
    "conv_tbc" [&[4, 2, 2], &[3, 2, 3], &[3]], |x| ops::conv_tbc::call(&x[0], &x[1], &x[2], 1);
};
const NATIVE: &[Case] = cases! {
    "_slow_conv2d_forward" [&[1, 1, 3, 3], &[2, 1, 2, 2], &[2]], |x| {
        ops::_slow_conv2d_forward::call(&x[0], &x[1], &[2,2], Some(&x[2]), &[1,1], &[0,0])
    };
    "slow_conv3d_forward" [&[1, 1, 2, 3, 2], &[1, 1, 2, 2, 2], &[1]], |x| {
        ops::slow_conv3d_forward::call(&x[0], &x[1], &[2;3], Some(&x[2]), &[1;3], &[0;3])
    };
    "slow_conv_dilated2d" [&[1, 1, 3, 3], &[1, 1, 2, 2], &[1]], |x| {
        ops::slow_conv_dilated2d::call(&x[0], &x[1], &[2;2], Some(&x[2]), &[1;2], &[0;2], &[2;2])
    };
    "slow_conv_dilated3d" [&[1, 1, 3, 2, 2], &[1, 1, 2, 2, 2], &[1]], |x| {
        ops::slow_conv_dilated3d::call(&x[0], &x[1], &[2;3], Some(&x[2]), &[1;3], &[0;3], &[2,1,1])
    };
    "slow_conv_transpose2d" [&[1, 1, 2, 2], &[1, 2, 2, 2], &[2]], |x| {
        ops::slow_conv_transpose2d::call(&x[0], &x[1], &[2;2], Some(&x[2]), &[2;2], &[0;2], &[1;2], &[1;2])
    };
    "slow_conv_transpose3d" [&[1, 1, 2, 2, 2], &[1, 1, 2, 2, 2], &[1]], |x| {
        ops::slow_conv_transpose3d::call(&x[0], &x[1], &[2;3], Some(&x[2]), &[1;3], &[0;3], &[0;3], &[1;3])
    };
};
tests! { images IMAGES, rearrangements REARRANGEMENTS, native_convolutions NATIVE }

// These names have no CPU dispatch. Check that fact with actual calls, then
// run finite differences on CUDA when available. The separate vendor_convolutions
// family compares all five nodes to PyTorch CUDA, including the second pass.
const CUDA_GRIDS_AND_CONVOLUTIONS: &[Case] = cases! {
    "cudnn_convolution" [&[1,1,3,3], &[1,1,2,2]], |x| {
        ops::cudnn_convolution::call(&x[0],&x[1],&[0,0],&[1,1],&[1,1],1,false,true,false)
    };
    "cudnn_convolution_transpose" [&[1,1,2,2], &[1,1,2,2]], |x| {
        ops::cudnn_convolution_transpose::call(&x[0],&x[1],&[0,0],&[0,0],&[1,1],&[1,1],1,false,true,false)
    };
    "cudnn_affine_grid_generator" [&[1,2,3]], |x| {
        ops::cudnn_affine_grid_generator::call(&x[0],1,1,2,3)
    };
    "cudnn_grid_sampler" [&[1,1,3,3], &[1,1,2,2]], |x| {
        ops::cudnn_grid_sampler::call(&x[0],&x[1])
    };
    "cudnn_grid_sampler_backward" [&[1,1,3,3], &[1,1,2,2], &[1,1,1,2]], |x| {
        let (a,b)=ops::cudnn_grid_sampler_backward::call(&x[0],&x[1],&x[2])?;
        ops::cat::call(&[a.reshape([-1]),b.reshape([-1])],0)
    };
};

pub(crate) fn cuda_nodes(checked: &mut BTreeSet<&'static str>) -> BTreeSet<&'static str> {
    use torch2rust_c10::{DeviceType, ErrorKind};
    use torch2rust_gpu::cuda;
    register();
    torch2rust_gpu::register();
    let available = cuda::is_available();
    let mut unavailable = BTreeSet::new();
    for case in CUDA_GRIDS_AND_CONVOLUTIONS {
        let inputs: Vec<_> = case
            .shapes
            .iter()
            .enumerate()
            .map(|(seed, shape)| (numbers(shape.iter().product(), seed), shape.to_vec()))
            .collect();
        let leaves: Vec<_> = inputs.iter().map(|(v, s)| leaf(v, s)).collect();
        let error = (case.f)(&leaves).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::NotImplemented);
        assert!(error.message().contains(&format!("'aten::{}'", case.name)));
        if !available {
            unavailable.insert(case.name);
            continue;
        }
        let f = |xs: &[Tensor]| {
            let args: Vec<_> = xs.iter().map(|x| x.to(cuda::CUDA)).collect();
            (case.f)(&args).map(|out| out.to(DeviceType::CPU))
        };
        gradcheck(case.name, &f, &inputs);
        collect_nodes(&f(&leaves).unwrap(), checked);
    }
    if !available {
        println!("skipped CUDA finite differences for {unavailable:?}: no CUDA device");
    }
    unavailable
}

const BACKEND_CASES: &[Case] = cases! {
    "_nnpack_spatial_convolution" [&[1,1,3,3], &[1,1,2,2], &[1]], |x| {
        ops::_nnpack_spatial_convolution::call(&x[0],&x[1],Some(&x[2]),&[0,0],&[1,1])
    };
    "mkldnn_convolution" [&[1,1,3,3], &[1,1,2,2], &[1]], |x| {
        ops::mkldnn_convolution::call(&x[0],&x[1],Some(&x[2]),&[0,0],&[1,1],&[1,1],1)
    };
    "_mps_convolution" [&[1,1,3,3], &[1,1,2,2]], |x| {
        ops::_mps_convolution::call(&x[0],&x[1],None,&[0,0],&[1,1],&[1,1],1)
    };
    "_mps_convolution_transpose" [&[1,1,2,2], &[1,1,2,2]], |x| {
        ops::_mps_convolution_transpose::call(&x[0],&x[1],&[0,0],&[0,0],&[1,1],&[1,1],1)
    };
    "mps_convolution_backward" [&[1,1,3,3], &[1,1,2,2], &[1,1,2,2]], |x| {
        let (dx,dw,_)=ops::mps_convolution_backward::call(&x[0],&x[1],&x[2],&[0,0],&[1,1],&[1,1],1,[true,true,false])?;
        ops::cat::call(&[dx.unwrap().reshape([-1]),dw.unwrap().reshape([-1])],0)
    };
};

/// NNPACK and Metal cannot use the float64 inputs of the general checker.
/// Each output is affine in a single argument. Integer inputs and unit
/// perturbations give exact differences in float32 for these small sums.
pub(crate) fn backend_nodes(checked: &mut BTreeSet<&'static str>) -> BTreeSet<&'static str> {
    use torch2rust_c10::{DeviceType, ErrorKind};
    let mut unavailable = BTreeSet::new();
    for case in BACKEND_CASES {
        let mps = case.name.contains("mps_convolution");
        let device = if mps && torch2rust_gpu::mps::is_available() {
            DeviceType::MPS
        } else {
            DeviceType::CPU
        };
        let make = |change: Option<(usize, usize, f32)>| {
            case.shapes
                .iter()
                .enumerate()
                .map(|(i, &shape)| {
                    let n = shape.iter().product::<i64>();
                    let mut values: Vec<_> = (0..n).map(|j| j as f32 - 2.).collect();
                    if let Some((arg, j, step)) = change
                        && arg == i
                    {
                        values[j] += step;
                    }
                    Tensor::from_slice(&values, shape).to(device).requires_grad_()
                })
                .collect::<Vec<_>>()
        };
        let leaves = make(None);
        let output = (case.f)(&leaves);
        if mps && device == DeviceType::CPU {
            let error = output.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::NotImplemented);
            assert!(error.message().contains(case.name));
            println!("skipped Metal differences for {}: no MPS device", case.name);
            unavailable.insert(case.name);
            continue;
        }
        if case.name == "mkldnn_convolution" && cfg!(target_os = "macos") {
            let error = output.unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Runtime);
            assert!(error.message().contains("not compiled with MKLDNN support"));
            unavailable.insert(case.name);
            continue;
        }
        let output = output.unwrap();
        collect_nodes(&output, checked);
        let grads = torch2rust_autograd::try_grad(&[output.sum()], &leaves).unwrap();
        assert_eq!(grads.len(), leaves.len());
        for (i, grad) in grads.iter().enumerate() {
            for (j, actual) in grad.to_vec::<f32>().into_iter().enumerate() {
                let at =
                    |step| (case.f)(&make(Some((i, j, step)))).unwrap().sum().to_vec::<f32>()[0];
                assert_eq!(
                    actual,
                    (at(1.) - at(-1.)) * 0.5,
                    "{} argument {i} element {j}",
                    case.name
                );
            }
        }
    }
    unavailable
}
