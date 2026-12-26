// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   ported  aten/src/ATen/native/SobolEngineOps.cpp

//! Core tensor operations for `torch.quasirandom.SobolEngine`.

use crate::native::sobol_engine_ops_utils::{
    INITSOBOLSTATE, MAXBIT, MAXDIM, POLY, RECIPD, bit_length, bitsubseq, rightmost_zero,
};
use crate::{Tensor, ops};
use torch2rust_c10::{MemoryFormat, Result, Scalar, ScalarType, torch_check, torch_check_not_implemented};

fn cdot_pow2(bmat: &Tensor) -> Result<Tensor> {
    let n = bmat.size(-1);
    let inter = ops::arange_start_step::call(
        Scalar::Long(n - 1),
        Scalar::Long(-1),
        Scalar::Long(-1),
        Some(bmat.dtype()),
        None,
        Some(bmat.device()),
        None,
    )?;
    let inter = ops::pow_scalar::call(Scalar::Long(2), &inter)?;
    let inter = ops::expand::call(&inter, &bmat.sizes(), false)?;
    ops::sum_dim_intlist::call(&ops::mul::call(&inter, bmat)?, Some(&[-1]), false, None)
}

pub fn _sobol_engine_draw(
    quasi: &Tensor,
    n: i64,
    sobolstate: &Tensor,
    dimension: i64,
    mut num_generated: i64,
    dtype: Option<ScalarType>,
) -> Result<(Tensor, Tensor)> {
    torch_check!(sobolstate.dtype() == ScalarType::Long, "sobolstate needs to be of type Long");
    torch_check!(quasi.dtype() == ScalarType::Long, "quasi needs to be of type Long");
    let result_dtype = dtype.unwrap_or(ScalarType::Float);
    torch_check_not_implemented!(
        matches!(result_dtype, ScalarType::Float | ScalarType::Double),
        "\"_sobol_engine_draw\" not implemented for '{result_dtype}'"
    );
    let dim = dimension as usize;
    let n_usize = usize::try_from(n).unwrap_or(0);
    let wquasi = ops::clone::call(quasi, Some(MemoryFormat::Contiguous))?;
    let sobol_contig = ops::clone::call(sobolstate, Some(MemoryFormat::Contiguous))?;
    let sobol_cols = sobol_contig.size(1) as usize;
    let sobol_data = sobol_contig.try_with_data::<i64, _>(|s| s.to_vec())?;
    let mut wquasi_data = wquasi.try_with_data::<i64, _>(|s| s.to_vec())?;

    let result = ops::empty::call(
        &[n, dimension],
        Some(result_dtype),
        None,
        Some(sobolstate.device()),
        None,
        None,
    )?;

    if result_dtype == ScalarType::Float {
        result.try_with_data_mut::<f32, _>(|out| {
            for i in 0..n_usize {
                let l = rightmost_zero(num_generated);
                num_generated += 1;
                for j in 0..dim {
                    wquasi_data[j] ^= sobol_data[j * sobol_cols + l];
                    out[i * dim + j] = wquasi_data[j] as f32;
                }
            }
        })?;
    } else {
        result.try_with_data_mut::<f64, _>(|out| {
            for i in 0..n_usize {
                let l = rightmost_zero(num_generated);
                num_generated += 1;
                for j in 0..dim {
                    wquasi_data[j] ^= sobol_data[j * sobol_cols + l];
                    out[i * dim + j] = wquasi_data[j] as f64;
                }
            }
        })?;
    }
    wquasi.try_with_data_mut::<i64, _>(|dst| dst.copy_from_slice(&wquasi_data))?;
    ops::mul__scalar::call(&result, Scalar::Double(RECIPD))?;
    Ok((result, wquasi))
}

pub fn _sobol_engine_ff_(
    quasi: &Tensor,
    n: i64,
    sobolstate: &Tensor,
    dimension: i64,
    mut num_generated: i64,
) -> Result<Tensor> {
    torch_check!(sobolstate.dtype() == ScalarType::Long, "sobolstate needs to be of type Long");
    torch_check!(quasi.dtype() == ScalarType::Long, "quasi needs to be of type Long");
    let dim = dimension as usize;
    let n_usize = usize::try_from(n).unwrap_or(0);
    let sobol_contig = ops::clone::call(sobolstate, Some(MemoryFormat::Contiguous))?;
    let sobol_cols = sobol_contig.size(1) as usize;
    let sobol_data = sobol_contig.try_with_data::<i64, _>(|s| s.to_vec())?;
    let tmp = ops::clone::call(quasi, Some(MemoryFormat::Contiguous))?;
    tmp.try_with_data_mut::<i64, _>(|q| {
        for _ in 0..n_usize {
            let l = rightmost_zero(num_generated);
            num_generated += 1;
            for j in 0..dim {
                q[j] ^= sobol_data[j * sobol_cols + l];
            }
        }
    })?;
    ops::copy_::call(quasi, &tmp, false)?;
    Ok(quasi.shallow_clone())
}

pub fn _sobol_engine_scramble_(
    sobolstate: &Tensor,
    ltm: &Tensor,
    dimension: i64,
) -> Result<Tensor> {
    torch_check!(sobolstate.dtype() == ScalarType::Long, "sobolstate needs to be of type Long");
    let dim = dimension as usize;
    let diag_true = ops::clone::call(ltm, Some(MemoryFormat::Contiguous))?;
    let diag = ops::diagonal::call(&diag_true, 0, -2, -1)?;
    ops::fill__scalar::call(&diag, Scalar::Long(1))?;
    let ltm_dots = cdot_pow2(&diag_true)?;
    let ltm_contig = ops::clone::call(&ltm_dots, Some(MemoryFormat::Contiguous))?;
    let ltm_cols = ltm_contig.size(1) as usize;
    let ltm_data = ltm_contig.try_with_data::<i64, _>(|s| s.to_vec())?;

    let tmp = ops::clone::call(sobolstate, Some(MemoryFormat::Contiguous))?;
    let ss_cols = tmp.size(1) as usize;
    tmp.try_with_data_mut::<i64, _>(|ss| {
        for d in 0..dim {
            for j in 0..MAXBIT {
                let vdj = ss[d * ss_cols + j];
                let mut l = 1_i64;
                let mut t2 = 0_i64;
                for p in (0..MAXBIT).rev() {
                    let lsmdp = ltm_data[d * ltm_cols + p];
                    let mut t1 = 0_i64;
                    for k in 0..MAXBIT {
                        t1 += bitsubseq(lsmdp, k, 1) * bitsubseq(vdj, k, 1);
                    }
                    t1 %= 2;
                    t2 += t1 * l;
                    l <<= 1;
                }
                ss[d * ss_cols + j] = t2;
            }
        }
    })?;
    ops::copy_::call(sobolstate, &tmp, false)?;
    Ok(sobolstate.shallow_clone())
}

pub fn _sobol_engine_initialize_state_(sobolstate: &Tensor, dimension: i64) -> Result<Tensor> {
    torch_check!(sobolstate.dtype() == ScalarType::Long, "sobolstate needs to be of type Long");
    let dim = dimension as usize;
    torch_check!(dim <= MAXDIM, "dimension {dim} exceeds MAXDIM {MAXDIM}");
    let tmp = ops::clone::call(sobolstate, Some(MemoryFormat::Contiguous))?;
    let ss_cols = tmp.size(1) as usize;
    tmp.try_with_data_mut::<i64, _>(|ss| {
        for m in 0..MAXBIT {
            ss[m] = 1;
        }
        for d in 1..dim {
            let p = i64::from(POLY[d]);
            let m = bit_length(p) - 1;
            for i in 0..m {
                ss[d * ss_cols + i] = i64::from(INITSOBOLSTATE[d][i]);
            }
            for j in m..MAXBIT {
                let mut newv = ss[d * ss_cols + (j - m)];
                let mut pow2 = 1_i64;
                for k in 0..m {
                    pow2 <<= 1;
                    if ((p >> (m - 1 - k)) & 1) != 0 {
                        newv ^= pow2 * ss[d * ss_cols + (j - k - 1)];
                    }
                }
                ss[d * ss_cols + j] = newv;
            }
        }
    })?;
    let pow2s = ops::pow_scalar::call(
        Scalar::Long(2),
        &ops::arange_start_step::call(
            Scalar::Long((MAXBIT - 1) as i64),
            Scalar::Long(-1),
            Scalar::Long(-1),
            Some(sobolstate.dtype()),
            None,
            Some(sobolstate.device()),
            None,
        )?,
    )?;
    ops::mul_::call(&tmp, &pow2s)?;
    ops::copy_::call(sobolstate, &tmp, false)?;
    Ok(sobolstate.shallow_clone())
}
