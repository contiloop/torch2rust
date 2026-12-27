// SPDX-License-Identifier: BSD-3-Clause

use super::*;

fields! { Bilinear { in1_features, in2_features, out_features, weight, bias } }
reset! { Bilinear }

fn construct<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
    let (a, b, out, opts) = (r.get(0)?, r.get(1)?, r.get(2)?, Options::read(r, 3)?);
    finish_and_reset(r, move || nn::Bilinear::try_uninit_opts(a, b, out, opts))
}

pub(super) fn register(file: &File<'_, '_>, module: &Bound<'_, PyType>) -> PyResult<()> {
    let methods = with_reset!(
        nn::Bilinear,
        vec![
            init!(
                "int64_t in1_features, int64_t in2_features, int64_t out_features",
                nn::BilinearOpts,
                construct
            ),
            binding!(
                Class,
                c"forward",
                ["forward(Tensor input1, Tensor input2)"],
                forward_loss::<nn::Bilinear>
            ),
            binding!(Class, c"extra_repr", ["extra_repr()"], extra_repr::<nn::Bilinear>),
        ]
    );
    file.add("Bilinear", module, "Applies a bilinear transformation to two inputs.", methods)?;
    Ok(())
}
