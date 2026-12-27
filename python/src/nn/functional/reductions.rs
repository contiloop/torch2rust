// SPDX-License-Identifier: BSD-3-Clause

macro_rules! softmaxes {
    ($($name:ident: $function:ident;)*) => { $(
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let input = r.tensor(0)?;
            let dim: Option<i64> = r.get(1)?;
            let opts = SoftmaxOpts { dtype: r.get::<Option<ScalarType>>(3)? };
            r.call(|| functional::$function(&input, dim, opts))
        }
    )* };
}

softmaxes! {
    softmin: try_softmin_opts;
    softmax: try_softmax_opts;
    log_softmax: try_log_softmax_opts;
}

fn reductions_bindings() -> Vec<&'static Binding> {
    vec![
        binding!(
            Torch,
            c"softmax",
            [
                "softmax(Tensor input, int64_t? dim=None, int64_t _stacklevel=3, ScalarType? dtype=None)"
            ],
            softmax,
            "`exp(x) / sum(exp(x))` along the dimension `dim`."
        ),
        binding!(
            Torch,
            c"log_softmax",
            [
                "log_softmax(Tensor input, int64_t? dim=None, int64_t _stacklevel=3, ScalarType? dtype=None)"
            ],
            log_softmax,
            "The logarithm of `softmax`, which is more accurate than two calls."
        ),
    ]
}
