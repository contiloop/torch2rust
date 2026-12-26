// SPDX-License-Identifier: BSD-3-Clause

/// Says that the rule for the dimension of `softmax` is an old one.
pub fn warn_about_implicit_dim(py: Python<'_>, name: &str) -> PyResult<()> {
    warn(
        py,
        &format!(
            "Implicit dimension choice for {name} has been deprecated. Change the call to include dim=X as \
             an argument."
        ),
    )
}

macro_rules! softmaxes {
    ($($name:ident: $function:ident;)*) => { $(
        fn $name<'py>(r: &PythonArgs<'_, 'py>) -> PyResult<Object<'py>> {
            let input = r.tensor(0)?;
            let dim: Option<i64> = r.get(1)?;
            if dim.is_none() {
                warn_about_implicit_dim(r.py(), stringify!($name))?;
            }
            let opts = SoftmaxOpts { dtype: r.get::<Option<ScalarType>>(3)? };
            r.call(|| functional::$function(&input, dim, opts))
        }
    )* };
}

softmaxes! {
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
