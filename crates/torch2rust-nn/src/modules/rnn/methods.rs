// SPDX-License-Identifier: BSD-3-Clause

use super::*;
use torch2rust_c10::{torch_check, torch_check_value};

/// The bound for all parameters, including parameters registered by subclasses.
#[doc(hidden)]
pub fn recurrent_bound(hidden_size: i64) -> f64 {
    if hidden_size > 0 { 1.0 / (hidden_size as f64).sqrt() } else { 0.0 }
}

pub fn try_apply_permutation(tensor: &Tensor, permutation: &Tensor, dim: i64) -> Result<Tensor> {
    tensor.try_index_select(dim, permutation)
}

pub fn apply_permutation(tensor: &Tensor, permutation: &Tensor, dim: i64) -> Tensor {
    try_apply_permutation(tensor, permutation, dim).unwrap_or_else(|e| panic!("{e}"))
}

impl RecurrentBase {
    /// Build the parameters of RNNBase before a subclass calls reset_parameters.
    pub fn try_uninit_opts(
        mode: &str,
        input_size: i64,
        hidden_size: i64,
        opts: LSTMOpts,
    ) -> Result<Self> {
        torch_check_value!(
            matches!(mode, "RNN_TANH" | "RNN_RELU" | "GRU" | "LSTM"),
            "Unrecognized RNN mode: {mode}"
        );
        let mut base = Self {
            input_size,
            hidden_size,
            num_layers: opts.num_layers,
            bias: opts.bias,
            batch_first: opts.batch_first,
            dropout: opts.dropout,
            bidirectional: opts.bidirectional,
            proj_size: opts.proj_size,
            training: Training::default(),
            weights: RecurrentWeights(Vec::new()),
        };
        base.allocate(mode_of(mode), opts.device, opts.dtype)?;
        Ok(base)
    }

    pub fn try_reset_parameters(&self) -> Result<()> {
        let b = recurrent_bound(self.hidden_size);
        let mut seen = std::collections::HashSet::new();
        for (_, p) in self.weights.0.iter().flatten() {
            if seen.insert(std::sync::Arc::as_ptr(p.as_impl())) {
                init::try_uniform__opts(p, init::UniformOpts { a: -b, b, generator: None })?;
            }
        }
        Ok(())
    }

    pub fn reset_parameters(&self) {
        self.try_reset_parameters().unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_check_input(&self, input: &Tensor, batch_sizes: Option<&Tensor>) -> Result<()> {
        let dtype = input.dtype().name();
        let weight = self
            .weights
            .0
            .first()
            .and_then(|g| g.first())
            .ok_or_else(|| {
                torch2rust_c10::torch_error!(Runtime, "incorrect number of RNN parameters")
            })?
            .1
            .dtype()
            .name();
        torch_check_value!(
            dtype == weight,
            "RNN input dtype (torch.{dtype}) does not match weight dtype (torch.{weight}). Convert input: input.to(torch.{weight}), or convert model: model.to(torch.{dtype})"
        );
        let dim = if batch_sizes.is_some() { 2 } else { 3 };
        torch_check!(input.dim() == dim, "input must have {dim} dimensions, got {}", input.dim());
        let width = input.try_size(-1)?;
        torch_check!(
            width == self.input_size,
            "input.size(-1) must be equal to input_size. Expected {}, got {width}",
            self.input_size
        );
        Ok(())
    }

    pub fn check_input(&self, input: &Tensor, batch_sizes: Option<&Tensor>) {
        self.try_check_input(input, batch_sizes).unwrap_or_else(|e| panic!("{e}"))
    }

    fn expected_size(
        &self,
        input: &Tensor,
        batch_sizes: Option<&Tensor>,
        width: i64,
    ) -> Result<[i64; 3]> {
        let batch = match batch_sizes {
            Some(sizes) => ops::select::call(sizes, 0, 0)?.try_item()?.to::<i64>()?,
            None => input.try_size(if self.batch_first { 0 } else { 1 })?,
        };
        Ok([self.num_layers * self.directions(), batch, width])
    }

    pub fn try_get_expected_hidden_size(
        &self,
        input: &Tensor,
        batch_sizes: Option<&Tensor>,
    ) -> Result<[i64; 3]> {
        self.expected_size(input, batch_sizes, self.output_size())
    }
    pub fn get_expected_hidden_size(
        &self,
        input: &Tensor,
        batch_sizes: Option<&Tensor>,
    ) -> [i64; 3] {
        self.try_get_expected_hidden_size(input, batch_sizes).unwrap_or_else(|e| panic!("{e}"))
    }

    pub fn try_get_expected_cell_size(
        &self,
        input: &Tensor,
        batch_sizes: Option<&Tensor>,
    ) -> Result<[i64; 3]> {
        self.expected_size(input, batch_sizes, self.hidden_size)
    }
    pub fn get_expected_cell_size(&self, input: &Tensor, batch_sizes: Option<&Tensor>) -> [i64; 3] {
        self.try_get_expected_cell_size(input, batch_sizes).unwrap_or_else(|e| panic!("{e}"))
    }

    pub(crate) fn check_state(
        hx: &Tensor,
        [layers, batch, size]: [i64; 3],
        label: &str,
    ) -> Result<()> {
        let shape = hx.shape();
        torch_check!(
            shape[..] == [layers, batch, size],
            "Expected hidden{label} size ({layers}, {batch}, {size}), got {:?}",
            &shape[..]
        );
        Ok(())
    }
    pub fn try_check_hidden_size(&self, hx: &Tensor, expected: [i64; 3]) -> Result<()> {
        Self::check_state(hx, expected, "")
    }
    pub fn check_hidden_size(&self, hx: &Tensor, expected: [i64; 3]) {
        self.try_check_hidden_size(hx, expected).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_check_forward_args(
        &self,
        input: &Tensor,
        hidden: &Tensor,
        batch_sizes: Option<&Tensor>,
    ) -> Result<()> {
        self.try_check_input(input, batch_sizes)?;
        self.try_check_hidden_size(hidden, self.try_get_expected_hidden_size(input, batch_sizes)?)
    }
    pub fn check_forward_args(
        &self,
        input: &Tensor,
        hidden: &Tensor,
        batch_sizes: Option<&Tensor>,
    ) {
        self.try_check_forward_args(input, hidden, batch_sizes).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_permute_hidden(&self, hx: &Tensor, permutation: Option<&Tensor>) -> Result<Tensor> {
        match permutation {
            None => Ok(hx.shallow_clone()),
            Some(idx) => try_apply_permutation(hx, idx, 1),
        }
    }
    pub fn permute_hidden(&self, hx: &Tensor, permutation: Option<&Tensor>) -> Tensor {
        self.try_permute_hidden(hx, permutation).unwrap_or_else(|e| panic!("{e}"))
    }
}

impl LSTM {
    pub fn try_check_forward_args(
        &self,
        input: &Tensor,
        hidden: (&Tensor, &Tensor),
        batch_sizes: Option<&Tensor>,
    ) -> Result<()> {
        self.try_check_input(input, batch_sizes)?;
        RecurrentBase::check_state(
            hidden.0,
            self.try_get_expected_hidden_size(input, batch_sizes)?,
            "[0]",
        )?;
        RecurrentBase::check_state(
            hidden.1,
            self.try_get_expected_cell_size(input, batch_sizes)?,
            "[1]",
        )
    }
    pub fn check_forward_args(
        &self,
        input: &Tensor,
        hidden: (&Tensor, &Tensor),
        batch_sizes: Option<&Tensor>,
    ) {
        self.try_check_forward_args(input, hidden, batch_sizes).unwrap_or_else(|e| panic!("{e}"))
    }
    pub fn try_permute_hidden(
        &self,
        hx: (&Tensor, &Tensor),
        permutation: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        Ok((
            self.base.try_permute_hidden(hx.0, permutation)?,
            self.base.try_permute_hidden(hx.1, permutation)?,
        ))
    }
    pub fn permute_hidden(
        &self,
        hx: (&Tensor, &Tensor),
        permutation: Option<&Tensor>,
    ) -> (Tensor, Tensor) {
        self.try_permute_hidden(hx, permutation).unwrap_or_else(|e| panic!("{e}"))
    }
}
