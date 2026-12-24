// SPDX-License-Identifier: BSD-3-Clause

//! Reads the files of MNIST.

use std::path::Path;
use torch::utils::data::TensorDataset;
use torch::{Error, ErrorKind, Result, Tensor};
use torch2rust as torch;

/// The images as rows of 784 numbers from 0 to 1, and the digits on them. `part` is `train` or `t10k`,
/// which has the images for tests.
pub fn read(folder: &Path, part: &str) -> Result<TensorDataset<2>> {
    let images = read_idx(&folder.join(format!("{part}-images-idx3-ubyte")))?;
    let labels = read_idx(&folder.join(format!("{part}-labels-idx1-ubyte")))?;
    let images = images.reshape([-1, 28 * 28]).to(torch::float32) / 255;
    TensorDataset::try_new([images, labels.to(torch::int64)])
}

/// Reads a file in the format IDX: two zeros, the type of the elements, the number of dimensions, the
/// size of each as four bytes, and then the elements.
fn read_idx(path: &Path) -> Result<Tensor> {
    let bytes = std::fs::read(path).map_err(|error| {
        let message = format!("cannot read {}: {error}; run `cargo xtask data`", path.display());
        Error::from(error).with_message(message)
    })?;
    let parts = || {
        // The type 8 stands for bytes.
        let ([0, 0, 8, num_dims], rest) = bytes.split_first_chunk()? else { return None };
        rest.split_at_checked(4 * usize::from(*num_dims))
    };
    let (sizes, elements) = parts().ok_or_else(|| {
        Error::new(ErrorKind::Value, format!("{} is no IDX file with bytes", path.display()))
    })?;
    let sizes = sizes.as_chunks().0.iter().map(|size| u32::from_be_bytes(*size).into());
    Tensor::try_from_slice(elements, sizes.collect::<Vec<i64>>())
}
