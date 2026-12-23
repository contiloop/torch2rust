// SPDX-License-Identifier: BSD-3-Clause

//! Downloads the example datasets into `data/`.

use crate::util::{root, run as sh};
use sha2::{Digest, Sha256};
use std::io::Read;

struct File {
    url: &'static str,
    path: &'static str,
    /// SHA-256 of the file as downloaded.
    sha256: &'static str,
}

const FILES: &[File] = &[
    File {
        url: "https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz",
        path: "mnist/train-images-idx3-ubyte",
        sha256: "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609",
    },
    File {
        url: "https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz",
        path: "mnist/train-labels-idx1-ubyte",
        sha256: "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c",
    },
    File {
        url: "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz",
        path: "mnist/t10k-images-idx3-ubyte",
        sha256: "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    },
    File {
        url: "https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz",
        path: "mnist/t10k-labels-idx1-ubyte",
        sha256: "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
    },
    File {
        url: "https://raw.githubusercontent.com/karpathy/char-rnn/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt",
        path: "tinyshakespeare.txt",
        sha256: "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
    },
];

pub fn run() -> Result<(), String> {
    let data = root().join("data");
    std::fs::create_dir_all(data.join("mnist")).map_err(|e| e.to_string())?;
    for file in FILES {
        let target = data.join(file.path);
        if target.exists() {
            continue;
        }
        let partial = data.join("download.part");
        sh("curl", &["-fsSL", "--retry", "3", "-o", &partial.to_string_lossy(), file.url])?;
        let bytes = std::fs::read(&partial).map_err(|e| e.to_string())?;
        std::fs::remove_file(&partial).map_err(|e| e.to_string())?;
        let digest = format!("{:x}", Sha256::digest(&bytes));
        if digest != file.sha256 {
            return Err(format!("{} has SHA-256 {digest}, expected {}", file.url, file.sha256));
        }
        let mut content = Vec::new();
        if file.url.ends_with(".gz") {
            flate2::read::GzDecoder::new(&bytes[..])
                .read_to_end(&mut content)
                .map_err(|e| format!("{}: {e}", file.url))?;
        } else {
            content = bytes;
        }
        std::fs::write(&target, content).map_err(|e| e.to_string())?;
        println!("{}", target.display());
    }
    Ok(())
}
