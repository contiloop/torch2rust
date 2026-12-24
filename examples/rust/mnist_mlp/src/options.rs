// SPDX-License-Identifier: BSD-3-Clause

//! The options of the command line.

use std::error::Error;
use std::path::PathBuf;
use torch2rust as torch;

const USAGE: &str = "\
Usage: cargo run --release -p <example> -- [options]

  --device <name>    where to compute: cpu, mps or cuda (default: cpu)
  --epochs <number>  how often to train with all images (default: 3)
  --seed <number>    the seed of the random numbers (default: 0)
  --workers <number> threads that load the images (default: 0, the main thread does it)
  --data <folder>    the folder with the files of MNIST (default: data/mnist)
  --load <file>      start with the parameters in this file
  --save <file>      save the parameters at the end
  --help             show this text";

pub struct Options {
    pub device: torch::Device,
    pub epochs: usize,
    pub seed: u64,
    pub workers: usize,
    pub data: PathBuf,
    pub load: Option<PathBuf>,
    pub save: Option<PathBuf>,
}

impl Options {
    /// Reads the command line, and ends the program if it is wrong.
    pub fn parse() -> Options {
        let mut options = Options::default();
        let mut arguments = std::env::args().skip(1);
        while let Some(name) = arguments.next() {
            if name == "--help" {
                println!("{USAGE}");
                std::process::exit(0);
            }
            let value = arguments.next().unwrap_or_default();
            if let Err(error) = options.set(&name, &value) {
                eprintln!("{}: {error}\n\n{USAGE}", format!("{name} {value}").trim_end());
                std::process::exit(2);
            }
        }
        options
    }

    fn set(&mut self, name: &str, value: &str) -> Result<(), Box<dyn Error>> {
        if value.is_empty() {
            return Err("the value is missing".into());
        }
        match name {
            "--device" => self.device = value.parse()?,
            "--epochs" => self.epochs = value.parse()?,
            "--seed" => self.seed = value.parse()?,
            "--workers" => self.workers = value.parse()?,
            "--data" => self.data = value.into(),
            "--load" => self.load = Some(value.into()),
            "--save" => self.save = Some(value.into()),
            _ => return Err("there is no such option".into()),
        }
        Ok(())
    }
}

impl Default for Options {
    fn default() -> Options {
        Options {
            device: torch::device("cpu"),
            epochs: 3,
            seed: 0,
            workers: 0,
            data: "data/mnist".into(),
            load: None,
            save: None,
        }
    }
}
