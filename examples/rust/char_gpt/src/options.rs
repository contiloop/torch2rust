// SPDX-License-Identifier: BSD-3-Clause

//! The options of the command line.

use std::error::Error;
use std::path::PathBuf;
use torch2rust as torch;

const USAGE: &str = "\
Usage: char_gpt [options]

  --device <name>    where to compute: cpu, mps or cuda (default: cpu)
  --steps <number>   how many batches to train with (default: 2000)
  --seed <number>    the seed of the random numbers (default: 0)
  --length <number>  how many characters to write at the end (default: 500)
  --data <file>      the text to learn from (default: data/tinyshakespeare.txt)
  --load <file>      start with the parameters in this file
  --save <file>      save the parameters at the end
  --help             show this text";

pub struct Options {
    pub device: torch::Device,
    pub steps: usize,
    pub seed: u64,
    pub length: usize,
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
            "--steps" => self.steps = value.parse()?,
            "--seed" => self.seed = value.parse()?,
            "--length" => self.length = value.parse()?,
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
            steps: 2000,
            seed: 0,
            length: 500,
            data: "data/tinyshakespeare.txt".into(),
            load: None,
            save: None,
        }
    }
}
