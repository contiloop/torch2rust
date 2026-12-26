// SPDX-License-Identifier: BSD-3-Clause

//! A synchronous marker for a backend with a single queue.
//! Timing measures elapsed wall time between completed submissions, including host work.

use std::time::Instant;
use torch2rust_c10::{Device, Result, torch_check};

#[derive(Debug)]
pub struct Event {
    timing: bool,
    completed: Option<(Device, Instant)>,
}

impl Event {
    pub fn new(enable_timing: bool) -> Self {
        Self { timing: enable_timing, completed: None }
    }

    pub fn try_record(&mut self, device: Device) -> Result<()> {
        torch_check!(
            self.completed.is_none_or(|(d, _)| d == device),
            "event recorded on a different device"
        );
        crate::stream::queue(device)?.synchronize()?;
        self.completed = Some((device, Instant::now()));
        Ok(())
    }

    pub fn record(&mut self, device: Device) {
        self.try_record(device).unwrap_or_else(|error| panic!("{error}"));
    }

    pub fn query(&self) -> bool {
        self.completed.is_some()
    }

    /// Recording is synchronous, so there is no outstanding work to wait for.
    pub fn synchronize(&self) {}

    pub fn wait(&self) {
        self.synchronize();
    }

    pub fn try_elapsed_time(&self, end: &Self) -> Result<f64> {
        torch_check!(self.timing && end.timing, "Both events must have timing enabled");
        let (Some((a, start)), Some((b, finish))) = (self.completed, end.completed) else {
            return Err(torch2rust_c10::torch_error!(Runtime, "Both events must be recorded"));
        };
        torch_check!(a == b, "Events must be on the same device");
        Ok(if finish >= start {
            finish.duration_since(start).as_secs_f64() * 1000.0
        } else {
            -start.duration_since(finish).as_secs_f64() * 1000.0
        })
    }

    pub fn elapsed_time(&self, end: &Self) -> f64 {
        self.try_elapsed_time(end).unwrap_or_else(|error| panic!("{error}"))
    }
}
