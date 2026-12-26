// SPDX-License-Identifier: BSD-3-Clause
// Ported from PyTorch v2.12.1:
//   partial torch/csrc/autograd/anomaly_mode.h (missing: parent metadata)
//   partial torch/csrc/autograd/anomaly_mode.cpp (missing: parent metadata)

use std::cell::RefCell;
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};

static MODE: AtomicU8 = AtomicU8::new(2);
pub fn is_anomaly_enabled() -> bool {
    MODE.load(Ordering::Acquire) & 1 != 0
}
pub fn is_anomaly_check_nan_enabled() -> bool {
    MODE.load(Ordering::Acquire) & 2 != 0
}
pub fn set_anomaly_enabled(mode: bool, check_nan: bool) {
    MODE.store(u8::from(mode) | u8::from(check_nan) << 1, Ordering::Release);
}

thread_local! {static TRACE:RefCell<Option<Arc<str>>>=const{RefCell::new(None)};}
pub struct ForwardTrace(Option<Arc<str>>, std::marker::PhantomData<*const ()>);
impl Drop for ForwardTrace {
    fn drop(&mut self) {
        TRACE.set(self.0.take());
    }
}
pub fn forward_trace(trace: String) -> ForwardTrace {
    ForwardTrace(TRACE.replace(Some(trace.into())), std::marker::PhantomData)
}
pub(crate) fn capture() -> Option<Arc<str>> {
    is_anomaly_enabled().then(|| {
        TRACE
            .with_borrow(Clone::clone)
            .unwrap_or_else(|| std::backtrace::Backtrace::capture().to_string().into())
    })
}

/// Restore the previous configuration when this guard leaves scope.
#[must_use]
pub struct AnomalyGuard(u8);
impl Drop for AnomalyGuard {
    fn drop(&mut self) {
        MODE.store(self.0, Ordering::Release);
    }
}
pub fn detect_anomaly(check_nan: bool) -> AnomalyGuard {
    let old = MODE.load(Ordering::Acquire);
    set_anomaly_enabled(true, check_nan);
    AnomalyGuard(old)
}
