pub mod kernel;
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
pub mod sme2;
pub const STREAMING_VECTOR_BYTES: usize = 64;
