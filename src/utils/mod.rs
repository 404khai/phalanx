//! Shared utilities that do not belong to a domain subsystem.
//!
//! Phase 1 only exposes logging initialization. Future phases may add
//! alignment helpers, timing primitives, or path utilities here — keep this
//! module free of model/math logic so domain crates stay cohesive.

#[cfg(feature = "cli")]
mod logging;

#[cfg(feature = "cli")]
pub use logging::{LogConfig, init_logging};
