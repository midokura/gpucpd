//! Scheduler policy: the Rust port of `pkg/gpusched`.
//!
//! `memsched` plans device-memory eviction (the 4-step order + convergence);
//! `gcgroup` wraps it and couples each tenant's compute to its memory, emitting
//! the joint `Directive` the daemon enacts.

pub mod gcgroup;
pub mod memsched;
