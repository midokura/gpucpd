//! GPU control-plane daemon (ADR-0001).
//!
//! Extracts the GPU scheduler + time-slicing + gmem swapping out of runsc into a
//! standalone Rust node-daemon. Modules:
//!   * [`sched`]    — policy: `memsched` (eviction) + `gcgroup` (compute↔memory).
//!   * [`registry`] — the `container -> gmem_group -> TSG` map (P0 Hello/Update).
//!   * [`compute`]  — time-slicing / TSG preemption (`/proc/driver/nvidia/gpusched`).
//!   * [`swap`]     — node-level gmem control (P1 `/dev/nvidia-uvm-gmemctl`).
//!   * [`ipc`]      — the P0 registration server (UDS).
//!
//! This is the P0 skeleton: `sched` is fully ported + tested; `compute`/`swap`/`ipc`
//! are interface-complete with stub/fake backends until P1 (kernel control) and P2
//! (real IPC, shadow-mode cutover) land.

pub mod compute;
pub mod cpuweight;
pub mod gpu;
pub mod ipc;
pub mod mux;
pub mod proto;
pub mod registry;
pub mod sched;
pub mod scheduler;
pub mod shadow;
pub mod swap;
pub mod types;
pub mod wire;
