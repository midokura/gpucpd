//! Time-slicing / compute control.
//!
//! On a node this drives `/proc/driver/nvidia/gpusched` (the runlist-control) to
//! set per-group time-slice weights and to detach/attach TSGs (preemption). It is
//! node-level — no per-sandbox fd — so the daemon holds it directly. Tests and
//! shadow mode use `NullCompute`.

use crate::types::GroupId;

pub trait ComputeControl {
    /// Set the compute weight (fair-share time-slice) for a group's TSGs.
    fn set_weight(&mut self, group: GroupId, tsgs: &[u64], weight: u64) -> std::io::Result<()>;
    /// Detach a group's TSGs from the runlist (preempt — stop scheduling it).
    fn detach(&mut self, group: GroupId, tsgs: &[u64]) -> std::io::Result<()>;
    /// Re-attach a group's TSGs (resume scheduling after swap-in).
    fn attach(&mut self, group: GroupId, tsgs: &[u64]) -> std::io::Result<()>;
}

/// No-op control for shadow mode / no-node: records nothing, touches no driver.
#[derive(Default)]
pub struct NullCompute;

impl ComputeControl for NullCompute {
    fn set_weight(&mut self, _group: GroupId, _tsgs: &[u64], _weight: u64) -> std::io::Result<()> {
        Ok(())
    }
    fn detach(&mut self, _group: GroupId, _tsgs: &[u64]) -> std::io::Result<()> {
        Ok(())
    }
    fn attach(&mut self, _group: GroupId, _tsgs: &[u64]) -> std::io::Result<()> {
        Ok(())
    }
}

// TODO(P2): `ProcGpusched` — write /proc/driver/nvidia/gpusched. The runlist-control
// path and the TSG id semantics come from the existing Go `computegate`.
