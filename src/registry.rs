//! In-memory tenant registry, populated by the P0 registration protocol
//! (`Hello`/`Update`/`Goodbye`). It is the single source of the
//! `container -> gmem_group -> TSG` mapping all three modules key on.

use crate::sched::gcgroup::Group;
use crate::types::{GroupId, MemSpec};
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct GroupEntry {
    pub group: GroupId,
    pub container_id: String,
    pub gpu_uuids: Vec<String>,
    /// GPU channel/TSG ids — the compute module's preemption targets.
    pub tsg_ids: Vec<u64>,
    pub tier: u32,
    pub weight: u64,
    pub managed: MemSpec,
    /// Hard pinned cap (bytes), for the Σ-admission invariant only.
    pub pinned_cap: u64,
    /// The Sentry's host PID. The compute enforcer (/proc/driver/nvidia/gpusched)
    /// keys on it — the driver resolves pid -> TSGs. 0 until a Hello carries it.
    pub sentry_pid: u32,
}

#[derive(Default)]
pub struct Registry {
    groups: HashMap<GroupId, GroupEntry>,
}

impl Registry {
    pub fn new() -> Self {
        Registry::default()
    }

    /// Add or replace a tenant (idempotent `Hello`, or an `Update`).
    pub fn upsert(&mut self, e: GroupEntry) {
        self.groups.insert(e.group, e);
    }

    /// Drop a tenant (`Goodbye` or connection close).
    pub fn remove(&mut self, group: GroupId) -> Option<GroupEntry> {
        self.groups.remove(&group)
    }

    pub fn get(&self, group: GroupId) -> Option<&GroupEntry> {
        self.groups.get(&group)
    }

    pub fn len(&self) -> usize {
        self.groups.len()
    }

    pub fn is_empty(&self) -> bool {
        self.groups.is_empty()
    }

    /// The scheduler's view of the current tenants.
    pub fn groups(&self) -> Vec<Group> {
        self.groups
            .values()
            .map(|e| Group { id: e.group, tier: e.tier, weight: e.weight, managed: e.managed })
            .collect()
    }

    /// TSG ids for a group (compute preemption target).
    pub fn tsgs(&self, group: GroupId) -> Vec<u64> {
        self.groups.get(&group).map(|e| e.tsg_ids.clone()).unwrap_or_default()
    }

    /// Each group's GPU assignment (the `gpu_uuids` from its Hello). A group with no
    /// GPU listed maps to an empty vec — the caller treats that as the single default
    /// GPU, so a node whose Hellos omit the UUID behaves exactly as the single-GPU node.
    pub fn group_gpus(&self) -> HashMap<GroupId, Vec<String>> {
        self.groups.values().map(|e| (e.group, e.gpu_uuids.clone())).collect()
    }

    /// Σ pinned caps + Σ managed floors — the input to the pinned-admission
    /// invariant (`Σ pinned + Σ floors ≤ physical`).
    pub fn reserved_bytes(&self) -> u64 {
        self.groups.values().map(|e| e.pinned_cap + e.managed.floor).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(group: GroupId, pinned: u64, floor: u64) -> GroupEntry {
        GroupEntry {
            group,
            container_id: format!("c{group}"),
            gpu_uuids: vec![],
            tsg_ids: vec![group * 10],
            tier: 0,
            weight: 100,
            managed: MemSpec { cap: 0, floor },
            pinned_cap: pinned,
            sentry_pid: 0,
        }
    }

    #[test]
    fn upsert_remove_and_reserved() {
        let mut r = Registry::new();
        r.upsert(entry(1, 10, 5));
        r.upsert(entry(2, 20, 0));
        assert_eq!(r.len(), 2);
        assert_eq!(r.reserved_bytes(), 10 + 5 + 20);
        assert_eq!(r.tsgs(2), vec![20]);
        r.remove(1);
        assert_eq!(r.len(), 1);
        assert_eq!(r.reserved_bytes(), 20);
    }
}
