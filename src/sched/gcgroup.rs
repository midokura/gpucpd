//! Unified memory+compute controller — Rust port of `pkg/gpusched/gcgroup`.
//!
//! Couples each tenant's compute to its memory (GVM §6.5): an unresolved page
//! fault blocks GPU context switches, so a tenant whose working set is swapped
//! out would stall everyone even under fair time-slicing. So:
//!
//! * unlimited      -> compute Active, no eviction;
//! * memory-limited -> compute Active, evict cold pages above the floor
//!   (cold-cache eviction keeps compute);
//! * preempted      -> working set swapped out below floor -> DETACH compute
//!   (stops the stall), recover via swap-in when there's room.
//!
//! The preempted classification must PERSIST `PREEMPT_PERSIST_PERIODS` periods
//! before detaching, so a transient swapped spike (e.g. a process exiting) does
//! not false-detach a healthy tenant.

use crate::sched::memsched::MemSched;
use crate::types::{Container, GroupId, GroupStats, MemSpec, Reported};
use std::collections::HashMap;

/// Per-container device headroom reserved below physical, so pressure fires on
/// honest reports (contexts consume device memory the sandbox doesn't report).
pub const DEFAULT_DEVICE_HEADROOM_PER_CONTAINER: u64 = 320 << 20; // 320 MiB
/// How far above its fair share a tenant must be before device pressure takes from it.
pub const DEFAULT_CONVERGENCE_BAND: u64 = 64 << 20; // 64 MiB
/// Overshoot above a tenant's own managed cap left alone (kernel already enforces it).
pub const DEFAULT_CAP_TRIM_TOLERANCE: u64 = 64 << 20; // 64 MiB
/// Headroom below the pressure threshold required before a squeezed tenant is released.
pub const DEFAULT_SWAP_IN_SLACK: u64 = 256 << 20; // 256 MiB
/// Periods a tenant must stay swapped-out-below-floor before its compute is detached.
pub const PREEMPT_PERSIST_PERIODS: u32 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Compute {
    Active,
    Detached,
}

/// A tenant group as the registry supplies it (from the P0 Hello/Update).
#[derive(Clone, Copy, Debug)]
pub struct Group {
    pub id: GroupId,
    pub tier: u32,
    pub weight: u64,
    pub managed: MemSpec,
}

/// The joint memory+compute directive the daemon enacts: evict/swap via the P1
/// gmem control, detach/attach via the time-slicing control.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Directive {
    pub group: GroupId,
    pub compute: Compute,
    pub weight: u64,
    /// Bytes to evict this period (0 = none). Relative to the last reported resident.
    pub evict_bytes: u64,
    /// Opportunistically restore swapped pages this period.
    pub swap_in: bool,
}

/// The smallest residency cap a squeeze may set: one UVM root chunk (2 MiB).
/// A smaller cap makes the kernel evictor shed everything down to a sub-chunk,
/// which the Go `applyMemDirective` deliberately avoided (`gmemMinSqueezeBytes`).
pub const GMEM_MIN_SQUEEZE_BYTES: u64 = 2 << 20;

pub struct Controller {
    mem: MemSched,
    swap_in_slack: u64,
    /// Consecutive periods each group has been classified swapped-out-below-floor.
    preempted_periods: HashMap<GroupId, u32>,
    /// The absolute cap currently enforced on each group (`managedEnforced` in the
    /// Go port). STATEFUL: a squeeze persists across the no-op ticks that follow it,
    /// and only an explicit swap-in restores the quota — otherwise an over-pressure
    /// node oscillates evict -> restore -> regrow and pages the working set across
    /// PCIe every couple of periods, defeating the convergence/swap-in-slack logic.
    enforced: HashMap<GroupId, u64>,
}

impl Controller {
    pub fn new(physical: u64) -> Self {
        Controller {
            mem: MemSched::new(physical),
            swap_in_slack: 0,
            preempted_periods: HashMap::new(),
            enforced: HashMap::new(),
        }
    }

    /// The ABSOLUTE residency cap to write via the P1 gmem `SET` ioctl this tick,
    /// re-asserted EVERY tick (each new process re-enrolls at `UVM_INITIALIZE` and
    /// resets the kernel limit to the pod static cap, so a one-shot write is
    /// silently raised again). Stateful, matching Go `applyMemDirective`:
    ///
    /// * `evict_bytes > 0` — squeeze: target `resident - evict_bytes`, clamped to
    ///   `[max(floor, 2 MiB), managed.cap]` (the pod quota is the ceiling; `cap == 0`
    ///   means uncapped, so no upper clamp). Never a `0` "uncapped" write.
    /// * `swap_in` — the ONLY path that raises the cap: restore the quota `managed.cap`.
    /// * otherwise — HOLD the previously enforced value (leave the squeeze in place).
    ///
    /// A group not yet squeezed defaults to its quota `managed.cap`. The pod quota is
    /// the ceiling in every case — including a held squeeze after a re-Hello LOWERED
    /// `managed.cap` below the held value (`cap == 0` means uncapped, no ceiling).
    pub fn enforced_cap(
        &mut self,
        group: GroupId,
        evict_bytes: u64,
        swap_in: bool,
        resident: u64,
        managed: MemSpec,
    ) -> u64 {
        let prev = self.enforced.get(&group).copied().unwrap_or(managed.cap);
        let mut next = if evict_bytes > 0 {
            resident.saturating_sub(evict_bytes).max(managed.floor).max(GMEM_MIN_SQUEEZE_BYTES)
        } else if swap_in {
            managed.cap
        } else {
            prev // hold the squeeze
        };
        if managed.cap != 0 {
            next = next.min(managed.cap);
        }
        self.enforced.insert(group, next);
        next
    }

    pub fn set_device_headroom_per_container(&mut self, bytes: u64) {
        self.mem.set_headroom_per_container(bytes);
    }

    /// Device memory usable by managed residency for `n` containers: physical minus
    /// the per-container headroom. The over-budget time-multiplex policy compares the
    /// lowest-tier working sets against this, not raw physical (contexts hold device
    /// memory the gmem counters never see — same reason memsched reserves headroom).
    pub fn usable_memory(&self, n_containers: usize) -> u64 {
        self.mem.threshold(n_containers)
    }

    /// Configure convergence band, step-1 cap-trim tolerance, and swap-in slack.
    /// The server sets the `DEFAULT_*` values; they default to 0 so unit tests see
    /// exact thresholds.
    pub fn set_convergence(&mut self, band: u64, cap_trim_tolerance: u64, swap_in_slack: u64) {
        self.mem.set_convergence(band, cap_trim_tolerance);
        self.swap_in_slack = swap_in_slack;
    }

    pub fn plan(
        &mut self,
        groups: &[Group],
        stats: &HashMap<GroupId, GroupStats>,
    ) -> Vec<Directive> {
        let containers: Vec<Container> = groups
            .iter()
            .map(|g| Container { group: g.id, tier: g.tier, weight: g.weight, managed: g.managed })
            .collect();
        // Managed residency from the gmem counters; pinned-used is wired when the
        // pinned (memKindVRAM) accounting is fed in (nvproxy frontend). 0 for now.
        let reported: HashMap<GroupId, Reported> = groups
            .iter()
            .map(|g| {
                let m = stats.get(&g.id).map(|s| s.resident).unwrap_or(0);
                (g.id, Reported { managed_resident: m, pinned_used: 0 })
            })
            .collect();

        let evicts = self.mem.plan(&containers, &reported);
        let mut evict_map: HashMap<GroupId, u64> = HashMap::new();
        for e in &evicts {
            *evict_map.entry(e.group).or_insert(0) += e.bytes;
        }

        // Slack from the pre-plan residency: a period with evictions has ~0 slack,
        // so swap-in is naturally held back while squeezing.
        let slack = self.mem.slack(&containers, &reported);

        let mut out = Vec::with_capacity(groups.len());
        for g in groups {
            let st = stats.get(&g.id).copied().unwrap_or_default();

            // Floor-based "swapped out": resident at/below the protected floor AND a
            // working set is on host. Must persist before we detach compute.
            let swapped_out = g.managed.floor > 0 && st.resident <= g.managed.floor && st.swapped > 0;
            let periods = self.preempted_periods.entry(g.id).or_insert(0);
            *periods = if swapped_out { *periods + 1 } else { 0 };
            let detached = *periods >= PREEMPT_PERSIST_PERIODS;

            let evict_bytes = evict_map.get(&g.id).copied().unwrap_or(0);

            let (compute, weight, swap_in) = if detached {
                // Preempted: detach compute to stop the stall; request swap-in only
                // when there's room, to recover toward Active.
                let recover = st.swapped > 0 && (self.swap_in_slack == 0 || slack >= self.swap_in_slack);
                (Compute::Detached, 0, recover)
            } else {
                // Active (unlimited or memory-limited). Opportunistically restore
                // swapped pages, but not while being squeezed and not until the
                // device has room (else it refills and pushes neighbours out).
                let swap_in = st.swapped > 0
                    && (self.swap_in_slack == 0
                        || (evict_bytes == 0 && slack >= self.swap_in_slack));
                (Compute::Active, g.weight, swap_in)
            };

            out.push(Directive { group: g.id, compute, weight, evict_bytes, swap_in });
        }

        // Drop persistence state for groups no longer present.
        let live: std::collections::HashSet<GroupId> = groups.iter().map(|g| g.id).collect();
        self.preempted_periods.retain(|k, _| live.contains(k));
        self.enforced.retain(|k, _| live.contains(k));

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn g(id: GroupId, cap: u64, floor: u64) -> Group {
        Group { id, tier: 0, weight: 100, managed: MemSpec { cap, floor } }
    }
    fn stats(pairs: &[(GroupId, GroupStats)]) -> HashMap<GroupId, GroupStats> {
        pairs.iter().copied().collect()
    }
    fn find(ds: &[Directive], id: GroupId) -> Directive {
        *ds.iter().find(|d| d.group == id).unwrap()
    }

    #[test]
    fn enforced_cap_holds_squeeze_until_swap_in() {
        // The core fix: a squeeze persists across no-op ticks; only swap_in restores.
        let mut c = Controller::new(1000 * MIB);
        let m = MemSpec { cap: 100 * MIB, floor: 0 };
        assert_eq!(c.enforced_cap(1, 30 * MIB, false, 100 * MIB, m), 70 * MIB, "evict squeezes");
        assert_eq!(c.enforced_cap(1, 0, false, 70 * MIB, m), 70 * MIB, "no-op HOLDS the squeeze");
        assert_eq!(c.enforced_cap(1, 0, false, 70 * MIB, m), 70 * MIB, "still held");
        assert_eq!(c.enforced_cap(1, 0, true, 70 * MIB, m), 100 * MIB, "swap_in restores the quota");
        assert_eq!(c.enforced_cap(1, 0, false, 100 * MIB, m), 100 * MIB, "then holds the restored value");
    }

    #[test]
    fn enforced_cap_defaults_to_quota_until_squeezed() {
        let mut c = Controller::new(1000 * MIB);
        let m = MemSpec { cap: 100 * MIB, floor: 0 };
        // Never squeezed: a no-op tick re-asserts the pod quota (0 = uncapped).
        assert_eq!(c.enforced_cap(1, 0, false, 10 * MIB, m), 100 * MIB);
        assert_eq!(c.enforced_cap(2, 0, false, 10 * MIB, MemSpec { cap: 0, floor: 0 }), 0);
    }

    #[test]
    fn enforced_cap_clamps_floor_quota_and_min_squeeze() {
        let mut c = Controller::new(1000 * MIB);
        // Never below the floor.
        assert_eq!(c.enforced_cap(1, 90 * MIB, false, 100 * MIB, MemSpec { cap: 0, floor: 20 * MIB }), 20 * MIB);
        // Never above the pod quota, even if resident overshot it.
        assert_eq!(c.enforced_cap(2, 10 * MIB, false, 200 * MIB, MemSpec { cap: 100 * MIB, floor: 0 }), 100 * MIB);
        // A full evict floors at 2 MiB (one UVM root chunk), never 0/1 byte.
        assert_eq!(c.enforced_cap(3, 50 * MIB, false, 50 * MIB, MemSpec { cap: 0, floor: 0 }), GMEM_MIN_SQUEEZE_BYTES);
        assert_eq!(c.enforced_cap(4, 999 * MIB, false, 50 * MIB, MemSpec { cap: 0, floor: 0 }), GMEM_MIN_SQUEEZE_BYTES);
    }

    #[test]
    fn enforced_cap_held_value_clamped_to_lowered_quota() {
        // A re-Hello that LOWERS managed.cap must pull a held squeeze down to the new
        // quota, not leave it sitting above it (gvisor-fury edge case).
        let mut c = Controller::new(1000 * MIB);
        assert_eq!(c.enforced_cap(1, 30 * MIB, false, 100 * MIB, MemSpec { cap: 100 * MIB, floor: 0 }), 70 * MIB);
        assert_eq!(
            c.enforced_cap(1, 0, false, 70 * MIB, MemSpec { cap: 50 * MIB, floor: 0 }),
            50 * MIB,
            "held value clamps down to the lowered quota"
        );
    }

    #[test]
    fn enforced_cap_pruned_when_group_leaves() {
        // A restarted group id must not inherit its predecessor's squeeze.
        let mut c = Controller::new(1000 * MIB);
        let m = MemSpec { cap: 100 * MIB, floor: 0 };
        c.enforced_cap(1, 30 * MIB, false, 100 * MIB, m); // squeeze group 1
        c.plan(&[g(2, 100 * MIB, 0)], &HashMap::new()); // group 1 no longer present -> pruned
        assert_eq!(c.enforced_cap(1, 0, false, 100 * MIB, m), 100 * MIB, "fresh group 1 defaults to quota");
    }

    #[test]
    fn memory_limited_keeps_compute() {
        // Over cap, being evicted, but NOT swapped out below floor -> stays Active.
        let mut c = Controller::new(100 * MIB);
        let groups = vec![g(1, 10 * MIB, 0), g(2, 10 * MIB, 0)];
        let s = stats(&[
            (1, GroupStats { resident: 100 * MIB, evicted: 0, swapped: 0 }),
            (2, GroupStats { resident: 100 * MIB, evicted: 0, swapped: 0 }),
        ]);
        let ds = c.plan(&groups, &s);
        for d in &ds {
            assert_eq!(d.compute, Compute::Active, "over-cap tenant keeps compute");
            assert!(d.evict_bytes > 0, "and is told to evict");
        }
    }

    #[test]
    fn preempt_requires_persistence() {
        // Swapped out below floor, but only detach after PREEMPT_PERSIST_PERIODS.
        let mut c = Controller::new(100 * MIB);
        let groups = vec![g(1, 0, 20 * MIB)];
        let s = stats(&[(1, GroupStats { resident: 10 * MIB, evicted: 0, swapped: 50 * MIB })]);
        for period in 1..PREEMPT_PERSIST_PERIODS {
            let d = find(&c.plan(&groups, &s), 1);
            assert_eq!(d.compute, Compute::Active, "period {period}: not yet detached");
        }
        let d = find(&c.plan(&groups, &s), 1);
        assert_eq!(d.compute, Compute::Detached, "detached once persisted");
    }

    #[test]
    fn transient_swap_spike_does_not_detach() {
        let mut c = Controller::new(100 * MIB);
        let groups = vec![g(1, 0, 20 * MIB)];
        let swapped = stats(&[(1, GroupStats { resident: 10 * MIB, evicted: 0, swapped: 50 * MIB })]);
        let healthy = stats(&[(1, GroupStats { resident: 40 * MIB, evicted: 0, swapped: 0 })]);
        c.plan(&groups, &swapped); // 1
        c.plan(&groups, &swapped); // 2
        // recovers before the 3rd consecutive -> counter resets, no detach
        let d = find(&c.plan(&groups, &healthy), 1);
        assert_eq!(d.compute, Compute::Active);
        let d = find(&c.plan(&groups, &swapped), 1); // only 1 again
        assert_eq!(d.compute, Compute::Active);
    }

    #[test]
    fn swap_in_held_back_under_pressure() {
        let mut c = Controller::new(100 * MIB);
        c.set_convergence(0, 0, 32 * MIB); // swapInSlack = 32 MiB
        let groups = vec![g(1, 0, 0)];
        // swapped>0 but device near full -> slack < swapInSlack -> no swap-in.
        let under_pressure = stats(&[(1, GroupStats { resident: 95 * MIB, evicted: 0, swapped: 20 * MIB })]);
        let d = find(&c.plan(&groups, &under_pressure), 1);
        assert!(!d.swap_in, "should hold back swap-in under pressure");
        // plenty of room -> swap-in allowed.
        let roomy = stats(&[(1, GroupStats { resident: 10 * MIB, evicted: 0, swapped: 20 * MIB })]);
        let d = find(&c.plan(&groups, &roomy), 1);
        assert!(d.swap_in, "should swap in when there's slack");
    }
}
