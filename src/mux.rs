//! Over-budget time-multiplex policy.
//!
//! When the combined working sets of the lowest-tier tenants exceed usable device
//! memory, squeezing everyone to share just makes them all thrash — each pages its
//! set across PCIe every period and none makes progress. Instead, give the device
//! to ONE of them at a time: the active tenant gets its full cap and compute, the
//! rest are parked (squeezed to their floor and detached), and the active slot
//! rotates. Each tenant then runs at full speed during its slice and stalls for
//! roughly one slice while parked, which beats everyone crawling.
//!
//! Decisions (set by the operator, per gvisor-fury's user):
//!   * Engage only when ΣWS(lowest-tier thrashers) > usable AND ≥2 of them have
//!     thrashed persistently; exit with hysteresis once they fit.
//!   * Only the LOWEST tier present may be parked. Higher tiers are never parked.
//!   * The slice is not fixed: it is set from the measured switch cost so that the
//!     switching overhead meets `overhead_target`, clamped to `max_stall_us`. If
//!     that ceiling cannot meet the target, do NOT multiplex — fall back to squeeze.
//!   * Evicted GPU pages are NOT charged to the pod cgroup (they are driver
//!     alloc_pages with no mm), so the daemon budgets host RAM for parked bytes
//!     itself: never park a set whose bytes would exceed `host_park_budget`.

use crate::sched::gcgroup::{Compute, Directive, Group};
use crate::types::{GroupId, GroupStats};
use std::collections::HashMap;

/// Ticks a tenant must thrash before it counts toward the trigger.
pub const MUX_THRASH_PERSIST_TICKS: u32 = 5;

/// Operator configuration for the time-multiplex policy.
#[derive(Clone, Copy, Debug)]
pub struct MuxConfig {
    /// Target switching overhead: switch_cost / (switch_cost + slice). Smaller =
    /// longer slices, less PCIe churn, but a longer worst-case stall.
    pub overhead_target: f64,
    /// Hard ceiling on the slice length = the worst stall a parked tenant tolerates.
    pub max_stall_us: u64,
    /// Cap on host RAM (bytes) the daemon will let parked GPU data occupy, since
    /// nothing else accounts for it.
    pub host_park_budget: u64,
    /// Conservative GPU<->host bandwidth (bytes/s) seeding the switch-cost estimate
    /// until a real transfer rate is observed.
    pub seed_bandwidth_bps: u64,
}

impl Default for MuxConfig {
    fn default() -> Self {
        MuxConfig {
            overhead_target: 0.10,
            max_stall_us: 10_000_000,          // 10 s (operator tunes via --mux-max-stall-ms;
            // seconds-scale switch costs at a 10% overhead want multi-second slices)
            host_park_budget: 2 << 30,        // 2 GiB (main overrides from MemAvailable)
            seed_bandwidth_bps: 1_500_000_000, // 1.5 GiB/s, below a T400's measured ~1.9
        }
    }
}

/// What the multiplexer did this tick (for logging).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuxStatus {
    /// Not over budget (or <2 persistent thrashers): normal squeeze stands.
    NotEngaged,
    /// Over budget, but the stall ceiling can't meet the overhead target, or the
    /// parked set wouldn't fit host RAM: fell back to squeeze.
    FellBack,
    /// Multiplexing: `active` runs full-speed; the other candidates are parked.
    Engaged { active: GroupId, parked: usize, slice_us: u64 },
}

pub struct TimeMultiplexer {
    cfg: MuxConfig,
    engaged: bool, // hysteresis latch
    thrash_streak: HashMap<GroupId, u32>,
    active: Option<GroupId>,
    slice_remaining_us: f64,
    bandwidth_bps: f64,
    prev_resident: HashMap<GroupId, u64>,
}

impl TimeMultiplexer {
    pub fn new(cfg: MuxConfig) -> Self {
        TimeMultiplexer {
            bandwidth_bps: cfg.seed_bandwidth_bps as f64,
            cfg,
            engaged: false,
            thrash_streak: HashMap::new(),
            active: None,
            slice_remaining_us: 0.0,
            prev_resident: HashMap::new(),
        }
    }

    fn demand(stats: &HashMap<GroupId, GroupStats>, id: GroupId) -> u64 {
        stats.get(&id).map(|s| s.resident + s.swapped).unwrap_or(0)
    }

    /// Refine the GPU<->host bandwidth estimate from the fastest resident change
    /// seen this tick (a tenant draining or refilling), EMA'd so noise is damped.
    fn observe_bandwidth(&mut self, groups: &[Group], stats: &HashMap<GroupId, GroupStats>, period_us: f64) {
        let mut max_delta = 0u64;
        for g in groups {
            let now = stats.get(&g.id).map(|s| s.resident).unwrap_or(0);
            if let Some(&prev) = self.prev_resident.get(&g.id) {
                max_delta = max_delta.max(now.abs_diff(prev));
            }
            self.prev_resident.insert(g.id, now);
        }
        // Only learn from a transfer big enough to be signal, not jitter (>64 MiB/tick).
        if max_delta > (64 << 20) && period_us > 0.0 {
            let observed = max_delta as f64 / (period_us / 1e6);
            self.bandwidth_bps = 0.7 * self.bandwidth_bps + 0.3 * observed;
        }
    }

    /// Estimated cost of one switch: drain the outgoing tenant to its floor and
    /// refill the incoming one — approximated as two average working sets moved at
    /// the current bandwidth estimate.
    fn switch_cost_us(&self, candidates: &[GroupId], stats: &HashMap<GroupId, GroupStats>) -> f64 {
        if candidates.is_empty() {
            return 0.0;
        }
        let total: u64 = candidates.iter().map(|&id| Self::demand(stats, id)).sum();
        let avg = total as f64 / candidates.len() as f64;
        let bw = self.bandwidth_bps.max(1.0);
        (2.0 * avg / bw) * 1e6
    }

    /// Rewrite `directives` in place for the lowest-tier thrashers when the node is
    /// over budget. Returns what it did. `usable` is the device memory threshold.
    pub fn plan(
        &mut self,
        usable: u64,
        groups: &[Group],
        stats: &HashMap<GroupId, GroupStats>,
        period_us: f64,
        directives: &mut [Directive],
    ) -> MuxStatus {
        self.observe_bandwidth(groups, stats, period_us);

        // Thrash persistence: a tenant with pages on host (swapped) is paging.
        let live: std::collections::HashSet<GroupId> = groups.iter().map(|g| g.id).collect();
        self.thrash_streak.retain(|k, _| live.contains(k));
        self.prev_resident.retain(|k, _| live.contains(k));
        for g in groups {
            let thrashing = stats.get(&g.id).map(|s| s.swapped > 0).unwrap_or(false);
            let e = self.thrash_streak.entry(g.id).or_insert(0);
            *e = if thrashing { *e + 1 } else { 0 };
        }

        // Candidates: the lowest tier present, persistently thrashing.
        let min_tier = match groups.iter().map(|g| g.tier).min() {
            Some(t) => t,
            None => return self.disengage(),
        };
        let mut candidates: Vec<GroupId> = groups
            .iter()
            .filter(|g| g.tier == min_tier)
            .filter(|g| self.thrash_streak.get(&g.id).copied().unwrap_or(0) >= MUX_THRASH_PERSIST_TICKS)
            .map(|g| g.id)
            .collect();
        candidates.sort_unstable();

        let combined_ws: u64 = candidates.iter().map(|&id| Self::demand(stats, id)).sum();

        // Trigger with hysteresis: engage above `usable`, stay engaged until the set
        // fits under 90% of it, drop out if fewer than two candidates remain.
        let over = if self.engaged { combined_ws > usable * 9 / 10 } else { combined_ws > usable };
        if candidates.len() < 2 || !over {
            return self.disengage();
        }

        // Slice from the switch cost so switching overhead meets the target; if even
        // the stall ceiling can't meet it, don't multiplex (fall back to squeeze).
        let switch = self.switch_cost_us(&candidates, stats);
        let want_slice = switch * (1.0 - self.cfg.overhead_target) / self.cfg.overhead_target;
        if want_slice > self.cfg.max_stall_us as f64 {
            return self.fall_back();
        }
        let slice_us = want_slice.min(self.cfg.max_stall_us as f64).max(period_us);

        // Pick / rotate the active tenant, resetting the countdown on a fresh slice.
        self.advance_slice(&candidates, period_us, slice_us);
        let active = self.active.expect("engaged implies an active tenant");

        // Host-RAM budget: the parked tenants' GPU data lives in host RAM, uncharged.
        let parked_bytes: u64 =
            candidates.iter().filter(|&&id| id != active).map(|&id| Self::demand(stats, id)).sum();
        if parked_bytes > self.cfg.host_park_budget {
            return self.fall_back(); // can't park safely in host RAM; squeeze instead
        }

        // Rewrite the candidates' directives: active gets full memory + compute,
        // parked tenants are driven to their floor and detached.
        self.engaged = true;
        for d in directives.iter_mut() {
            if !candidates.contains(&d.group) {
                continue;
            }
            if d.group == active {
                d.compute = Compute::Active;
                d.evict_bytes = 0;
                d.swap_in = true;
            } else {
                let g = groups.iter().find(|g| g.id == d.group).unwrap();
                let resident = stats.get(&d.group).map(|s| s.resident).unwrap_or(0);
                d.compute = Compute::Detached;
                d.weight = 0;
                d.evict_bytes = resident.saturating_sub(g.managed.floor);
                d.swap_in = false;
            }
        }
        MuxStatus::Engaged { active, parked: candidates.len() - 1, slice_us: slice_us as u64 }
    }

    /// Choose the active tenant: keep the current one until its slice expires, then
    /// round-robin to the next; (re)seed if the current active has left the set.
    /// `slice_us` is the fresh-slice countdown set on (re)seed and on rotation.
    fn advance_slice(&mut self, candidates: &[GroupId], period_us: f64, slice_us: f64) {
        match self.active.filter(|a| candidates.contains(a)) {
            None => {
                self.active = candidates.first().copied();
                self.slice_remaining_us = slice_us;
            }
            Some(a) => {
                self.slice_remaining_us -= period_us;
                if self.slice_remaining_us <= 0.0 {
                    let i = candidates.iter().position(|&c| c == a).unwrap();
                    self.active = Some(candidates[(i + 1) % candidates.len()]);
                    self.slice_remaining_us = slice_us;
                }
            }
        }
    }

    fn reset(&mut self) {
        self.engaged = false;
        self.active = None;
        self.slice_remaining_us = 0.0;
    }

    /// Not over budget (or too few candidates): normal squeeze stands.
    fn disengage(&mut self) -> MuxStatus {
        self.reset();
        MuxStatus::NotEngaged
    }

    /// Over budget, but multiplexing isn't affordable (slice ceiling can't meet the
    /// overhead target, or the parked set won't fit host RAM): squeeze instead.
    fn fall_back(&mut self) -> MuxStatus {
        self.reset();
        MuxStatus::FellBack
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sched::gcgroup::Compute;
    use crate::types::MemSpec;

    const MIB: u64 = 1 << 20;
    const PERIOD: f64 = 100_000.0; // 100 ms

    fn cfg() -> MuxConfig {
        MuxConfig {
            overhead_target: 0.10,
            max_stall_us: 60_000_000, // permissive: slice feasibility is not the constraint here
            host_park_budget: 100 * MIB * 100, // large; budget not the constraint here
            seed_bandwidth_bps: 10 * MIB * 1000, // ~10 GiB/s -> cheap switch, short slice
        }
    }
    fn g(id: GroupId, tier: u32, cap: u64, floor: u64) -> Group {
        Group { id, tier, weight: 100, managed: MemSpec { cap, floor } }
    }
    fn st(resident: u64, swapped: u64) -> GroupStats {
        GroupStats { resident, evicted: 0, swapped }
    }
    fn directives(groups: &[Group]) -> Vec<Directive> {
        groups
            .iter()
            .map(|g| Directive { group: g.id, compute: Compute::Active, weight: g.weight, evict_bytes: 0, swap_in: false })
            .collect()
    }
    fn find(ds: &[Directive], id: GroupId) -> Directive {
        *ds.iter().find(|d| d.group == id).unwrap()
    }
    /// Run n ticks of the same over-budget state; return the final status.
    fn run(m: &mut TimeMultiplexer, usable: u64, groups: &[Group], stats: &HashMap<GroupId, GroupStats>, n: u32) -> (MuxStatus, Vec<Directive>) {
        let mut last = MuxStatus::NotEngaged;
        let mut ds = directives(groups);
        for _ in 0..n {
            ds = directives(groups);
            last = m.plan(usable, groups, stats, PERIOD, &mut ds);
        }
        (last, ds)
    }

    #[test]
    fn does_not_engage_when_within_budget() {
        let mut m = TimeMultiplexer::new(cfg());
        let groups = vec![g(1, 0, 2 * 1024 * MIB, 128 * MIB), g(2, 0, 2 * 1024 * MIB, 128 * MIB)];
        // Each small, not swapped: fits.
        let stats = HashMap::from([(1, st(500 * MIB, 0)), (2, st(400 * MIB, 0))]);
        let (status, _) = run(&mut m, 3 * 1024 * MIB, &groups, &stats, 10);
        assert_eq!(status, MuxStatus::NotEngaged);
    }

    #[test]
    fn engages_and_parks_all_but_active_when_over_budget() {
        let mut m = TimeMultiplexer::new(cfg());
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 128 * MIB), g(2, 0, 3 * 1024 * MIB, 128 * MIB)];
        // Both thrashing, combined WS 4.5 GiB > 3 GiB usable.
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(1500 * MIB, 500 * MIB))]);
        let (status, ds) = run(&mut m, 3 * 1024 * MIB, &groups, &stats, MUX_THRASH_PERSIST_TICKS + 1);
        let active = match status {
            MuxStatus::Engaged { active, parked, .. } => {
                assert_eq!(parked, 1);
                active
            }
            other => panic!("expected Engaged, got {other:?}"),
        };
        // The active tenant keeps compute + full memory; the parked one is detached
        // and driven toward its floor.
        assert_eq!(find(&ds, active).compute, Compute::Active);
        assert!(find(&ds, active).swap_in);
        let parked = if active == 1 { 2 } else { 1 };
        assert_eq!(find(&ds, parked).compute, Compute::Detached);
        assert!(find(&ds, parked).evict_bytes > 0, "parked tenant is driven down");
    }

    #[test]
    fn active_slot_rotates_between_candidates() {
        let mut m = TimeMultiplexer::new(cfg());
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        // Warm up to engage.
        run(&mut m, 3 * 1024 * MIB, &groups, &stats, MUX_THRASH_PERSIST_TICKS + 1);
        // Over many ticks the active slot must cover both tenants (it rotates).
        let mut seen = std::collections::HashSet::new();
        for _ in 0..200 {
            let mut ds = directives(&groups);
            if let MuxStatus::Engaged { active, .. } = m.plan(3 * 1024 * MIB, &groups, &stats, PERIOD, &mut ds) {
                seen.insert(active);
            }
        }
        assert_eq!(seen.len(), 2, "both tenants take turns as active");
    }

    #[test]
    fn higher_tier_is_never_parked() {
        let mut m = TimeMultiplexer::new(cfg());
        // tier 1 (higher priority) and tier 0 (lowest) both thrash; only tier 0 is a
        // candidate, so there is just ONE candidate -> no multiplexing.
        let groups = vec![g(1, 1, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        let (status, _) = run(&mut m, 1024 * MIB, &groups, &stats, MUX_THRASH_PERSIST_TICKS + 1);
        assert_eq!(status, MuxStatus::NotEngaged, "a lone lowest-tier tenant is not multiplexed");
    }

    #[test]
    fn falls_back_when_host_budget_too_small() {
        let mut c = cfg();
        c.host_park_budget = 10 * MIB; // tiny: can't hold a parked 2 GiB set
        let mut m = TimeMultiplexer::new(c);
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        let (status, _) = run(&mut m, 3 * 1024 * MIB, &groups, &stats, MUX_THRASH_PERSIST_TICKS + 1);
        assert_eq!(status, MuxStatus::FellBack, "no host RAM to park -> fall back to squeeze");
    }

    #[test]
    fn falls_back_when_slice_cannot_meet_overhead_target() {
        // A very slow bandwidth makes the switch cost huge, so the slice needed to
        // hit a 10% overhead exceeds the stall ceiling -> don't multiplex.
        let mut c = cfg();
        c.seed_bandwidth_bps = MIB; // 1 MiB/s: moving GiBs costs thousands of seconds
        c.max_stall_us = 500_000; // 0.5 s ceiling
        let mut m = TimeMultiplexer::new(c);
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        let (status, _) = run(&mut m, 3 * 1024 * MIB, &groups, &stats, MUX_THRASH_PERSIST_TICKS + 1);
        assert_eq!(status, MuxStatus::FellBack, "unaffordable switch cost -> fall back");
    }
}
