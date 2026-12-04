//! Over-budget time-multiplex policy.
//!
//! When the combined working sets of the lowest-tier tenants exceed usable device
//! memory, squeezing everyone to share just makes them all thrash — each pages its
//! set across PCIe every period and none makes progress. Instead, give the device
//! to ONE of them at a time: the active tenant gets its full cap and compute, the
//! rest are parked (squeezed to their floor and detached), and the active slot
//! rotates. Each tenant then runs at full speed during its slice and stalls for
//! roughly a cycle while parked, which beats everyone crawling.
//!
//! Decisions (set by the operator, per gvisor-fury's user):
//!   * Engage only when ΣWS(lowest-tier thrashers) > usable AND ≥2 of them have
//!     thrashed persistently; exit with hysteresis once they fit.
//!   * Only the LOWEST tier present may be parked. Higher tiers are never parked.
//!   * The candidate set is LATCHED at engage time: once a tenant refills during its
//!     active slice its page traffic stops, but it must stay in the set or the group
//!     would fall back below two members and disengage, re-thrash, and oscillate. The
//!     latch is released only by hysteresis on the set's combined demand, or when a
//!     member leaves the registry or changes tier.
//!   * "Thrashing" is the cumulative `evicted` counter still climbing (eviction is
//!     ongoing), not merely `swapped > 0` (which only means cold pages sit on host).
//!   * The slice is set from the measured switch cost so the switching overhead meets
//!     `overhead_target`; the WAIT a parked tenant endures is the rest of the cycle
//!     (not one slice), so that is what is bounded by `max_stall_us`. If the bound
//!     forces a slice shorter than the switch cost, do NOT multiplex — fall back.
//!   * Slices are weight-proportional among the lowest-tier candidates, matching the
//!     credit scheduler that runs alongside.
//!   * Evicted GPU pages are NOT charged to the pod cgroup (driver alloc_pages with
//!     no mm), so the daemon budgets host RAM for parked bytes itself: never park a
//!     set whose bytes would exceed `host_park_budget`.

use crate::sched::gcgroup::{Compute, Directive, Group};
use crate::types::{GroupId, GroupStats};
use std::collections::{HashMap, HashSet};

/// Sliding window (ticks) over which eviction activity is judged, and how many of
/// those ticks must show the `evicted` counter climbing to count as thrashing.
pub const MUX_THRASH_WINDOW: u32 = 8;
pub const MUX_THRASH_MIN: u32 = 5;

/// Operator configuration for the time-multiplex policy.
#[derive(Clone, Copy, Debug)]
pub struct MuxConfig {
    /// Target switching overhead: switch_cost / (switch_cost + slice). Smaller =
    /// longer slices, less PCIe churn, but a longer worst-case stall.
    pub overhead_target: f64,
    /// Hard ceiling on the WAIT a parked tenant endures (the rest of the rotation
    /// cycle) = the worst stall it tolerates.
    pub max_stall_us: u64,
    /// Cap on host RAM (bytes) the daemon will let parked GPU data occupy, since
    /// nothing else accounts for it.
    pub host_park_budget: u64,
    /// Conservative GPU<->host bandwidth (bytes/s) seeding the switch-cost estimate
    /// until a real refill rate is observed.
    pub seed_bandwidth_bps: u64,
}

impl Default for MuxConfig {
    fn default() -> Self {
        MuxConfig {
            overhead_target: 0.10,
            // Seconds-scale switch costs at a 10% overhead want multi-second slices;
            // the operator tunes this against hardware via --mux-max-stall-ms.
            max_stall_us: 10_000_000, // 10 s
            host_park_budget: 2 << 30, // 2 GiB (main overrides from MemAvailable)
            seed_bandwidth_bps: 1_500_000_000, // 1.5 GiB/s, below a T400's measured ~1.9
        }
    }
}

/// What the multiplexer did this tick (for logging).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MuxStatus {
    /// Not over budget (or <2 persistent thrashers): normal squeeze stands.
    NotEngaged,
    /// Over budget, but the wait bound can't meet the overhead target, or the parked
    /// set wouldn't fit host RAM: fell back to squeeze.
    FellBack,
    /// Multiplexing: `active` runs full-speed; the other candidates are parked.
    Engaged { active: GroupId, parked: usize, slice_us: u64 },
}

pub struct TimeMultiplexer {
    cfg: MuxConfig,
    /// The frozen candidate set while engaged; `None` when not multiplexing.
    latched: Option<Vec<GroupId>>,
    /// Per-group bitmask of the last `MUX_THRASH_WINDOW` ticks: bit set where the
    /// cumulative `evicted` counter climbed.
    evict_history: HashMap<GroupId, u32>,
    prev_evicted: HashMap<GroupId, u64>,
    prev_resident: HashMap<GroupId, u64>,
    active: Option<GroupId>,
    slice_remaining_us: f64,
    bandwidth_bps: f64,
}

impl TimeMultiplexer {
    pub fn new(cfg: MuxConfig) -> Self {
        TimeMultiplexer {
            bandwidth_bps: cfg.seed_bandwidth_bps as f64,
            cfg,
            latched: None,
            evict_history: HashMap::new(),
            prev_evicted: HashMap::new(),
            prev_resident: HashMap::new(),
            active: None,
            slice_remaining_us: 0.0,
        }
    }

    fn demand(stats: &HashMap<GroupId, GroupStats>, id: GroupId) -> u64 {
        stats.get(&id).map(|s| s.resident + s.swapped).unwrap_or(0)
    }

    /// Refine the GPU<->host bandwidth estimate from the active tenant's refill only
    /// (its resident climbing as faults pull pages back). Refill is the slower,
    /// fault-driven leg; counting the parked tenant's instant eviction drop would
    /// inflate the estimate and shorten slices below target. Also refreshes the
    /// resident baseline for every group so a newly-active tenant has one.
    fn observe_bandwidth(&mut self, groups: &[Group], stats: &HashMap<GroupId, GroupStats>, period_us: f64) {
        let active = self.active;
        for g in groups {
            let now = stats.get(&g.id).map(|s| s.resident).unwrap_or(0);
            let prev = self.prev_resident.insert(g.id, now);
            if Some(g.id) == active {
                if let Some(p) = prev {
                    let refill = now.saturating_sub(p); // increase only
                    if refill > (64 << 20) && period_us > 0.0 {
                        let observed = refill as f64 / (period_us / 1e6);
                        self.bandwidth_bps = 0.7 * self.bandwidth_bps + 0.3 * observed;
                    }
                }
            }
        }
    }

    /// Update the eviction-activity window for every live group.
    fn update_thrash(&mut self, live: &HashSet<GroupId>, groups: &[Group], stats: &HashMap<GroupId, GroupStats>) {
        self.evict_history.retain(|k, _| live.contains(k));
        self.prev_evicted.retain(|k, _| live.contains(k));
        self.prev_resident.retain(|k, _| live.contains(k));
        let mask = (1u32 << MUX_THRASH_WINDOW) - 1;
        for g in groups {
            let ev = stats.get(&g.id).map(|s| s.evicted).unwrap_or(0);
            let prev = self.prev_evicted.insert(g.id, ev).unwrap_or(ev);
            let climbed = u32::from(ev > prev);
            let h = self.evict_history.entry(g.id).or_insert(0);
            *h = ((*h << 1) | climbed) & mask;
        }
    }

    /// A tenant is thrashing if its `evicted` counter climbed in at least
    /// `MUX_THRASH_MIN` of the last `MUX_THRASH_WINDOW` ticks AND it currently has
    /// pages on host.
    fn is_thrashing(&self, id: GroupId, stats: &HashMap<GroupId, GroupStats>) -> bool {
        let active_evict = self.evict_history.get(&id).copied().unwrap_or(0).count_ones() >= MUX_THRASH_MIN;
        let has_cold = stats.get(&id).map(|s| s.swapped > 0).unwrap_or(false);
        active_evict && has_cold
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
        (2.0 * avg / self.bandwidth_bps.max(1.0)) * 1e6
    }

    /// Rewrite `directives` in place for the lowest-tier thrashers when the node is
    /// over budget. Returns what it did. `usable` is the device memory threshold
    /// (physical minus headroom — see `Controller::usable_memory`).
    pub fn plan(
        &mut self,
        usable: u64,
        groups: &[Group],
        stats: &HashMap<GroupId, GroupStats>,
        period_us: f64,
        directives: &mut [Directive],
    ) -> MuxStatus {
        self.observe_bandwidth(groups, stats, period_us);
        let live: HashSet<GroupId> = groups.iter().map(|g| g.id).collect();
        self.update_thrash(&live, groups, stats);

        let min_tier = match groups.iter().map(|g| g.tier).min() {
            Some(t) => t,
            None => return self.disengage(),
        };
        let tier_of: HashMap<GroupId, u32> = groups.iter().map(|g| (g.id, g.tier)).collect();

        // While engaged the candidate set is latched — only membership (still live,
        // still lowest tier) is re-checked, never the per-tick thrash signal — so a
        // tenant that refilled during its slice does not drop out and oscillate.
        // Otherwise form a fresh set from the persistent thrashers.
        let mut candidates: Vec<GroupId> = match &self.latched {
            Some(set) => set
                .iter()
                .copied()
                .filter(|id| live.contains(id) && tier_of.get(id).copied() == Some(min_tier))
                .collect(),
            None => groups
                .iter()
                .filter(|g| g.tier == min_tier && self.is_thrashing(g.id, stats))
                .map(|g| g.id)
                .collect(),
        };
        candidates.sort_unstable();

        let combined_ws: u64 = candidates.iter().map(|&id| Self::demand(stats, id)).sum();
        // Hysteresis: engage above `usable`, stay engaged until the set fits under 90%
        // of it; drop out below two members either way.
        let over = if self.latched.is_some() { combined_ws > usable * 9 / 10 } else { combined_ws > usable };
        if candidates.len() < 2 || !over {
            return self.disengage();
        }

        // Weight-proportional slices: slice_i = base * w_i / mean(w).
        let weights: HashMap<GroupId, u64> = candidates
            .iter()
            .map(|&id| (id, groups.iter().find(|g| g.id == id).map(|g| g.weight.max(1)).unwrap_or(1)))
            .collect();
        let n = candidates.len() as f64;
        let mean_w = weights.values().sum::<u64>() as f64 / n;
        let min_w = *weights.values().min().unwrap() as f64;

        // Base slice from the switch cost to meet the overhead target, bounded so the
        // worst wait (the whole cycle minus the lightest tenant's own slice, in units
        // of base: n - min_w/mean_w) stays under the stall ceiling. If even that bound
        // forces base below the switch cost (overhead would exceed 50%), fall back.
        let switch = self.switch_cost_us(&candidates, stats);
        let want_base = switch * (1.0 - self.cfg.overhead_target) / self.cfg.overhead_target;
        let worst_wait_factor = (n - min_w / mean_w).max(1e-9);
        let wait_cap_base = self.cfg.max_stall_us as f64 / worst_wait_factor;
        let base = want_base.min(wait_cap_base);
        if base < switch {
            return self.fall_back();
        }
        let base = base.max(period_us);

        // Pick / rotate the active tenant, resetting its countdown on a fresh slice.
        self.advance_slice(&candidates, period_us, base, mean_w, &weights);
        let active = self.active.expect("engaged implies an active tenant");

        // Host-RAM budget: the parked tenants' GPU data lives in host RAM, uncharged.
        let parked_bytes: u64 =
            candidates.iter().filter(|&&id| id != active).map(|&id| Self::demand(stats, id)).sum();
        if parked_bytes > self.cfg.host_park_budget {
            return self.fall_back(); // can't park safely in host RAM; squeeze instead
        }

        // Latch the set on first engage (frozen until hysteresis releases it).
        self.latched = Some(candidates.clone());

        // Rewrite the candidates' directives: active gets full memory + compute,
        // parked tenants are driven to their floor and detached.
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
        let active_slice = base * (weights[&active] as f64 / mean_w);
        MuxStatus::Engaged { active, parked: candidates.len() - 1, slice_us: active_slice as u64 }
    }

    /// Choose the active tenant: keep the current one until its slice expires, then
    /// round-robin to the next; (re)seed if the current active has left the set. The
    /// fresh-slice countdown is weight-proportional: base * w_active / mean(w).
    fn advance_slice(
        &mut self,
        candidates: &[GroupId],
        period_us: f64,
        base: f64,
        mean_w: f64,
        weights: &HashMap<GroupId, u64>,
    ) {
        let slice_for = |id: GroupId| base * (weights[&id] as f64 / mean_w);
        match self.active.filter(|a| candidates.contains(a)) {
            None => {
                let a = candidates[0];
                self.active = Some(a);
                self.slice_remaining_us = slice_for(a);
            }
            Some(a) => {
                self.slice_remaining_us -= period_us;
                if self.slice_remaining_us <= 0.0 {
                    let i = candidates.iter().position(|&c| c == a).unwrap();
                    let next = candidates[(i + 1) % candidates.len()];
                    self.active = Some(next);
                    self.slice_remaining_us = slice_for(next);
                }
            }
        }
    }

    fn reset(&mut self) {
        self.latched = None;
        self.active = None;
        self.slice_remaining_us = 0.0;
    }

    /// Not over budget (or too few candidates): normal squeeze stands.
    fn disengage(&mut self) -> MuxStatus {
        self.reset();
        MuxStatus::NotEngaged
    }

    /// Over budget, but multiplexing isn't affordable (wait bound can't meet the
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
            host_park_budget: 100 * 1024 * MIB, // large; budget not the constraint here
            seed_bandwidth_bps: 10 * 1024 * MIB, // ~10 GiB/s -> cheap switch, short slice
        }
    }
    fn g(id: GroupId, tier: u32, cap: u64, floor: u64) -> Group {
        Group { id, tier, weight: 100, managed: MemSpec { cap, floor } }
    }
    fn gw(id: GroupId, tier: u32, weight: u64) -> Group {
        Group { id, tier, weight, managed: MemSpec { cap: 3 * 1024 * MIB, floor: 0 } }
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

    /// Run `n` ticks. Each tick the `evicted` counter of any tenant with pages on
    /// host climbs (ongoing eviction = thrashing), so the thrash window fills.
    fn run(
        m: &mut TimeMultiplexer,
        usable: u64,
        groups: &[Group],
        base: &HashMap<GroupId, GroupStats>,
        n: u32,
    ) -> (MuxStatus, Vec<Directive>) {
        let mut stats = base.clone();
        let mut last = MuxStatus::NotEngaged;
        let mut ds = directives(groups);
        for _ in 0..n {
            for s in stats.values_mut() {
                if s.swapped > 0 {
                    s.evicted += 100 * MIB;
                }
            }
            ds = directives(groups);
            last = m.plan(usable, groups, &stats, PERIOD, &mut ds);
        }
        (last, ds)
    }

    #[test]
    fn does_not_engage_when_within_budget() {
        let mut m = TimeMultiplexer::new(cfg());
        let groups = vec![g(1, 0, 2 * 1024 * MIB, 128 * MIB), g(2, 0, 2 * 1024 * MIB, 128 * MIB)];
        let stats = HashMap::from([(1, st(500 * MIB, 0)), (2, st(400 * MIB, 0))]);
        let (status, _) = run(&mut m, 3 * 1024 * MIB, &groups, &stats, 10);
        assert_eq!(status, MuxStatus::NotEngaged);
    }

    #[test]
    fn engages_and_parks_all_but_active_when_over_budget() {
        let mut m = TimeMultiplexer::new(cfg());
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 128 * MIB), g(2, 0, 3 * 1024 * MIB, 128 * MIB)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(1500 * MIB, 500 * MIB))]);
        let (status, ds) = run(&mut m, 3 * 1024 * MIB, &groups, &stats, 10);
        let active = match status {
            MuxStatus::Engaged { active, parked, .. } => {
                assert_eq!(parked, 1);
                active
            }
            other => panic!("expected Engaged, got {other:?}"),
        };
        assert_eq!(find(&ds, active).compute, Compute::Active);
        assert!(find(&ds, active).swap_in);
        let parked = if active == 1 { 2 } else { 1 };
        assert_eq!(find(&ds, parked).compute, Compute::Detached);
        assert!(find(&ds, parked).evict_bytes > 0, "parked tenant is driven down");
    }

    #[test]
    fn stays_engaged_after_active_tenant_refills() {
        // gvisor-fury's blocker repro: once engaged, the active tenant gets its set
        // back (swapped -> 0, eviction stops), which previously reset its streak and
        // dropped it below two candidates, disengaging and oscillating. With the latch
        // it stays engaged.
        let mut m = TimeMultiplexer::new(cfg());
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let base = HashMap::from([(1, st(1800 * MIB, 200 * MIB)), (2, st(1800 * MIB, 700 * MIB))]);
        let (status, _) = run(&mut m, 3 * 1024 * MIB, &groups, &base, 10);
        let active = match status {
            MuxStatus::Engaged { active, .. } => active,
            other => panic!("expected Engaged before the refill, got {other:?}"),
        };
        // The active tenant has refilled (no cold pages, no eviction); the parked one
        // was squeezed and now holds almost all its set on host.
        let parked = if active == 1 { 2 } else { 1 };
        let refilled = HashMap::from([
            (active, GroupStats { resident: 2000 * MIB, evicted: 500 * MIB, swapped: 0 }),
            (parked, GroupStats { resident: 2 * MIB, evicted: 900 * MIB, swapped: 2498 * MIB }),
        ]);
        let mut ds = directives(&groups);
        let status = m.plan(3 * 1024 * MIB, &groups, &refilled, PERIOD, &mut ds);
        assert!(
            matches!(status, MuxStatus::Engaged { .. }),
            "must stay engaged after the active tenant refills, got {status:?}"
        );
    }

    #[test]
    fn active_slot_rotates_between_candidates() {
        let mut m = TimeMultiplexer::new(cfg());
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        run(&mut m, 3 * 1024 * MIB, &groups, &stats, 10); // engage
        let mut seen = HashSet::new();
        let mut live = stats.clone();
        for _ in 0..200 {
            for s in live.values_mut() {
                s.evicted += 100 * MIB;
            }
            let mut ds = directives(&groups);
            if let MuxStatus::Engaged { active, .. } = m.plan(3 * 1024 * MIB, &groups, &live, PERIOD, &mut ds) {
                seen.insert(active);
            }
        }
        assert_eq!(seen.len(), 2, "both tenants take turns as active");
    }

    #[test]
    fn slice_is_weight_proportional() {
        // A 3:1 weight pair: the heavier tenant's slice is ~3x the lighter one's.
        let mut m = TimeMultiplexer::new(cfg());
        let groups = vec![gw(1, 0, 300), gw(2, 0, 100)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        run(&mut m, 3 * 1024 * MIB, &groups, &stats, 10);
        // Collect the reported slice for each tenant as it becomes active.
        let mut slice_of: HashMap<GroupId, u64> = HashMap::new();
        let mut live = stats.clone();
        for _ in 0..400 {
            for s in live.values_mut() {
                s.evicted += 100 * MIB;
            }
            let mut ds = directives(&groups);
            if let MuxStatus::Engaged { active, slice_us, .. } = m.plan(3 * 1024 * MIB, &groups, &live, PERIOD, &mut ds) {
                slice_of.entry(active).or_insert(slice_us);
            }
        }
        let (s1, s2) = (slice_of[&1] as f64, slice_of[&2] as f64);
        assert!((s1 / s2 - 3.0).abs() < 0.3, "slice ratio ~3:1, got {:.2} ({s1} vs {s2})", s1 / s2);
    }

    #[test]
    fn higher_tier_is_never_parked() {
        let mut m = TimeMultiplexer::new(cfg());
        // tier 1 (higher) and tier 0 (lowest) both thrash; only tier 0 is a candidate,
        // so there is just ONE candidate -> no multiplexing.
        let groups = vec![g(1, 1, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        let (status, _) = run(&mut m, 1024 * MIB, &groups, &stats, 10);
        assert_eq!(status, MuxStatus::NotEngaged, "a lone lowest-tier tenant is not multiplexed");
    }

    #[test]
    fn cold_tail_without_ongoing_eviction_is_not_a_candidate() {
        // Both have cold pages on host (swapped>0) but their eviction counters are
        // flat — they fit their share with a cold tail, not thrashing. Driving plan
        // with constant stats keeps evicted flat, so the thrash window never fills.
        let mut m = TimeMultiplexer::new(cfg());
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        let mut last = MuxStatus::NotEngaged;
        for _ in 0..12 {
            let mut ds = directives(&groups);
            last = m.plan(3 * 1024 * MIB, &groups, &stats, PERIOD, &mut ds); // evicted never climbs
        }
        assert_eq!(last, MuxStatus::NotEngaged, "a flat cold tail is not thrashing");
    }

    #[test]
    fn falls_back_when_host_budget_too_small() {
        let mut c = cfg();
        c.host_park_budget = 10 * MIB; // tiny: can't hold a parked 2 GiB set
        let mut m = TimeMultiplexer::new(c);
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        let (status, _) = run(&mut m, 3 * 1024 * MIB, &groups, &stats, 10);
        assert_eq!(status, MuxStatus::FellBack, "no host RAM to park -> fall back to squeeze");
    }

    #[test]
    fn falls_back_when_wait_bound_cannot_meet_overhead_target() {
        // A very slow bandwidth makes the switch cost huge, so even the stall-bounded
        // slice is below the switch cost -> don't multiplex.
        let mut c = cfg();
        c.seed_bandwidth_bps = MIB; // 1 MiB/s: moving GiBs costs thousands of seconds
        c.max_stall_us = 500_000; // 0.5 s ceiling
        let mut m = TimeMultiplexer::new(c);
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        let (status, _) = run(&mut m, 3 * 1024 * MIB, &groups, &stats, 10);
        assert_eq!(status, MuxStatus::FellBack, "unaffordable switch cost -> fall back");
    }
}
