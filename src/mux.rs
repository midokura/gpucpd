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

/// Ticks the active tenant must stay idle before its slice is ended early.
pub const MUX_IDLE_ROTATE_TICKS: u32 = 5;

/// Sliding window for the weighted fair-share accounting that governs wakeup
/// preemption — a few rotation cycles, so a periodic tenant that idled builds a
/// real deficit while a balanced pair's deficits stay small.
pub const MUX_FAIRNESS_WINDOW_US: f64 = 60_000_000.0;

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
    /// Deficit (us) a willing waker must exceed to preempt mid-slice. `None` defaults
    /// to one slice: a tenant only preempts when it has fallen more than a full slice
    /// behind its weighted share, so a fairly-rotating pair doesn't churn. Lowering it
    /// (e.g. toward one switch cost) makes a woken tenant preempt sooner, but where
    /// the switch cost approaches the woken tenant's period (fury's T400: ~2 s ≈ A's
    /// 2 s), it only buys switching overhead and doubles eviction without helping —
    /// so it's a per-GPU knob (`--mux-preempt-deficit-ms`), not a lower default.
    pub preempt_deficit_us: Option<f64>,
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
            preempt_deficit_us: None, // default: one slice (set per GPU via flag)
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
    /// `overhead_permille` is the achieved switching overhead switch_cost/slice ×1000
    /// (the design targets `overhead_target`, but a slice pinned at the stall ceiling
    /// can exceed it — on the T400 ~2 s switches at a 10 s slice gave ~200‰).
    Engaged { active: GroupId, parked: usize, slice_us: u64, overhead_permille: u32 },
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
    /// Wall time the current active tenant has held the device since the last switch.
    residency_us: f64,
    bandwidth_bps: f64,
    /// Consecutive ticks the active tenant has been idle (not computing, not pulling
    /// its set in). Past `MUX_IDLE_ROTATE_TICKS` (and once the switch-in is amortized)
    /// the slice ends early so a parked tenant gets the device it isn't using.
    active_idle_ticks: u32,
    /// The active tenant's resident increase (refill) observed this tick.
    last_active_refill: u64,
    /// Decayed active-wall-time per candidate over ~`MUX_FAIRNESS_WINDOW_US`, the
    /// credit a weighted waker's preemption is judged against (CFS-style).
    service_us: HashMap<GroupId, f64>,
    /// Tenants that left the device via the idle yield and haven't shown activity
    /// since. Only these are assumed NOT to want the device — a tenant parked by
    /// slice expiry or preemption while working keeps wanting, because the gpusched
    /// signal can't see a context stalled mid-kernel under detach.
    yielded_idle: HashSet<GroupId>,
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
            residency_us: 0.0,
            active_idle_ticks: 0,
            last_active_refill: 0,
            service_us: HashMap::new(),
            yielded_idle: HashSet::new(),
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
        self.last_active_refill = 0;
        for g in groups {
            let now = stats.get(&g.id).map(|s| s.resident).unwrap_or(0);
            let prev = self.prev_resident.insert(g.id, now);
            if Some(g.id) == active {
                if let Some(p) = prev {
                    let refill = now.saturating_sub(p); // increase only
                    self.last_active_refill = refill;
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
        busy: Option<&HashSet<GroupId>>,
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

        // Is the current active tenant using the device? It wants to run if it is
        // computing (gpusched's active flag, one tick lagged via `busy`) or still
        // refilling its set. Without a compute source (`busy` None) we can't tell idle
        // from compute-bound, so we treat it as always wanting (full slices, no
        // idle/preempt — the pre-work-conservation behaviour).
        let incumbent_wants = match (busy, self.active) {
            (Some(busy), Some(a)) if candidates.contains(&a) => {
                busy.contains(&a) || self.last_active_refill >= (16 << 20)
            }
            _ => true,
        };

        // Schedule the active slot: weighted slices for overhead control, plus
        // CFS-style wakeup preemption so a parked tenant that is below its weighted
        // share and has pending work (gpusched-active) can reclaim the device, and an
        // idle incumbent yields once its switch-in is amortized.
        self.schedule(&candidates, period_us, base, mean_w, &weights, switch, busy, incumbent_wants);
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
        let overhead_permille = if active_slice > 0.0 { (switch / active_slice * 1000.0) as u32 } else { 0 };
        MuxStatus::Engaged {
            active,
            parked: candidates.len() - 1,
            slice_us: active_slice as u64,
            overhead_permille,
        }
    }

    /// Pick / rotate the active tenant. A tenant holds the device for its weighted
    /// slice (base × w/mean, the overhead control), but three things can switch
    /// sooner, each guarded so bursty tenants can't ping-pong at ~100% overhead:
    ///   * idle yield: once the incumbent has been idle for `MUX_IDLE_ROTATE_TICKS`
    ///     AND held at least one switch cost (so its own switch-in is amortized), hand
    ///     the device to a waiting tenant;
    ///   * wakeup preemption: a parked tenant that has pending work (gpusched-active)
    ///     and is below its weighted share by more than a slice reclaims the device,
    ///     once the incumbent has had its minimum residency (one switch cost);
    ///   * slice expiry: the weighted slice elapsed — rotate to the neediest waker.
    ///
    /// The waker chosen is always the one furthest below its share.
    #[allow(clippy::too_many_arguments)]
    fn schedule(
        &mut self,
        candidates: &[GroupId],
        period_us: f64,
        base: f64,
        mean_w: f64,
        weights: &HashMap<GroupId, u64>,
        switch_cost_us: f64,
        busy: Option<&HashSet<GroupId>>,
        incumbent_wants: bool,
    ) {
        self.service_us.retain(|k, _| candidates.contains(k));
        self.yielded_idle.retain(|k| candidates.contains(k));
        for &id in candidates {
            self.service_us.entry(id).or_insert(0.0);
        }
        // Decay the service window so only recent activity counts toward shares.
        let decay = (-period_us / MUX_FAIRNESS_WINDOW_US).exp();
        for v in self.service_us.values_mut() {
            *v *= decay;
        }
        // A tenant the driver reports computing has clearly woken: it wants the device
        // again, so clear its "yielded idle" mark.
        if let Some(b) = busy {
            self.yielded_idle.retain(|id| !b.contains(id));
        }
        let slice_for = |id: GroupId| base * (weights[&id] as f64 / mean_w);

        let incumbent = self.active.filter(|a| candidates.contains(a));
        let a = match incumbent {
            None => {
                // (Re)seed on the neediest candidate (all ~0 at engage -> the first).
                let a = *candidates
                    .iter()
                    .max_by(|&&x, &&y| self.deficit(x, weights).total_cmp(&self.deficit(y, weights)))
                    .unwrap();
                self.active = Some(a);
                self.residency_us = 0.0;
                self.active_idle_ticks = 0;
                self.yielded_idle.remove(&a);
                *self.service_us.get_mut(&a).unwrap() += period_us;
                return;
            }
            Some(a) => a,
        };
        // The incumbent is the only tenant actually on the device this tick.
        *self.service_us.get_mut(&a).unwrap() += period_us;
        self.residency_us += period_us;
        if incumbent_wants {
            self.active_idle_ticks = 0;
        } else {
            self.active_idle_ticks += 1;
        }

        // Whether a parked tenant wants the device. The gpusched `active` flag is
        // BLIND to a tenant stalled mid-kernel under detach (its GPFIFO entry is
        // already consumed, GP_PUT doesn't advance while it faults, so it reads
        // active=0). So a parked tenant is assumed to want the device — every latched
        // candidate is an over-budget thrasher by construction — UNLESS it left via
        // the idle yield and hasn't shown activity since. The incumbent's own want is
        // the compute/refill signal.
        let wants = |id: GroupId| -> bool {
            if id == a {
                incumbent_wants
            } else {
                match busy {
                    Some(b) => b.contains(&id) || !self.yielded_idle.contains(&id),
                    None => true,
                }
            }
        };

        // Neediest other candidate overall (for slice rotation, which must proceed
        // whatever the blind signal says) and neediest that wants (for idle yield and
        // wakeup preemption).
        let mut neediest_any: Option<GroupId> = None;
        let mut neediest_wanting: Option<GroupId> = None;
        let (mut best_any, mut best_wanting) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for &id in candidates {
            if id == a {
                continue;
            }
            let d = self.deficit(id, weights);
            if d > best_any {
                best_any = d;
                neediest_any = Some(id);
            }
            if wants(id) && d > best_wanting {
                best_wanting = d;
                neediest_wanting = Some(id);
            }
        }

        let min_resident = self.residency_us >= switch_cost_us;
        let idle = self.active_idle_ticks >= MUX_IDLE_ROTATE_TICKS;
        let slice_expired = self.residency_us >= slice_for(a);

        // Three ways to switch, each guarded against ping-pong:
        //  * idle yield — incumbent idle and its switch-in amortized; hand to a willing
        //    waker (its own voluntary departure is marked so it isn't instantly recalled);
        //  * slice expiry — the weighted slice elapsed; rotate to the neediest candidate
        //    regardless of the blind signal, so nobody waits past the stall bound;
        //  * wakeup preemption — a willing waker is below its weighted share by more than
        //    the preempt deficit (default one slice, so a fairly-rotating pair doesn't
        //    trigger), once the incumbent has had its minimum residency.
        let (switch_to, via_idle) = if idle && min_resident && neediest_wanting.is_some() {
            (neediest_wanting, true)
        } else if slice_expired {
            (neediest_any, false)
        } else if min_resident
            && neediest_wanting.is_some_and(|w| self.deficit(w, weights) > self.cfg.preempt_deficit_us.unwrap_or(base))
        {
            (neediest_wanting, false)
        } else {
            (None, false)
        };
        if let Some(w) = switch_to {
            if via_idle {
                self.yielded_idle.insert(a); // the incumbent chose to leave while idle
            }
            self.yielded_idle.remove(&w); // the next tenant is being scheduled -> wants
            self.active = Some(w);
            self.residency_us = 0.0;
            self.active_idle_ticks = 0;
        }
    }

    /// How far a candidate is below its weighted share of recent service (us). A
    /// periodic tenant that idled builds a large positive deficit; a tenant that has
    /// been getting its share sits near zero or negative.
    fn deficit(&self, id: GroupId, weights: &HashMap<GroupId, u64>) -> f64 {
        let total: f64 = self.service_us.values().sum();
        let wsum: f64 = self.service_us.keys().map(|k| weights.get(k).copied().unwrap_or(1) as f64).sum();
        let w = weights.get(&id).copied().unwrap_or(1) as f64;
        let share = if wsum > 0.0 { total * w / wsum } else { 0.0 };
        share - self.service_us.get(&id).copied().unwrap_or(0.0)
    }

    fn reset(&mut self) {
        self.latched = None;
        self.active = None;
        self.residency_us = 0.0;
        self.active_idle_ticks = 0;
        self.service_us.clear();
        self.yielded_idle.clear();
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
            preempt_deficit_us: None, // default: one slice (the tests that need a lower one set it)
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
            last = m.plan(usable, groups, &stats, PERIOD, None, &mut ds);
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
        let status = m.plan(3 * 1024 * MIB, &groups, &refilled, PERIOD, None, &mut ds);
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
            if let MuxStatus::Engaged { active, .. } = m.plan(3 * 1024 * MIB, &groups, &live, PERIOD, None, &mut ds) {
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
            if let MuxStatus::Engaged { active, slice_us, .. } = m.plan(3 * 1024 * MIB, &groups, &live, PERIOD, None, &mut ds) {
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
            last = m.plan(3 * 1024 * MIB, &groups, &stats, PERIOD, None, &mut ds); // evicted never climbs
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

    /// Engage, then report which tenant ended up active and its partner.
    fn engage_pair(m: &mut TimeMultiplexer, groups: &[Group], stats: &HashMap<GroupId, GroupStats>) -> (GroupId, GroupId) {
        let (status, _) = run(m, 3 * 1024 * MIB, groups, stats, 10);
        let active = match status {
            MuxStatus::Engaged { active, .. } => active,
            other => panic!("expected Engaged, got {other:?}"),
        };
        (active, if active == 1 { 2 } else { 1 })
    }

    #[test]
    fn idle_incumbent_yields_to_a_waiting_tenant() {
        // Once the active tenant is idle (not in `busy`) and its switch-in is amortized,
        // it hands the device to a parked tenant that wants to run.
        let mut m = TimeMultiplexer::new(cfg());
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        let (_active, parked) = engage_pair(&mut m, &groups, &stats);
        let busy = HashSet::from([parked]); // active is idle; the parked tenant wants in
        let mut rotated = false;
        for _ in 0..(MUX_IDLE_ROTATE_TICKS + 3) {
            let mut ds = directives(&groups);
            if let MuxStatus::Engaged { active: a, .. } =
                m.plan(3 * 1024 * MIB, &groups, &stats, PERIOD, Some(&busy), &mut ds)
            {
                if a == parked {
                    rotated = true;
                }
            }
        }
        assert!(rotated, "an idle incumbent yields to a waiting tenant");
    }

    #[test]
    fn continuous_pair_does_not_ping_pong_faster_than_min_residency() {
        // Two tenants both continuously wanting the device will trade it back and
        // forth (each is below the other's share once it has waited), but the
        // min-residency guard (>= one switch cost) must stop them switching every
        // tick — otherwise the overhead approaches 100%.
        let mut m = TimeMultiplexer::new(cfg());
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        let (x, y) = engage_pair(&mut m, &groups, &stats);
        let busy = HashSet::from([x, y]); // both always want
        // switch cost here is ~0.5 s = 5 ticks at a 100 ms period.
        let min_gap_ticks = 4i64;
        let mut switch_ticks = Vec::new();
        let mut prev: Option<GroupId> = None;
        for t in 0..300i64 {
            let mut ds = directives(&groups);
            if let MuxStatus::Engaged { active, .. } =
                m.plan(3 * 1024 * MIB, &groups, &stats, PERIOD, Some(&busy), &mut ds)
            {
                if prev != Some(active) {
                    if prev.is_some() {
                        switch_ticks.push(t);
                    }
                    prev = Some(active);
                }
            }
        }
        assert!(switch_ticks.len() >= 2, "a continuous pair does rotate");
        for w in switch_ticks.windows(2) {
            assert!(w[1] - w[0] >= min_gap_ticks, "no ping-pong faster than min residency: gap {}", w[1] - w[0]);
        }
    }

    #[test]
    fn preempt_deficit_flag_makes_a_waker_preempt_sooner() {
        // The --mux-preempt-deficit-ms knob: with a lower threshold a below-share
        // waker preempts the incumbent earlier. Two continuous tenants; measure the
        // first hand-off under the default (one slice) vs a one-switch-cost threshold.
        let first_switch = |preempt_deficit_us: Option<f64>| -> i64 {
            let mut c = cfg();
            c.preempt_deficit_us = preempt_deficit_us;
            let mut m = TimeMultiplexer::new(c);
            let groups = vec![g(1, 0, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
            let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
            let (x, y) = engage_pair(&mut m, &groups, &stats);
            let busy = HashSet::from([x, y]);
            let start = x;
            for t in 0..600i64 {
                let mut ds = directives(&groups);
                if let MuxStatus::Engaged { active, .. } =
                    m.plan(3 * 1024 * MIB, &groups, &stats, PERIOD, Some(&busy), &mut ds)
                {
                    if active != start {
                        return t;
                    }
                }
            }
            i64::MAX
        };
        let default_switch = first_switch(None);
        let lowered_switch = first_switch(Some(500_000.0)); // 0.5 s ~= one switch cost here
        assert!(
            lowered_switch < default_switch,
            "a lower preempt deficit hands off sooner (lowered {lowered_switch} < default {default_switch})"
        );
    }

    #[test]
    fn slice_expiry_rotates_to_a_parked_tenant_reading_idle() {
        // gvisor-fury's a3c252a regression: a tenant parked while stalled mid-kernel
        // reads gpusched-idle (its GPFIFO entry already consumed, GP_PUT frozen under
        // detach), so it never appears in `busy`. It must still get the device at slice
        // expiry — it is an over-budget thrasher by construction — not wait until the
        // other pod exits (B was parked ~60 s and completed one pass).
        let mut m = TimeMultiplexer::new(cfg());
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        let (incumbent, parked) = engage_pair(&mut m, &groups, &stats);
        let busy = HashSet::from([incumbent]); // incumbent computes; parked reads idle forever
        let mut first_parked = None;
        for t in 0..200u32 {
            let mut ds = directives(&groups);
            if let MuxStatus::Engaged { active, .. } =
                m.plan(3 * 1024 * MIB, &groups, &stats, PERIOD, Some(&busy), &mut ds)
            {
                if active == parked {
                    first_parked = Some(t);
                    break;
                }
            }
        }
        // It gets the device within a bounded time — via preemption (it is below its
        // share and assumed to want) or slice expiry — never only after the other exits.
        assert!(first_parked.is_some(), "a parked idle-reading tenant still gets the device, not starved");
    }

    #[test]
    fn periodic_tenant_is_not_starved_by_a_continuous_one() {
        // fury's A/B workload in miniature: a periodic tenant (short bursts, idle
        // between) sharing with a continuous one at equal weight. The periodic tenant
        // must be served repeatedly — not starved behind the continuous tenant's
        // slices — while the continuous one, which demands more, keeps most of the
        // device.
        let mut m = TimeMultiplexer::new(cfg());
        let groups = vec![g(1, 0, 3 * 1024 * MIB, 0), g(2, 0, 3 * 1024 * MIB, 0)];
        let stats = HashMap::from([(1, st(2 * 1024 * MIB, 500 * MIB)), (2, st(2 * 1024 * MIB, 500 * MIB))]);
        let (cont, periodic) = engage_pair(&mut m, &groups, &stats);
        let (mut cont_ticks, mut periodic_ticks, mut periodic_turns) = (0u32, 0u32, 0u32);
        let mut was_periodic = false;
        for t in 0..1000u32 {
            // Continuous tenant always busy; periodic tenant busy for a 3-tick burst
            // every 40 ticks.
            let mut busy = HashSet::from([cont]);
            if t % 40 < 3 {
                busy.insert(periodic);
            }
            let mut ds = directives(&groups);
            if let MuxStatus::Engaged { active, .. } =
                m.plan(3 * 1024 * MIB, &groups, &stats, PERIOD, Some(&busy), &mut ds)
            {
                if active == periodic {
                    periodic_ticks += 1;
                    periodic_turns += u32::from(!was_periodic);
                    was_periodic = true;
                } else {
                    cont_ticks += 1;
                    was_periodic = false;
                }
            }
        }
        assert!(periodic_turns >= 3, "periodic tenant served repeatedly, not starved (turns={periodic_turns})");
        assert!(
            cont_ticks > periodic_ticks,
            "the continuous tenant keeps most of the device ({cont_ticks} vs {periodic_ticks})"
        );
    }
}
