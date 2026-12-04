//! Device-memory eviction planner — faithful Rust port of `pkg/gpusched/memsched`.
//!
//! Eviction order (matches the Go, including the convergence fix):
//!
//! 1. a container over its managed cap -> back to cap, regardless of tier
//!    (overshoot within `cap_trim_tolerance` is left alone);
//! 2. device-wide pressure -> above the protected floor, lowest tier first:
//!    (a) take from containers more than `convergence_band` above their weighted
//!    fair share, down to that share, furthest first; (b) remainder in proportion
//!    to what each holds above its floor;
//! 4. at/below the floor -> evicted last, best-effort.
//!
//! Fair share (the piece a naive port gets wrong): the distributable pool is
//! `threshold - Σ pinned_used - Σ floors`, and a container's share is
//! `floor + weight/weightTotal · pool` — i.e. its protected floor PLUS a weighted
//! slice of what's left. Pinned memory counts toward device pressure but is never
//! evicted; only managed residency moves.

use crate::types::{Container, GroupId, Reported};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Evict {
    pub group: GroupId,
    pub bytes: u64,
    pub step: u32,
}

pub struct MemSched {
    physical: u64,
    headroom_per_container: u64,
    convergence_band: u64,
    cap_trim_tolerance: u64,
}

impl MemSched {
    pub fn new(physical: u64) -> Self {
        MemSched { physical, headroom_per_container: 0, convergence_band: 0, cap_trim_tolerance: 0 }
    }

    pub fn set_headroom_per_container(&mut self, bytes: u64) {
        self.headroom_per_container = bytes;
    }

    pub fn set_convergence(&mut self, band: u64, cap_trim_tolerance: u64) {
        self.convergence_band = band;
        self.cap_trim_tolerance = cap_trim_tolerance;
    }

    /// Pressure threshold: physical minus per-container headroom for every container.
    /// This is the device memory actually usable by managed residency — the same
    /// budget the over-budget time-multiplex policy compares working sets against.
    pub fn threshold(&self, n: usize) -> u64 {
        let h = (n as u64).saturating_mul(self.headroom_per_container);
        self.physical.saturating_sub(h)
    }

    /// How far reported device residency (pinned + managed) is below the threshold.
    pub fn slack(&self, containers: &[Container], reported: &HashMap<GroupId, Reported>) -> u64 {
        let t = self.threshold(containers.len());
        let dev: u64 = containers
            .iter()
            .map(|c| {
                let r = reported.get(&c.group).copied().unwrap_or_default();
                r.managed_resident + r.pinned_used
            })
            .sum();
        t.saturating_sub(dev)
    }

    pub fn plan(&self, containers: &[Container], reported: &HashMap<GroupId, Reported>) -> Vec<Evict> {
        let mut order: Vec<&Container> = containers.iter().collect();
        order.sort_by_key(|c| c.group);

        let rep = |g: GroupId| reported.get(&g).copied().unwrap_or_default();

        // Working managed residency the plan reduces; pinned never moves.
        let mut res: HashMap<GroupId, u64> =
            order.iter().map(|c| (c.group, rep(c.group).managed_resident)).collect();
        let mut device: f64 = order
            .iter()
            .map(|c| {
                let r = rep(c.group);
                (r.managed_resident + r.pinned_used) as f64
            })
            .sum();
        let pinned_total: f64 = order.iter().map(|c| rep(c.group).pinned_used as f64).sum();
        let floor_total: f64 = order.iter().map(|c| c.managed.floor as f64).sum();
        let weight_total: u64 = order.iter().map(|c| c.effective_weight()).sum();
        let threshold = self.threshold(order.len()) as f64;

        let mut plan: Vec<Evict> = Vec::new();

        // Step 1: trim anyone over its own managed cap, regardless of tier.
        for c in &order {
            let r = res[&c.group];
            if c.managed.cap != 0 && r > c.managed.cap + self.cap_trim_tolerance {
                do_evict(&mut plan, &mut res, &mut device, c.group, r - c.managed.cap, 1);
            }
        }

        let mut pool = threshold - pinned_total - floor_total;
        if pool < 0.0 {
            pool = 0.0;
        }
        let share = |c: &Container| -> f64 {
            fair_share(c.managed.floor, c.effective_weight(), weight_total, pool)
                .max(c.managed.floor as f64)
        };

        // Step 2, tier by tier from the lowest.
        for tier in tiers(&order) {
            if device <= threshold {
                break;
            }
            let members: Vec<&Container> = order.iter().copied().filter(|c| c.tier == tier).collect();

            // (a) furthest above share first, down to share, only if > band.
            while device > threshold {
                let mut best: Option<&Container> = None;
                let mut best_over = 0.0f64;
                for c in &members {
                    let over = res[&c.group] as f64 - share(c);
                    if over > self.convergence_band as f64 && over > best_over {
                        best = Some(*c);
                        best_over = over;
                    }
                }
                let Some(c) = best else { break };
                let amt = (device - threshold).min(best_over) as u64;
                if amt == 0 {
                    break;
                }
                do_evict(&mut plan, &mut res, &mut device, c.group, amt, 2);
            }

            // (b) remainder in proportion to what each holds above its floor.
            if device > threshold {
                evict_proportionally(&members, &mut plan, &mut res, &mut device, threshold);
            }
        }

        // Step 4: below the protected floors, best-effort and last.
        while device > threshold {
            let mut cands: Vec<&Container> =
                order.iter().copied().filter(|c| res[&c.group] > 0).collect();
            if cands.is_empty() {
                break;
            }
            cands.sort_by(|a, b| {
                a.tier.cmp(&b.tier).then_with(|| {
                    let da = res[&a.group] as f64
                        - fair_share(a.managed.floor, a.effective_weight(), weight_total, pool);
                    let db = res[&b.group] as f64
                        - fair_share(b.managed.floor, b.effective_weight(), weight_total, pool);
                    db.partial_cmp(&da).unwrap_or(std::cmp::Ordering::Equal)
                })
            });
            let c = cands[0];
            let amt = (device - threshold).min(res[&c.group] as f64) as u64;
            do_evict(&mut plan, &mut res, &mut device, c.group, amt, 4);
        }

        plan
    }
}

fn do_evict(
    plan: &mut Vec<Evict>,
    res: &mut HashMap<GroupId, u64>,
    device: &mut f64,
    group: GroupId,
    bytes: u64,
    step: u32,
) {
    let avail = res.get(&group).copied().unwrap_or(0);
    let b = bytes.min(avail);
    if b == 0 {
        return;
    }
    if let Some(r) = res.get_mut(&group) {
        *r -= b;
    }
    *device -= b as f64;
    plan.push(Evict { group, bytes: b, step });
}

/// `fairShare = floor + weightOr1(weight)/weightTotal · pool` (Go `fairShare`).
fn fair_share(floor: u64, weight: u64, weight_total: u64, pool: f64) -> f64 {
    let wt = if weight_total == 0 { 1.0 } else { weight_total as f64 };
    floor as f64 + (weight as f64) / wt * pool
}

fn evict_proportionally(
    members: &[&Container],
    plan: &mut Vec<Evict>,
    res: &mut HashMap<GroupId, u64>,
    device: &mut f64,
    threshold: f64,
) {
    let above: f64 = members
        .iter()
        .map(|c| {
            let r = res[&c.group];
            if r > c.managed.floor { (r - c.managed.floor) as f64 } else { 0.0 }
        })
        .sum();
    if above == 0.0 {
        return;
    }
    let need = (*device - threshold).min(above);
    let snapshot: Vec<(GroupId, u64, u64)> =
        members.iter().map(|c| (c.group, res[&c.group], c.managed.floor)).collect();
    for (g, r, floor) in snapshot {
        if r > floor {
            let take = (need * (r - floor) as f64 / above).ceil() as u64;
            do_evict(plan, res, device, g, take, 2);
        }
    }
}

fn tiers(order: &[&Container]) -> Vec<u32> {
    let mut v: Vec<u32> = order.iter().map(|c| c.tier).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// The admission invariant (Go `Manager.Admit`): Σ pinned caps + Σ managed floors
/// must fit physical. Managed caps are not reserved and may overcommit.
pub fn pinned_admission_fits(physical: u64, total_pinned_caps: u64, total_floors: u64) -> bool {
    total_pinned_caps + total_floors <= physical
}

#[cfg(test)]
mod tests {
    //! Vectors ported verbatim from `pkg/gpusched/memsched/memsched_test.go`
    //! (feat/broker-mem-enact). Names a/b map to group ids 1/2. Tiers:
    //! BestEffort=0, Standard=1, Reserved=2 (lower evicted first).
    use super::*;
    use crate::types::MemSpec;

    const BEST_EFFORT: u32 = 0;
    const STANDARD: u32 = 1;

    fn ctr(group: GroupId, tier: u32, cap: u64, floor: u64) -> Container {
        Container { group, tier, weight: 0, managed: MemSpec { cap, floor } }
    }
    fn rep(pairs: &[(GroupId, u64, u64)]) -> HashMap<GroupId, Reported> {
        // (group, pinned_used, managed_resident)
        pairs
            .iter()
            .map(|&(g, p, m)| (g, Reported { managed_resident: m, pinned_used: p }))
            .collect()
    }
    fn evicted_from(plan: &[Evict], group: GroupId) -> (u64, u32) {
        let mut bytes = 0;
        let mut last = 0;
        for e in plan {
            if e.group == group {
                bytes += e.bytes;
                last = e.step;
            }
        }
        (bytes, last)
    }
    fn total(plan: &[Evict]) -> u64 {
        plan.iter().map(|e| e.bytes).sum()
    }

    #[test]
    fn step1_over_managed_cap() {
        let m = MemSched::new(1000);
        let cs = vec![ctr(1, 0, 300, 0)];
        let plan = m.plan(&cs, &rep(&[(1, 0, 500)])); // 200 over cap
        assert_eq!(evicted_from(&plan, 1), (200, 1));
    }

    #[test]
    fn step2_lowest_tier_first() {
        let m = MemSched::new(1000);
        let cs = vec![ctr(1, STANDARD, 0, 0), ctr(2, BEST_EFFORT, 0, 0)];
        let plan = m.plan(&cs, &rep(&[(1, 0, 600), (2, 0, 600)])); // device 1200
        assert_eq!(evicted_from(&plan, 1).0, 0, "standard tier spared");
        assert_eq!(evicted_from(&plan, 2), (200, 2), "best-effort gives 200 at step 2");
    }

    #[test]
    fn step3_converges_toward_fair_share() {
        let m = MemSched::new(900);
        let cs = vec![ctr(1, 0, 0, 0), ctr(2, 0, 0, 0)];
        let plan = m.plan(&cs, &rep(&[(1, 0, 600), (2, 0, 500)])); // fair 450 each
        assert_eq!(evicted_from(&plan, 1).0, 150, "a 600 -> 450");
        assert_eq!(evicted_from(&plan, 2).0, 50, "b 500 -> 450");
    }

    #[test]
    fn never_below_share_while_another_above() {
        let m = MemSched::new(1000);
        let cs = vec![ctr(1, 0, 0, 0), ctr(2, 0, 0, 0)];
        let plan = m.plan(&cs, &rep(&[(1, 0, 520), (2, 0, 900)])); // fair 500; need 420
        assert_eq!(evicted_from(&plan, 2).0, 400, "b to its 500 share");
        assert_eq!(evicted_from(&plan, 1).0, 20, "a to its 500 share");
        // At the fair split there is nothing left to do.
        let plan2 = m.plan(&cs, &rep(&[(1, 0, 500), (2, 0, 500)]));
        assert!(plan2.is_empty(), "stable at the split, got {plan2:?}");
    }

    #[test]
    fn convergence_band_ignores_jitter() {
        let mut m = MemSched::new(1000);
        m.set_convergence(64, 0);
        let cs = vec![ctr(1, 0, 0, 0), ctr(2, 0, 0, 0)];
        let plan = m.plan(&cs, &rep(&[(1, 0, 530), (2, 0, 900)])); // a 30 over (in band), b 400 over
        assert!(evicted_from(&plan, 2).0 >= 400, "b gives its overshoot");
        assert!(evicted_from(&plan, 1).0 < 30, "a gives under its jitter");
        assert!(1050 - total(&plan) <= 1000, "device brought to <= threshold");
    }

    #[test]
    fn within_band_taken_proportionally() {
        let mut m = MemSched::new(1000);
        m.set_convergence(64, 0);
        let cs = vec![ctr(1, 0, 0, 0), ctr(2, 0, 0, 0)];
        let plan = m.plan(&cs, &rep(&[(1, 0, 520), (2, 0, 530)])); // both in band; need 50
        let ea = evicted_from(&plan, 1).0;
        let eb = evicted_from(&plan, 2).0;
        assert!(ea > 0 && eb > 0, "shared, not from one: a {ea} b {eb}");
        assert!(ea <= eb, "a holds less above floor, gives no more: a {ea} b {eb}");
    }

    #[test]
    fn cap_trim_tolerance() {
        let mut m = MemSched::new(1000);
        m.set_convergence(0, 64);
        let cs = vec![ctr(1, 0, 300, 0)];
        assert!(m.plan(&cs, &rep(&[(1, 0, 340)])).is_empty(), "40 over within tolerance");
        assert_eq!(evicted_from(&m.plan(&cs, &rep(&[(1, 0, 400)])), 1), (100, 1), "100 over trimmed");
    }

    #[test]
    fn slack_with_headroom_and_pinned() {
        let mut m = MemSched::new(1000);
        m.set_headroom_per_container(100);
        let cs = vec![ctr(1, 0, 0, 0), ctr(2, 0, 0, 0)]; // threshold 800
        assert_eq!(m.slack(&cs, &rep(&[(1, 50, 300), (2, 50, 200)])), 200); // device 600
        assert_eq!(m.slack(&cs, &rep(&[(1, 50, 300), (2, 50, 500)])), 0); // device 900 > 800
    }

    #[test]
    fn step4_below_floor_last() {
        let m = MemSched::new(500);
        let cs = vec![ctr(1, 0, 0, 400), ctr(2, 0, 0, 400)]; // floors sum 800 > physical
        let plan = m.plan(&cs, &rep(&[(1, 0, 400), (2, 0, 400)])); // device 800
        assert!(800 - total(&plan) <= 500, "brought to <= 500");
        assert!(plan.iter().any(|e| e.step == 4), "a step-4 eviction, got {plan:?}");
    }

    #[test]
    fn protected_floor_spares_hot_set() {
        let m = MemSched::new(500);
        let cs = vec![ctr(1, 0, 0, 300), ctr(2, 0, 0, 0)];
        let plan = m.plan(&cs, &rep(&[(1, 0, 400), (2, 0, 300)])); // device 700
        assert_eq!(evicted_from(&plan, 1).0, 0, "floor-protected a spared");
        assert_eq!(evicted_from(&plan, 2).0, 200, "b (floor 0) gives 200");
    }

    #[test]
    fn plan_empty_when_under_physical() {
        let m = MemSched::new(1000);
        let cs = vec![ctr(1, 0, 0, 0), ctr(2, 0, 0, 0)];
        assert!(m.plan(&cs, &rep(&[(1, 0, 400), (2, 0, 300)])).is_empty()); // device 700
    }

    #[test]
    fn admit_pinned_plus_floors_must_fit() {
        // a(pinned 400, floor 100) + b(400,100) = 1000 fits; +c(100,100) = 1100 exceeds.
        assert!(pinned_admission_fits(1000, 400 + 400, 100 + 100));
        assert!(!pinned_admission_fits(1000, 400 + 400 + 100, 100 + 100 + 100));
    }

    #[test]
    fn admit_managed_caps_overcommit() {
        // Managed caps are not reserved: two 2000-cap tenants on a 1000 GPU still admit
        // (only pinned caps + floors count, here 0).
        assert!(pinned_admission_fits(1000, 0, 0));
    }
}
