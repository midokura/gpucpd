//! Per-GPU scheduling: one memory planner (`Controller`/MemSched), credit planner
//! (`ComputeEnforcer`) and optional time-multiplex (`TimeMultiplexer`) per GPU, keyed
//! on the tenant's `gpu_uuid` from its P0 Hello.
//!
//! A node with one GPU — or whose Hellos omit the UUID — has a single default domain
//! (`uuid = ""`, an unscoped gpusched handle, the global `--physical-mib`), and the
//! whole path reduces to exactly what the single-GPU daemon did: one `Controller`, one
//! credit planner, one mux, unscoped `ts/detach/attach`, and the same per-group gmem
//! SET + forget sequence. Multi-GPU just runs several such domains and routes each
//! GPU's gpusched commands with a `dev <bus>` suffix.
//!
//! Memory is the one place the domains meet: a sandbox may span several GPUs (its Hello
//! lists several UUIDs), so its gmem group is planned in each of those domains and the
//! daemon applies the **smallest** cap across them (the most restrictive window), as the
//! Go side does. Compute stays fully per-GPU (each GPU's runlist is independent).

use crate::compute::{ComputeClient, ComputeControl, ComputeEnforcer, CreditParams, NullCompute, ProcGpusched};
use crate::cpuweight::CpuDeprioritizer;
use crate::gpu::GpuTopology;
use crate::mux::{MuxConfig, MuxStatus, TimeMultiplexer};
use crate::registry::Registry;
use crate::sched::gcgroup::{Compute, Controller, Group};
use crate::swap::{Forget, GmemControl};
use crate::types::{GroupId, GroupStats};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

const MIB: u64 = 1 << 20;

/// Everything needed to spin up a per-GPU domain on demand (shared across domains).
pub struct DomainConfig {
    pub topology: GpuTopology,
    pub default_physical: u64,
    pub headroom_per_container: u64,
    /// (convergence band, cap-trim tolerance, swap-in slack).
    pub convergence: (u64, u64, u64),
    pub credit: CreditParams,
    /// `Some` enables the time-multiplex policy on every domain; `None` disables it.
    pub mux: Option<MuxConfig>,
    /// Path to the gpusched control file, or `None` for `NullCompute` (no compute enact).
    pub gpusched_path: Option<String>,
    /// Whether the mux may use the driver's idle signal (true iff a gpusched path is set).
    pub track_idle: bool,
}

/// One GPU's scheduling state.
struct GpuDomain {
    uuid: String,
    ctrl: Controller,
    enforcer: ComputeEnforcer,
    mux: Option<TimeMultiplexer>,
    compute: Box<dyn ComputeControl>,
    prev_mux_key: (u8, GroupId),
}

fn make_domain(cfg: &DomainConfig, uuid: &str) -> GpuDomain {
    // Per-UUID override if the topology has one, else the global default. (The default
    // domain, uuid "", is always the global default.)
    let physical = cfg.topology.physical_override(uuid).unwrap_or(cfg.default_physical);
    let mut ctrl = Controller::new(physical);
    ctrl.set_device_headroom_per_container(cfg.headroom_per_container);
    ctrl.set_convergence(cfg.convergence.0, cfg.convergence.1, cfg.convergence.2);
    let compute: Box<dyn ComputeControl> = match &cfg.gpusched_path {
        Some(path) => match (!uuid.is_empty()).then(|| cfg.topology.bus_for(uuid)).flatten() {
            Some(bus) => {
                eprintln!("gpucpd: gpu domain {uuid} -> gpusched dev {bus}, physical {} MiB", physical / MIB);
                Box::new(ProcGpusched::with_dev(path, bus))
            }
            None => {
                if !uuid.is_empty() {
                    eprintln!("gpucpd: gpu domain {uuid}: no PCI bus in topology; using an unscoped gpusched handle");
                }
                Box::new(ProcGpusched::new(path))
            }
        },
        None => Box::new(NullCompute),
    };
    GpuDomain {
        uuid: uuid.to_string(),
        ctrl,
        enforcer: ComputeEnforcer::with_params(cfg.credit),
        mux: cfg.mux.map(TimeMultiplexer::new),
        compute,
        prev_mux_key: (0, 0),
    }
}

/// The orchestrator: owns the per-GPU domains and the optional CPU-park throttle, and
/// drives one control period across all of them.
pub struct Scheduler {
    cfg: DomainConfig,
    domains: BTreeMap<String, GpuDomain>, // ordered for deterministic logging/iteration
    cpu_deprio: Option<CpuDeprioritizer>,
    shadow: bool,
}

impl Scheduler {
    pub fn new(cfg: DomainConfig, cpu_deprio: Option<CpuDeprioritizer>, shadow: bool) -> Self {
        Scheduler { cfg, domains: BTreeMap::new(), cpu_deprio, shadow }
    }

    /// Crash recovery before the first tick: a prior instance may have died holding a
    /// tenant detached. An unscoped poll+attach re-attaches every pid the driver reports
    /// on every GPU (attach is idempotent), which is all we can do before any Hello tells
    /// us the GPU topology. Mirrors the single-GPU `startup_reattach`.
    pub fn startup_reattach(&mut self) {
        if self.shadow {
            return;
        }
        let mut compute: Box<dyn ComputeControl> = match &self.cfg.gpusched_path {
            Some(path) => Box::new(ProcGpusched::new(path)),
            None => return, // NullCompute: nothing to recover
        };
        ComputeEnforcer::new().startup_reattach(compute.as_mut());
    }

    /// Graceful shutdown: re-attach every tenant any domain holds detached, and restore
    /// every CPU-throttled pod. Never leaves a tenant frozen or a pod throttled.
    pub fn shutdown(&mut self) {
        if self.shadow {
            return;
        }
        for d in self.domains.values_mut() {
            d.enforcer.shutdown_attach_all(d.compute.as_mut());
        }
        if let Some(dep) = self.cpu_deprio.as_mut() {
            dep.restore_all();
        }
    }

    /// One control period across every GPU domain.
    pub fn tick(&mut self, registry: &Arc<Mutex<Registry>>, gmem: &mut dyn GmemControl, period_us: f64) {
        // Registry snapshot: the tenants, their GPU assignment, and their Sentry pids.
        let (groups, assign, reg_pids) = {
            let r = registry.lock().unwrap();
            let groups = r.groups();
            let assign = r.group_gpus();
            let reg_pids: HashMap<GroupId, u32> =
                groups.iter().map(|g| (g.id, r.get(g.id).map(|e| e.sentry_pid).unwrap_or(0))).collect();
            (groups, assign, reg_pids)
        };

        // Global kernel view + counters (the gmem device is shared across GPUs).
        let listed = gmem.list_groups().ok();
        let kernel = listed.clone().unwrap_or_default();
        let mut ids: Vec<GroupId> = kernel.clone();
        for g in &groups {
            if !ids.contains(&g.id) {
                ids.push(g.id);
            }
        }
        let mut stats = HashMap::new();
        for id in ids {
            if let Ok(s) = gmem.read_group(id) {
                stats.insert(id, s);
            }
        }

        // Partition tenants into GPU domains. A group with no UUID lands in the default
        // domain (""); a group on several GPUs lands in each of them.
        let mut by_domain: BTreeMap<String, Vec<Group>> = BTreeMap::new();
        for g in &groups {
            match assign.get(&g.id) {
                Some(uuids) if !uuids.is_empty() => {
                    for u in uuids {
                        by_domain.entry(u.clone()).or_default().push(*g);
                    }
                }
                _ => by_domain.entry(String::new()).or_default().push(*g),
            }
        }

        let track_idle = self.cfg.track_idle;
        let shadow = self.shadow;
        // group -> (smallest cap across its domains, floor). Fed to the single global SET.
        let mut caps: HashMap<GroupId, (u64, u64)> = HashMap::new();
        // group -> sentry pid for every tenant parked (Detached while its mux is engaged).
        let mut parked: HashMap<GroupId, u32> = HashMap::new();

        for (key, gd_groups) in &by_domain {
            let stats_d: HashMap<GroupId, GroupStats> =
                gd_groups.iter().filter_map(|g| stats.get(&g.id).map(|s| (g.id, *s))).collect();
            // get-or-create the domain (borrow cfg separately from domains).
            let cfg = &self.cfg;
            let domain = self.domains.entry(key.clone()).or_insert_with(|| make_domain(cfg, key));

            let (caps_d, parked_d) =
                run_domain(domain, gd_groups, &stats_d, &reg_pids, period_us, track_idle, shadow);

            for (g, (cap, floor)) in caps_d {
                caps.entry(g)
                    .and_modify(|e| {
                        e.0 = e.0.min(cap); // smallest window across GPUs
                        e.1 = e.1.max(floor);
                    })
                    .or_insert((cap, floor));
            }
            parked.extend(parked_d);
        }

        if shadow {
            return; // planned + logged per domain; never touch the device
        }

        // One SET per group, with the smallest cap across its domains. Write only to a
        // group the kernel has (SET is get-or-create; conjuring an absent group leaks it).
        for g in &groups {
            let Some(&(cap, floor)) = caps.get(&g.id) else { continue };
            if listed.as_ref().is_some_and(|k| !k.contains(&g.id)) {
                continue;
            }
            if let Err(e) = gmem.set_group_limit(g.id, cap, floor) {
                eprintln!("gpucpd: set_group_limit(group={} cap={cap} floor={floor}) failed: {e}", g.id);
            }
        }

        // Free kernel groups no registered tenant owns (same policy as single-GPU).
        if let Some(kernel) = &listed {
            for &id in kernel {
                if groups.iter().any(|g| g.id == id) {
                    continue;
                }
                match gmem.forget_group(id) {
                    Ok(Forget::Freed) => eprintln!("gpucpd: freed unowned gmem group {id:#x}"),
                    Ok(Forget::InUse) | Ok(Forget::NotFound) => {}
                    Err(e) => eprintln!("gpucpd: forget_group({id:#x}) failed: {e}"),
                }
            }
        }

        // CPU-park throttle: union of parked tenants across GPUs (a pod parked on any
        // engaged GPU spins a core). reconcile restores anything no longer parked.
        if let Some(dep) = self.cpu_deprio.as_mut() {
            dep.reconcile(&parked);
        }
    }

    /// Number of live GPU domains (for tests/status).
    #[cfg(test)]
    fn domain_count(&self) -> usize {
        self.domains.len()
    }
}

/// Plan and enact one GPU domain: memory caps (returned for the global SET), compute
/// detach/attach (enacted here on this domain's gpusched handle), and the parked set
/// (for the CPU throttle). Does not touch gmem — that is global. In shadow it only logs.
#[allow(clippy::type_complexity)]
fn run_domain(
    domain: &mut GpuDomain,
    groups: &[Group],
    stats: &HashMap<GroupId, GroupStats>,
    reg_pids: &HashMap<GroupId, u32>,
    period_us: f64,
    track_idle: bool,
    shadow: bool,
) -> (HashMap<GroupId, (u64, u64)>, HashMap<GroupId, u32>) {
    let usable = domain.ctrl.usable_memory(groups.len());
    let mut directives = domain.ctrl.plan(groups, stats);

    let busy: Option<HashSet<GroupId>> = if track_idle {
        let bp = domain.enforcer.busy_pids().clone();
        Some(
            groups
                .iter()
                .filter(|g| {
                    let pid = reg_pids.get(&g.id).copied().unwrap_or(0);
                    pid != 0 && bp.contains(&pid)
                })
                .map(|g| g.id)
                .collect(),
        )
    } else {
        None
    };

    let mux_status = domain.mux.as_mut().map(|m| m.plan(usable, groups, stats, period_us, busy.as_ref(), &mut directives));
    if let Some(s) = mux_status {
        let k = mux_key(&s);
        if domain.prev_mux_key != k {
            log_mux_transition(&domain.uuid, &s);
            domain.prev_mux_key = k;
        }
    }

    if shadow {
        for d in &directives {
            let tag = if domain.uuid.is_empty() { String::new() } else { format!(" gpu={}", domain.uuid) };
            eprintln!(
                "[shadow]{tag} group={} compute={:?} evict={}MiB swap_in={}",
                d.group,
                d.compute,
                d.evict_bytes / MIB,
                d.swap_in
            );
        }
        return (HashMap::new(), HashMap::new());
    }

    // Memory caps for this domain's groups (stateful squeeze held inside ctrl).
    let mut caps: HashMap<GroupId, (u64, u64)> = HashMap::new();
    for d in &directives {
        let managed = groups.iter().find(|g| g.id == d.group).map(|g| g.managed).unwrap_or_default();
        let resident = stats.get(&d.group).map(|s| s.resident).unwrap_or(0);
        let cap = domain.ctrl.enforced_cap(d.group, d.evict_bytes, d.swap_in, resident, managed);
        caps.insert(d.group, (cap, managed.floor));
    }

    // Compute: fair-share the active tenants, detach the memory-preempted ones, on this
    // GPU's runlist. A tenant with no Sentry pid yet (Hello not seen) is skipped.
    let mut active: Vec<ComputeClient> = Vec::new();
    let mut preempted: Vec<u32> = Vec::new();
    let mut parked: HashMap<GroupId, u32> = HashMap::new();
    let engaged = matches!(mux_status, Some(MuxStatus::Engaged { .. }));
    for d in &directives {
        let pid = reg_pids.get(&d.group).copied().unwrap_or(0);
        if pid == 0 {
            continue;
        }
        match d.compute {
            Compute::Active => active.push(ComputeClient { pid, weight: d.weight, group: d.group }),
            Compute::Detached => {
                preempted.push(pid);
                if engaged {
                    parked.insert(d.group, pid);
                }
            }
        }
    }
    domain.enforcer.enforce(&active, &preempted, period_us, domain.compute.as_mut());
    (caps, parked)
}

/// A coarse key for a mux status so we log only on real transitions.
fn mux_key(s: &MuxStatus) -> (u8, GroupId) {
    match s {
        MuxStatus::NotEngaged => (0, 0),
        MuxStatus::FellBack => (1, 0),
        MuxStatus::Engaged { active, .. } => (2, *active),
    }
}

fn log_mux_transition(uuid: &str, s: &MuxStatus) {
    let tag = if uuid.is_empty() { String::new() } else { format!(" gpu={uuid}") };
    match s {
        MuxStatus::Engaged { active, parked, slice_us, overhead_permille } => eprintln!(
            "gpucpd:{tag} time-multiplex active={active:#x} ({parked} parked, slice {}ms, overhead {}.{}%)",
            slice_us / 1000,
            overhead_permille / 10,
            overhead_permille % 10
        ),
        MuxStatus::FellBack => eprintln!("gpucpd:{tag} time-multiplex over budget but unaffordable; squeezing all"),
        MuxStatus::NotEngaged => eprintln!("gpucpd:{tag} time-multiplex disengaged (within budget)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::GroupEntry;
    use crate::sched::gcgroup;
    use crate::swap::FakeGmem;
    use crate::types::MemSpec;

    const PERIOD: f64 = 1_000_000.0;

    fn cfg_single(physical: u64) -> DomainConfig {
        DomainConfig {
            topology: GpuTopology::default(),
            default_physical: physical,
            headroom_per_container: 0,
            convergence: (0, 0, 0),
            credit: CreditParams::default(),
            mux: None,
            gpusched_path: None, // NullCompute
            track_idle: false,
        }
    }

    fn reg() -> Arc<Mutex<Registry>> {
        Arc::new(Mutex::new(Registry::new()))
    }

    fn entry(group: GroupId, managed: MemSpec, gpu_uuids: Vec<String>) -> GroupEntry {
        GroupEntry {
            group,
            container_id: format!("c{group}"),
            gpu_uuids,
            tsg_ids: vec![group * 10],
            tier: 0,
            weight: 100,
            managed,
            pinned_cap: 0,
            sentry_pid: (1000 + group) as u32,
        }
    }

    fn sched_single(physical: u64) -> Scheduler {
        Scheduler::new(cfg_single(physical), None, false)
    }

    // ---- single default domain: the single-GPU behaviour is preserved --------------

    #[test]
    fn reasserts_pod_cap_when_not_squeezing() {
        // Within budget: the group is re-asserted at its pod cap (managed.cap), not 0.
        let mut s = sched_single(100 * 1024 * MIB);
        let r = reg();
        r.lock().unwrap().upsert(entry(1, MemSpec { cap: 8 * 1024 * MIB, floor: 1024 * MIB }, vec![]));
        let mut fake = FakeGmem::new();
        fake.set_stats(1, GroupStats { resident: 2 * 1024 * MIB, evicted: 0, swapped: 0 });
        s.tick(&r, &mut fake, PERIOD);
        assert_eq!(s.domain_count(), 1, "one default domain");
        assert_eq!(fake.applied_limit(1).unwrap().0, 8 * 1024 * MIB, "re-asserted at the pod cap");
    }

    #[test]
    fn squeezes_within_quota_never_uncapped() {
        // Over budget with two tenants: the SET cap is positive and within the pod quota.
        let mut s = sched_single(3 * 1024 * MIB);
        let r = reg();
        let m = MemSpec { cap: 2 * 1024 * MIB, floor: 0 };
        r.lock().unwrap().upsert(entry(1, m, vec![]));
        r.lock().unwrap().upsert(entry(2, m, vec![]));
        let mut fake = FakeGmem::new();
        fake.set_stats(1, GroupStats { resident: 2 * 1024 * MIB, evicted: 0, swapped: 0 });
        fake.set_stats(2, GroupStats { resident: 2 * 1024 * MIB, evicted: 0, swapped: 0 });
        s.tick(&r, &mut fake, PERIOD);
        for g in [1, 2] {
            let cap = fake.applied_limit(g).unwrap().0;
            assert!(cap > 0 && cap <= 2 * 1024 * MIB, "group {g} squeezed within quota, never uncapped: {cap}");
        }
    }

    #[test]
    fn never_writes_a_group_the_kernel_does_not_have() {
        // The tenant registered but its group is not in the kernel yet: no SET.
        let mut s = sched_single(100 * 1024 * MIB);
        let r = reg();
        r.lock().unwrap().upsert(entry(7, MemSpec { cap: 4 * 1024 * MIB, floor: 0 }, vec![]));
        let mut fake = FakeGmem::new(); // empty: list_groups returns []
        s.tick(&r, &mut fake, PERIOD);
        assert!(fake.applied_limit(7).is_none(), "no SET to a group the kernel lacks");
    }

    #[test]
    fn forgets_unowned_group_and_spares_live_one() {
        let mut s = sched_single(100 * 1024 * MIB);
        let r = reg();
        r.lock().unwrap().upsert(entry(1, MemSpec { cap: 4 * 1024 * MIB, floor: 0 }, vec![]));
        let mut fake = FakeGmem::new();
        fake.set_stats(1, GroupStats { resident: 1024 * MIB, evicted: 0, swapped: 0 });
        // Group 9 exists in the kernel (a leftover cap) but no tenant owns it.
        fake.set_group_limit(9, 1234, 0).unwrap();
        s.tick(&r, &mut fake, PERIOD);
        assert!(fake.applied_limit(1).is_some(), "the owned group is still SET");
        assert!(fake.applied_limit(9).is_none(), "the unowned leftover group is freed");
    }

    #[test]
    fn shadow_writes_no_cap() {
        let mut s = Scheduler::new(cfg_single(3 * 1024 * MIB), None, true); // shadow
        let r = reg();
        r.lock().unwrap().upsert(entry(1, MemSpec { cap: 2 * 1024 * MIB, floor: 0 }, vec![]));
        let mut fake = FakeGmem::new();
        fake.set_stats(1, GroupStats { resident: 2 * 1024 * MIB, evicted: 0, swapped: 0 });
        s.tick(&r, &mut fake, PERIOD);
        assert!(fake.applied_limit(1).is_none(), "shadow mode never SETs");
    }

    #[test]
    fn mux_parks_all_but_one_lowest_tier_tenant_over_budget() {
        let mut cfg = cfg_single(3 * 1024 * MIB);
        cfg.mux = Some(MuxConfig {
            overhead_target: 0.10,
            max_stall_us: 60_000_000,
            host_park_budget: 100 * 1024 * MIB,
            seed_bandwidth_bps: 10 * 1024 * MIB,
            preempt_deficit_us: None,
        });
        let mut s = Scheduler::new(cfg, None, false);
        let r = reg();
        let m = MemSpec { cap: 3 * 1024 * MIB, floor: 0 };
        r.lock().unwrap().upsert(entry(1, m, vec![]));
        r.lock().unwrap().upsert(entry(2, m, vec![]));
        let mut fake = FakeGmem::new();
        // Both over budget; grow evicted each tick so the mux sees thrash.
        for i in 1..=12u64 {
            for g in [1, 2] {
                fake.set_stats(g, GroupStats { resident: 2 * 1024 * MIB, evicted: i * 256 * MIB, swapped: 512 * MIB });
            }
            s.tick(&r, &mut fake, 100_000.0);
        }
        // One tenant held at its quota, the other squeezed to its floor (parked).
        let (c1, c2) = (fake.applied_limit(1).unwrap().0, fake.applied_limit(2).unwrap().0);
        assert!(c1 != c2, "mux parks one and holds the other (caps differ): {c1} vs {c2}");
    }

    // ---- multi-GPU: partition + smallest-window cap --------------------------------

    #[test]
    fn two_gpus_are_separate_domains() {
        let mut s = sched_single(100 * 1024 * MIB);
        let r = reg();
        r.lock().unwrap().upsert(entry(1, MemSpec { cap: 4 * 1024 * MIB, floor: 0 }, vec!["GPU-a".into()]));
        r.lock().unwrap().upsert(entry(2, MemSpec { cap: 4 * 1024 * MIB, floor: 0 }, vec!["GPU-b".into()]));
        let mut fake = FakeGmem::new();
        fake.set_stats(1, GroupStats { resident: 1024 * MIB, evicted: 0, swapped: 0 });
        fake.set_stats(2, GroupStats { resident: 1024 * MIB, evicted: 0, swapped: 0 });
        s.tick(&r, &mut fake, PERIOD);
        assert_eq!(s.domain_count(), 2, "one domain per GPU UUID");
        assert_eq!(fake.applied_limit(1).unwrap().0, 4 * 1024 * MIB);
        assert_eq!(fake.applied_limit(2).unwrap().0, 4 * 1024 * MIB);
    }

    #[test]
    fn multi_gpu_group_gets_the_smallest_cap_across_its_gpus() {
        // One sandbox on two GPUs. GPU-a is roomy (cap re-asserted); GPU-b is jammed by a
        // co-tenant, so the shared group is squeezed there. The SET must take the smaller.
        let mut s = sched_single(100 * 1024 * MIB); // GPU-a default-sized (roomy)
        // Make GPU-b tiny via a per-UUID physical override so its domain squeezes.
        s.cfg.topology = GpuTopology::probe_root(
            std::path::Path::new("/no/such"),
            100 * 1024 * MIB,
            HashMap::from([("GPU-b".to_string(), 3 * 1024 * MIB)]),
        );
        let r = reg();
        // Shared sandbox (group 1) on both GPUs, plus a co-tenant (group 2) only on GPU-b.
        r.lock().unwrap().upsert(entry(1, MemSpec { cap: 4 * 1024 * MIB, floor: 0 }, vec!["GPU-a".into(), "GPU-b".into()]));
        r.lock().unwrap().upsert(entry(2, MemSpec { cap: 4 * 1024 * MIB, floor: 0 }, vec!["GPU-b".into()]));
        let mut fake = FakeGmem::new();
        fake.set_stats(1, GroupStats { resident: 2 * 1024 * MIB, evicted: 0, swapped: 0 });
        fake.set_stats(2, GroupStats { resident: 2 * 1024 * MIB, evicted: 0, swapped: 0 });
        s.tick(&r, &mut fake, PERIOD);
        assert_eq!(s.domain_count(), 2);
        // On GPU-b the two 2 GiB sets exceed its 3 GiB, so group 1 is squeezed below its
        // 4 GiB pod cap there; GPU-a would re-assert 4 GiB. The SET is the smaller.
        let cap1 = fake.applied_limit(1).unwrap().0;
        assert!(cap1 < 4 * 1024 * MIB, "multi-GPU group held to the smaller (GPU-b) window: {cap1}");
    }

    #[test]
    fn group_without_uuid_uses_default_domain() {
        let mut s = sched_single(100 * 1024 * MIB);
        let r = reg();
        r.lock().unwrap().upsert(entry(1, MemSpec { cap: 4 * 1024 * MIB, floor: 0 }, vec![]));
        let mut fake = FakeGmem::new();
        fake.set_stats(1, GroupStats { resident: 1024 * MIB, evicted: 0, swapped: 0 });
        s.tick(&r, &mut fake, PERIOD);
        assert_eq!(s.domain_count(), 1);
        assert_eq!(fake.applied_limit(1).unwrap().0, 4 * 1024 * MIB);
    }

    #[test]
    fn default_headroom_matches_single_gpu_setup() {
        // Sanity: the default-domain Controller is tuned exactly like the old daemon.
        let mut cfg = cfg_single(100 * 1024 * MIB);
        cfg.headroom_per_container = gcgroup::DEFAULT_DEVICE_HEADROOM_PER_CONTAINER;
        cfg.convergence =
            (gcgroup::DEFAULT_CONVERGENCE_BAND, gcgroup::DEFAULT_CAP_TRIM_TOLERANCE, gcgroup::DEFAULT_SWAP_IN_SLACK);
        let mut s = Scheduler::new(cfg, None, false);
        let r = reg();
        r.lock().unwrap().upsert(entry(1, MemSpec { cap: 8 * 1024 * MIB, floor: 1024 * MIB }, vec![]));
        let mut fake = FakeGmem::new();
        fake.set_stats(1, GroupStats { resident: 2 * 1024 * MIB, evicted: 0, swapped: 0 });
        s.tick(&r, &mut fake, PERIOD);
        assert_eq!(fake.applied_limit(1).unwrap().0, 8 * 1024 * MIB);
    }
}
