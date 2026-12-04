//! `gpucpd` — GPU control-plane daemon entry point.
//!
//! Binds the P0 registration server (sandboxes register over the UDS), and runs
//! the control loop: each period, read every tenant's stats, plan the joint
//! directives, then either log them (`--shadow`) or enact them (gmem cap +
//! compute detach/attach). The P1 kernel gmem backend and the real stat source
//! (direct kernel reads / the Go broker's reports in shadow) land next; today the
//! stat source is `FakeGmem`.

use gpucpd::compute::{
    ComputeClient, ComputeControl, ComputeEnforcer, CreditParams, NullCompute, ProcGpusched,
};
use gpucpd::cpuweight::CpuDeprioritizer;
use gpucpd::ipc::Server;
use gpucpd::mux::{MuxConfig, MuxStatus, TimeMultiplexer};
use gpucpd::registry::Registry;
use gpucpd::sched::gcgroup::{self, Compute, Controller};
use gpucpd::swap::{DevGmemctl, FakeGmem, Forget, GmemControl};
use gpucpd::types::GroupId;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const MIB: u64 = 1 << 20;

/// Set by SIGTERM/SIGINT so the control loop can re-attach detached tenants and
/// exit cleanly instead of freezing them off the runlist.
static SHUTDOWN: AtomicBool = AtomicBool::new(false);

extern "C" fn on_shutdown_signal(_sig: libc::c_int) {
    // Async-signal-safe: a single atomic store, no allocation or I/O.
    SHUTDOWN.store(true, Ordering::SeqCst);
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let shadow = args.iter().any(|a| a == "--shadow");
    let physical = arg_u64(&args, "--physical-mib=").map(|m| m * MIB).unwrap_or(45_486 * MIB);
    let socket = arg_str(&args, "--socket=").unwrap_or_else(default_socket);
    // 100 ms default: the credit params (4 ms quantum, 4 ms detach debt) are tuned
    // for Go's 100 ms period. A longer period coarsens the detach duty cycle — at
    // 1000 ms a 3:1 weight ratio measured ~1.7:1 with multi-second on/off swings.
    let interval = Duration::from_millis(arg_u64(&args, "--interval-ms=").unwrap_or(100));
    let max_ticks = arg_u64(&args, "--ticks="); // None => run forever (daemon)

    // Enact is the default: memory is enacted via the P1 gmem SET ioctl
    // (evict_bytes -> absolute cap, re-asserted every tick, never above the pod
    // quota, never a 0 "uncapped" write — see gcgroup::desired_cap). `--shadow`
    // is now an opt-in mode that only plans and logs (for diffing against the Go
    // broker), and never touches the device.

    eprintln!("gpucpd 0.0.1 — GPU control-plane daemon (ADR-0001)");
    eprintln!("  mode:     {}", if shadow { "shadow (plan + log only, do NOT enact)" } else { "enact (memory)" });
    eprintln!("  physical: {} MiB", physical / MIB);

    let registry = Arc::new(Mutex::new(Registry::new()));

    match Server::bind(&socket, registry.clone(), physical) {
        Ok(server) => {
            eprintln!("  socket:   {socket} (awaiting Hello)");
            thread::spawn(move || server.serve());
        }
        Err(e) => eprintln!("  socket:   FAILED to bind {socket}: {e} (continuing without IPC)"),
    }

    let mut ctrl = Controller::new(physical);
    ctrl.set_device_headroom_per_container(gcgroup::DEFAULT_DEVICE_HEADROOM_PER_CONTAINER);
    ctrl.set_convergence(
        gcgroup::DEFAULT_CONVERGENCE_BAND,
        gcgroup::DEFAULT_CAP_TRIM_TOLERANCE,
        gcgroup::DEFAULT_SWAP_IN_SLACK,
    );
    // Stats source: the real P1 device when --gmemctl=<path> is given, else the fake.
    let mut gmem: Box<dyn GmemControl> = match arg_str(&args, "--gmemctl=") {
        Some(path) => match DevGmemctl::open(&path) {
            Ok(d) => {
                eprintln!("  gmem:     {path} (DevGmemctl)");
                Box::new(d)
            }
            Err(e) => {
                eprintln!("  gmem:     FAILED to open {path}: {e}");
                std::process::exit(1);
            }
        },
        None => {
            eprintln!("  gmem:     FakeGmem (no --gmemctl; stats are 0)");
            Box::new(FakeGmem::new())
        }
    };
    // Compute enact: drive /proc/driver/nvidia/gpusched when --gpusched=<path> is
    // given (fury passes the real control file), else NullCompute (no compute enact).
    let mut compute: Box<dyn ComputeControl> = match arg_str(&args, "--gpusched=") {
        Some(path) => {
            eprintln!("  compute:  {path} (ProcGpusched)");
            Box::new(ProcGpusched::new(&path))
        }
        None => {
            eprintln!("  compute:  NullCompute (no --gpusched; compute not enacted)");
            Box::new(NullCompute)
        }
    };
    // Credit tunables (sweepable against hardware). Defaults match Go's 100 ms-period
    // scheduler: 4 ms quantum, 4 ms detach debt, 2 periods of banked credit.
    let defaults = CreditParams::default();
    let credit = CreditParams {
        quantum_us: arg_u64(&args, "--credit-quantum-us=").unwrap_or(defaults.quantum_us),
        detach_debt_us: arg_f64(&args, "--credit-detach-debt-us=").unwrap_or(defaults.detach_debt_us),
        cap_periods: arg_f64(&args, "--credit-cap-periods=").unwrap_or(defaults.cap_periods),
    };
    eprintln!(
        "  credit:   quantum={}us detach_debt={}us cap_periods={}",
        credit.quantum_us, credit.detach_debt_us, credit.cap_periods
    );
    let mut enforcer = ComputeEnforcer::with_params(credit);
    let period_us = interval.as_micros() as f64;

    // Over-budget time-multiplex (opt-in via --mux). Off by default: this is a new
    // tenant-facing policy that parks all but one of the lowest-tier tenants in turn
    // when they are genuinely over device memory (squeezing them all just thrashes).
    // The host-park budget defaults to half of MemAvailable at startup, because
    // evicted GPU pages are driver alloc_pages charged to no pod cgroup.
    let mut multiplexer = if args.iter().any(|a| a == "--mux") {
        let d = MuxConfig::default();
        let host_park_budget = arg_u64(&args, "--host-park-budget-mib=")
            .map(|m| m * MIB)
            .unwrap_or_else(|| mem_available_bytes().map(|b| b / 2).unwrap_or(d.host_park_budget));
        let cfg = MuxConfig {
            overhead_target: arg_f64(&args, "--mux-overhead=").unwrap_or(d.overhead_target),
            max_stall_us: arg_u64(&args, "--mux-max-stall-ms=").map(|ms| ms * 1000).unwrap_or(d.max_stall_us),
            host_park_budget,
            seed_bandwidth_bps: arg_u64(&args, "--mux-seed-bandwidth-mibps=")
                .map(|m| m * MIB)
                .unwrap_or(d.seed_bandwidth_bps),
            // Mid-slice preemption threshold, in ms of accumulated deficit. Default
            // (None) is one slice. Lower it per GPU only where the switch cost is well
            // below the woken tenant's period; on fury's T400 (~2 s switch ~= A's 2 s
            // period) lowering it only added switching overhead, so the default stands.
            preempt_deficit_us: arg_u64(&args, "--mux-preempt-deficit-ms=").map(|ms| (ms * 1000) as f64),
        };
        eprintln!(
            "  mux:      ENABLED overhead={} max_stall={}ms host_park_budget={}MiB preempt_deficit={}",
            cfg.overhead_target,
            cfg.max_stall_us / 1000,
            cfg.host_park_budget / MIB,
            cfg.preempt_deficit_us.map(|us| format!("{}ms", (us / 1000.0) as u64)).unwrap_or_else(|| "1 slice (default)".into())
        );
        Some(TimeMultiplexer::new(cfg))
    } else {
        eprintln!("  mux:      disabled (no --mux)");
        None
    };
    let mut prev_mux_key: (u8, GroupId) = (0, 0); // NotEngaged, for transition-only logging
    // The time-multiplex idle early-end needs gpusched's active flag; only meaningful
    // when a real compute source is driving it.
    let track_idle = arg_str(&args, "--gpusched=").is_some();

    // Optional CPU throttling of mux-parked tenants via cpu.max. Off by default; it only
    // ever acts while the mux is engaged and a tenant is parked, so it is harmless
    // without --mux, but startup recovery still runs so a prior crash can't strand a pod.
    // --mux-cpu-deprioritize is kept as a deprecated alias of --mux-park-cpu-max.
    let park_cpu = args.iter().any(|a| a == "--mux-park-cpu-max" || a == "--mux-cpu-deprioritize");
    let mut cpu_deprio = if park_cpu {
        let pct = arg_u64(&args, "--mux-park-cpu-pct=").unwrap_or(gpucpd::cpuweight::DEFAULT_PARK_CPU_PCT);
        eprintln!("  park-cpu:  ENABLED (parked tenants' cgroup cpu.max -> {pct}% of a core, restored on un-park)");
        if multiplexer.is_none() {
            eprintln!("  park-cpu:  note: no --mux, so nothing is ever parked; recovery only");
        }
        let mut d = CpuDeprioritizer::new(pct);
        if !shadow {
            d.startup_recover();
        }
        Some(d)
    } else {
        None
    };

    // Reconcile against the kernel at start: which gmem groups already exist? (Path 2
    // — the kernel is the source of truth for the live group set. Also exercises the
    // list_groups ioctl so a stats-source misconfiguration surfaces immediately.)
    match gmem.list_groups() {
        Ok(k) => eprintln!("  groups:   kernel reports {} at start {k:?}", k.len()),
        Err(e) => eprintln!("  groups:   list_groups failed at start: {e}"),
    }

    // Crash recovery: a prior instance (e.g. systemd Restart=on-failure) may have
    // died holding a tenant detached; re-attach everything the driver reports before
    // planning, and re-attach on shutdown, so a daemon restart never freezes a tenant.
    if !shadow {
        enforcer.startup_reattach(compute.as_mut());
    }
    // SAFETY: on_shutdown_signal is async-signal-safe (a single atomic store).
    unsafe {
        let handler = on_shutdown_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGINT, handler);
    }

    let mut n = 0u64;
    loop {
        let mux_status = tick(
            &mut ctrl,
            &registry,
            gmem.as_mut(),
            compute.as_mut(),
            &mut enforcer,
            multiplexer.as_mut(),
            cpu_deprio.as_mut(),
            track_idle,
            period_us,
            shadow,
        );
        if let Some(now) = mux_status {
            if prev_mux_key != mux_key(&now) {
                match now {
                    MuxStatus::Engaged { active, parked, slice_us, overhead_permille } => eprintln!(
                        "gpucpd: time-multiplex active={active:#x} ({parked} parked, slice {}ms, overhead {}.{}%)",
                        slice_us / 1000,
                        overhead_permille / 10,
                        overhead_permille % 10
                    ),
                    MuxStatus::FellBack => {
                        eprintln!("gpucpd: time-multiplex over budget but unaffordable; squeezing all")
                    }
                    MuxStatus::NotEngaged => {
                        eprintln!("gpucpd: time-multiplex disengaged (within budget)")
                    }
                }
                prev_mux_key = mux_key(&now);
            }
        }
        n += 1;
        if SHUTDOWN.load(Ordering::SeqCst) {
            eprintln!("gpucpd: shutdown signal received; re-attaching detached tenants and exiting");
            if !shadow {
                enforcer.shutdown_attach_all(compute.as_mut());
                if let Some(d) = cpu_deprio.as_mut() {
                    d.restore_all(); // never leave a pod deprioritized across a clean exit
                }
            }
            break;
        }
        if let Some(max) = max_ticks {
            if n >= max {
                break;
            }
        }
        thread::sleep(interval);
    }
}

/// One control period over the live registry. Returns the time-multiplex status
/// when the policy is enabled (`Some`), so the caller can log state transitions.
#[allow(clippy::too_many_arguments)]
fn tick(
    ctrl: &mut Controller,
    registry: &Arc<Mutex<Registry>>,
    gmem: &mut dyn GmemControl,
    compute: &mut dyn ComputeControl,
    enforcer: &mut ComputeEnforcer,
    mux: Option<&mut TimeMultiplexer>,
    cpu_deprio: Option<&mut CpuDeprioritizer>,
    track_idle: bool,
    period_us: f64,
    shadow: bool,
) -> Option<MuxStatus> {
    let groups = registry.lock().unwrap().groups();

    // Path 2: the kernel is the source of truth for which gmem groups exist. Read
    // counters for every live kernel group plus every registered tenant (the two can
    // briefly differ — a tenant may Hello just before it enrolls in-kernel, or linger
    // in-kernel a tick after Goodbye).
    // None if the list failed: then caps are written as before and nothing is
    // forgotten, since without the list nothing can be told apart.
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

    if shadow {
        let unregistered: Vec<GroupId> = kernel
            .iter()
            .copied()
            .filter(|id| !groups.iter().any(|g| g.id == *id))
            .collect();
        eprintln!(
            "[shadow] kernel groups: {} {kernel:?}; registered: {}; unregistered: {unregistered:?}",
            kernel.len(),
            groups.len()
        );
    }

    // Usable device memory is physical minus headroom (memsched's pressure
    // threshold), not raw physical — contexts hold device memory the gmem counters
    // never see, so raw physical would engage the multiplex late, mid-thrash.
    let usable = ctrl.usable_memory(groups.len());
    let mut directives = ctrl.plan(&groups, &stats);

    // Over-budget time-multiplex: when the lowest-tier tenants' working sets exceed
    // usable device memory, rewrite their directives to park all but one in turn,
    // rather than squeezing them all into mutual thrash. Runs before enact so the
    // overridden caps + detaches drive the SET and compute paths below; in shadow it
    // only reshapes the logged plan.
    //
    // Work conservation: when compute enact is on (`track_idle`), pass the set of
    // groups the driver reported computing at the last poll (one tick lagged, mapped
    // group<-sentry_pid), so the multiplexer can cut an idle tenant's slice short.
    // Without a gpusched source there is no compute-idle signal, so pass None and the
    // multiplexer runs each tenant's full slice.
    let busy: Option<HashSet<GroupId>> = if track_idle {
        let reg = registry.lock().unwrap();
        let bp = enforcer.busy_pids();
        Some(
            groups
                .iter()
                .filter(|g| {
                    let pid = reg.get(g.id).map(|e| e.sentry_pid).unwrap_or(0);
                    pid != 0 && bp.contains(&pid)
                })
                .map(|g| g.id)
                .collect(),
        )
    } else {
        None
    };
    let mux_status = mux.map(|m| m.plan(usable, &groups, &stats, period_us, busy.as_ref(), &mut directives));

    for d in &directives {
        if shadow {
            eprintln!(
                "[shadow] group={} compute={:?} evict={}MiB swap_in={}",
                d.group,
                d.compute,
                d.evict_bytes / MIB,
                d.swap_in
            );
            continue;
        }
        // Memory: re-assert the absolute residency cap this tick. enforced_cap is
        // stateful — a squeeze is held across no-op ticks and only swap_in restores
        // the quota — never writes a 0 "uncapped" limit while squeezing, and never
        // exceeds the pod quota, so this can only modulate a tenant below the cap
        // runsc enrolled it with.
        let managed = groups
            .iter()
            .find(|g| g.id == d.group)
            .map(|g| g.managed)
            .unwrap_or_default();
        let resident = stats.get(&d.group).map(|s| s.resident).unwrap_or(0);
        let cap = ctrl.enforced_cap(d.group, d.evict_bytes, d.swap_in, resident, managed);
        // Write only to a group the kernel has. SET is get-or-create, so writing to
        // one that is absent -- the Sentry has not enrolled yet, or its last GPU
        // process has exited and the kernel freed the group -- would conjure a
        // group no sandbox holds, and the kernel never frees those by itself. The
        // Sentry enrolls under its own static cap, so nothing is lost by waiting
        // for it to appear.
        if listed.as_ref().is_some_and(|k| !k.contains(&d.group)) {
            continue;
        }
        if let Err(e) = gmem.set_group_limit(d.group, cap, managed.floor) {
            eprintln!("gpucpd: set_group_limit(group={} cap={} floor={}) failed: {e}", d.group, cap, managed.floor);
        }

    }

    if shadow {
        return mux_status; // plan + log only; never touch the device
    }

    // Free kernel groups no registered tenant owns. The kernel frees a group with
    // its last enrolled process; what is left are groups with nothing enrolled --
    // written to by SET in the instant after their sandbox's last process exited,
    // or by an earlier daemon -- which nothing else would ever free. A group
    // something is still enrolled in (a sandbox whose Hello was missed) answers
    // InUse and is left alone.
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

    // Compute: fair-share the GPU among the memory-active tenants (credit, keyed on
    // the Sentry host pid), and detach the memory-preempted ones (swapped out below
    // floor). A tenant with no sentry_pid yet (Hello not seen) is skipped — we have
    // no key to enforce it. Both come from the same joint plan the memory SET used.
    let mut active: Vec<ComputeClient> = Vec::new();
    let mut preempted: Vec<u32> = Vec::new();
    {
        let reg = registry.lock().unwrap();
        for d in &directives {
            let pid = reg.get(d.group).map(|e| e.sentry_pid).unwrap_or(0);
            if pid == 0 {
                continue;
            }
            match d.compute {
                Compute::Active => active.push(ComputeClient { pid, weight: d.weight, group: d.group }),
                Compute::Detached => preempted.push(pid),
            }
        }
    }
    enforcer.enforce(&active, &preempted, period_us, compute);

    // CPU deprioritization: a tenant the mux has parked (detached + squeezed while the
    // policy is engaged) spins a core in CUDA sync on its detached context. Deprioritize
    // exactly the set parked this tick; `reconcile` restores anything no longer parked,
    // so mux disengage (empty set), rotation, and Goodbye (group gone) all flow through
    // here without a special case. Only acts in the non-shadow path.
    if let Some(dep) = cpu_deprio {
        let mut parked_now: HashMap<GroupId, u32> = HashMap::new();
        if matches!(mux_status, Some(MuxStatus::Engaged { .. })) {
            let reg = registry.lock().unwrap();
            for d in &directives {
                if d.compute == Compute::Detached {
                    let pid = reg.get(d.group).map(|e| e.sentry_pid).unwrap_or(0);
                    if pid != 0 {
                        parked_now.insert(d.group, pid);
                    }
                }
            }
        }
        dep.reconcile(&parked_now);
    }
    mux_status
}

/// A coarse key for MuxStatus so we log only on real transitions (engage, rotate to
/// a new active tenant, fall back, disengage) rather than every 100 ms tick.
fn mux_key(s: &MuxStatus) -> (u8, GroupId) {
    match s {
        MuxStatus::NotEngaged => (0, 0),
        MuxStatus::FellBack => (1, 0),
        MuxStatus::Engaged { active, .. } => (2, *active),
    }
}

/// MemAvailable from /proc/meminfo, in bytes — the ceiling the host-park budget is
/// derived from, since evicted GPU pages land in host RAM uncharged to any cgroup.
fn mem_available_bytes() -> Option<u64> {
    let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in meminfo.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

fn default_socket() -> String {
    match std::env::var("XDG_RUNTIME_DIR") {
        Ok(dir) if !dir.is_empty() => format!("{dir}/gpucpd.sock"),
        _ => "/tmp/gpucpd.sock".to_string(),
    }
}

fn arg_str(args: &[String], prefix: &str) -> Option<String> {
    args.iter().find_map(|a| a.strip_prefix(prefix).map(|s| s.to_string()))
}

fn arg_u64(args: &[String], prefix: &str) -> Option<u64> {
    args.iter().find_map(|a| a.strip_prefix(prefix).and_then(|s| s.parse().ok()))
}

fn arg_f64(args: &[String], prefix: &str) -> Option<f64> {
    args.iter().find_map(|a| a.strip_prefix(prefix).and_then(|s| s.parse().ok()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gpucpd::registry::GroupEntry;
    use gpucpd::types::{GroupStats, MemSpec};

    fn reg_with(group: GroupId, managed: MemSpec) -> Arc<Mutex<Registry>> {
        let reg = Arc::new(Mutex::new(Registry::new()));
        reg.lock().unwrap().upsert(GroupEntry {
            group,
            container_id: format!("c{group}"),
            gpu_uuids: vec![],
            tsg_ids: vec![],
            tier: 1,
            weight: 100,
            managed,
            pinned_cap: 0,
            sentry_pid: 0,
        });
        reg
    }

    fn reg_pair(managed: MemSpec) -> Arc<Mutex<Registry>> {
        let reg = reg_with(1, managed);
        reg.lock().unwrap().upsert(GroupEntry {
            group: 2,
            container_id: "c2".into(),
            gpu_uuids: vec![],
            tsg_ids: vec![],
            tier: 1,
            weight: 100,
            managed,
            pinned_cap: 0,
            sentry_pid: 0,
        });
        reg
    }

    #[test]
    fn mux_parks_all_but_one_lowest_tier_tenant_over_budget() {
        // Two equal-tier tenants both thrashing; combined working set 5 GiB > 3 GiB
        // usable. With --mux, one is held at full quota and the other squeezed to its
        // floor (parked), instead of both squeezed into mutual thrash.
        let cap = 3 * 1024 * MIB;
        let floor = 128 * MIB;
        let reg = reg_pair(MemSpec { cap, floor });
        let mut fake = FakeGmem::new();
        // Controller with physical = 3 GiB and no headroom => usable 3 GiB; two 2.5 GiB
        // working sets are over it. Eviction climbs each tick (thrashing).
        let mut ctrl = Controller::new(3 * 1024 * MIB);
        let mut compute = NullCompute;
        let mut enf = ComputeEnforcer::new();
        let cfg = MuxConfig {
            overhead_target: 0.10,
            max_stall_us: 60_000_000,
            host_park_budget: 100 * 1024 * MIB,
            seed_bandwidth_bps: 10 * 1024 * MIB, // ~10 GiB/s -> short, feasible slice
            preempt_deficit_us: None,
        };
        let mut mux = TimeMultiplexer::new(cfg);

        let mut last = None;
        for i in 0..10 {
            let evicted = (i + 1) * 100 * MIB;
            fake.set_stats(1, GroupStats { resident: 2 * 1024 * MIB, evicted, swapped: 500 * MIB });
            fake.set_stats(2, GroupStats { resident: 2 * 1024 * MIB, evicted, swapped: 500 * MIB });
            last = tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut enf, Some(&mut mux), None, false, 100_000.0, false);
        }
        let active = match last {
            Some(MuxStatus::Engaged { active, parked, .. }) => {
                assert_eq!(parked, 1, "one of the two is parked");
                active
            }
            other => panic!("expected Engaged after warmup, got {other:?}"),
        };
        let parked = if active == 1 { 2 } else { 1 };
        assert_eq!(fake.applied_limit(active).unwrap().0, cap, "active tenant holds full quota");
        assert_eq!(fake.applied_limit(parked).unwrap().0, floor, "parked tenant squeezed to floor");
    }

    #[test]
    fn enact_reasserts_pod_cap_when_not_squeezing() {
        // Well under any pressure => no evict => the absolute cap written is the
        // pod's own quota, re-asserted this tick (defeats a new process's reset).
        let reg = reg_with(1, MemSpec { cap: 100 << 20, floor: 0 });
        let mut fake = FakeGmem::new();
        fake.set_stats(1, GroupStats { resident: 10 << 20, evicted: 0, swapped: 0 });
        let mut ctrl = Controller::new(10_000 << 20);
        let mut compute = NullCompute;
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut ComputeEnforcer::new(), None, None, false, 1_000_000.0, false);
        assert_eq!(fake.applied_limit(1), Some((100 << 20, 0)), "re-asserts the pod quota");
    }

    #[test]
    fn enact_squeezes_within_quota_never_uncapped() {
        // Resident over the pod's own cap => trimmed toward it; the cap written is
        // >0 (never a 0 "uncapped" write) and never above the quota.
        let reg = reg_with(1, MemSpec { cap: 50 << 20, floor: 0 });
        let mut fake = FakeGmem::new();
        fake.set_stats(1, GroupStats { resident: 100 << 20, evicted: 0, swapped: 0 });
        let mut ctrl = Controller::new(10_000 << 20);
        let mut compute = NullCompute;
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut ComputeEnforcer::new(), None, None, false, 1_000_000.0, false);
        let (cap, _floor) = fake.applied_limit(1).expect("a cap was written");
        assert!(cap > 0 && cap <= (50 << 20), "squeezed within quota, never uncapped: {cap}");
    }

    #[test]
    fn never_writes_a_group_the_kernel_does_not_have() {
        // Registered, but its group is not in the kernel: the Sentry has not enrolled
        // yet, or its processes have exited and the kernel freed the group. A SET
        // would re-create it with nothing enrolled, so none is written.
        let reg = reg_with(1, MemSpec { cap: 100 << 20, floor: 0 });
        let mut fake = FakeGmem::new();
        let mut ctrl = Controller::new(10_000 << 20);
        let mut compute = NullCompute;
        let mut enf = ComputeEnforcer::new();
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut enf, None, None, false, 1_000_000.0, false);
        assert!(fake.sets.is_empty(), "no SET before the Sentry enrolls");

        // It enrolls: now capped every tick.
        fake.set_stats(1, GroupStats { resident: 10 << 20, evicted: 0, swapped: 0 });
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut enf, None, None, false, 1_000_000.0, false);
        assert_eq!(fake.applied_limit(1), Some((100 << 20, 0)));

        // Its last process exits (pod Completed, not yet deleted, still registered):
        // the kernel frees the group and it stays freed.
        fake.unenroll(1);
        let before = fake.sets.len();
        for _ in 0..3 {
            tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut enf, None, None, false, 1_000_000.0, false);
        }
        assert_eq!(fake.sets.len(), before, "a freed group is not re-created");
        assert!(fake.list_groups().unwrap().is_empty());
    }

    #[test]
    fn forgets_unowned_groups_and_spares_live_ones() {
        // Group 1 is registered; 2 is a leftover nothing is enrolled in (written by
        // SET just after its sandbox's last process exited, then Goodbye); 3 is a
        // live sandbox whose Hello the daemon missed.
        let reg = reg_with(1, MemSpec { cap: 100 << 20, floor: 0 });
        let mut fake = FakeGmem::new();
        fake.set_stats(1, GroupStats { resident: 10 << 20, evicted: 0, swapped: 0 });
        fake.set_group_limit(2, 64 << 20, 0).unwrap();
        fake.set_stats(3, GroupStats { resident: 5 << 20, evicted: 0, swapped: 0 });
        let mut ctrl = Controller::new(10_000 << 20);
        let mut compute = NullCompute;
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut ComputeEnforcer::new(), None, None, false, 1_000_000.0, false);
        assert!(!fake.forgets.contains(&1), "a registered tenant's group is never forgotten");
        assert_eq!(fake.list_groups().unwrap(), vec![1, 3], "the leftover is freed, the live one kept");
    }

    #[test]
    fn goodbye_then_leftover_is_freed() {
        // A tenant's group lingers after Goodbye (SET raced its last process's exit).
        // Once it is unregistered, the next tick frees it.
        let reg = reg_with(1, MemSpec { cap: 100 << 20, floor: 0 });
        let mut fake = FakeGmem::new();
        fake.set_group_limit(1, 100 << 20, 0).unwrap(); // in the kernel, nothing enrolled
        let mut ctrl = Controller::new(10_000 << 20);
        let mut compute = NullCompute;
        let mut enf = ComputeEnforcer::new();
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut enf, None, None, false, 1_000_000.0, false);
        assert_eq!(fake.list_groups().unwrap(), vec![1], "kept while registered");
        reg.lock().unwrap().remove(1); // Goodbye
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut enf, None, None, false, 1_000_000.0, false);
        assert!(fake.list_groups().unwrap().is_empty(), "freed after Goodbye");
    }

    #[test]
    fn shadow_mode_writes_no_cap() {
        let reg = reg_with(1, MemSpec { cap: 50 << 20, floor: 0 });
        let mut fake = FakeGmem::new();
        fake.set_stats(1, GroupStats { resident: 100 << 20, evicted: 0, swapped: 0 });
        let mut ctrl = Controller::new(10_000 << 20);
        let mut compute = NullCompute;
        fake.set_group_limit(2, 64 << 20, 0).unwrap(); // an unowned leftover
        fake.sets.clear();
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut ComputeEnforcer::new(), None, None, false, 1_000_000.0, true); // shadow
        assert!(fake.sets.is_empty(), "shadow mode must not touch the device");
        assert!(fake.forgets.is_empty(), "shadow mode must not forget groups");
    }
}
