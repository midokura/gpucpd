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
use gpucpd::ipc::Server;
use gpucpd::registry::Registry;
use gpucpd::sched::gcgroup::{self, Compute, Controller};
use gpucpd::swap::{DevGmemctl, FakeGmem, Forget, GmemControl};
use gpucpd::types::GroupId;
use std::collections::HashMap;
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
        tick(&mut ctrl, &registry, gmem.as_mut(), compute.as_mut(), &mut enforcer, period_us, shadow);
        n += 1;
        if SHUTDOWN.load(Ordering::SeqCst) {
            eprintln!("gpucpd: shutdown signal received; re-attaching detached tenants and exiting");
            if !shadow {
                enforcer.shutdown_attach_all(compute.as_mut());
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

/// One control period over the live registry.
#[allow(clippy::too_many_arguments)]
fn tick(
    ctrl: &mut Controller,
    registry: &Arc<Mutex<Registry>>,
    gmem: &mut dyn GmemControl,
    compute: &mut dyn ComputeControl,
    enforcer: &mut ComputeEnforcer,
    period_us: f64,
    shadow: bool,
) {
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

    let directives = ctrl.plan(&groups, &stats);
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
        return; // plan + log only; never touch the device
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

    #[test]
    fn enact_reasserts_pod_cap_when_not_squeezing() {
        // Well under any pressure => no evict => the absolute cap written is the
        // pod's own quota, re-asserted this tick (defeats a new process's reset).
        let reg = reg_with(1, MemSpec { cap: 100 << 20, floor: 0 });
        let mut fake = FakeGmem::new();
        fake.set_stats(1, GroupStats { resident: 10 << 20, evicted: 0, swapped: 0 });
        let mut ctrl = Controller::new(10_000 << 20);
        let mut compute = NullCompute;
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut ComputeEnforcer::new(), 1_000_000.0, false);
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
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut ComputeEnforcer::new(), 1_000_000.0, false);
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
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut enf, 1_000_000.0, false);
        assert!(fake.sets.is_empty(), "no SET before the Sentry enrolls");

        // It enrolls: now capped every tick.
        fake.set_stats(1, GroupStats { resident: 10 << 20, evicted: 0, swapped: 0 });
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut enf, 1_000_000.0, false);
        assert_eq!(fake.applied_limit(1), Some((100 << 20, 0)));

        // Its last process exits (pod Completed, not yet deleted, still registered):
        // the kernel frees the group and it stays freed.
        fake.unenroll(1);
        let before = fake.sets.len();
        for _ in 0..3 {
            tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut enf, 1_000_000.0, false);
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
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut ComputeEnforcer::new(), 1_000_000.0, false);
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
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut enf, 1_000_000.0, false);
        assert_eq!(fake.list_groups().unwrap(), vec![1], "kept while registered");
        reg.lock().unwrap().remove(1); // Goodbye
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut enf, 1_000_000.0, false);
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
        tick(&mut ctrl, &reg, &mut fake, &mut compute, &mut ComputeEnforcer::new(), 1_000_000.0, true); // shadow
        assert!(fake.sets.is_empty(), "shadow mode must not touch the device");
        assert!(fake.forgets.is_empty(), "shadow mode must not forget groups");
    }
}
