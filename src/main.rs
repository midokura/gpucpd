//! `gpucpd` — GPU control-plane daemon entry point.
//!
//! Binds the P0 registration server (sandboxes register over the UDS), and runs
//! the control loop: each period, read every tenant's stats, plan the joint
//! directives, then either log them (`--shadow`) or enact them (gmem cap +
//! compute detach/attach). The P1 kernel gmem backend and the real stat source
//! (direct kernel reads / the Go broker's reports in shadow) land next; today the
//! stat source is `FakeGmem`.

use gpucpd::compute::{ComputeControl, NullCompute};
use gpucpd::ipc::Server;
use gpucpd::registry::Registry;
use gpucpd::sched::gcgroup::{self, Compute, Controller};
use gpucpd::swap::{DevGmemctl, FakeGmem, GmemControl};
use gpucpd::types::GroupId;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const MIB: u64 = 1 << 20;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let shadow = args.iter().any(|a| a == "--shadow");
    let physical = arg_u64(&args, "--physical-mib=").map(|m| m * MIB).unwrap_or(45_486 * MIB);
    let socket = arg_str(&args, "--socket=").unwrap_or_else(default_socket);
    let interval = Duration::from_millis(arg_u64(&args, "--interval-ms=").unwrap_or(1000));
    let max_ticks = arg_u64(&args, "--ticks="); // None => run forever (daemon)

    // Safety: enact mode is not implemented yet (the evict_bytes -> absolute-cap gmem
    // translation and compute enaction are P2/P3). Enacting today could only CLEAR the
    // caps runsc set, never set them, so refuse to run without --shadow until it lands.
    if !shadow {
        eprintln!("gpucpd: REFUSING to start without --shadow.");
        eprintln!("Enact mode is not implemented yet (P2/P3); running it could only clear");
        eprintln!("the caps runsc set, never set them. Re-run with --shadow (plan + log).");
        std::process::exit(2);
    }

    eprintln!("gpucpd 0.0.1 — GPU control-plane daemon (ADR-0001)");
    eprintln!("  mode:     {}", if shadow { "shadow (plan only, do NOT enact)" } else { "enact" });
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
    let mut compute: Box<dyn ComputeControl> = Box::new(NullCompute);

    // Reconcile against the kernel at start: which gmem groups already exist? (Path 2
    // — the kernel is the source of truth for the live group set. Also exercises the
    // list_groups ioctl so a stats-source misconfiguration surfaces immediately.)
    match gmem.list_groups() {
        Ok(k) => eprintln!("  groups:   kernel reports {} at start {k:?}", k.len()),
        Err(e) => eprintln!("  groups:   list_groups failed at start: {e}"),
    }

    let mut n = 0u64;
    loop {
        tick(&mut ctrl, &registry, gmem.as_mut(), compute.as_mut(), shadow);
        n += 1;
        if let Some(max) = max_ticks {
            if n >= max {
                break;
            }
        }
        thread::sleep(interval);
    }
}

/// One control period over the live registry.
fn tick(
    ctrl: &mut Controller,
    registry: &Arc<Mutex<Registry>>,
    gmem: &mut dyn GmemControl,
    compute: &mut dyn ComputeControl,
    shadow: bool,
) {
    let groups = registry.lock().unwrap().groups();

    // Path 2: the kernel is the source of truth for which gmem groups exist. Read
    // counters for every live kernel group plus every registered tenant (the two can
    // briefly differ — a tenant may Hello just before it enrolls in-kernel, or linger
    // in-kernel a tick after Goodbye).
    let kernel = gmem.list_groups().unwrap_or_default();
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
        let tsgs = registry.lock().unwrap().tsgs(d.group);
        let _ = match d.compute {
            Compute::Detached => compute.detach(d.group, &tsgs),
            Compute::Active => compute.attach(d.group, &tsgs),
        };
        // No gmem write yet: enact needs the evict_bytes -> absolute-cap translation
        // (P2), and must NEVER write limit 0 (= uncapped), which would clear the cap
        // runsc set. main() refuses to start without --shadow until that lands, so this
        // path is currently unreachable and deliberately performs no gmem write.
    }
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
