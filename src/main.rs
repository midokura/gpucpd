//! `gpucpd` — GPU control-plane daemon entry point.
//!
//! Binds the P0 registration server (sandboxes register over the UDS), and runs
//! the control loop: each period, read every tenant's stats, plan the joint
//! directives, then either log them (`--shadow`) or enact them (gmem cap +
//! compute detach/attach). The P1 kernel gmem backend and the real stat source
//! (direct kernel reads / the Go broker's reports in shadow) land next; today the
//! stat source is `FakeGmem`.

use gpucpd::compute::CreditParams;
use gpucpd::cpuweight::CpuDeprioritizer;
use gpucpd::gpu::{self, GpuTopology};
use gpucpd::ipc::Server;
use gpucpd::mux::MuxConfig;
use gpucpd::registry::Registry;
use gpucpd::sched::gcgroup;
use gpucpd::scheduler::{DomainConfig, Scheduler};
use gpucpd::swap::{DevGmemctl, FakeGmem, GmemControl};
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

    // Stats source: the real P1 device when --gmemctl=<path> is given, else the fake.
    // The gmem device is node-level (shared across GPUs); the per-GPU split is in the
    // compute + memory planners, not here.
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

    // Per-GPU topology: UUID -> PCI bus (to scope gpusched commands with `dev <bus>`)
    // and per-GPU physical memory (--gpu-physical-mib=<uuid>:<mib>, else --physical-mib).
    let topology = GpuTopology::probe(physical, gpu::parse_physical_overrides(&args, MIB));
    if topology.is_empty() {
        eprintln!("  gpus:     none discovered (single default domain, physical {} MiB)", physical / MIB);
    } else {
        eprintln!("  gpus:     {} discovered from /proc/driver/nvidia/gpus", topology.len());
    }

    // Compute enact: a single gpusched control file when --gpusched=<path> is given
    // (each GPU domain scopes it with `dev <bus>`), else NullCompute (no compute enact).
    let gpusched_path = arg_str(&args, "--gpusched=");
    match &gpusched_path {
        Some(p) => eprintln!("  compute:  {p} (ProcGpusched, per-GPU dev scoping)"),
        None => eprintln!("  compute:  NullCompute (no --gpusched; compute not enacted)"),
    }
    // The time-multiplex idle early-end needs gpusched's active flag; meaningful only
    // when a real compute source drives it.
    let track_idle = gpusched_path.is_some();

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
    let period_us = interval.as_micros() as f64;

    // Over-budget time-multiplex (opt-in via --mux). Off by default; applied per GPU
    // domain. The host-park budget defaults to half of MemAvailable at startup, because
    // evicted GPU pages are driver alloc_pages charged to no pod cgroup.
    let mux = if args.iter().any(|a| a == "--mux") {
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
        Some(cfg)
    } else {
        eprintln!("  mux:      disabled (no --mux)");
        None
    };

    // Optional CPU throttling of mux-parked tenants via cpu.max. Off by default; it only
    // ever acts while the mux is engaged and a tenant is parked, so it is harmless
    // without --mux, but startup recovery still runs so a prior crash can't strand a pod.
    // --mux-cpu-deprioritize is kept as a deprecated alias of --mux-park-cpu-max.
    let park_cpu = args.iter().any(|a| a == "--mux-park-cpu-max" || a == "--mux-cpu-deprioritize");
    let cpu_deprio = if park_cpu {
        let pct = arg_u64(&args, "--mux-park-cpu-pct=").unwrap_or(gpucpd::cpuweight::DEFAULT_PARK_CPU_PCT);
        eprintln!("  park-cpu:  ENABLED (parked tenants' cgroup cpu.max -> {pct}% of a core, restored on un-park)");
        if mux.is_none() {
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

    let cfg = DomainConfig {
        topology,
        default_physical: physical,
        headroom_per_container: gcgroup::DEFAULT_DEVICE_HEADROOM_PER_CONTAINER,
        convergence: (
            gcgroup::DEFAULT_CONVERGENCE_BAND,
            gcgroup::DEFAULT_CAP_TRIM_TOLERANCE,
            gcgroup::DEFAULT_SWAP_IN_SLACK,
        ),
        credit,
        mux,
        gpusched_path,
        track_idle,
    };
    let mut sched = Scheduler::new(cfg, cpu_deprio, shadow);

    // Crash recovery: a prior instance (e.g. systemd Restart=on-failure) may have died
    // holding a tenant detached; re-attach everything the driver reports before planning,
    // and re-attach on shutdown, so a daemon restart never freezes a tenant.
    sched.startup_reattach();

    // SAFETY: on_shutdown_signal is async-signal-safe (a single atomic store).
    unsafe {
        let handler = on_shutdown_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
        libc::signal(libc::SIGTERM, handler);
        libc::signal(libc::SIGINT, handler);
    }

    let mut n = 0u64;
    loop {
        sched.tick(&registry, gmem.as_mut(), period_us);
        n += 1;
        if SHUTDOWN.load(Ordering::SeqCst) {
            eprintln!("gpucpd: shutdown signal received; re-attaching detached tenants and exiting");
            sched.shutdown();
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

