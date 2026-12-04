//! Time-slicing / compute control — the credit-based GPU scheduler.
//!
//! On a node this drives `/proc/driver/nvidia/gpusched` (the ghost runlist
//! control): per-process time-slices and detach/attach, all keyed on the
//! **Sentry host pid** (the driver resolves pid -> TSGs itself). It is
//! node-level — no per-sandbox fd — so the daemon holds it directly. Tests and
//! shadow mode use `NullCompute`.
//!
//! Port of the Go broker's `pkg/gpusched` credit scheduler (credit.go +
//! enforce.go). Weight sets how fast a tenant accrues *credit*; every tenant
//! runs at the same large quantum; the share actually consumed (its fraction of
//! the attached channel groups) is charged back. This is what makes packing
//! pointless — a tenant's extra channel groups draw on the same account — and it
//! avoids the 42% aggregate cost of dividing the quantum instead (SECURITY-
//! FINDINGS.md V4). Everything below is keyed on the host pid, never on TSG ids.

use crate::types::GroupId;
use std::collections::{HashMap, HashSet};
use std::fs::OpenOptions;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};

/// What the driver reports about one tenant (host pid).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TenantState {
    /// Whether any of its channel groups advanced GP_PUT since the last poll.
    pub active: bool,
    /// How many channel groups it owns (its share of the device under a uniform
    /// per-group quantum). The credit planner charges by this.
    pub tsgs: u32,
}

/// The node-level time-slicing control. Every method keys on the Sentry host pid.
pub trait ComputeControl {
    /// Set a process's per-TSG timeslice (microseconds).
    fn set_timeslice(&mut self, pid: u32, us: u64) -> io::Result<()>;
    /// Take a process off the runlist (preempt — stop scheduling it).
    fn detach(&mut self, pid: u32) -> io::Result<()>;
    /// Put a process back on the runlist.
    fn attach(&mut self, pid: u32) -> io::Result<()>;
    /// Refresh and read the driver's per-pid activity snapshot.
    fn poll_active(&mut self) -> io::Result<HashMap<u32, TenantState>>;
}

/// No-op control for shadow mode / no-node: records nothing, touches no driver.
#[derive(Default)]
pub struct NullCompute;

impl ComputeControl for NullCompute {
    fn set_timeslice(&mut self, _pid: u32, _us: u64) -> io::Result<()> {
        Ok(())
    }
    fn detach(&mut self, _pid: u32) -> io::Result<()> {
        Ok(())
    }
    fn attach(&mut self, _pid: u32) -> io::Result<()> {
        Ok(())
    }
    fn poll_active(&mut self) -> io::Result<HashMap<u32, TenantState>> {
        Ok(HashMap::new())
    }
}

/// `ProcGpusched` drives the ghost runlist control at
/// `/proc/driver/nvidia/gpusched`. Commands are one line each:
/// `ts <pid> <us>`, `detach <pid>`, `attach <pid>`, `poll`. Reading the file
/// yields per-pid lines `pid <p> active <0|1> [tsgs <n>]`, each optionally
/// prefixed `dev <bus-id>` on a multi-GPU driver.
///
/// A single handle may be scoped to one GPU by its PCI bus id (`with_dev`): then
/// every command carries a trailing `dev <bus>` so the driver applies it to that
/// GPU's runlist only, and `poll_active` returns only that GPU's pids. With no dev
/// (the single-GPU node, `AllGPUs`) commands and polling are unscoped — identical
/// to before this change, so a one-GPU node behaves exactly as it did.
pub struct ProcGpusched {
    path: PathBuf,
    /// PCI bus id this handle is scoped to, or `None` for all GPUs.
    dev: Option<String>,
}

impl ProcGpusched {
    pub const DEFAULT_PATH: &'static str = "/proc/driver/nvidia/gpusched";

    pub fn new<P: AsRef<Path>>(path: P) -> Self {
        ProcGpusched { path: path.as_ref().to_path_buf(), dev: None }
    }

    /// Scope this handle to one GPU by PCI bus id (e.g. `0000:01:00.0`).
    pub fn with_dev<P: AsRef<Path>>(path: P, bus: impl Into<String>) -> Self {
        ProcGpusched { path: path.as_ref().to_path_buf(), dev: Some(bus.into()) }
    }

    fn write_cmd(&self, cmd: &str) -> io::Result<()> {
        let mut f = OpenOptions::new().write(true).open(&self.path)?;
        // Append the bus id so a per-GPU handle only touches its GPU. Bare, with
        // no "dev" keyword: the driver parses "<cmd> <pid> [<us>] DDDD:BB:SS[.F]"
        // and returns EINVAL for anything else (verified on fury). Only the
        // report lines carry a "dev <bus>" prefix.
        let line = match &self.dev {
            Some(bus) => format!("{cmd} {bus}"),
            None => cmd.to_string(),
        };
        f.write_all(line.as_bytes())
    }
}

/// Whether a report line belongs to the GPU a handle is scoped to. An unscoped
/// handle (`want == None`) keeps every line. A scoped handle keeps a line only if
/// it carries a matching `dev <bus>` prefix; a line with no dev prefix is ambiguous
/// on a multi-GPU driver, so a scoped handle drops it (the driver always prefixes
/// per-GPU reports) while an unscoped handle keeps it (the single-GPU case).
fn line_matches_dev(line: &str, want: Option<&str>) -> bool {
    let Some(want) = want else { return true };
    let mut f = line.split_whitespace();
    matches!((f.next(), f.next()), (Some("dev"), Some(bus)) if bus == want)
}

/// Parse one `[dev <bus>] pid <p> active <0|1> [tsgs <n>]` report line.
fn parse_tenant_line(line: &str) -> Option<(u32, TenantState)> {
    let mut f: Vec<&str> = line.split_whitespace().collect();
    if f.first() == Some(&"dev") && f.len() >= 2 {
        f = f.split_off(2); // drop "dev <bus-id>"
    }
    if f.len() < 4 || f[0] != "pid" || f[2] != "active" {
        return None;
    }
    let pid: u32 = f[1].parse().ok()?;
    let active: u32 = f[3].parse().ok()?;
    let mut ts = TenantState { active: active != 0, tsgs: 0 };
    if f.len() >= 6 && f[4] == "tsgs" {
        if let Ok(n) = f[5].parse() {
            ts.tsgs = n;
        }
    }
    Some((pid, ts))
}

impl ComputeControl for ProcGpusched {
    fn set_timeslice(&mut self, pid: u32, us: u64) -> io::Result<()> {
        self.write_cmd(&format!("ts {pid} {us}"))
    }
    fn detach(&mut self, pid: u32) -> io::Result<()> {
        self.write_cmd(&format!("detach {pid}"))
    }
    fn attach(&mut self, pid: u32) -> io::Result<()> {
        self.write_cmd(&format!("attach {pid}"))
    }
    fn poll_active(&mut self) -> io::Result<HashMap<u32, TenantState>> {
        // Read the current snapshot, then ask the driver to refresh for next tick
        // (one tick of lag, which the idle hysteresis already tolerates).
        let mut s = String::new();
        OpenOptions::new().read(true).open(&self.path)?.read_to_string(&mut s)?;
        // A device-scoped handle keeps only its GPU's lines; an unscoped one keeps all.
        let map: HashMap<u32, TenantState> = s
            .lines()
            .filter(|l| line_matches_dev(l, self.dev.as_deref()))
            .filter_map(parse_tenant_line)
            .collect();
        let _ = self.write_cmd("poll"); // best-effort; the snapshot we return is valid
        Ok(map)
    }
}

// ---- the credit planner (pure port of credit.go) ----------------------------

/// Tunables of the credit scheduler.
#[derive(Clone, Copy, Debug)]
pub struct CreditParams {
    /// The per-TSG timeslice handed to *every* tenant — uniform and large: it
    /// sets how often the GPU context-switches, not who gets what.
    pub quantum_us: u64,
    /// How much credit an idle tenant may bank, in periods of its own fair share.
    pub cap_periods: f64,
    /// How far a tenant overdraws before coming off the runlist — a dead band, so
    /// tenants sitting at ~0 credit do not flap on and off every tick.
    pub detach_debt_us: f64,
}

impl Default for CreditParams {
    fn default() -> Self {
        CreditParams { quantum_us: 4000, cap_periods: 2.0, detach_debt_us: 4000.0 }
    }
}

/// One tenant's running account.
#[derive(Clone, Copy, Debug, Default)]
struct CreditState {
    credit: f64,
    detached: bool,
    timeslice_us: u64,
    written: bool,
    ever_written: bool,
}

impl CreditState {
    /// The attach/detach state already issued. Before anything is written the
    /// driver has every group attached (the zero value), so only a detach emits.
    fn last_detached_written(&self) -> bool {
        self.ever_written && self.written
    }
}

/// One scheduling input: a tenant the driver may run this period.
#[derive(Clone, Copy, Debug)]
pub struct EnforceClient {
    pub pid: u32,
    pub weight: u64,
    pub idle: bool,
    pub tsgs: u32,
}

fn weight_of(c: &EnforceClient) -> f64 {
    if c.weight == 0 { 1.0 } else { c.weight as f64 }
}
/// A tenant the driver has not reported groups for still takes a share once it
/// starts: floor the count at one.
fn tsgs_of(c: &EnforceClient) -> f64 {
    if c.tsgs < 1 { 1.0 } else { c.tsgs as f64 }
}

/// One command to issue to the driver.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnforceCmd {
    Ts { pid: u32, us: u64 },
    Detach { pid: u32 },
    Attach { pid: u32 },
}

/// Computes runlist commands from tenant credit. Pure — no clock, no I/O — so the
/// policy is unit-testable without a GPU.
#[derive(Default)]
pub struct CreditPlanner {
    params: CreditParams,
    st: HashMap<u32, CreditState>,
}

impl CreditPlanner {
    pub fn new(params: CreditParams) -> Self {
        CreditPlanner { params, st: HashMap::new() }
    }

    /// Drop the memory of what was last written, so the next plan re-issues every
    /// timeslice. Done on a slow cadence because a CUDA workload creates its real
    /// compute TSG lazily — an edge-triggered write can land before it exists.
    pub fn forget_written(&mut self) {
        for s in self.st.values_mut() {
            s.timeslice_us = 0;
        }
    }

    /// Pids the planner currently holds detached (for crash-recovery re-attach).
    pub fn detached_pids(&self) -> Vec<u32> {
        self.st.iter().filter(|(_, s)| s.detached).map(|(p, _)| *p).collect()
    }

    /// Advance every tenant's account by one period and return the commands that
    /// follow. `period_us` is the wall-clock length of the tick.
    pub fn plan(&mut self, clients: &[EnforceClient], period_us: f64) -> Vec<EnforceCmd> {
        let mut clients = clients.to_vec();
        clients.sort_by_key(|c| c.pid); // deterministic emitted order

        // Forget tenants that have gone away, so a restarted sandbox does not
        // inherit its predecessor's debt or credit.
        let live: HashSet<u32> = clients.iter().map(|c| c.pid).collect();
        for c in &clients {
            self.st.entry(c.pid).or_default();
        }
        self.st.retain(|pid, _| live.contains(pid));

        // Participants are tenants that want the GPU: those the driver reports
        // submitting, plus any the scheduler itself has detached (whose activity
        // signal is silent *because* of that detachment).
        let mut participants: Vec<EnforceClient> = Vec::new();
        let mut total_weight = 0.0;
        for c in &clients {
            if !c.idle || self.st[&c.pid].detached {
                participants.push(*c);
                total_weight += weight_of(c);
            }
        }
        if participants.is_empty() || total_weight == 0.0 {
            return self.emit(&clients);
        }

        // Accrue in proportion to weight, over the tenants actually contending.
        for c in &participants {
            self.st.get_mut(&c.pid).unwrap().credit += period_us * weight_of(c) / total_weight;
        }

        // Charge the attached tenants for the share they took: their fraction of
        // the attached groups. Packing cannot pay — more groups, bigger charge.
        let mut attached_tsgs = 0.0;
        for c in &participants {
            if !self.st[&c.pid].detached {
                attached_tsgs += tsgs_of(c);
            }
        }
        if attached_tsgs > 0.0 {
            for c in &participants {
                if self.st[&c.pid].detached {
                    continue;
                }
                self.st.get_mut(&c.pid).unwrap().credit -= period_us * tsgs_of(c) / attached_tsgs;
            }
        }

        // Bound banked credit so an idle tenant cannot return and monopolize.
        let cap_periods = self.params.cap_periods;
        for c in &participants {
            let cap = cap_periods * period_us * weight_of(c) / total_weight;
            let s = self.st.get_mut(&c.pid).unwrap();
            if s.credit > cap {
                s.credit = cap;
            }
        }

        // Overdrawn tenants come off the runlist; recovered ones go back on. Never
        // detach the last runnable tenant — that idles the GPU rather than divide it.
        let debt = self.params.detach_debt_us;
        let mut runnable = participants.iter().filter(|c| !self.st[&c.pid].detached).count();
        for c in &participants {
            let s = self.st.get_mut(&c.pid).unwrap();
            if !s.detached && s.credit <= -debt && runnable > 1 {
                s.detached = true;
                runnable -= 1;
            } else if s.detached && s.credit > 0.0 {
                s.detached = false;
                runnable += 1;
            }
        }
        self.emit(&clients)
    }

    /// Turn the current account state into the commands that differ from what was
    /// last written, so a steady division issues nothing.
    fn emit(&mut self, clients: &[EnforceClient]) -> Vec<EnforceCmd> {
        let mut cmds = Vec::new();
        let q = self.params.quantum_us;
        for c in clients {
            if let Some(s) = self.st.get_mut(&c.pid) {
                if s.timeslice_us != q {
                    cmds.push(EnforceCmd::Ts { pid: c.pid, us: q });
                    s.timeslice_us = q;
                }
            }
        }
        for c in clients {
            if let Some(s) = self.st.get_mut(&c.pid) {
                if s.detached != s.last_detached_written() {
                    cmds.push(if s.detached {
                        EnforceCmd::Detach { pid: c.pid }
                    } else {
                        EnforceCmd::Attach { pid: c.pid }
                    });
                    s.written = s.detached;
                    s.ever_written = true;
                }
            }
        }
        cmds
    }
}

// ---- the enforcer: credit fair-share + the memory-coupling preempt gate ------

/// How often the enforcer re-issues every timeslice even when nothing changed. A
/// timeslice binds the channel groups a process has *when it is written*, but a
/// CUDA workload creates its real compute TSG lazily, so an edge-triggered write
/// can land on nothing. At a 1s period this re-asserts every ~20s.
pub const REASSERT_EVERY_TICKS: u64 = 20;

/// A memory-active tenant eligible for the compute fair share.
#[derive(Clone, Copy, Debug)]
pub struct ComputeClient {
    /// The Sentry host pid.
    pub pid: u32,
    pub weight: u64,
    /// Carried only for logging / future per-GPU placement.
    pub group: GroupId,
}

/// Composes the credit planner with the memory controller's preempt decision.
///
/// Two stages, memory authoritative:
///
/// 1. A tenant the memory controller preempted (swapped out below its floor —
///    `Compute::Detached`) is detached outright and kept OUT of the credit
///    planner: it is not contending for compute, and its recovery is driven by
///    the memory side (swap-in), not by credit. This gate edge-triggers so a
///    steady preempt issues one detach, and issues the attach when the tenant
///    recovers (the driver still has it detached, and a freshly-seen tenant
///    reads as attached to the planner, so the planner would not re-attach it).
/// 2. The credit planner divides the GPU among the remaining (memory-active)
///    tenants by weight.
#[derive(Default)]
pub struct ComputeEnforcer {
    planner: CreditPlanner,
    /// Pids currently detached for memory reasons (stage-1 edge state).
    mem_detached: HashSet<u32>,
    ticks: u64,
    /// Pids the driver reported as active (on the runlist) at the last poll. The
    /// time-multiplex policy reads this (one tick lagged) to end an active slice
    /// early when its tenant goes compute-idle.
    last_busy: HashSet<u32>,
}

impl ComputeEnforcer {
    pub fn new() -> Self {
        Self::with_params(CreditParams::default())
    }

    /// Build with explicit credit tunables (the daemon's --credit-* flags), for
    /// sweeping the quantum / detach-debt / cap-periods against hardware.
    pub fn with_params(params: CreditParams) -> Self {
        ComputeEnforcer {
            planner: CreditPlanner::new(params),
            mem_detached: HashSet::new(),
            ticks: 0,
            last_busy: HashSet::new(),
        }
    }

    /// Pids the driver reported active at the last `enforce` poll (one tick lagged).
    pub fn busy_pids(&self) -> &HashSet<u32> {
        &self.last_busy
    }

    /// Crash recovery, called once at startup before the first tick: the credit
    /// scheduler assumes the driver starts with every group attached ("only a detach
    /// emits"), but a prior instance that died (or was restarted by systemd) while
    /// holding a tenant detached left it off the runlist, frozen, with nobody to
    /// re-attach it. So attach every pid the driver currently reports — idempotent
    /// for already-attached ones — clearing any stuck detach before planning begins.
    pub fn startup_reattach(&mut self, ctl: &mut dyn ComputeControl) {
        let pids: Vec<u32> = match ctl.poll_active() {
            Ok(poll) => poll.keys().copied().collect(),
            Err(e) => {
                eprintln!("gpucpd: compute startup poll failed (no crash-recovery re-attach): {e}");
                return;
            }
        };
        let mut n = 0;
        for pid in pids {
            if ctl.attach(pid).is_ok() {
                n += 1;
            }
        }
        if n > 0 {
            eprintln!("gpucpd: compute re-attached {n} pid(s) at startup (crash recovery)");
        }
    }

    /// The pids this daemon is currently holding detached, for either reason.
    pub fn detached_pids(&self) -> Vec<u32> {
        let mut v: Vec<u32> = self.mem_detached.iter().copied().collect();
        v.extend(self.planner.detached_pids());
        v.sort_unstable();
        v.dedup();
        v
    }

    /// Graceful shutdown: re-attach every tenant we hold detached, so stopping the
    /// daemon never leaves a tenant frozen off the runlist. Called on SIGTERM/SIGINT.
    pub fn shutdown_attach_all(&mut self, ctl: &mut dyn ComputeControl) {
        let pids = self.detached_pids();
        for pid in &pids {
            if let Err(e) = ctl.attach(*pid) {
                eprintln!("gpucpd: compute shutdown attach(pid={pid}) failed: {e}");
            }
        }
        if !pids.is_empty() {
            eprintln!("gpucpd: compute re-attached {} pid(s) on shutdown", pids.len());
        }
        self.mem_detached.clear();
    }

    /// One compute period. `active` are the memory-active tenants (fair-shared);
    /// `preempted` are the Sentry pids the memory controller detached this tick.
    pub fn enforce(
        &mut self,
        active: &[ComputeClient],
        preempted: &[u32],
        period_us: f64,
        ctl: &mut dyn ComputeControl,
    ) {
        self.ticks += 1;

        // Stage 1: the memory-coupling preempt gate (edge-triggered).
        let now: HashSet<u32> = preempted.iter().copied().collect();
        for &pid in &now {
            if self.mem_detached.insert(pid) {
                if let Err(e) = ctl.detach(pid) {
                    eprintln!("gpucpd: compute detach(pid={pid}) [mem-preempt] failed: {e}");
                }
            }
        }
        let recovered: Vec<u32> = self.mem_detached.difference(&now).copied().collect();
        for pid in recovered {
            self.mem_detached.remove(&pid);
            if let Err(e) = ctl.attach(pid) {
                eprintln!("gpucpd: compute attach(pid={pid}) [mem-recover] failed: {e}");
            }
        }

        // Stage 2: credit fair-share over the memory-active tenants.
        let poll = ctl.poll_active().unwrap_or_default();
        self.last_busy = poll.iter().filter(|(_, st)| st.active).map(|(pid, _)| *pid).collect();
        let clients: Vec<EnforceClient> = active
            .iter()
            .filter(|c| c.pid != 0 && !self.mem_detached.contains(&c.pid))
            .map(|c| {
                let st = poll.get(&c.pid).copied().unwrap_or_default();
                EnforceClient { pid: c.pid, weight: c.weight, idle: !st.active, tsgs: st.tsgs }
            })
            .collect();

        if self.ticks.is_multiple_of(REASSERT_EVERY_TICKS) {
            self.planner.forget_written();
        }
        let cmds = self.planner.plan(&clients, period_us);
        if !cmds.is_empty() {
            eprintln!("gpucpd: compute enforce: {} clients -> {} cmds", clients.len(), cmds.len());
        }
        for cmd in cmds {
            let r = match cmd {
                EnforceCmd::Ts { pid, us } => ctl.set_timeslice(pid, us),
                EnforceCmd::Detach { pid } => ctl.detach(pid),
                EnforceCmd::Attach { pid } => ctl.attach(pid),
            };
            if let Err(e) = r {
                eprintln!("gpucpd: compute {cmd:?} failed: {e}");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PERIOD: f64 = 100_000.0; // 100 ms

    #[test]
    fn parse_tenant_lines() {
        assert_eq!(parse_tenant_line("pid 100 active 1 tsgs 3"), Some((100, TenantState { active: true, tsgs: 3 })));
        assert_eq!(parse_tenant_line("pid 200 active 0"), Some((200, TenantState { active: false, tsgs: 0 })));
        // a per-GPU prefix is tolerated
        assert_eq!(parse_tenant_line("dev 0000:01:00.0 pid 5 active 1 tsgs 2"), Some((5, TenantState { active: true, tsgs: 2 })));
        assert_eq!(parse_tenant_line("garbage"), None);
        assert_eq!(parse_tenant_line("poll ok"), None);
    }

    #[test]
    fn proc_gpusched_poll_parses_file() {
        let path = std::env::temp_dir().join(format!("gpucpd-gpusched-{}.txt", std::process::id()));
        std::fs::write(&path, "pid 100 active 1 tsgs 3\npid 200 active 0 tsgs 1\n").unwrap();
        let mut p = ProcGpusched::new(&path);
        let m = p.poll_active().unwrap();
        assert_eq!(m.get(&100), Some(&TenantState { active: true, tsgs: 3 }));
        assert_eq!(m.get(&200), Some(&TenantState { active: false, tsgs: 1 }));
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn dev_scoped_handle_prefixes_commands_and_filters_poll() {
        let path = std::env::temp_dir().join(format!("gpucpd-gpusched-dev-{}.txt", std::process::id()));
        // A multi-GPU report: two GPUs, same pid namespace.
        std::fs::write(
            &path,
            "dev 0000:01:00.0 pid 100 active 1 tsgs 3\ndev 0000:02:00.0 pid 200 active 1 tsgs 1\n",
        )
        .unwrap();
        let mut a = ProcGpusched::with_dev(&path, "0000:01:00.0");
        let m = a.poll_active().unwrap();
        assert_eq!(m.get(&100), Some(&TenantState { active: true, tsgs: 3 }), "GPU-A handle sees its pid");
        assert!(!m.contains_key(&200), "GPU-A handle does not see GPU-B's pid");
        // A command from a scoped handle carries the bare bus id as its last
        // argument: the driver's write parser (ghost_parse_gpu) takes
        // "<cmd> <pid> [<us>] DDDD:BB:SS[.F]" and rejects a "dev" keyword with
        // EINVAL. Only the *report* lines are prefixed "dev <bus>".
        std::fs::write(&path, "").unwrap(); // the fake is a plain file: clear the report first
        a.set_timeslice(7, 4000).unwrap();
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "ts 7 4000 0000:01:00.0");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn unscoped_handle_sees_all_and_keeps_undeved_lines() {
        assert!(line_matches_dev("pid 5 active 1", None), "unscoped keeps an undeved line");
        assert!(line_matches_dev("dev 0000:01:00.0 pid 5 active 1", None), "unscoped keeps a deved line");
        assert!(line_matches_dev("dev 0000:01:00.0 pid 5 active 1", Some("0000:01:00.0")), "scoped keeps its dev");
        assert!(!line_matches_dev("dev 0000:02:00.0 pid 5 active 1", Some("0000:01:00.0")), "scoped drops other dev");
        assert!(!line_matches_dev("pid 5 active 1", Some("0000:01:00.0")), "scoped drops an undeved line");
    }

    fn client(pid: u32, weight: u64, idle: bool, tsgs: u32) -> EnforceClient {
        EnforceClient { pid, weight, idle, tsgs }
    }
    fn has_ts(cmds: &[EnforceCmd], pid: u32) -> bool {
        cmds.iter().any(|c| matches!(c, EnforceCmd::Ts { pid: p, .. } if *p == pid))
    }

    #[test]
    fn steady_equal_division_quiets_after_warmup() {
        let mut p = CreditPlanner::new(CreditParams::default());
        let cs = [client(1, 100, false, 1), client(2, 100, false, 1)];
        // First tick issues a ts for each; neither overdraws (balanced), none detaches.
        let first = p.plan(&cs, PERIOD);
        assert!(has_ts(&first, 1) && has_ts(&first, 2));
        assert!(!first.iter().any(|c| matches!(c, EnforceCmd::Detach { .. })));
        // A steady division then emits nothing.
        assert!(p.plan(&cs, PERIOD).is_empty(), "steady state is silent");
    }

    #[test]
    fn packed_low_weight_tenant_is_detached() {
        // pid 2 holds many TSGs but is weighted far lower -> it overdraws and is
        // taken off the runlist; the high-weight pid 1 keeps running.
        let mut p = CreditPlanner::new(CreditParams::default());
        let cs = [client(1, 300, false, 1), client(2, 1, false, 20)];
        let mut detached2 = false;
        for _ in 0..50 {
            for c in p.plan(&cs, PERIOD) {
                if c == (EnforceCmd::Detach { pid: 2 }) {
                    detached2 = true;
                }
            }
        }
        assert!(detached2, "the packed low-weight tenant should be detached");
    }

    #[test]
    fn credit_duty_cycle_divides_three_to_one() {
        // Isolates the runlist-ONLY ratio the CreditPlanner produces (no submission
        // gate) — the number fury couldn't measure on hardware because the Sentry
        // gate also divides. A(300):B(100), equal TSGs, both always active. The heavy
        // tenant keeps running; the light one is duty-cycled off to yield the share.
        let mut p = CreditPlanner::new(CreditParams::default());
        let cs = [client(1, 300, false, 1), client(2, 100, false, 1)];
        let (mut a_det, mut b_det) = (false, false);
        let (mut a_run, mut b_run, n) = (0u32, 0u32, 1000u32);
        for _ in 0..n {
            for c in p.plan(&cs, PERIOD) {
                match c {
                    EnforceCmd::Detach { pid: 1 } => a_det = true,
                    EnforceCmd::Attach { pid: 1 } => a_det = false,
                    EnforceCmd::Detach { pid: 2 } => b_det = true,
                    EnforceCmd::Attach { pid: 2 } => b_det = false,
                    _ => {}
                }
            }
            if !a_det {
                a_run += 1;
            }
            if !b_det {
                b_run += 1;
            }
        }
        assert!(a_run > b_run, "the heavy-weight tenant runs more ({a_run} vs {b_run})");
        assert!(b_run > 0 && b_run < n, "the light tenant is duty-cycled, not starved: {b_run}/{n}");
        // The running-time ratio approximates the 3:1 weight ratio, blunted by the
        // detach dead band — the same "blunted, not perfect" compression seen on GPUs.
        let ratio = a_run as f64 / b_run as f64;
        assert!((1.2..=4.0).contains(&ratio), "runlist-only 3:1 duty ratio = {ratio:.2}");
    }

    /// Runlist-only running-time ratio for a 2-tenant, equal-TSG, both-active
    /// contention at a given weight pair and credit params, over `n` ticks.
    fn duty_ratio(params: CreditParams, w_a: u64, w_b: u64, n: u32) -> f64 {
        let mut p = CreditPlanner::new(params);
        let cs = [client(1, w_a, false, 1), client(2, w_b, false, 1)];
        let (mut a_det, mut b_det, mut a_run, mut b_run) = (false, false, 0u32, 0u32);
        for _ in 0..n {
            for c in p.plan(&cs, PERIOD) {
                match c {
                    EnforceCmd::Detach { pid: 1 } => a_det = true,
                    EnforceCmd::Attach { pid: 1 } => a_det = false,
                    EnforceCmd::Detach { pid: 2 } => b_det = true,
                    EnforceCmd::Attach { pid: 2 } => b_det = false,
                    _ => {}
                }
            }
            if !a_det {
                a_run += 1;
            }
            if !b_det {
                b_run += 1;
            }
        }
        a_run as f64 / b_run.max(1) as f64
    }

    #[test]
    fn credit_sweep_prints_model_curve() {
        // The model-side curve for gvisor-fury to grid against the T400's spin pair.
        // Run with `cargo test credit_sweep -- --nocapture` to see the table. Weight
        // drives the target ratio; the detach dead band blunts it.
        eprintln!("--- credit runlist-only running ratio (period {PERIOD} us) ---");
        eprintln!("weight  debt_us  quantum_us  cap_periods  ->  measured_ratio (target)");
        let base = CreditParams::default();
        for &(wa, wb) in &[(1u64, 1u64), (2, 1), (3, 1), (5, 1)] {
            for &debt in &[1000.0_f64, 4000.0, 16000.0] {
                for &quantum in &[2000u64, 4000, 8000] {
                    let params = CreditParams { detach_debt_us: debt, quantum_us: quantum, ..base };
                    let r = duty_ratio(params, wa, wb, 2000);
                    eprintln!(
                        "{wa}:{wb}  {debt:>7}  {quantum:>8}  {:>6}  ->  {r:.3}  ({})",
                        params.cap_periods, wa as f64 / wb as f64
                    );
                }
            }
        }
        // Sanity: equal weights never favour one; a 3:1 target always exceeds 1:1.
        assert!((0.8..=1.25).contains(&duty_ratio(base, 1, 1, 2000)), "1:1 is fair");
        assert!(duty_ratio(base, 3, 1, 2000) > duty_ratio(base, 1, 1, 2000), "3:1 beats 1:1");
    }

    #[test]
    fn lone_tenant_never_detached() {
        let mut p = CreditPlanner::new(CreditParams::default());
        let cs = [client(1, 1, false, 50)];
        for _ in 0..50 {
            for c in p.plan(&cs, PERIOD) {
                assert!(!matches!(c, EnforceCmd::Detach { .. }), "never detach the last runnable tenant");
            }
        }
    }

    #[test]
    fn forget_written_reissues_timeslice() {
        let mut p = CreditPlanner::new(CreditParams::default());
        let cs = [client(1, 100, false, 1)];
        assert!(has_ts(&p.plan(&cs, PERIOD), 1));
        assert!(!has_ts(&p.plan(&cs, PERIOD), 1), "no re-issue while steady");
        p.forget_written();
        assert!(has_ts(&p.plan(&cs, PERIOD), 1), "re-issue after forget_written");
    }

    /// Records every command for assertions, and serves a settable poll snapshot.
    #[derive(Default)]
    struct FakeCompute {
        cmds: Vec<EnforceCmd>,
        poll: HashMap<u32, TenantState>,
    }
    impl ComputeControl for FakeCompute {
        fn set_timeslice(&mut self, pid: u32, us: u64) -> io::Result<()> {
            self.cmds.push(EnforceCmd::Ts { pid, us });
            Ok(())
        }
        fn detach(&mut self, pid: u32) -> io::Result<()> {
            self.cmds.push(EnforceCmd::Detach { pid });
            Ok(())
        }
        fn attach(&mut self, pid: u32) -> io::Result<()> {
            self.cmds.push(EnforceCmd::Attach { pid });
            Ok(())
        }
        fn poll_active(&mut self) -> io::Result<HashMap<u32, TenantState>> {
            Ok(self.poll.clone())
        }
    }

    #[test]
    fn mem_preempt_gate_edge_triggers_detach_then_attach() {
        let mut e = ComputeEnforcer::new();
        let mut ctl = FakeCompute::default();

        // pid 7 preempted for memory -> exactly one detach.
        e.enforce(&[], &[7], PERIOD, &mut ctl);
        assert_eq!(ctl.cmds, vec![EnforceCmd::Detach { pid: 7 }]);

        // Still preempted next tick -> no re-detach.
        ctl.cmds.clear();
        e.enforce(&[], &[7], PERIOD, &mut ctl);
        assert!(ctl.cmds.is_empty(), "a steady preempt issues no new command");

        // Recovered -> one attach (the driver still had it detached).
        ctl.cmds.clear();
        e.enforce(&[ComputeClient { pid: 7, weight: 100, group: 7 }], &[], PERIOD, &mut ctl);
        assert!(ctl.cmds.contains(&EnforceCmd::Attach { pid: 7 }), "recovery re-attaches");
    }

    #[test]
    fn preempted_pid_excluded_from_fair_share() {
        // pid 7 is both offered as active and listed preempted: the preempt wins,
        // so it is detached and not given a timeslice.
        let mut e = ComputeEnforcer::new();
        let mut ctl = FakeCompute::default();
        ctl.poll.insert(7, TenantState { active: true, tsgs: 1 });
        e.enforce(&[ComputeClient { pid: 7, weight: 100, group: 7 }], &[7], PERIOD, &mut ctl);
        assert!(ctl.cmds.contains(&EnforceCmd::Detach { pid: 7 }));
        assert!(!has_ts(&ctl.cmds, 7), "a memory-preempted pid gets no timeslice");
    }

    #[test]
    fn startup_reattach_attaches_every_reported_pid() {
        // A fresh daemon (post-crash/restart) attaches every pid the driver reports,
        // clearing any tenant a dead instance left stuck detached.
        let mut e = ComputeEnforcer::new();
        let mut ctl = FakeCompute::default();
        ctl.poll.insert(100, TenantState { active: true, tsgs: 1 });
        ctl.poll.insert(200, TenantState { active: false, tsgs: 1 });
        e.startup_reattach(&mut ctl);
        assert!(ctl.cmds.contains(&EnforceCmd::Attach { pid: 100 }));
        assert!(ctl.cmds.contains(&EnforceCmd::Attach { pid: 200 }));
    }

    #[test]
    fn shutdown_reattaches_everything_detached() {
        let mut e = ComputeEnforcer::new();
        let mut ctl = FakeCompute::default();
        // Detach pid 7 for memory, and drive a credit detach of the packed pid 2.
        e.enforce(&[], &[7], PERIOD, &mut ctl);
        ctl.poll.insert(1, TenantState { active: true, tsgs: 1 });
        ctl.poll.insert(2, TenantState { active: true, tsgs: 20 });
        for _ in 0..50 {
            e.enforce(
                &[ComputeClient { pid: 1, weight: 300, group: 1 }, ComputeClient { pid: 2, weight: 1, group: 2 }],
                &[7],
                PERIOD,
                &mut ctl,
            );
        }
        assert!(e.detached_pids().contains(&7), "mem-preempted pid is detached");
        assert!(e.detached_pids().contains(&2), "credit-overdrawn pid is detached");
        ctl.cmds.clear();
        e.shutdown_attach_all(&mut ctl);
        assert!(ctl.cmds.contains(&EnforceCmd::Attach { pid: 7 }));
        assert!(ctl.cmds.contains(&EnforceCmd::Attach { pid: 2 }));
    }
}
