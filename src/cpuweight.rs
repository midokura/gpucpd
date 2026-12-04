//! Optional CPU throttling of mux-parked tenants (`--mux-park-cpu-max`).
//!
//! A GPU tenant parked by the time-multiplex policy keeps a CPU thread spinning in
//! CUDA synchronization on its detached context — on the T400 ~73% of a core, charged
//! to the pod's cgroup and unbounded for a BestEffort pod.
//!
//! The first cut used `cpu.weight`; hardware showed it does nothing for the pods that
//! matter (gvisor-fury, 83e0bf2 run). Kubernetes already gives BestEffort pods
//! `cpu.weight` 1 everywhere, so there is nothing to lower; and a scope's weight only
//! divides CPU among that pod's own containers, never against other pods (which compete
//! one level up at the pod slice, then the QoS slice), and a weight can't push a pod
//! below the floor its QoS class already guarantees. So weight is the wrong lever.
//!
//! This version writes an absolute quota via `cpu.max` on the Sentry's container scope:
//! `"<quota> <period>"` with quota = `--mux-park-cpu-pct` percent of the period. An
//! absolute quota throttles the subtree regardless of siblings or QoS class — exactly
//! the BestEffort case the weight approach missed. The original string (usually
//! `"max <period>"`) is restored on un-park / disengage / Goodbye / shutdown.
//!
//! Trade-off (documented, accepted): a parked Sentry also does the sandbox's non-GPU
//! work (I/O, networking), so a parked *server* would be throttled too. Only the lowest
//! (batch) tier is ever parked, so this is acceptable.
//!
//! Correctness still hinges on never leaving a pod throttled forever: every park records
//! the original and the value we wrote, every lifecycle exit restores the original, and
//! a `/run` state file lets a fresh daemon reconcile after a SIGKILL — restoring any
//! scope whose `cpu.max` still equals the value we wrote, and leaving anything else
//! alone. cgroup v2 only; a missing/non-writable `cpu.max` is skipped with a log line.

use crate::types::GroupId;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// Default cgroup v2 CPU period (microseconds) when a scope's `cpu.max` omits one.
const DEFAULT_PERIOD_US: u64 = 100_000;
/// Default parked quota as a percent of one core (10% of one core).
pub const DEFAULT_PARK_CPU_PCT: u64 = 10;

/// Default directory and file for the crash-recovery state.
const DEFAULT_STATE_DIR: &str = "/run/gpucpd";
const STATE_FILE: &str = "park-cpu-max.state";

/// What we remember about one throttled tenant so we can put it back exactly.
#[derive(Clone, Debug)]
struct Parked {
    /// Absolute path of the cgroup's `cpu.max` file.
    path: PathBuf,
    /// The `cpu.max` value before we throttled it (restored verbatim on un-park).
    original: String,
    /// The value we wrote (the parked quota). Recovery restores only a scope still at it.
    target: String,
}

/// Throttles mux-parked tenants' CPU via `cpu.max` and guarantees restoration.
pub struct CpuDeprioritizer {
    /// `/sys/fs/cgroup` in production; a temp root in tests.
    cgroup_root: PathBuf,
    /// `/proc` in production; a temp root in tests.
    proc_root: PathBuf,
    /// The `/run` state file backing crash recovery.
    state_path: PathBuf,
    /// Parked quota as a percent of one core.
    park_pct: u64,
    /// group id -> what we changed, for the currently-parked set.
    parked: HashMap<GroupId, Parked>,
}

impl CpuDeprioritizer {
    /// Production constructor: real `/proc`, `/sys/fs/cgroup`, and `/run` paths.
    pub fn new(park_pct: u64) -> Self {
        CpuDeprioritizer {
            cgroup_root: PathBuf::from("/sys/fs/cgroup"),
            proc_root: PathBuf::from("/proc"),
            state_path: Path::new(DEFAULT_STATE_DIR).join(STATE_FILE),
            park_pct: park_pct.max(1), // 0 would be an invalid (rejected) quota
            parked: HashMap::new(),
        }
    }

    #[cfg(test)]
    fn with_roots(cgroup_root: PathBuf, proc_root: PathBuf, state_path: PathBuf, park_pct: u64) -> Self {
        CpuDeprioritizer { cgroup_root, proc_root, state_path, park_pct: park_pct.max(1), parked: HashMap::new() }
    }

    /// Reconcile the throttled set to exactly `parked_now` (group -> sentry pid): park
    /// any newly-parked tenant, restore any no longer parked (rotated in, disengaged, or
    /// gone via Goodbye — all three surface here as absence). Idempotent.
    pub fn reconcile(&mut self, parked_now: &HashMap<GroupId, u32>) {
        let stale: Vec<GroupId> = self.parked.keys().copied().filter(|g| !parked_now.contains_key(g)).collect();
        for g in stale {
            self.unpark(g);
        }
        for (&group, &pid) in parked_now {
            if !self.parked.contains_key(&group) {
                self.park(group, pid);
            }
        }
    }

    /// Restore every throttled tenant. Called on mux disengage and on shutdown.
    pub fn restore_all(&mut self) {
        let groups: Vec<GroupId> = self.parked.keys().copied().collect();
        for g in groups {
            self.unpark(g);
        }
    }

    /// Throttle one tenant's CPU to the parked quota, remembering the original.
    fn park(&mut self, group: GroupId, sentry_pid: u32) {
        let path = match self.cpu_max_path(sentry_pid) {
            Some(p) => p,
            None => {
                eprintln!("gpucpd: park-cpu: no cgroup cpu.max for group={group:#x} pid={sentry_pid}; skipping");
                return;
            }
        };
        let original = match std::fs::read_to_string(&path) {
            Ok(s) => s.trim().to_string(),
            Err(e) => {
                eprintln!("gpucpd: park-cpu: read {} failed: {e}; skipping group={group:#x}", path.display());
                return;
            }
        };
        let target = park_value(&original, self.park_pct);
        if original == target {
            // Already at the parked quota (operator set it, or an identical prior us).
            eprintln!("gpucpd: park-cpu: group={group:#x} cpu.max already at target {target:?}; recording only");
            self.parked.insert(group, Parked { path, original, target });
            self.persist();
            return;
        }
        if let Err(e) = write_atomic(&path, &target) {
            eprintln!("gpucpd: park-cpu: write {} = {target:?} failed: {e}; skipping group={group:#x}", path.display());
            return;
        }
        eprintln!("gpucpd: park-cpu: group={group:#x} pid={sentry_pid} cpu.max {original:?} -> {target:?}");
        self.parked.insert(group, Parked { path, original, target });
        self.persist();
    }

    /// Restore one tenant's original cpu.max. Safe if the cgroup is already gone.
    fn unpark(&mut self, group: GroupId) {
        let Some(p) = self.parked.remove(&group) else { return };
        if p.original == p.target {
            self.persist();
            return; // we never changed it
        }
        if !p.path.exists() {
            self.persist(); // scope went away with the pod; nothing to restore
            return;
        }
        match write_atomic(&p.path, &p.original) {
            Ok(()) => eprintln!("gpucpd: park-cpu: group={group:#x} cpu.max restored to {:?}", p.original),
            Err(e) => eprintln!("gpucpd: park-cpu: restore {} to {:?} failed: {e}", p.path.display(), p.original),
        }
        self.persist();
    }

    /// Crash recovery: a prior instance may have died mid-park. For every scope in the
    /// state file whose `cpu.max` still equals the value we wrote, put its recorded
    /// original back, then clear the file. Run once at startup, before the control loop.
    pub fn startup_recover(&mut self) {
        let contents = match std::fs::read_to_string(&self.state_path) {
            Ok(c) => c,
            Err(_) => return,
        };
        let mut recovered = 0u32;
        for line in contents.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            // Format: "<original>\t<target>\t<cpu.max path>". original/target may hold a
            // space ("max 100000"), the path may hold spaces, but none holds a tab.
            let mut parts = line.splitn(3, '\t');
            let (Some(original), Some(target), Some(path)) = (parts.next(), parts.next(), parts.next()) else {
                continue;
            };
            let path = PathBuf::from(path);
            match std::fs::read_to_string(&path) {
                Ok(cur) if cur.trim() == target && original != target => {
                    if let Err(e) = write_atomic(&path, original) {
                        eprintln!("gpucpd: park-cpu: startup restore {} to {original:?} failed: {e}", path.display());
                    } else {
                        eprintln!("gpucpd: park-cpu: startup restored {} to {original:?}", path.display());
                        recovered += 1;
                    }
                }
                _ => {}
            }
        }
        if recovered > 0 {
            eprintln!("gpucpd: park-cpu: startup recovered {recovered} stranded cgroup(s)");
        }
        let _ = std::fs::remove_file(&self.state_path);
    }

    /// sentry pid -> its cgroup v2 cpu.max file, or None if there is no v2 scope.
    fn cpu_max_path(&self, sentry_pid: u32) -> Option<PathBuf> {
        let cgroup = std::fs::read_to_string(self.proc_root.join(sentry_pid.to_string()).join("cgroup")).ok()?;
        let rel = cgroup.lines().find_map(|l| l.strip_prefix("0::"))?.trim();
        let rel = rel.strip_prefix('/').unwrap_or(rel);
        Some(self.cgroup_root.join(rel).join("cpu.max"))
    }

    /// Persist the current parked set so a crash can be reconciled. Best-effort.
    fn persist(&self) {
        if let Some(dir) = self.state_path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut body = String::new();
        for p in self.parked.values() {
            body.push_str(&p.original);
            body.push('\t');
            body.push_str(&p.target);
            body.push('\t');
            body.push_str(&p.path.to_string_lossy());
            body.push('\n');
        }
        if let Err(e) = write_atomic(&self.state_path, &body) {
            eprintln!("gpucpd: park-cpu: persist state to {} failed: {e}", self.state_path.display());
        }
    }

    #[cfg(test)]
    fn parked_groups(&self) -> std::collections::HashSet<GroupId> {
        self.parked.keys().copied().collect()
    }
}

/// The parked `cpu.max` value for a scope currently at `original`: keep its period,
/// set the quota to `pct` percent of that period. `original` is `"<quota> <period>"`
/// or `"max [period]"`; a missing period defaults to 100 ms.
fn park_value(original: &str, pct: u64) -> String {
    let mut f = original.split_whitespace();
    let _quota = f.next();
    let period: u64 = f.next().and_then(|p| p.parse().ok()).unwrap_or(DEFAULT_PERIOD_US);
    let quota = (period.saturating_mul(pct) / 100).max(1_000); // never below 1 ms/period
    format!("{quota} {period}")
}

/// Write `contents` to `path`. cgroup pseudo-files want a single `write()` of the whole
/// value; the state file is small and a direct overwrite is fine too.
fn write_atomic(path: &Path, contents: &str) -> std::io::Result<()> {
    let mut f = std::fs::OpenOptions::new().write(true).truncate(true).create(true).open(path)?;
    f.write_all(contents.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Build a fake host: /proc/<pid>/cgroup -> a v2 scope, and that scope's cpu.max
    /// seeded with `cpu_max`. Returns (deprioritizer, scope dir).
    fn fixture(dir: &Path, pid: u32, scope: &str, cpu_max: &str, pct: u64) -> (CpuDeprioritizer, PathBuf) {
        let cgroup_root = dir.join("cgroup");
        let proc_root = dir.join("proc");
        let state_path = dir.join("run").join("state");
        let procpid = proc_root.join(pid.to_string());
        std::fs::create_dir_all(&procpid).unwrap();
        std::fs::write(procpid.join("cgroup"), format!("0::/{scope}\n")).unwrap();
        let scopedir = cgroup_root.join(scope);
        std::fs::create_dir_all(&scopedir).unwrap();
        std::fs::write(scopedir.join("cpu.max"), format!("{cpu_max}\n")).unwrap();
        let d = CpuDeprioritizer::with_roots(cgroup_root, proc_root, state_path, pct);
        (d, scopedir)
    }

    fn tmp(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("gpucpd-cpumax-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn read_max(scope: &Path) -> String {
        std::fs::read_to_string(scope.join("cpu.max")).unwrap().trim().to_string()
    }

    #[test]
    fn park_value_keeps_period_and_takes_percent() {
        assert_eq!(park_value("max 100000", 10), "10000 100000");
        assert_eq!(park_value("50000 100000", 10), "10000 100000");
        assert_eq!(park_value("max", 10), "10000 100000", "missing period -> default");
        assert_eq!(park_value("max 50000", 20), "10000 50000", "percent of the scope's own period");
        assert_eq!(park_value("max 100000", 0), "1000 100000", "floored at 1ms, never a 0 quota");
    }

    #[test]
    fn park_sets_quota_and_unpark_restores_the_original_string() {
        let dir = tmp("basic");
        // A BestEffort pod: unlimited (the case weight could never touch).
        let (mut d, scope) = fixture(&dir, 1234, "kubepods-besteffort.slice/pod-a.scope", "max 100000", 10);
        d.reconcile(&HashMap::from([(0xA, 1234u32)]));
        assert_eq!(read_max(&scope), "10000 100000", "parked tenant throttled to 10% of a core");
        assert_eq!(d.parked_groups(), HashSet::from([0xA]));
        d.reconcile(&HashMap::new());
        assert_eq!(read_max(&scope), "max 100000", "original cpu.max restored verbatim on un-park");
        assert!(d.parked_groups().is_empty());
    }

    #[test]
    fn restore_all_puts_everything_back() {
        let dir = tmp("restoreall");
        let (mut d, scope) = fixture(&dir, 7, "pod-b.scope", "max 100000", 10);
        d.reconcile(&HashMap::from([(0xB, 7u32)]));
        assert_eq!(read_max(&scope), "10000 100000");
        d.restore_all();
        assert_eq!(read_max(&scope), "max 100000");
        assert!(d.parked_groups().is_empty());
    }

    #[test]
    fn missing_cpu_max_is_skipped_not_fatal() {
        let dir = tmp("missing");
        let cgroup_root = dir.join("cgroup");
        let proc_root = dir.join("proc");
        let procpid = proc_root.join("55");
        std::fs::create_dir_all(&procpid).unwrap();
        std::fs::write(procpid.join("cgroup"), "0::/nocpu.scope\n").unwrap();
        std::fs::create_dir_all(cgroup_root.join("nocpu.scope")).unwrap();
        let mut d = CpuDeprioritizer::with_roots(cgroup_root, proc_root, dir.join("run/state"), 10);
        d.reconcile(&HashMap::from([(0xC, 55u32)]));
        assert!(d.parked_groups().is_empty(), "a tenant with no cpu.max is skipped");
    }

    #[test]
    fn already_at_target_is_recorded_but_not_restored() {
        let dir = tmp("already");
        let (mut d, scope) = fixture(&dir, 9, "pod-min.scope", "10000 100000", 10);
        d.reconcile(&HashMap::from([(0xD, 9u32)]));
        assert_eq!(read_max(&scope), "10000 100000");
        d.reconcile(&HashMap::new());
        assert_eq!(read_max(&scope), "10000 100000", "a scope already at the quota is left as-is on un-park");
    }

    #[test]
    fn startup_recover_restores_a_stranded_scope() {
        let dir = tmp("recover");
        let (mut d, scope) = fixture(&dir, 42, "pod-crash.scope", "max 100000", 10);
        d.reconcile(&HashMap::from([(0xE, 42u32)])); // throttled, state persisted
        assert_eq!(read_max(&scope), "10000 100000");
        let state_path = dir.join("run").join("state");
        assert!(state_path.exists());
        let mut fresh = CpuDeprioritizer::with_roots(dir.join("cgroup"), dir.join("proc"), state_path.clone(), 10);
        fresh.startup_recover();
        assert_eq!(read_max(&scope), "max 100000", "startup recovery restores a stranded pod");
        assert!(!state_path.exists(), "state file cleared after recovery");
    }

    #[test]
    fn startup_recover_leaves_a_changed_scope_alone() {
        let dir = tmp("recover-changed");
        let (mut d, scope) = fixture(&dir, 43, "pod-reused.scope", "max 100000", 10);
        d.reconcile(&HashMap::from([(0xF, 43u32)]));
        // Something legitimately set a different cpu.max after we parked (pod replaced).
        std::fs::write(scope.join("cpu.max"), "80000 100000\n").unwrap();
        let state_path = dir.join("run").join("state");
        let mut fresh = CpuDeprioritizer::with_roots(dir.join("cgroup"), dir.join("proc"), state_path, 10);
        fresh.startup_recover();
        assert_eq!(read_max(&scope), "80000 100000", "recovery never clobbers a cpu.max that isn't the parked value");
    }

    #[test]
    fn reconcile_rotation_restores_old_and_parks_new() {
        let dir = tmp("rotate");
        let (mut d, scope_a) = fixture(&dir, 100, "pod-a.scope", "max 100000", 10);
        let procpid = dir.join("proc").join("200");
        std::fs::create_dir_all(&procpid).unwrap();
        std::fs::write(procpid.join("cgroup"), "0::/pod-b.scope\n").unwrap();
        let scope_b = dir.join("cgroup").join("pod-b.scope");
        std::fs::create_dir_all(&scope_b).unwrap();
        std::fs::write(scope_b.join("cpu.max"), "max 100000\n").unwrap();

        d.reconcile(&HashMap::from([(0x1, 100u32)]));
        assert_eq!(read_max(&scope_a), "10000 100000");
        d.reconcile(&HashMap::from([(0x2, 200u32)]));
        assert_eq!(read_max(&scope_a), "max 100000", "rotated-in tenant restored");
        assert_eq!(read_max(&scope_b), "10000 100000", "rotated-out tenant throttled");
        assert_eq!(d.parked_groups(), HashSet::from([0x2]));
    }
}
