//! Optional CPU deprioritization of mux-parked tenants (`--mux-cpu-deprioritize`).
//!
//! A GPU tenant parked by the time-multiplex policy keeps a CPU thread spinning in
//! CUDA synchronization on its detached context — on the T400 this was ~73% of a core,
//! charged to the pod's cgroup and unbounded for a BestEffort pod. When enabled, the
//! daemon squeezes a parked tenant's cgroup `cpu.weight` to the minimum (1) so that
//! spin yields to anything else under contention, and restores the original weight the
//! moment the tenant is un-parked (rotated back in, mux disengaged, Goodbye, or daemon
//! shutdown).
//!
//! Correctness hinges on never leaving a pod deprioritized forever:
//!   * every park records the original weight, and every lifecycle exit restores it;
//!   * originals are persisted to a `/run` state file, and a fresh daemon reconciles
//!     against it at startup, so a SIGKILL mid-park cannot strand a pod at weight 1.
//!
//! cgroup v2 only (the single unified hierarchy fury runs). If the `cpu.weight` file
//! is missing or not writable — a non-k8s sandbox, cgroup v1, or `cpu` not delegated —
//! the tenant is skipped with a log line, never a hard failure.

use crate::types::GroupId;
use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};

/// The minimum cgroup v2 cpu.weight (range 1..=10000). A parked tenant gets this.
const PARKED_WEIGHT: &str = "1";

/// Default directory and file for the crash-recovery state.
const DEFAULT_STATE_DIR: &str = "/run/gpucpd";
const STATE_FILE: &str = "cpu-deprioritize.state";

/// What we remember about one deprioritized tenant so we can put it back exactly.
#[derive(Clone, Debug)]
struct Parked {
    /// Absolute path of the cgroup's `cpu.weight` file.
    path: PathBuf,
    /// The value the tenant had before we squeezed it, restored verbatim on un-park.
    original: String,
}

/// Deprioritizes mux-parked tenants' CPU weight and guarantees restoration.
pub struct CpuDeprioritizer {
    /// `/sys/fs/cgroup` in production; a temp root in tests.
    cgroup_root: PathBuf,
    /// `/proc` in production; a temp root in tests.
    proc_root: PathBuf,
    /// The `/run` state file backing crash recovery.
    state_path: PathBuf,
    /// group id -> what we changed, for the currently-parked set.
    parked: HashMap<GroupId, Parked>,
}

impl CpuDeprioritizer {
    /// Production constructor: real `/proc`, `/sys/fs/cgroup`, and `/run` paths.
    pub fn new() -> Self {
        CpuDeprioritizer {
            cgroup_root: PathBuf::from("/sys/fs/cgroup"),
            proc_root: PathBuf::from("/proc"),
            state_path: Path::new(DEFAULT_STATE_DIR).join(STATE_FILE),
            parked: HashMap::new(),
        }
    }

    /// Test constructor with overridable roots.
    #[cfg(test)]
    fn with_roots(cgroup_root: PathBuf, proc_root: PathBuf, state_path: PathBuf) -> Self {
        CpuDeprioritizer { cgroup_root, proc_root, state_path, parked: HashMap::new() }
    }

    /// Reconcile the deprioritized set to exactly `parked_now` (group -> sentry pid):
    /// park any newly-parked tenant, restore any that is no longer parked (rotated in,
    /// disengaged, or gone via Goodbye — all three surface here as absence). Idempotent.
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

    /// Restore every deprioritized tenant. Called on mux disengage and on shutdown.
    pub fn restore_all(&mut self) {
        let groups: Vec<GroupId> = self.parked.keys().copied().collect();
        for g in groups {
            self.unpark(g);
        }
    }

    /// Squeeze one tenant's cpu.weight to the minimum, remembering the original.
    fn park(&mut self, group: GroupId, sentry_pid: u32) {
        let path = match self.cpu_weight_path(sentry_pid) {
            Some(p) => p,
            None => {
                eprintln!("gpucpd: cpu-deprioritize: no cgroup cpu.weight for group={group:#x} pid={sentry_pid}; skipping");
                return;
            }
        };
        let original = match std::fs::read_to_string(&path) {
            Ok(s) => s.trim().to_string(),
            Err(e) => {
                eprintln!("gpucpd: cpu-deprioritize: read {} failed: {e}; skipping group={group:#x}", path.display());
                return;
            }
        };
        if original == PARKED_WEIGHT {
            // Already at the floor (another actor, or a prior us). Record it so we never
            // "restore" a genuinely-1 pod to something else, but there is nothing to write.
            self.parked.insert(group, Parked { path, original });
            self.persist();
            return;
        }
        if let Err(e) = write_atomic(&path, PARKED_WEIGHT) {
            eprintln!("gpucpd: cpu-deprioritize: write {} failed: {e}; skipping group={group:#x}", path.display());
            return;
        }
        eprintln!("gpucpd: cpu-deprioritize: group={group:#x} pid={sentry_pid} cpu.weight {original} -> {PARKED_WEIGHT}");
        self.parked.insert(group, Parked { path, original });
        self.persist();
    }

    /// Restore one tenant's original cpu.weight. Safe if the cgroup is already gone.
    fn unpark(&mut self, group: GroupId) {
        let Some(p) = self.parked.remove(&group) else { return };
        if p.original == PARKED_WEIGHT {
            self.persist();
            return; // we never changed it
        }
        if !p.path.exists() {
            // The scope went away with the pod; nothing to restore. Not an error.
            self.persist();
            return;
        }
        match write_atomic(&p.path, &p.original) {
            Ok(()) => eprintln!("gpucpd: cpu-deprioritize: group={group:#x} cpu.weight restored to {}", p.original),
            Err(e) => eprintln!("gpucpd: cpu-deprioritize: restore {} to {} failed: {e}", p.path.display(), p.original),
        }
        self.persist();
    }

    /// Crash recovery: a prior instance may have died mid-park. For every scope in the
    /// state file still sitting at the parked weight, put its recorded original back,
    /// then clear the file. Run once at startup, before the control loop.
    pub fn startup_recover(&mut self) {
        let contents = match std::fs::read_to_string(&self.state_path) {
            Ok(c) => c,
            Err(_) => return, // no state file -> nothing to recover
        };
        let mut recovered = 0u32;
        for line in contents.lines() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            // Format: "<original>\t<cpu.weight path>". The path may contain spaces but
            // not tabs (cgroup scope names don't), so split on the first tab only.
            let Some((original, path)) = line.split_once('\t') else { continue };
            let path = PathBuf::from(path);
            // Only touch a scope still at the parked floor: if something has since set a
            // real weight, or the pod is gone, leave it.
            match std::fs::read_to_string(&path) {
                Ok(cur) if cur.trim() == PARKED_WEIGHT && original != PARKED_WEIGHT => {
                    if let Err(e) = write_atomic(&path, original) {
                        eprintln!("gpucpd: cpu-deprioritize: startup restore {} to {original} failed: {e}", path.display());
                    } else {
                        eprintln!("gpucpd: cpu-deprioritize: startup restored {} to {original}", path.display());
                        recovered += 1;
                    }
                }
                _ => {}
            }
        }
        if recovered > 0 {
            eprintln!("gpucpd: cpu-deprioritize: startup recovered {recovered} stranded cgroup(s)");
        }
        // The in-memory set is authoritative from here; drop the stale file.
        let _ = std::fs::remove_file(&self.state_path);
    }

    /// sentry pid -> its cgroup v2 cpu.weight file, or None if there is no v2 scope.
    fn cpu_weight_path(&self, sentry_pid: u32) -> Option<PathBuf> {
        let cgroup = std::fs::read_to_string(self.proc_root.join(sentry_pid.to_string()).join("cgroup")).ok()?;
        // cgroup v2 unified line: "0::<path>". That is the only line on a v2-only host.
        let rel = cgroup.lines().find_map(|l| l.strip_prefix("0::"))?.trim();
        let rel = rel.strip_prefix('/').unwrap_or(rel);
        Some(self.cgroup_root.join(rel).join("cpu.weight"))
    }

    /// Persist the current parked set so a crash can be reconciled. Best-effort: a
    /// failure to write only weakens crash recovery, so it logs and continues.
    fn persist(&self) {
        if let Some(dir) = self.state_path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        let mut body = String::new();
        for p in self.parked.values() {
            body.push_str(&p.original);
            body.push('\t');
            body.push_str(&p.path.to_string_lossy());
            body.push('\n');
        }
        if let Err(e) = write_atomic(&self.state_path, &body) {
            eprintln!("gpucpd: cpu-deprioritize: persist state to {} failed: {e}", self.state_path.display());
        }
    }

    /// Currently-deprioritized group ids (for tests and status).
    #[cfg(test)]
    fn parked_groups(&self) -> std::collections::HashSet<GroupId> {
        self.parked.keys().copied().collect()
    }
}

impl Default for CpuDeprioritizer {
    fn default() -> Self {
        Self::new()
    }
}

/// Write `contents` to `path`. cgroup pseudo-files want a single `write()` of the whole
/// value (no truncate/rename), so write directly; the state file is small and a direct
/// overwrite is fine there too.
fn write_atomic(path: &Path, contents: &str) -> std::io::Result<()> {
    let mut f = std::fs::OpenOptions::new().write(true).truncate(true).create(true).open(path)?;
    f.write_all(contents.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    /// Build a fake host: /proc/<pid>/cgroup pointing at a v2 scope, and that scope's
    /// cpu.weight seeded with `weight`. Returns (deprioritizer, cgroup scope dir).
    fn fixture(dir: &Path, pid: u32, scope: &str, weight: &str) -> (CpuDeprioritizer, PathBuf) {
        let cgroup_root = dir.join("cgroup");
        let proc_root = dir.join("proc");
        let state_path = dir.join("run").join("state");
        // /proc/<pid>/cgroup
        let procpid = proc_root.join(pid.to_string());
        std::fs::create_dir_all(&procpid).unwrap();
        std::fs::write(procpid.join("cgroup"), format!("0::/{scope}\n")).unwrap();
        // /sys/fs/cgroup/<scope>/cpu.weight
        let scopedir = cgroup_root.join(scope);
        std::fs::create_dir_all(&scopedir).unwrap();
        std::fs::write(scopedir.join("cpu.weight"), format!("{weight}\n")).unwrap();
        let d = CpuDeprioritizer::with_roots(cgroup_root, proc_root, state_path);
        (d, scopedir)
    }

    fn tmp(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("gpucpd-cpuw-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn read_weight(scope: &Path) -> String {
        std::fs::read_to_string(scope.join("cpu.weight")).unwrap().trim().to_string()
    }

    #[test]
    fn park_squeezes_to_one_and_unpark_restores_original() {
        let dir = tmp("basic");
        let (mut d, scope) = fixture(&dir, 1234, "kubepods.slice/pod-a.scope", "100");
        d.reconcile(&HashMap::from([(0xA, 1234u32)]));
        assert_eq!(read_weight(&scope), "1", "parked tenant squeezed to the minimum");
        assert_eq!(d.parked_groups(), HashSet::from([0xA]));
        // Un-park (rotated back in): the directive set no longer contains the group.
        d.reconcile(&HashMap::new());
        assert_eq!(read_weight(&scope), "100", "original weight restored on un-park");
        assert!(d.parked_groups().is_empty());
    }

    #[test]
    fn restore_all_puts_everything_back() {
        let dir = tmp("restoreall");
        let (mut d, scope) = fixture(&dir, 7, "kubepods.slice/pod-b.scope", "250");
        d.reconcile(&HashMap::from([(0xB, 7u32)]));
        assert_eq!(read_weight(&scope), "1");
        d.restore_all(); // mux disengage / shutdown
        assert_eq!(read_weight(&scope), "250");
        assert!(d.parked_groups().is_empty());
    }

    #[test]
    fn missing_cpu_weight_file_is_skipped_not_fatal() {
        let dir = tmp("missing");
        let cgroup_root = dir.join("cgroup");
        let proc_root = dir.join("proc");
        // A pid whose cgroup scope has no cpu.weight (e.g. cpu not delegated).
        let procpid = proc_root.join("55");
        std::fs::create_dir_all(&procpid).unwrap();
        std::fs::write(procpid.join("cgroup"), "0::/nodeleg.scope\n").unwrap();
        std::fs::create_dir_all(cgroup_root.join("nodeleg.scope")).unwrap();
        let mut d = CpuDeprioritizer::with_roots(cgroup_root, proc_root, dir.join("run/state"));
        d.reconcile(&HashMap::from([(0xC, 55u32)])); // must not panic
        assert!(d.parked_groups().is_empty(), "a tenant with no cpu.weight is skipped");
    }

    #[test]
    fn already_minimum_weight_is_recorded_but_not_restored_upward() {
        let dir = tmp("alreadymin");
        let (mut d, scope) = fixture(&dir, 9, "pod-min.scope", "1");
        d.reconcile(&HashMap::from([(0xD, 9u32)]));
        assert_eq!(read_weight(&scope), "1");
        d.reconcile(&HashMap::new());
        assert_eq!(read_weight(&scope), "1", "a genuinely-1 pod is never bumped up on un-park");
    }

    #[test]
    fn startup_recover_restores_a_stranded_scope() {
        let dir = tmp("recover");
        let (mut d, scope) = fixture(&dir, 42, "kubepods.slice/pod-crash.scope", "320");
        // Simulate a crash mid-park: weight is at 1 and the state file records the original.
        d.reconcile(&HashMap::from([(0xE, 42u32)]));
        assert_eq!(read_weight(&scope), "1");
        // A fresh daemon with the same roots recovers from the state file.
        let state_path = dir.join("run").join("state");
        assert!(state_path.exists(), "park persisted a state file");
        let mut fresh = CpuDeprioritizer::with_roots(dir.join("cgroup"), dir.join("proc"), state_path.clone());
        fresh.startup_recover();
        assert_eq!(read_weight(&scope), "320", "startup recovery restores a stranded pod");
        assert!(!state_path.exists(), "state file cleared after recovery");
    }

    #[test]
    fn startup_recover_leaves_a_reused_weight_alone() {
        let dir = tmp("recover-reused");
        let (mut d, scope) = fixture(&dir, 43, "pod-reused.scope", "320");
        d.reconcile(&HashMap::from([(0xF, 43u32)]));
        // Something legitimately set a new weight after we parked (pod replaced, operator).
        std::fs::write(scope.join("cpu.weight"), "500\n").unwrap();
        let state_path = dir.join("run").join("state");
        let mut fresh = CpuDeprioritizer::with_roots(dir.join("cgroup"), dir.join("proc"), state_path);
        fresh.startup_recover();
        assert_eq!(read_weight(&scope), "500", "recovery never clobbers a weight that isn't the parked floor");
    }

    #[test]
    fn reconcile_rotation_restores_old_and_parks_new() {
        let dir = tmp("rotate");
        let (mut d, scope_a) = fixture(&dir, 100, "pod-a.scope", "100");
        // Add a second tenant sharing the same roots.
        let procpid = dir.join("proc").join("200");
        std::fs::create_dir_all(&procpid).unwrap();
        std::fs::write(procpid.join("cgroup"), "0::/pod-b.scope\n").unwrap();
        let scope_b = dir.join("cgroup").join("pod-b.scope");
        std::fs::create_dir_all(&scope_b).unwrap();
        std::fs::write(scope_b.join("cpu.weight"), "100\n").unwrap();

        d.reconcile(&HashMap::from([(0x1, 100u32)])); // A parked
        assert_eq!(read_weight(&scope_a), "1");
        d.reconcile(&HashMap::from([(0x2, 200u32)])); // rotate: B parked, A back
        assert_eq!(read_weight(&scope_a), "100", "rotated-in tenant restored");
        assert_eq!(read_weight(&scope_b), "1", "rotated-out tenant parked");
        assert_eq!(d.parked_groups(), HashSet::from([0x2]));
    }
}
