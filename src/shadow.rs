//! Shadow-mode replay + diff harness.
//!
//! Replays a sequence of per-tick reports through the Rust `gcgroup` Controller
//! and records the directives it produces, so they can be diffed against a
//! reference stream — on a node, the Go broker's logged directives for the same
//! inputs (ADR-0001 P2); locally, hand/Go-derived expectations. This is the
//! machinery the live shadow uses; `tests/harness.rs` exercises it end to end.

use crate::sched::gcgroup::{Controller, Directive, Group};
use crate::types::{GroupId, GroupStats};
use std::collections::HashMap;

/// Production-equivalent knobs (0 = exact thresholds, for algorithm scenarios).
#[derive(Clone, Copy, Debug)]
pub struct Knobs {
    pub headroom: u64,
    pub band: u64,
    pub cap_trim: u64,
    pub swap_in_slack: u64,
}

impl Knobs {
    pub fn exact() -> Self {
        Knobs { headroom: 0, band: 0, cap_trim: 0, swap_in_slack: 0 }
    }
}

/// One tick's input: the groups present and each one's reported stats.
#[derive(Clone, Debug, Default)]
pub struct Frame {
    pub groups: Vec<Group>,
    pub stats: HashMap<GroupId, GroupStats>,
}

/// Replay frames through a fresh Controller, returning the directives per tick.
pub fn replay(physical: u64, knobs: Knobs, frames: &[Frame]) -> Vec<Vec<Directive>> {
    let mut ctrl = Controller::new(physical);
    ctrl.set_device_headroom_per_container(knobs.headroom);
    ctrl.set_convergence(knobs.band, knobs.cap_trim, knobs.swap_in_slack);
    frames.iter().map(|f| ctrl.plan(&f.groups, &f.stats)).collect()
}

/// A single divergence between a replayed directive and a reference one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diff {
    pub tick: usize,
    pub group: GroupId,
    pub field: &'static str,
    pub got: String,
    pub want: String,
}

/// Diff a replayed directive stream against a reference (e.g. the Go broker's).
/// Order-independent within a tick (keyed by group).
pub fn diff(got: &[Vec<Directive>], want: &[Vec<Directive>]) -> Vec<Diff> {
    let mut out = Vec::new();
    let n = got.len().max(want.len());
    for tick in 0..n {
        let g = index(got.get(tick));
        let w = index(want.get(tick));
        let mut ids: Vec<GroupId> = g.keys().chain(w.keys()).copied().collect();
        ids.sort_unstable();
        ids.dedup();
        for id in ids {
            match (g.get(&id), w.get(&id)) {
                (Some(a), Some(b)) => {
                    if a.compute != b.compute {
                        out.push(d(tick, id, "compute", format!("{:?}", a.compute), format!("{:?}", b.compute)));
                    }
                    if a.weight != b.weight {
                        out.push(d(tick, id, "weight", a.weight.to_string(), b.weight.to_string()));
                    }
                    if a.evict_bytes != b.evict_bytes {
                        out.push(d(tick, id, "evict_bytes", a.evict_bytes.to_string(), b.evict_bytes.to_string()));
                    }
                    if a.swap_in != b.swap_in {
                        out.push(d(tick, id, "swap_in", a.swap_in.to_string(), b.swap_in.to_string()));
                    }
                }
                (Some(_), None) => out.push(d(tick, id, "present", "yes".into(), "no".into())),
                (None, Some(_)) => out.push(d(tick, id, "present", "no".into(), "yes".into())),
                (None, None) => {}
            }
        }
    }
    out
}

fn index(frame: Option<&Vec<Directive>>) -> HashMap<GroupId, &Directive> {
    frame.map(|v| v.iter().map(|x| (x.group, x)).collect()).unwrap_or_default()
}

fn d(tick: usize, group: GroupId, field: &'static str, got: String, want: String) -> Diff {
    Diff { tick, group, field, got, want }
}
