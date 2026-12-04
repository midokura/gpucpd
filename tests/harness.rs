//! Local harness (ADR-0001 P2, path A): proves the registration path (2) and the
//! shadow replay/diff machinery (3) end to end, without touching the soaking stack.

use gpucpd::ipc::Server;
use gpucpd::proto;
use gpucpd::registry::Registry;
use gpucpd::sched::gcgroup::{Compute, Controller, Group};
use gpucpd::shadow::{self, Frame, Knobs};
use gpucpd::types::{GroupStats, MemSpec};
use gpucpd::wire::Client;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

const MIB: u64 = 1 << 20;

fn hello(group: u64, tier: u32, cap: u64, floor: u64) -> proto::Hello {
    proto::Hello {
        protocol_version: 1,
        container_id: format!("c{group}"),
        group_id: group,
        gpu_uuid: vec![],
        managed: Some(proto::MemSpec { cap, floor }),
        pinned_cap: 0,
        tier,
        weight: 100,
        tsg_ids: vec![group * 10],
        sentry_pid: 0,
    }
}

fn grp(id: u64, tier: u32, cap: u64, floor: u64) -> Group {
    Group { id, tier, weight: 100, managed: MemSpec { cap, floor } }
}

fn stat(resident: u64, swapped: u64) -> GroupStats {
    GroupStats { resident, evicted: 0, swapped }
}

// ---- (2)+(3): register over the real UDS, then plan over the live registry ----

#[test]
fn register_then_plan_end_to_end() {
    let reg = Arc::new(Mutex::new(Registry::new()));
    let path = std::env::temp_dir().join(format!("gpucpd-e2e-{}.sock", std::process::id()));
    let server = Server::bind(&path, reg.clone(), 1000 * MIB).unwrap();
    let connect_path = path.clone();
    thread::spawn(move || server.serve());
    thread::sleep(Duration::from_millis(50));

    // Two sandboxes register (keep the clients alive so they stay registered).
    let mut a = Client::connect(&connect_path).unwrap();
    let mut b = Client::connect(&connect_path).unwrap();
    a.hello(hello(1, 1, 0, 0)).unwrap();
    b.hello(hello(2, 1, 0, 0)).unwrap();
    assert_eq!(reg.lock().unwrap().len(), 2, "both registered over the wire");

    // Live stats the daemon would read from the kernel: A under its 500-MiB share,
    // B oversubscribed. device 1200 > 1000.
    let stats = HashMap::from([(1, stat(300 * MIB, 0)), (2, stat(900 * MIB, 0))]);
    let groups = reg.lock().unwrap().groups();
    let mut ctrl = Controller::new(1000 * MIB);
    let directives = ctrl.plan(&groups, &stats);

    let da = directives.iter().find(|d| d.group == 1).unwrap();
    let db = directives.iter().find(|d| d.group == 2).unwrap();
    assert_eq!(da.evict_bytes, 0, "A under its share is spared");
    assert_eq!(db.evict_bytes, 200 * MIB, "B over its share gives 200 MiB");
    assert_eq!(da.compute, Compute::Active);
    assert_eq!(db.compute, Compute::Active, "memory-limited keeps compute");

    drop(a);
    drop(b);
}

// ---- (3): shadow replay reproduces the Go convergence vector ----

#[test]
fn shadow_convergence_frame_matches_go_vector() {
    // physical 900, two equal tenants at 600/500 -> fair 450 -> evict 150/50.
    let frame = Frame {
        groups: vec![grp(1, 0, 0, 0), grp(2, 0, 0, 0)],
        stats: HashMap::from([(1, stat(600, 0)), (2, stat(500, 0))]),
    };
    let got = shadow::replay(900, Knobs::exact(), &[frame]);
    let t0 = &got[0];
    let a = t0.iter().find(|d| d.group == 1).unwrap();
    let b = t0.iter().find(|d| d.group == 2).unwrap();
    assert_eq!(a.evict_bytes, 150);
    assert_eq!(b.evict_bytes, 50);
    assert_eq!(a.compute, Compute::Active);
    assert_eq!(b.compute, Compute::Active);
}

// ---- (3): preempt classification persists across ticks in a replay ----

#[test]
fn shadow_preempt_detaches_only_after_persistence() {
    // One tenant floor 20, swapped out below it. 3 identical ticks -> Detached on the 3rd.
    let frame = Frame {
        groups: vec![grp(1, 0, 0, 20)],
        stats: HashMap::from([(1, stat(10, 50))]),
    };
    let frames = vec![frame.clone(), frame.clone(), frame.clone()];
    let got = shadow::replay(1000, Knobs::exact(), &frames);
    assert_eq!(got[0][0].compute, Compute::Active, "tick 1: not yet");
    assert_eq!(got[1][0].compute, Compute::Active, "tick 2: not yet");
    assert_eq!(got[2][0].compute, Compute::Detached, "tick 3: persisted -> detached");
}

// ---- (3): the diff tool matches identical streams and flags divergences ----

#[test]
fn shadow_diff_matches_self_and_detects_divergence() {
    let frame = Frame {
        groups: vec![grp(1, 0, 0, 0), grp(2, 0, 0, 0)],
        stats: HashMap::from([(1, stat(600, 0)), (2, stat(500, 0))]),
    };
    let got = shadow::replay(900, Knobs::exact(), std::slice::from_ref(&frame));
    assert!(shadow::diff(&got, &got).is_empty(), "identical streams: no diff");

    // A reference where the split is wrong (all 200 from group 1): diff flags both.
    let mut reference = got.clone();
    for d in reference[0].iter_mut() {
        d.evict_bytes = if d.group == 1 { 200 } else { 0 };
    }
    let diffs = shadow::diff(&got, &reference);
    assert_eq!(diffs.len(), 2, "both groups' evict_bytes differ: {diffs:?}");
    assert!(diffs.iter().all(|d| d.field == "evict_bytes"));
}
