//! gpucpd-loadgen — a synthetic nvproxy. Opens N connections to the daemon's UDS,
//! sends one `Hello` per connection (registering N tenant groups), prints the
//! acks, and holds the connections so the tenants stay registered (close ==
//! Goodbye). Stands in for the real Go nvproxy client for local end-to-end runs:
//!
//!   gpucpd --shadow --socket=/tmp/gpucpd.sock &
//!   gpucpd-loadgen --socket=/tmp/gpucpd.sock --tenants=2 --hold-secs=10

use gpucpd::proto;
use gpucpd::wire::Client;
use std::thread;
use std::time::Duration;

const MIB: u64 = 1 << 20;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let socket = arg_str(&args, "--socket=").unwrap_or_else(|| "/tmp/gpucpd.sock".to_string());
    let tenants = arg_u64(&args, "--tenants=").unwrap_or(2);
    let hold = Duration::from_secs(arg_u64(&args, "--hold-secs=").unwrap_or(10));

    eprintln!("gpucpd-loadgen: registering {tenants} tenant(s) at {socket}");
    let mut clients = Vec::new();
    for i in 0..tenants {
        let group = 0x9000 + i;
        let mut c = match Client::connect(&socket) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("  connect failed: {e}");
                std::process::exit(1);
            }
        };
        let h = proto::Hello {
            protocol_version: 1,
            container_id: format!("demo-tenant-{i}"),
            group_id: group,
            gpu_uuid: vec!["GPU-SYNTHETIC".to_string()],
            managed: Some(proto::MemSpec { cap: 1024 * MIB, floor: 0 }),
            pinned_cap: 0,
            tier: 1,
            weight: 100,
            tsg_ids: vec![group * 10, group * 10 + 1],
            sentry_pid: 0,
        };
        match c.hello(h) {
            Ok(ack) => eprintln!(
                "  tenant {i} (group {group:#x}): ack result={} tier={} weight={}",
                ack.result, ack.assigned_tier, ack.assigned_weight
            ),
            Err(e) => eprintln!("  tenant {i}: hello failed: {e}"),
        }
        clients.push((group, c));
    }
    eprintln!("gpucpd-loadgen: holding {tenants} registration(s) for {hold:?} (then Goodbye)");
    thread::sleep(hold);
    for (group, mut c) in clients {
        let _ = c.goodbye(group);
    }
    eprintln!("gpucpd-loadgen: done");
}

fn arg_str(args: &[String], prefix: &str) -> Option<String> {
    args.iter().find_map(|a| a.strip_prefix(prefix).map(|s| s.to_string()))
}

fn arg_u64(args: &[String], prefix: &str) -> Option<u64> {
    args.iter().find_map(|a| a.strip_prefix(prefix).and_then(|s| s.parse().ok()))
}
