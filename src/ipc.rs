//! P0 registration server over a Unix domain socket.
//!
//! The sandbox (nvproxy) connects and sends length-prefixed protobuf `Envelope`
//! frames (`proto/registration.proto`): `Hello` to register, `Update` to amend
//! TSGs/caps, `Goodbye` to leave. **Connection close == Goodbye.** The server
//! replies to a `Hello` with a `HelloAck` carrying the pinned-admission result
//! (`Σ pinned + Σ floors ≤ physical`); managed memory is always admitted. A
//! connection owns one group; closing it drops that group from the registry.
//!
//! Threaded accept loop (one thread per sandbox) — no async runtime needed at
//! this connection count.

use crate::proto::{self, envelope::Msg, AdmitResult};
use crate::registry::{GroupEntry, Registry};
use crate::types::MemSpec;
use crate::wire::{envelope, read_frame, write_frame};
use std::io;
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;

pub struct Server {
    listener: UnixListener,
    path: PathBuf,
    registry: Arc<Mutex<Registry>>,
    physical: u64,
}

impl Server {
    pub fn bind<P: AsRef<Path>>(
        path: P,
        registry: Arc<Mutex<Registry>>,
        physical: u64,
    ) -> io::Result<Self> {
        let path = path.as_ref().to_path_buf();
        let _ = std::fs::remove_file(&path); // clear a stale socket
        let listener = UnixListener::bind(&path)?;
        Ok(Server { listener, path, registry, physical })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Daemon accept loop: one thread per sandbox connection.
    pub fn serve(&self) {
        for stream in self.listener.incoming() {
            match stream {
                Ok(s) => {
                    let reg = self.registry.clone();
                    let phys = self.physical;
                    thread::spawn(move || {
                        if let Err(e) = handle_conn(s, reg, phys) {
                            eprintln!("gpucpd: connection error: {e}");
                        }
                    });
                }
                Err(e) => eprintln!("gpucpd: accept error: {e}"),
            }
        }
    }

    /// Accept exactly one connection and handle it to completion (tests).
    pub fn accept_one(&self) -> io::Result<()> {
        let (stream, _addr) = self.listener.accept()?;
        handle_conn(stream, self.registry.clone(), self.physical)
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn handle_conn(stream: UnixStream, registry: Arc<Mutex<Registry>>, physical: u64) -> io::Result<()> {
    let mut writer = stream.try_clone()?;
    let mut reader = std::io::BufReader::new(stream);

    // A connection carries one fire-and-forget message then closes. A bare close is
    // NOT a Goodbye: the host-side announce (runsc) always closes immediately after a
    // Hello and sends an explicit Goodbye on a separate connection at teardown. So
    // only an explicit Goodbye removes a group; a disconnect (EOF or reset) is normal.
    loop {
        let env = match read_frame(&mut reader) {
            Ok(Some(env)) => env,
            Ok(None) => break,                    // clean EOF
            Err(e) if is_disconnect(&e) => break, // client reset after sending; expected
            Err(e) => return Err(e),
        };
        match env.msg {
            Some(Msg::Hello(h)) => {
                let (_result, ack) = apply_hello(&registry, physical, &h);
                // The client usually closes before reading the ack (fire-and-forget),
                // so a broken-pipe/reset here is expected — the upsert already happened.
                match write_frame(&mut writer, &envelope(Msg::HelloAck(ack))) {
                    Ok(()) => {}
                    Err(e) if is_disconnect(&e) => break,
                    Err(e) => return Err(e),
                }
            }
            Some(Msg::Update(u)) => apply_update(&registry, &u),
            Some(Msg::Goodbye(g)) => {
                registry.lock().unwrap().remove(g.group_id);
                break;
            }
            _ => {} // a client-sent HelloAck is not expected server-side
        }
    }
    Ok(())
}

fn is_disconnect(e: &io::Error) -> bool {
    matches!(e.kind(), io::ErrorKind::BrokenPipe | io::ErrorKind::ConnectionReset)
}

fn apply_hello(
    registry: &Arc<Mutex<Registry>>,
    physical: u64,
    h: &proto::Hello,
) -> (AdmitResult, proto::HelloAck) {
    let m = h.managed.clone().unwrap_or_default();

    let mut reg = registry.lock().unwrap();
    let would = reg.reserved_bytes() + h.pinned_cap + m.floor;
    let result = if would > physical {
        AdmitResult::DeniedPinnedOvercommit
    } else {
        // Hello is an upsert: every container of a pod announces the SAME group_id
        // (the sandbox id), so accumulate gpu_uuids rather than replace them.
        let mut gpu_uuids = reg.get(h.group_id).map(|e| e.gpu_uuids.clone()).unwrap_or_default();
        for u in &h.gpu_uuid {
            if !gpu_uuids.contains(u) {
                gpu_uuids.push(u.clone());
            }
        }
        reg.upsert(GroupEntry {
            group: h.group_id,
            container_id: h.container_id.clone(),
            gpu_uuids,
            tsg_ids: h.tsg_ids.clone(),
            tier: h.tier,
            weight: h.weight as u64,
            managed: MemSpec { cap: m.cap, floor: m.floor },
            pinned_cap: h.pinned_cap,
            sentry_pid: h.sentry_pid,
        });
        AdmitResult::Admitted
    };
    drop(reg);

    let reason = if result == AdmitResult::DeniedPinnedOvercommit {
        format!("pinned+floors {would} would exceed physical {physical}")
    } else {
        String::new()
    };
    let ack = proto::HelloAck {
        result: result as i32,
        reason,
        assigned_tier: h.tier,
        assigned_weight: h.weight,
    };
    (result, ack)
}

fn apply_update(registry: &Arc<Mutex<Registry>>, u: &proto::Update) {
    let mut reg = registry.lock().unwrap();
    if let Some(mut e) = reg.get(u.group_id).cloned() {
        for t in &u.add_tsg_ids {
            if !e.tsg_ids.contains(t) {
                e.tsg_ids.push(*t);
            }
        }
        e.tsg_ids.retain(|t| !u.del_tsg_ids.contains(t));
        if let Some(m) = &u.managed {
            e.managed = MemSpec { cap: m.cap, floor: m.floor };
        }
        reg.upsert(e);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::GroupId;
    use crate::wire::Client;
    use std::time::Duration;

    const MIB: u64 = 1 << 20;

    fn hello(group: GroupId, pinned: u64, floor: u64) -> proto::Hello {
        proto::Hello {
            protocol_version: 1,
            container_id: format!("c{group}"),
            group_id: group,
            gpu_uuid: vec![],
            managed: Some(proto::MemSpec { cap: 0, floor }),
            pinned_cap: pinned,
            tier: 0,
            weight: 100,
            tsg_ids: vec![group * 10],
            sentry_pid: 0,
        }
    }

    fn serve_one(reg: Arc<Mutex<Registry>>, physical: u64) -> (PathBuf, thread::JoinHandle<()>) {
        let path = std::env::temp_dir().join(format!(
            "gpucpd-ipc-{}-{:?}.sock",
            std::process::id(),
            thread::current().id()
        ));
        let server = Server::bind(&path, reg, physical).unwrap();
        let p = path.clone();
        let th = thread::spawn(move || {
            let _ = server.accept_one();
        });
        thread::sleep(Duration::from_millis(50)); // let the accept thread block on accept
        (p, th)
    }

    #[test]
    fn hello_registers_and_survives_disconnect() {
        let reg = Arc::new(Mutex::new(Registry::new()));
        let (path, th) = serve_one(reg.clone(), 100 * MIB);

        let mut client = Client::connect(&path).unwrap();
        let ack = client.hello(hello(7, 10 * MIB, 5 * MIB)).unwrap();
        assert_eq!(ack.result, AdmitResult::Admitted as i32);

        // The upsert is ordered before the ack, so by now the group is live.
        assert_eq!(reg.lock().unwrap().len(), 1);
        assert_eq!(reg.lock().unwrap().reserved_bytes(), 10 * MIB + 5 * MIB);

        drop(client); // a bare close is NOT a Goodbye (host-side announce is fire-and-forget)
        th.join().unwrap();
        assert_eq!(reg.lock().unwrap().len(), 1, "group survives a bare disconnect");
    }

    #[test]
    fn explicit_goodbye_removes() {
        let reg = Arc::new(Mutex::new(Registry::new()));
        let (path, th) = serve_one(reg.clone(), 100 * MIB);

        let mut client = Client::connect(&path).unwrap();
        client.hello(hello(7, 10 * MIB, 5 * MIB)).unwrap();
        assert_eq!(reg.lock().unwrap().len(), 1);

        client.goodbye(7).unwrap(); // only an explicit Goodbye removes the group
        drop(client);
        th.join().unwrap();
        assert_eq!(reg.lock().unwrap().len(), 0, "explicit Goodbye removes the group");
    }

    #[test]
    fn pinned_overcommit_denied_not_registered() {
        let reg = Arc::new(Mutex::new(Registry::new()));
        let (path, th) = serve_one(reg.clone(), 8 * MIB);

        let mut client = Client::connect(&path).unwrap();
        let ack = client.hello(hello(3, 10 * MIB, 0)).unwrap(); // pinned 10 > physical 8
        assert_eq!(ack.result, AdmitResult::DeniedPinnedOvercommit as i32);
        assert_eq!(reg.lock().unwrap().len(), 0, "denied tenant is not registered");

        drop(client);
        th.join().unwrap();
    }
}
