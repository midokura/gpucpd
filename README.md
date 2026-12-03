# gpucpd — GPU control-plane daemon

Standalone Rust node-daemon that owns GPU **scheduling**, **time-slicing**, and
**memory swapping**, extracted from runsc per **ADR-0001**
(`../docs/gpu-control-plane-rust/`).

## Why
The control plane is currently Go embedded in runsc, so a policy change needs a
runsc rebuild + a drained GPU maintenance window, and the broker↔client wire fails
closed on version mismatch. Pulling it into a daemon makes policy upgradable without
a window and fail-*open*; see the ADR for the full rationale and the Path-2 decision
(a kernel-level gmem control, `/dev/nvidia-uvm-gmemctl`).

## Modules (`src/`)
| module | role | status |
|---|---|---|
| `sched::memsched` | 4-step eviction + convergence | **ported + tested** |
| `sched::gcgroup` | compute↔memory coupling, detach persistence, gated swap-in | **ported + tested** |
| `registry` | `container → gmem_group → TSG` map (P0 Hello/Update) | done |
| `ipc` | P0 UDS registration server — protobuf `Hello`/`Update`/`Goodbye` + pinned admission; connection-close == Goodbye | **working (end-to-end tested)** |
| `wire` | length-prefixed protobuf framing + a blocking `Client` | done |
| `shadow` | replay a report trace through the scheduler + `diff` vs a reference (the Go broker's directives on a node) | done |
| `swap` | P1 node-level gmem control (`/dev/nvidia-uvm-gmemctl`) + ABI structs | trait + `FakeGmem`; device impl in P1 |
| `compute` | time-slicing / TSG preempt (`/proc/driver/nvidia/gpusched`) | trait + `NullCompute`; driver impl in P2 |

Binaries: `gpucpd` (the daemon) and `gpucpd-loadgen` (a synthetic nvproxy that
registers tenants over the UDS — stands in for the real Go client for local runs).

## Build / test / run
```
cargo test                    # 26 tests: scheduler (Go vectors) + registry + IPC + shadow harness
cargo run --bin gpucpd -- --shadow --socket=/tmp/gpucpd.sock --interval-ms=400 &
cargo run --bin gpucpd-loadgen -- --socket=/tmp/gpucpd.sock --tenants=2 --hold-secs=5
```
The scheduler tests are the verbatim `pkg/gpusched/memsched` vectors — the port is
checked faithful against the production Go. `tests/harness.rs` proves registration
end to end and exercises the shadow replay/diff.
The scheduler core is std-only. The P0 IPC uses protobuf (`prost`) over a UDS with a
threaded accept loop; `protoc` comes from `protoc-bin-vendored` at build time (no
system protoc). First build fetches crates; after that it builds offline. An async
runtime (tokio) is only added if the connection count ever warrants it.

## Phases (ADR-0001)
- **P0** — registration protocol (protobuf over UDS, admission, lifecycle) +
  daemon skeleton + scheduler port ← *done.*
- **P1** — the kernel `/dev/nvidia-uvm-gmemctl` control (additive on `feat/gmem-swapped`).
- **P2** — real IPC ✓ + the shadow replay/diff harness ✓ (path A, local). Remaining:
  the real Go nvproxy `Hello` client, and running the daemon **beside the Go broker
  on a node** to diff decisions on live traffic, then cut enaction over.
- **P3** — strip nvproxy to enroll + Hello only.

The policy port is deliberately faithful to the Go so the P2 shadow-mode diff is
meaningful; `proto/registration.proto` is the P0 wire contract.
