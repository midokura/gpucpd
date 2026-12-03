# ADR-0001: Extract the GPU control plane into a Rust node-daemon with a kernel-level gmem control

**Status:** Proposed
**Date:** 2026-12-01
**Deciders:** GPU infra lead (Dan)

## Context

The GPU scheduling + memory control plane for the multi-tenant gVisor GPU stack is written in Go and split across two tightly-coupled places:

- **Scheduler/broker** — `pkg/gpusched` (memsched's 4-step eviction, gcgroup's compute↔memory coupling + the just-added convergence). Runs as `runsc gpu-scheduler`, a long-running service that **is the same binary and version as runsc**.
- **Enactment** — inside each sandbox's Sentry, in nvproxy: `setGmemLimit` issues `UVM_SET_GMEM_LIMIT_V2` on the host UVM fd; `applyMemDirective` modulates the cap; `refreshGmem` reports resident/evicted/swapped back. Time-slicing (`computegate`) drives `/proc/driver/nvidia/gpusched`.

Forces at play:

1. **Deploy lockstep.** Because the scheduler *is* the runsc binary, any scheduling-policy change needs a full runsc rebuild **and a drained GPU maintenance window** (we executed two — nv-0 and nv-1 — on 2026-12-01). The broker↔client wire is version-locked and **fails closed**: a mismatched broker hangs every GPU pod in `created`. A one-line policy tweak costs a production outage.
2. **Safety.** The Go enactment path shipped a `copylocks` bug (value-copy of a struct holding a `sync.Mutex`) that silently broke cap reporting and reached hardware twice before a kernel-counter fix. Rust's ownership model eliminates that class at compile time.
3. **Entanglement.** Scheduling policy, compute preemption, and memory swapping are three concerns braided through runsc + nvproxy with no clean module boundary, though they share state (the scheduler's directives drive both the slicer and the swapper).
4. **Efficiency.** Reporting is per-sandbox: each Sentry's `refreshGmem` round-trips the kernel every period and reports to the broker — N round-trips/period for data the kernel already holds centrally in the gmem groups.

Constraints:

- **Isolation is non-negotiable.** A sandboxed tenant must never touch the host GPU driver directly; nvproxy interposes, holding the real host UVM fd and forwarding only allowlisted ioctls. Any redesign must preserve this boundary. (This is *why* the Sentry owns the fd.)
- **The kernel gmem foundation already exists** — per-`gmem_group` accounting, live `resident`/`evicted`/`swapped` counters, `gmem_group_lookup`, the periodic evictor, the hard ceiling. A node-level control is **additive over proven mechanism**, not new mechanism.
- The Go stack was **just validated on two production A6000 nodes** (nv-0 + nv-1, G1–G4 green, soaking clean). A big-bang rewrite would throw that validation away.

## Decision

Extract the GPU control plane out of runsc into a standalone **Rust node-daemon** with three modules — **scheduler** (policy), **compute** (time-slicing), **swapping** (gmem) — and add a **privileged kernel-level gmem control** (`/dev/nvidia-uvm-gmemctl`) so the daemon drives memory residency **directly by `gmem_group` id**, without any per-sandbox fd.

nvproxy's gmem role collapses to the two things that genuinely require the fd and the isolation boundary: **(1)** enroll a va_space into its group at `uvmInitialize`, and **(2)** announce the sandbox to the daemon (Hello). All *dynamic* control — cap modulation, swap-in/evict, reporting — leaves gVisor for the daemon + kernel.

## Options Considered

### Option A: Thin enactment shim stays in nvproxy (Path 1)
Daemon holds policy; nvproxy keeps a thin shim that issues the gmem ioctl on its fd, driven by the daemon over IPC.

| Dimension | Assessment |
|---|---|
| Complexity | Low–Med |
| Kernel risk | None |
| Isolation | Fully preserved (Sentry still mediates) |
| Deploy independence | Partial — policy upgrades free; enactment changes still need runsc |
| Efficiency | Unchanged — per-sandbox report round-trips remain |

**Pros:** no kernel change; incremental; keeps the just-validated enactment code; smallest blast radius.
**Cons:** enactment stays in runsc/Go (lockstep shrinks but doesn't vanish); per-sandbox report round-trips remain; the Sentry stays in the dynamic swapping loop.

### Option B: Kernel node-level gmem control (Path 2) — **CHOSEN**
Daemon owns swapping end-to-end via a new privileged kernel control keyed on group id. nvproxy does one-time enroll + Hello only.

| Dimension | Assessment |
|---|---|
| Complexity | High |
| Kernel risk | Med (new privileged path; additive on existing gmem) |
| Isolation | Preserved, but a new privileged device must be locked down |
| Deploy independence | Full — dynamic control is daemon + kernel; nvproxy only enrolls |
| Efficiency | Best — daemon reads all groups directly, no per-sandbox report traffic |

**Pros:** truly central swapping; daemon upgradable fully independently; one reader/writer for all group state; removes per-period Sentry involvement; yields a clean three-module control plane.
**Cons:** kernel change + one kernel deploy to introduce it; new privileged attack surface (must be root-only, unreachable from sandboxes); enrollment stays fd-bound so nvproxy isn't fully removed.

## Trade-off Analysis

The decisive axis is **deploy independence vs kernel risk**. Path 1 removes the *policy* lockstep cheaply but leaves the Sentry in the swapping loop and keeps per-sandbox report traffic. Path 2 pays a one-time kernel cost to get the Sentry out of the *dynamic* loop entirely and make the daemon the single reader/writer of gmem state — the clean separation the project is actually after.

The kernel risk is bounded: groups, counters, and lookup already exist, so Path 2 adds a *control surface* over proven mechanism. The genuinely new risk is **security of the privileged control device**, which is addressable by construction (root-only, never mapped into a sandbox, rejects unknown group ids).

Crucially, Path 2 is reachable **incrementally and shadow-testable** (see phasing), so choosing it is not a big-bang rewrite. Given the north star is a cleanly separable control plane — not merely unlocking policy deploys — Path 2 is chosen.

## Key design decisions (locked)

1. **Security of `/dev/nvidia-uvm-gmemctl` is non-negotiable.** Root-only (`0600 root:root`), opened by the daemon on the host, **never allowlisted into any sandbox**. Kernel ops reject unknown group ids (`gmem_group_lookup` null → error). This preserves the very isolation boundary that makes the Sentry own the fd.
2. **nvproxy owns the group-id namespace; the daemon learns it.** nvproxy self-assigns a collision-resistant 64-bit group id and announces it in Hello. **Sandbox startup never depends on the daemon** — a sandbox enrolls and runs even if the daemon is down.
3. **The daemon is never in the sandbox's critical path (fail-open).** Daemon-absent ⇒ managed groups run uncapped/burstable until it reconciles on startup (`LIST_GROUPS` → apply caps). This is *strictly better* than today's fail-closed broker mismatch that hangs pods. Pinned caps are unaffected (hard-enforced per-alloc in nvproxy; the daemon only tracks the Σ-pinned admission invariant).

## Consequences

**Easier:**
- Scheduling / compute / swapping policy ships by restarting a daemon — no drained window, no runsc rebuild, no fail-closed mismatch.
- One Rust codebase for the control plane, module-bounded, with a safety model that kills the copylocks class.
- Central, efficient reporting (one reader of all group stats).

**Harder:**
- A new privileged kernel component to build, secure, and deploy (one kernel window to introduce; additive).
- A stable daemon↔sandbox registration protocol and a stable kernel control ABI become public contracts to version carefully (we just learned how much ABI detail matters — the #82/#83 split).
- Two languages in the GPU stack (Go gVisor + Rust daemon) at the IPC seam.

**To revisit:**
- Whether pinned-memory admission should move behind the kernel control, or stay split (daemon admits Σ, nvproxy enforces per-alloc).
- Whether enrollment can ever be daemon-mediated (removing nvproxy's last gmem responsibility) — likely not without weakening isolation.

## Action items / phasing

1. [ ] **P0 — registration protocol** (`container → group → TSG`, caps/floors/tiers, Hello/Goodbye). Load-bearing for all three modules. → `P0-registration-protocol.md`
2. [ ] **P1 — kernel gmem control ABI** (`/dev/nvidia-uvm-gmemctl`: set/read/list, security, versioning). Additive; keep the per-fd ioctl for enrollment. → `P1-gmem-control-abi.md`
3. [ ] **P2 — Rust daemon in SHADOW mode** — register + read + *compute* directives but **do not enact**; run alongside the Go broker and diff decisions on live traffic; then cut enaction over.
4. [ ] **P3 — strip nvproxy** to enroll + Hello only.
5. [ ] Decide pinned-admission placement; decide IPC transport (UDS + length-prefixed protobuf vs gRPC).
