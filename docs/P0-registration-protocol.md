# P0 — Sandbox ↔ daemon registration protocol

Status: Draft (spec for ADR-0001, phase P0)

The registration protocol is the load-bearing interface: all three daemon modules
(scheduler, compute, swapping) key off the `container → gmem_group → context/TSG`
mapping it establishes. It is **lightweight by design** — in Path 2 the daemon reads
gmem stats directly from the kernel, so this channel carries *registration and
lifecycle*, not per-period telemetry.

## Transport

- **Unix domain socket**, daemon-side, at `/run/nvidia-gpu-control.sock` (root-owned,
  `0660`, group restricted to the runtime). The sandbox's Sentry (nvproxy) is the
  client; the daemon is the server.
- **Length-prefixed protobuf** frames (`u32 LE length` + message). protobuf gives us
  forward/backward field compatibility — the ABI-evolution property we want after the
  #82/#83 lesson. (gRPC is an option but adds a heavy dep in the Sentry; a hand-rolled
  UDS + protobuf framing keeps the sandbox side minimal.)
- **Connection = liveness.** The daemon treats socket close as `Goodbye` (sandbox
  died / torn down). No heartbeat needed for liveness; an optional keepalive ping
  exists only to detect a wedged daemon from the sandbox side.
- **Every message carries `protocol_version`.** The daemon supports a compat *range*;
  an out-of-range sandbox is **admitted degraded, never rejected** (fail-open, per ADR
  decision 3) — it runs uncapped until a compatible path caps it.

## Identity

- `container_id`: the k8s/CRI container id (stable per sandbox).
- `group_id`: **64-bit, self-assigned by nvproxy**, collision-resistant across the
  node (FNV-1a of `container_id` as today, or a random u64; must be non-zero — 0 means
  "standalone va_space" in the kernel). This is the key the kernel gmem group and the
  daemon both use. (Observed in the nv-1 trace: `group=1347515835055851154`.)
- `tsg_ids` / `context_ids`: the GPU channel/TSG identifiers the compute module needs
  to preempt/detach this tenant via `/proc/driver/nvidia/gpusched`. May be empty at
  Hello and amended later (see `Update`) — contexts are created as the app runs.

## Messages

### `Hello` (sandbox → daemon)
Sent **after** nvproxy has enrolled the va_space into its group (so the group exists
in the kernel before the daemon is told to control it).
```
Hello {
  u32    protocol_version
  string container_id
  u64    group_id            // self-assigned, already enrolled in-kernel
  repeated string gpu_uuid   // the GPU(s) this sandbox is placed on (HAMi)
  MemSpec managed            // { u64 cap, u64 floor }  — 0 cap = uncapped
  MemSpec pinned             // { u64 cap } — hard, for the Σ-admission invariant
  u32    tier                // scheduling tier (lower = evicted first)
  u32    weight              // fair-share weight
  repeated u64 tsg_ids       // may be empty initially
}
```

### `HelloAck` (daemon → sandbox)
```
HelloAck {
  AdmitResult result         // ADMITTED | DENIED_PINNED_OVERCOMMIT
  string      reason         // human-readable on denial
  u32         assigned_tier  // daemon may override (policy)
  u32         assigned_weight
}
```
- Admission here is **only** the pinned Σ-invariant (`Σ pinned caps + Σ managed floors
  ≤ physical`). **Managed is always ADMITTED** (overcommit is the point). A
  `DENIED_PINNED_OVERCOMMIT` tells nvproxy to fail the sandbox's *pinned* reservation;
  managed workloads never see a denial here.
- If the daemon is **down**, nvproxy proceeds without a HelloAck (fail-open): pinned
  falls back to its local per-alloc hard cap (already enforced in nvproxy), managed
  runs uncapped until the daemon reconciles.

### `Update` (sandbox → daemon)
Amends mutable facts without a full re-Hello: new `tsg_ids` as channels are created,
or a changed managed cap/floor if the tenant spec is edited live.
```
Update { u64 group_id; repeated u64 add_tsg_ids; repeated u64 del_tsg_ids; optional MemSpec managed }
```

### `Goodbye` (sandbox → daemon)
Best-effort on clean teardown; the daemon also infers it from socket close.
```
Goodbye { u64 group_id }
```
On Goodbye/disconnect the daemon: releases the pinned reservation from the Σ, stops
controlling the group, and drops it from tracking. (The kernel group is torn down by
the driver when the last va_space closes; the daemon does not delete it.)

## Daemon-side state (per group)

```
GroupState {
  container_id, group_id, gpu_uuids,
  tsg_ids,                         // for compute preemption
  pinned_cap, managed_cap, floor, tier, weight,
  // refreshed by DIRECT kernel reads (P1 READ_GROUP), NOT reported by the sandbox:
  resident, evicted, swapped,
  compute_state,                   // ACTIVE | DETACHED (gcgroup coupling)
  last_seen,
}
```

## Lifecycle & ordering guarantees

1. nvproxy opens host UVM fd → `UVM_INITIALIZE` → **enroll** va_space into `group_id`
   (per-fd ioctl, sets the kernel group + the sandbox's startup managed cap).
2. nvproxy sends `Hello(group_id, …)`.
3. Daemon admits (pinned Σ), begins controlling `group_id` via the P1 kernel control
   (set cap, read stats, drive compute). A group the daemon doesn't yet know (Hello in
   flight, or daemon just started) is simply **not controlled** — it runs on its
   enrolled startup cap, which is safe.
4. `Update` as TSGs appear. `Goodbye`/disconnect releases it.

**Startup independence:** step 1 never blocks on the daemon. **Reconciliation:** on
daemon (re)start it calls `LIST_GROUPS` (P1), matches against live Hellos, and applies
caps — so a daemon restart converges without touching sandboxes.

## Open questions for P0

- Does enrollment set the sandbox's requested managed cap immediately (capped from
  instant 0, daemon then modulates) or `limit=0` (uncapped until the daemon acts)?
  Leaning: **enroll with the requested cap** so there is never an uncapped window for a
  capped tenant, even pre-Hello.
- Protobuf vs a fixed C-struct wire. Leaning protobuf for evolvability; the Sentry
  already links protobuf elsewhere — confirm the footprint.
- Whether `Update` for live cap changes is needed in v1 or deferred (tenant specs are
  mostly static today).
