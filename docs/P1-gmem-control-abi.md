# P1 — Kernel node-level gmem control ABI

Status: Draft (spec for ADR-0001, phase P1)

A privileged, node-level control surface over the **existing** nvidia-uvm gmem group
mechanism, so the Rust daemon can set caps and read stats **by `gmem_group` id** with
no per-sandbox fd. This is *additive*: the per-fd `UVM_SET_GMEM_LIMIT_V2` stays and is
still how nvproxy **enrolls** a va_space into a group. The node control never enrolls;
it only operates on groups that already exist.

## Device

- New char device **`/dev/nvidia-uvm-gmemctl`**, created by the `nvidia-uvm` module.
- **`0600 root:root`.** Opened only by the daemon on the host.
- **Never exposed to a sandbox.** It is not a `/dev/nvidia*` device nvproxy forwards,
  and nvproxy's ioctl allowlist must never include its commands. Defense in depth: the
  module rejects `open()` from a non-initial user namespace / non-root (see Security).
- Rationale for a *separate* device rather than a flag on `/dev/nvidia-uvm`: distinct,
  auditable permissions, and zero chance of a sandbox-facing fd ever reaching a
  control op by confusion.

## Commands (ioctls)

Every params struct is **versioned and size-reserved from day one** (the #82/#83
lesson: a size/number mismatch must fail cleanly, never overrun). Layout rules:
`abi_version` first, explicit `NvU64` alignment, trailing `reserved[]` padding, and a
new command *number* (not a grown struct) for any future incompatible change.

### `GMEMCTL_SET_GROUP_LIMIT`
```c
typedef struct {
    NvU32     abi_version;   // IN  = GMEMCTL_ABI_V1
    NvU32     _pad0;
    NvU64     group_id;      // IN  tenant group (must already exist)
    NvU64     limit;         // IN  residency cap, bytes; 0 = uncapped
    NvU64     floor;         // IN  protected floor, bytes; 0 = none
    NvU64     reserved[4];   // IN  must be zero
    NV_STATUS rmStatus;      // OUT
} GMEMCTL_SET_GROUP_LIMIT_PARAMS;   // v1 = 64 bytes
```
Semantics: `gmem_group_lookup(group_id)`; null → `NV_ERR_OBJECT_NOT_FOUND`. Else
`atomic64_set(&group->limit, limit)` + `floor` (with the existing `floor ≤ limit`
guard: reject if `limit != 0 && floor > limit`). Identical side effects to the group
branch of the per-fd handler's `do_set_gmem_limit` — reuse that helper.

### `GMEMCTL_READ_GROUP`
```c
typedef struct {
    NvU32     abi_version;   // IN
    NvU32     _pad0;
    NvU64     group_id;      // IN
    NvU64     limit;         // OUT
    NvU64     floor;         // OUT
    NvU64     resident;      // OUT  gmem_read_nonneg(&group->resident)
    NvU64     evicted;       // OUT  cumulative (monotonic)
    NvU64     swapped;       // OUT  gmem_read_nonneg(&group->swapped)
    NvU64     reserved[2];   // OUT
    NV_STATUS rmStatus;      // OUT
} GMEMCTL_READ_GROUP_PARAMS;   // v1 = 72 bytes
```
Reads the live counters (same clamped readback as the #83 path). No lock needed beyond
the atomics; cheap.

### `GMEMCTL_LIST_GROUPS`
```c
typedef struct {
    NvU32     abi_version;   // IN
    NvU32     max;           // IN  capacity of ids[]
    NvU32     count;         // OUT groups returned (or total if > max)
    NvU32     _pad0;
    NvU64     ids_user_ptr;  // IN  userspace ptr to NvU64 ids[max]
    NvU64     reserved[2];
    NV_STATUS rmStatus;      // OUT
} GMEMCTL_LIST_GROUPS_PARAMS;
```
Enumerates active group ids (iterate the gmem group registry under its lock). The
daemon uses this to **reconcile on startup** — list groups, match live Hellos, apply
caps. If `count > max`, the daemon retries with a bigger buffer.

### `GMEMCTL_READ_GROUPS_BATCH` (efficiency; may land after v1)
Read `{resident, evicted, swapped, limit, floor}` for an array of `group_id`s in one
call, so the daemon's per-period sample is a single syscall for all tenants (the whole
point of moving reporting off the Sentries).

## Security model (the crux)

1. **Device perms:** `0600 root:root`. The daemon runs as root node infra (like the
   current broker). No other opener.
2. **In-kernel guard on `open()`:** reject unless the caller is in the initial user
   namespace and has `CAP_SYS_ADMIN` (defense in depth, in case perms are
   mis-provisioned). A sandboxed/tenant process fails here even if it somehow names the
   device.
3. **Not forwardable:** nvproxy's allowlist must never carry `GMEMCTL_*`; the sandbox
   never opens this device. (Mirror the "V2 is Sentry-originated only, not in the guest
   ioctl table" posture — here it's "control device is daemon-only, not in any sandbox
   fd table.")
4. **Group-id is not a secret, but control is gated by the device.** A tenant knowing
   its own `group_id` is harmless: it still cannot open the control device. Cross-tenant
   attack (set a victim's limit) is impossible because the only opener is the trusted
   daemon. The kernel still validates the id exists.
5. **Audit:** log `SET_GROUP_LIMIT` calls (group, old→new) at debug; the daemon is
   trusted but we want a trail.

## Relationship to enrollment (what stays per-fd)

- **Enrollment stays on the per-fd `UVM_SET_GMEM_LIMIT_V2`** in nvproxy: it sets
  `va_space->gmem_group = group_id`, which *creates/joins* the group. The node control
  cannot do this (no va_space without the fd) and must not try.
- **Open question (P0 overlap):** enrollment sets the *initial* managed cap too. Keep
  that (so a capped tenant is capped from instant 0, pre-daemon), then let the daemon
  take over modulation via `SET_GROUP_LIMIT`. The per-fd cap-set becomes the startup
  value; the node control owns the dynamic value thereafter.

## Concurrency

- `SET_GROUP_LIMIT` and `LIST_GROUPS` take the gmem group registry lock (consistent
  with the per-fd path). `READ_GROUP` uses atomic reads, lock-free.
- The daemon is the single writer of limits; the per-fd enroll writes the startup value
  once. No write/write race in steady state (enroll precedes the first daemon
  `SET_GROUP_LIMIT` by the Hello ordering in P0).

## Build / deploy notes

- Additive to the current `feat/gmem-swapped` kernel (which already has the groups,
  counters, `gmem_group_lookup`, `gmem_read_nonneg`). Mostly device plumbing +
  permission checks + reuse of `do_set_gmem_limit`'s group branch.
- Introducing it is **one kernel deploy** — use the proven
  `GMEM-SWAPPED-DEPLOY-SOAK-RUNBOOK.md` window (targeted eviction where possible).
  Keep the per-fd ioctl unchanged so old runsc still enrolls — the node control is
  orthogonal.

## Open questions for P1

- Separate device vs a privileged ioctl range on `/dev/nvidia-uvm`. Leaning separate
  device (cleaner perms/audit).
- Do we need `SET_GROUP_WEIGHT`/`SET_GROUP_TIER` in-kernel, or do weight/tier stay
  purely daemon-side policy (kernel only knows limit/floor)? Leaning: **kernel knows
  only limit/floor**; weight/tier are the daemon's scheduling inputs. Keep the kernel
  surface minimal.
- Batch-read struct shape and max fan-out per call.
