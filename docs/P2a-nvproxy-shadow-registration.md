# P2a — nvproxy/runsc shadow registration client (gVisor side)

Status: Draft spec for ADR-0001, phase P2. **Implementation lives in the gVisor
repo** (under active soak), so it is a coordinated gVisor-side change, not part of
the daemon crate. This spec is grounded in the existing broker-client code so the
implementer mirrors it exactly.

## Key finding: do it host-side, not in the Sentry

The Sentry does **not** dial the broker — its seccomp forbids `connect()` to a host
socket. Instead:
- `runsc/sandbox/sandbox.go:announceToGPUScheduler(socket, id, pid, devices)` dials
  the scheduler **on the host** at sandbox start (`net.DialTimeout("unix", …)`), and
  runsc donates a ready fd into the Sentry (`DonateAndClose("gpu-scheduler-fd", …)`),
  which nvproxy wraps with `gpusched.NewConn` (computegate.go:688).
- The gmem group id is `gmemGroupID(containerID)` = **FNV-1a 64-bit of the container
  id**, forced non-zero (nvproxy.go:139), set at `Register` (nvproxy.go:196).

Because the group id is a pure function of the container id — known host-side — the
shadow `Hello` can be sent **entirely host-side from runsc**, mirroring
`announceToGPUScheduler`, with the **same** group id the kernel gmem group uses. No
Sentry/nvproxy change, no new seccomp rule, no fd plumbing. This is the safest
possible shadow hook.

## The change (flag-gated, additive — zero effect unless the flag is set)

1. **Flag** (`runsc/config/config.go` + `flags.go`): add
   `NVProxyGpucpdSocket string flag:"nvproxy-gpucpd-socket"`, default `""`, mirroring
   `NVProxyGPUSchedulerSocket`. Unset ⇒ nothing below runs ⇒ the deployed runsc is
   unchanged.

2. **Host-side announce** (`runsc/sandbox/sandbox.go`): where it already calls
   `announceToGPUScheduler` for the broker (lines ~543, ~1437), add a parallel call
   to a new `announceToGpucpd(conf.NVProxyGpucpdSocket, s.ID, devices, contract)` when
   the flag is set. It:
   - computes `group_id = fnv1a64(containerID)` (copy `gmemGroupID`'s constants so
     host and Sentry agree bit-for-bit);
   - builds a `gpucp.registration.v1.Hello` (proto generated from the shared
     `registration.proto`) with `group_id`, `container_id`, `managed{cap,floor}` and
     `pinned_cap` (from the same contract/annotations nvproxy's `managedLimit`/floor
     come from), `gpu_uuid` (the `devices`), `tier`/`weight` (from the contract);
   - dials the daemon UDS and writes a length-prefixed `Envelope{Hello}` (u32-LE len
     + bytes — matches the daemon's `wire` framing), reads the `HelloAck`, logs it.
   Fire-and-forget with the same retry/backoff as `announceToGPUScheduler`.

3. **Goodbye** at teardown: in the sandbox destroy path, if the flag is set, dial and
   send `Envelope{Goodbye{group_id}}`. (The daemon also treats a dropped persistent
   connection as Goodbye; host-side announce is connectionless, so send an explicit
   Goodbye. If a persistent lifecycle is preferred later, donate a `gpucpd-fd` like
   `gpu-scheduler-fd` and let close == Goodbye — not needed for shadow.)

4. **Go protobuf**: generate Go types from the shared `registration.proto` with
   `protoc-gen-go` (a `go_proto_library` BUILD target), or hand-encode the handful of
   fields (the Hello is small). The daemon's Rust side is already prost-generated from
   the same file, so the wire matches.

## What shadow does and does not cover

- **Covers:** the daemon learns every tenant (group id, caps, tier/weight, gpus) as
  sandboxes start and stop, so its scheduler plans over the real tenant set — the
  input half of the live shadow diff (ADR P2).
- **Does NOT cover (deferred):** per-tenant **TSG ids** (created at runtime inside the
  Sentry) and live **managed-residency reports**. Shadow doesn't need TSGs (it never
  preempts) and reads residency another way (P1 kernel `READ_GROUP`, or the Go
  broker's report stream tapped for the diff). Sending `Update{tsg_ids}` from the
  Sentry over a donated fd is a later step, only needed when the daemon *enacts*
  compute.

## Build + validate (gVisor side, needs a node)

- `bazel build //runsc:runsc` on a node builder (as the deploy runbook does).
- Node E2E: run the Rust daemon (`gpucpd --shadow --socket=…`), set
  `--nvproxy-gpucpd-socket=…` on **one** probe sandbox, start it, and confirm the
  daemon logs the `Hello` (group id = `fnv1a64(containerID)`), and a `Goodbye` on
  teardown. qwen and every other sandbox are untouched (flag unset for them).

## Why this is safe against the running soak
The flag defaults off, the change is host-side runsc only (no Sentry, no kernel, no
nvproxy behavior change), and it is exercised on a single opt-in probe sandbox. It
cannot affect qwen or the gmem stack under soak.

## Handoff
This isolated daemon-repo fork cannot `git`/bazel the gVisor repo, and that repo is
under soak. Land this on a fresh gVisor branch off the current feature HEAD, built
and E2E'd by a session/agent with gVisor + node access (coordinating with the soak).
The daemon side (socket, wire, admission, shadow diff) is already done and tested.
