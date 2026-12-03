//! Shared domain types for the GPU control-plane daemon.
//!
//! The daemon keys everything on the kernel `gmem_group` id (a 64-bit value
//! self-assigned by nvproxy and announced in the P0 `Hello` — see
//! `docs/gpu-control-plane-rust/P0-registration-protocol.md`).

/// Kernel gmem group id — the tenant key across scheduler, compute and swapping.
pub type GroupId = u64;

/// A tenant's managed-memory spec, from the P0 `Hello`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemSpec {
    /// Residency cap in bytes; `0` means uncapped (burstable/overcommit).
    pub cap: u64,
    /// Protected floor in bytes ("gmem.limit.low"); evicted only as a last resort. `0` = none.
    pub floor: u64,
}

/// A tenant as the scheduler sees it. Built from the registry (`Hello`/`Update`).
#[derive(Clone, Debug)]
pub struct Container {
    pub group: GroupId,
    /// Lower tier is evicted first.
    pub tier: u32,
    /// Fair-share weight; treated as `1` when `0`.
    pub weight: u64,
    pub managed: MemSpec,
}

impl Container {
    pub fn effective_weight(&self) -> u64 {
        self.weight.max(1)
    }
}

/// Live per-group counters. In Path 2 these come from direct kernel reads
/// (P1 `GMEMCTL_READ_GROUP`); in shadow mode they can come from the Go broker's
/// reports for cross-checking. `resident` is the MANAGED residency.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GroupStats {
    /// Current managed device-resident bytes.
    pub resident: u64,
    /// Cumulative bytes evicted GPU->host (monotonic; a thrash-rate signal).
    pub evicted: u64,
    /// Bytes currently paged to host (live; rises under pressure, 0 when nothing is swapped).
    pub swapped: u64,
}

/// The reported usage the scheduler plans over: managed residency (what it can
/// evict) and pinned used (hard, never evicted, but counts toward device
/// pressure). Mirrors the Go `Container.{ManagedResident,PinnedUsed}`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Reported {
    pub managed_resident: u64,
    pub pinned_used: u64,
}
