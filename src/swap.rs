//! Swapping control — the P1 node-level gmem interface.
//!
//! On a node this opens `/dev/nvidia-uvm-gmemctl` (root-only) and sets caps / reads
//! stats BY `gmem_group` id, with no per-sandbox fd (see
//! `docs/gpu-control-plane-rust/P1-gmem-control-abi.md`). Tests and shadow mode use
//! `FakeGmem`. The real device ioctl impl lands with the P1 kernel work.

use crate::types::{GroupId, GroupStats};
use std::collections::HashMap;
use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::path::Path;

pub trait GmemControl {
    /// Set a group's residency cap + floor (bytes). `limit == 0` means uncapped.
    fn set_group_limit(&mut self, group: GroupId, limit: u64, floor: u64) -> std::io::Result<()>;
    /// Read a group's live counters.
    fn read_group(&self, group: GroupId) -> std::io::Result<GroupStats>;
    /// Enumerate active group ids (daemon startup reconciliation).
    fn list_groups(&self) -> std::io::Result<Vec<GroupId>>;
    /// Free a group no va_space is enrolled in. The kernel frees a group with its
    /// last enrolled va_space on its own; this is for groups `set_group_limit`
    /// created (it is get-or-create) that no sandbox holds.
    fn forget_group(&mut self, group: GroupId) -> std::io::Result<Forget>;
}

/// What `forget_group` did.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Forget {
    /// The group had no enrolled va_space and is gone.
    Freed,
    /// A va_space is still enrolled; the kernel frees it when the last one goes.
    InUse,
    /// No such group (never existed, or already freed with its last va_space).
    NotFound,
}

/// RM status codes `forget_group` distinguishes.
const NV_ERR_IN_USE: u32 = 0x17;
const NV_ERR_OBJECT_NOT_FOUND: u32 = 0x57;

/// P1 ABI version. Every params struct carries it so a size/number mismatch fails
/// cleanly instead of overrunning (the #82/#83 lesson, applied from day one).
pub const GMEMCTL_ABI_V1: u32 = 1;

/// `GMEMCTL_SET_GROUP_LIMIT` params (v1 = 72 bytes). Mirrors the kernel struct.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct SetGroupLimitParams {
    pub abi_version: u32,
    pub _pad0: u32,
    pub group_id: u64,
    pub limit: u64,
    pub floor: u64,
    pub reserved: [u64; 4],
    pub rm_status: u32,
    pub _pad1: u32,
}

/// `GMEMCTL_READ_GROUP` params (v1 = 80 bytes). Mirrors the kernel struct.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ReadGroupParams {
    pub abi_version: u32,
    pub _pad0: u32,
    pub group_id: u64,
    pub limit: u64,
    pub floor: u64,
    pub resident: u64,
    pub evicted: u64,
    pub swapped: u64,
    pub reserved: [u64; 2],
    pub rm_status: u32,
    pub _pad1: u32,
}

/// In-memory gmem for shadow mode / tests. Holds each group's cap/floor and the
/// stats a test injects; `set_group_limit` records the cap the daemon would apply.
/// It follows the kernel's lifetime rules: a group with injected stats has an
/// enrolled va_space, `unenroll` is that va_space's process exiting (which frees
/// the group), and `forget_group` frees only a group nothing is enrolled in.
#[derive(Default)]
pub struct FakeGmem {
    limits: HashMap<GroupId, (u64, u64)>, // group -> (limit, floor)
    stats: HashMap<GroupId, GroupStats>,
    /// Every `set_group_limit` call, in order (what a test asserts was written).
    pub sets: Vec<GroupId>,
    /// Every `forget_group` call, in order.
    pub forgets: Vec<GroupId>,
}

impl FakeGmem {
    pub fn new() -> Self {
        FakeGmem::default()
    }
    /// Inject the stats a `read_group` should return (simulating kernel counters).
    pub fn set_stats(&mut self, group: GroupId, stats: GroupStats) {
        self.stats.insert(group, stats);
    }
    /// The cap/floor the daemon last applied to a group (what a test asserts).
    pub fn applied_limit(&self, group: GroupId) -> Option<(u64, u64)> {
        self.limits.get(&group).copied()
    }
    /// The group's last enrolled process exits: the kernel frees the group.
    pub fn unenroll(&mut self, group: GroupId) {
        self.stats.remove(&group);
        self.limits.remove(&group);
    }
}

impl GmemControl for FakeGmem {
    fn set_group_limit(&mut self, group: GroupId, limit: u64, floor: u64) -> std::io::Result<()> {
        self.limits.insert(group, (limit, floor));
        self.sets.push(group);
        Ok(())
    }
    fn read_group(&self, group: GroupId) -> std::io::Result<GroupStats> {
        Ok(self.stats.get(&group).copied().unwrap_or_default())
    }
    fn list_groups(&self) -> std::io::Result<Vec<GroupId>> {
        let mut v: Vec<GroupId> = self.stats.keys().copied().chain(self.limits.keys().copied()).collect();
        v.sort_unstable();
        v.dedup();
        Ok(v)
    }
    fn forget_group(&mut self, group: GroupId) -> std::io::Result<Forget> {
        self.forgets.push(group);
        Ok(if self.stats.contains_key(&group) {
            Forget::InUse
        } else if self.limits.remove(&group).is_some() {
            Forget::Freed
        } else {
            Forget::NotFound
        })
    }
}

/// `GMEMCTL_FORGET_GROUP` params (v1 = 48 bytes). Mirrors the kernel struct.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ForgetGroupParams {
    pub abi_version: u32,
    pub _pad0: u32,
    pub group_id: u64,
    pub reserved: [u64; 3],
    pub rm_status: u32,
    pub _pad1: u32,
}

/// `GMEMCTL_LIST_GROUPS` params. `ids_user_ptr` points at a caller `[u64; max]`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ListGroupsParams {
    pub abi_version: u32,
    pub max: u32,
    pub count: u32,
    pub _pad0: u32,
    pub ids_user_ptr: u64,
    pub reserved: [u64; 2],
    pub rm_status: u32,
    pub _pad1: u32,
}

// ioctl numbers. A separate device uses standard _IOWR encoding; the magic and nrs
// here are the contract the P1 kernel device must match (shared with it). Chosen
// magic 0xB7 ("gmemctl"); nr 1/2/3/4 = set/read/list/forget.
const GMEMCTL_MAGIC: u8 = 0xB7;
const fn iowr(nr: u8, size: usize) -> libc::c_ulong {
    // _IOC(dir=_IOC_READ|_IOC_WRITE=3, type, nr, size)
    (3u64 << 30
        | (GMEMCTL_MAGIC as u64) << 8
        | nr as u64
        | (size as u64) << 16) as libc::c_ulong
}

/// The node-level gmem control device. Opened once by the daemon (root); never
/// reachable from a sandbox (see P1 security). All ops are keyed by group id.
pub struct DevGmemctl {
    dev: File,
}

impl DevGmemctl {
    pub const DEFAULT_PATH: &'static str = "/dev/nvidia-uvm-gmemctl";

    pub fn open<P: AsRef<Path>>(path: P) -> io::Result<Self> {
        let dev = OpenOptions::new().read(true).write(true).open(path)?;
        Ok(DevGmemctl { dev })
    }

    fn ioctl<T>(&self, nr: u8, p: &mut T) -> io::Result<()> {
        let req = iowr(nr, std::mem::size_of::<T>());
        // SAFETY: req encodes sizeof(T); p is a valid, writable T of that size.
        let r = unsafe { libc::ioctl(self.dev.as_raw_fd(), req, p as *mut T as *mut libc::c_void) };
        if r < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }
}

impl GmemControl for DevGmemctl {
    fn set_group_limit(&mut self, group: GroupId, limit: u64, floor: u64) -> io::Result<()> {
        let mut p = SetGroupLimitParams {
            abi_version: GMEMCTL_ABI_V1,
            group_id: group,
            limit,
            floor,
            ..Default::default()
        };
        self.ioctl(1, &mut p)?;
        status(p.rm_status)
    }

    fn read_group(&self, group: GroupId) -> io::Result<GroupStats> {
        let mut p = ReadGroupParams { abi_version: GMEMCTL_ABI_V1, group_id: group, ..Default::default() };
        self.ioctl(2, &mut p)?;
        status(p.rm_status)?;
        Ok(GroupStats { resident: p.resident, evicted: p.evicted, swapped: p.swapped })
    }

    fn list_groups(&self) -> io::Result<Vec<GroupId>> {
        let mut cap = 64usize;
        loop {
            let mut ids = vec![0u64; cap];
            let mut p = ListGroupsParams {
                abi_version: GMEMCTL_ABI_V1,
                max: cap as u32,
                ids_user_ptr: ids.as_mut_ptr() as u64,
                ..Default::default()
            };
            self.ioctl(3, &mut p)?;
            status(p.rm_status)?;
            let count = p.count as usize;
            if count > cap {
                cap = count; // the device reported more than fit; grow and retry
                continue;
            }
            ids.truncate(count);
            return Ok(ids);
        }
    }

    fn forget_group(&mut self, group: GroupId) -> io::Result<Forget> {
        let mut p = ForgetGroupParams { abi_version: GMEMCTL_ABI_V1, group_id: group, ..Default::default() };
        self.ioctl(4, &mut p)?;
        match p.rm_status {
            0 => Ok(Forget::Freed),
            NV_ERR_IN_USE => Ok(Forget::InUse),
            NV_ERR_OBJECT_NOT_FOUND => Ok(Forget::NotFound),
            s => status(s).map(|()| Forget::Freed),
        }
    }
}

fn status(rm_status: u32) -> io::Result<()> {
    if rm_status != 0 {
        return Err(io::Error::other(format!("gmemctl rmStatus {rm_status:#x}")));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fake_records_limits_and_returns_stats() {
        let mut f = FakeGmem::new();
        f.set_group_limit(7, 1 << 30, 0).unwrap();
        f.set_stats(7, GroupStats { resident: 1 << 30, evicted: 0, swapped: 0 });
        assert_eq!(f.applied_limit(7), Some((1 << 30, 0)));
        assert_eq!(f.read_group(7).unwrap().resident, 1 << 30);
        assert_eq!(f.list_groups().unwrap(), vec![7]);
    }

    #[test]
    fn abi_struct_sizes_are_pinned() {
        // Guard the wire layout; the kernel side must match these exactly.
        assert_eq!(std::mem::size_of::<SetGroupLimitParams>(), 72);
        assert_eq!(std::mem::size_of::<ReadGroupParams>(), 80);
        assert_eq!(std::mem::size_of::<ListGroupsParams>(), 48);
        assert_eq!(std::mem::size_of::<ForgetGroupParams>(), 48);
    }

    #[test]
    fn fake_forget_follows_kernel_lifetime() {
        let mut f = FakeGmem::new();
        f.set_group_limit(7, 1 << 30, 0).unwrap(); // created by SET, nothing enrolled
        f.set_stats(8, GroupStats { resident: 1, evicted: 0, swapped: 0 }); // enrolled
        assert_eq!(f.forget_group(7).unwrap(), Forget::Freed);
        assert_eq!(f.forget_group(7).unwrap(), Forget::NotFound);
        assert_eq!(f.forget_group(8).unwrap(), Forget::InUse);
        f.unenroll(8);
        assert_eq!(f.list_groups().unwrap(), Vec::<GroupId>::new());
    }

    #[test]
    fn ioctl_numbers_encode_iowr() {
        // _IOWR(magic=0xB7, nr, size): dir=3 in bits 30-31, size in bits 16-29.
        let n = iowr(1, std::mem::size_of::<SetGroupLimitParams>());
        assert_eq!((n >> 30) & 0b11, 3, "dir = _IOC_READ|_IOC_WRITE");
        assert_eq!((n >> 8) & 0xff, GMEMCTL_MAGIC as libc::c_ulong, "magic");
        assert_eq!(n & 0xff, 1, "nr");
        assert_eq!((n >> 16) & 0x3fff, 72, "size");
    }

    #[test]
    fn devgmemctl_open_missing_errors_cleanly() {
        // No device on this host; open must fail, not panic.
        let r = DevGmemctl::open("/definitely/not/a/device/nvidia-uvm-gmemctl");
        assert!(r.is_err());
    }
}
