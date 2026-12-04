//! GPU topology: map a tenant's GPU UUID (from its P0 Hello) to the PCI bus id the
//! gpusched control keys on, and to that GPU's physical memory.
//!
//! The driver exposes one directory per GPU under `/proc/driver/nvidia/gpus/<bus>/`,
//! whose `information` file carries both the `GPU UUID` and the `Bus Location`. We read
//! those once at startup to build the UUID→bus map used to scope per-GPU gpusched
//! commands (`dev <bus>`).
//!
//! Per-GPU physical memory is not in that file, so it comes from an explicit
//! `--gpu-physical-mib=<uuid>:<mib>` override, falling back to the global
//! `--physical-mib` for any GPU not named. (Auto-reading per-GPU memory can replace the
//! override once we settle the source on the multi-GPU node.)

use std::collections::HashMap;
use std::path::Path;

/// UUID → (bus id, physical bytes) for the GPUs on this node.
#[derive(Clone, Debug, Default)]
pub struct GpuTopology {
    uuid_to_bus: HashMap<String, String>,
    physical_override: HashMap<String, u64>,
    default_physical: u64,
}

impl GpuTopology {
    /// Probe the real driver tree.
    pub fn probe(default_physical: u64, physical_override: HashMap<String, u64>) -> Self {
        Self::probe_root(Path::new("/proc/driver/nvidia/gpus"), default_physical, physical_override)
    }

    /// Probe an arbitrary root (tests pass a temp tree). Missing tree → empty map, which
    /// means every UUID falls back to an unscoped handle + the default physical size.
    pub fn probe_root(root: &Path, default_physical: u64, physical_override: HashMap<String, u64>) -> Self {
        let mut uuid_to_bus = HashMap::new();
        if let Ok(entries) = std::fs::read_dir(root) {
            for e in entries.flatten() {
                let info = e.path().join("information");
                if let Ok(text) = std::fs::read_to_string(&info) {
                    // The directory name is the bus id, but "Bus Location" is
                    // authoritative; fall back to the dir name if the field is absent.
                    let dir_bus = e.file_name().to_string_lossy().to_string();
                    let bus = field(&text, "Bus Location").unwrap_or(dir_bus);
                    if let Some(uuid) = field(&text, "GPU UUID") {
                        uuid_to_bus.insert(uuid, bus);
                    }
                }
            }
        }
        GpuTopology { uuid_to_bus, physical_override, default_physical }
    }

    /// The PCI bus id for a UUID, or `None` if unknown (→ an unscoped gpusched handle).
    pub fn bus_for(&self, uuid: &str) -> Option<&str> {
        self.uuid_to_bus.get(uuid).map(|s| s.as_str())
    }

    /// Physical memory (bytes) for a UUID: its override, else the global default.
    pub fn physical_for(&self, uuid: &str) -> u64 {
        self.physical_override.get(uuid).copied().unwrap_or(self.default_physical)
    }

    /// The per-UUID physical override, if any (so a caller can supply its own default
    /// rather than this topology's). `None` means "no override — use your default".
    pub fn physical_override(&self, uuid: &str) -> Option<u64> {
        self.physical_override.get(uuid).copied()
    }

    /// Number of GPUs discovered (0 if the driver tree was absent).
    pub fn len(&self) -> usize {
        self.uuid_to_bus.len()
    }

    pub fn is_empty(&self) -> bool {
        self.uuid_to_bus.is_empty()
    }
}

/// Parse `--gpu-physical-mib=<uuid>:<mib>` flag values into a UUID→bytes map.
pub fn parse_physical_overrides(args: &[String], mib: u64) -> HashMap<String, u64> {
    let mut out = HashMap::new();
    for a in args {
        if let Some(rest) = a.strip_prefix("--gpu-physical-mib=") {
            if let Some((uuid, m)) = rest.split_once(':') {
                if let Ok(n) = m.parse::<u64>() {
                    out.insert(uuid.to_string(), n * mib);
                }
            }
        }
    }
    out
}

/// Value of a `Key: <value>` line in an `information` file (whitespace/tabs around the
/// colon tolerated, value trimmed). `None` if the key is absent.
fn field(text: &str, key: &str) -> Option<String> {
    for line in text.lines() {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim() == key {
                return Some(v.trim().to_string());
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    const MIB: u64 = 1 << 20;

    fn write_gpu(root: &Path, bus: &str, uuid: &str) {
        let dir = root.join(bus);
        std::fs::create_dir_all(&dir).unwrap();
        let info = format!(
            "Model: \t\t NVIDIA T400\nIRQ: \t\t 42\nGPU UUID: \t {uuid}\nBus Type: \t PCIe\nBus Location: \t {bus}\nDevice Minor: \t 0\n"
        );
        std::fs::write(dir.join("information"), info).unwrap();
    }

    fn tmp(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("gpucpd-topo-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn probe_maps_uuid_to_bus() {
        let root = tmp("map");
        write_gpu(&root, "0000:01:00.0", "GPU-aaaa");
        write_gpu(&root, "0000:02:00.0", "GPU-bbbb");
        let t = GpuTopology::probe_root(&root, 8192 * MIB, HashMap::new());
        assert_eq!(t.len(), 2);
        assert_eq!(t.bus_for("GPU-aaaa"), Some("0000:01:00.0"));
        assert_eq!(t.bus_for("GPU-bbbb"), Some("0000:02:00.0"));
        assert_eq!(t.bus_for("GPU-nope"), None);
    }

    #[test]
    fn physical_is_override_then_default() {
        let root = tmp("phys");
        write_gpu(&root, "0000:01:00.0", "GPU-aaaa");
        let overrides = HashMap::from([("GPU-aaaa".to_string(), 24564 * MIB)]);
        let t = GpuTopology::probe_root(&root, 8192 * MIB, overrides);
        assert_eq!(t.physical_for("GPU-aaaa"), 24564 * MIB, "override wins");
        assert_eq!(t.physical_for("GPU-bbbb"), 8192 * MIB, "default for an un-overridden GPU");
    }

    #[test]
    fn missing_driver_tree_is_empty_not_a_panic() {
        let t = GpuTopology::probe_root(Path::new("/no/such/path"), 8192 * MIB, HashMap::new());
        assert!(t.is_empty());
        assert_eq!(t.bus_for("GPU-x"), None, "unknown UUID -> unscoped fallback");
        assert_eq!(t.physical_for("GPU-x"), 8192 * MIB);
    }

    #[test]
    fn parse_overrides_flag() {
        let args = vec![
            "--gpu-physical-mib=GPU-aaaa:24564".to_string(),
            "--gpu-physical-mib=GPU-bbbb:8192".to_string(),
            "--gpu-physical-mib=malformed".to_string(),
            "--other=1".to_string(),
        ];
        let m = parse_physical_overrides(&args, MIB);
        assert_eq!(m.get("GPU-aaaa"), Some(&(24564 * MIB)));
        assert_eq!(m.get("GPU-bbbb"), Some(&(8192 * MIB)));
        assert_eq!(m.len(), 2, "malformed entries dropped");
    }
}
