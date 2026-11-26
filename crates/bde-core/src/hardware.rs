//! Local inventory. Presence in an inventory does not establish compute usability.
use serde::Serialize;
use std::{env, path::Path, thread};
use sysinfo::{Disks, System};

#[derive(Debug, Serialize)]
pub struct Gpu {
    pub id: String,
    pub vendor_id: Option<String>,
    pub device_id: Option<String>,
    pub dedicated_memory_bytes: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct Inventory {
    pub cpu_architecture: &'static str,
    pub available_threads: Option<usize>,
    pub total_memory_bytes: Option<u64>,
    pub available_memory_bytes: Option<u64>,
    pub storage_available_bytes: Option<u64>,
    pub gpu_inventory_source: Option<&'static str>,
    pub detected_gpus: Vec<Gpu>,
    pub verified_compute_devices: Vec<String>,
}

pub fn discover(storage_path: &Path) -> Inventory {
    let mut system = System::new();
    system.refresh_memory();
    let disks = Disks::new_with_refreshed_list();
    let absolute_path = std::path::absolute(storage_path).ok();
    let storage_available_bytes = absolute_path.as_ref().and_then(|path| {
        let existing = path
            .ancestors()
            .find_map(|ancestor| ancestor.canonicalize().ok())?;
        disks
            .list()
            .iter()
            .filter(|disk| existing.starts_with(disk.mount_point()))
            .max_by_key(|disk| disk.mount_point().components().count())
            .map(|disk| disk.available_space())
    });
    let (gpu_inventory_source, detected_gpus) = gpus();
    let memory_supported = system.total_memory() > 0;
    Inventory {
        cpu_architecture: env::consts::ARCH,
        available_threads: thread::available_parallelism().ok().map(usize::from),
        total_memory_bytes: memory_supported.then(|| system.total_memory()),
        available_memory_bytes: memory_supported.then(|| system.available_memory()),
        storage_available_bytes,
        gpu_inventory_source,
        detected_gpus,
        verified_compute_devices: Vec::new(),
    }
}

#[cfg(target_os = "linux")]
fn gpus() -> (Option<&'static str>, Vec<Gpu>) {
    use std::fs;
    let Ok(devices) = fs::read_dir("/sys/bus/pci/devices") else {
        return (None, Vec::new());
    };
    let mut detected = Vec::new();
    for entry in devices.flatten() {
        let path = entry.path();
        let read = |name| {
            fs::read_to_string(path.join(name))
                .ok()
                .map(|value| value.trim().to_owned())
        };
        if !read("class").is_some_and(|class| class.starts_with("0x03")) {
            continue;
        }
        detected.push(Gpu {
            id: entry.file_name().to_string_lossy().into_owned(),
            vendor_id: read("vendor"),
            device_id: read("device"),
            dedicated_memory_bytes: read("mem_info_vram_total")
                .and_then(|value| value.parse().ok()),
        });
    }
    detected.sort_by(|left, right| left.id.cmp(&right.id));
    (Some("linux_pci_sysfs"), detected)
}

#[cfg(not(target_os = "linux"))]
fn gpus() -> (Option<&'static str>, Vec<Gpu>) {
    (None, Vec::new())
}
