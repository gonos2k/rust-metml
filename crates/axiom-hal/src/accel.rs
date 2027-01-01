//! Live zero-SDK dynamic accelerator driver bridges (Vulkan & CUDA/NVRTC) via `axiom-pal`.
//!
//! Strictly whitelisted `unsafe` firewall file inside `axiom-hal`.

use axiom_pal::{DynamicLibrary, LibrarySearchPolicy};
use core::ffi::{c_char, c_int, c_void};

const VK_STRUCTURE_TYPE_APPLICATION_INFO: i32 = 0;
const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: i32 = 1;
const VK_QUEUE_COMPUTE_BIT: u32 = 0x0000_0002;

/// Metadata for a live Vulkan physical device discovered via headless `VkInstance` enumeration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanPhysicalDeviceInfo {
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: String,
    pub compute_queue_families: u32,
    pub total_compute_queues: u32,
}

/// Live Vulkan driver telemetry obtained via `dlopen("libvulkan.so.1")` + headless instance probe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanRuntimeInfo {
    pub library_name: String,
    pub api_major: u32,
    pub api_minor: u32,
    pub api_patch: u32,
    pub physical_devices: Vec<VulkanPhysicalDeviceInfo>,
}

/// Live CUDA + NVRTC driver telemetry obtained via `dlopen("libcuda.so.1")` + `cuDriverGetVersion`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaRuntimeInfo {
    pub driver_library: String,
    pub driver_version: i32,
    pub device_count: i32,
    pub nvrtc_version: Option<(i32, i32)>,
}

#[repr(C)]
struct VkApplicationInfo {
    s_type: i32,
    p_next: *const c_void,
    p_application_name: *const c_char,
    application_version: u32,
    p_engine_name: *const c_char,
    engine_version: u32,
    api_version: u32,
}

#[repr(C)]
struct VkInstanceCreateInfo {
    s_type: i32,
    p_next: *const c_void,
    flags: u32,
    p_application_info: *const VkApplicationInfo,
    enabled_layer_count: u32,
    pp_enabled_layer_names: *const *const c_char,
    enabled_extension_count: u32,
    pp_enabled_extension_names: *const *const c_char,
}

/// Prefix of `VkPhysicalDeviceProperties` padded safely beyond `VkPhysicalDeviceLimits` (~824 B).
#[repr(C, align(8))]
struct VkPhysicalDevicePropertiesBuf {
    api_version: u32,
    driver_version: u32,
    vendor_id: u32,
    device_id: u32,
    device_type: u32,
    device_name: [u8; 256],
    pipeline_cache_uuid: [u8; 16],
    _limits_and_sparse_pad: [u64; 128],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct VkQueueFamilyProperties {
    queue_flags: u32,
    queue_count: u32,
    timestamp_valid_bits: u32,
    min_image_granularity: [u32; 3],
}

fn vk_device_type_label(code: u32) -> &'static str {
    match code {
        1 => "IntegratedGPU",
        2 => "DiscreteGPU",
        3 => "VirtualGPU",
        4 => "CPU/Lavapipe",
        _ => "Other",
    }
}

/// Enumerate physical devices & Vulkan compute queues using a short-lived headless `VkInstance`.
fn enumerate_vulkan_physical_devices(lib: &DynamicLibrary) -> Vec<VulkanPhysicalDeviceInfo> {
    type FnCreateInstance =
        unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut *mut c_void) -> c_int;
    type FnGetInstanceProcAddr =
        unsafe extern "C" fn(*mut c_void, *const c_char) -> *const c_void;
    type FnDestroyInstance = unsafe extern "C" fn(*mut c_void, *const c_void);
    type FnEnumPhys = unsafe extern "C" fn(*mut c_void, *mut u32, *mut *mut c_void) -> c_int;
    type FnGetProps = unsafe extern "C" fn(*mut c_void, *mut VkPhysicalDevicePropertiesBuf);
    type FnGetQueues = unsafe extern "C" fn(*mut c_void, *mut u32, *mut VkQueueFamilyProperties);

    let Ok(sym_create) = lib.raw_symbol("vkCreateInstance") else {
        return Vec::new();
    };
    let create_instance: FnCreateInstance = unsafe { core::mem::transmute(sym_create.as_ptr()) };
    let get_proc: Option<FnGetInstanceProcAddr> = lib
        .raw_symbol("vkGetInstanceProcAddr")
        .ok()
        .map(|s| unsafe { core::mem::transmute(s.as_ptr()) });

    let app_info = VkApplicationInfo {
        s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
        p_next: core::ptr::null(),
        p_application_name: c"rust-metml".as_ptr(),
        application_version: 1,
        p_engine_name: c"AxiomDL".as_ptr(),
        engine_version: 3,
        api_version: (1 << 22), // Vulkan 1.0 baseline for maximal ICD compatibility
    };
    let create_info = VkInstanceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        p_next: core::ptr::null(),
        flags: 0,
        p_application_info: &app_info,
        enabled_layer_count: 0,
        pp_enabled_layer_names: core::ptr::null(),
        enabled_extension_count: 0,
        pp_enabled_extension_names: core::ptr::null(),
    };

    let mut instance: *mut c_void = core::ptr::null_mut();
    let rc = unsafe { create_instance(&create_info, core::ptr::null(), &mut instance) };
    if rc != 0 || instance.is_null() {
        return Vec::new();
    }

    let resolve = |c_name: &core::ffi::CStr, str_name: &str| -> Option<*const c_void> {
        if let Some(gp) = get_proc {
            let p = unsafe { gp(instance, c_name.as_ptr()) };
            if !p.is_null() {
                return Some(p);
            }
        }
        lib.raw_symbol(str_name)
            .ok()
            .map(|s| s.as_ptr() as *const c_void)
    };

    let mut out = Vec::new();
    if let (Some(p_enum), Some(p_props), Some(p_queues)) = (
        resolve(c"vkEnumeratePhysicalDevices", "vkEnumeratePhysicalDevices"),
        resolve(
            c"vkGetPhysicalDeviceProperties",
            "vkGetPhysicalDeviceProperties",
        ),
        resolve(
            c"vkGetPhysicalDeviceQueueFamilyProperties",
            "vkGetPhysicalDeviceQueueFamilyProperties",
        ),
    ) {
        let enum_phys: FnEnumPhys = unsafe { core::mem::transmute(p_enum) };
        let get_props: FnGetProps = unsafe { core::mem::transmute(p_props) };
        let get_queues: FnGetQueues = unsafe { core::mem::transmute(p_queues) };

        let mut count: u32 = 0;
        if unsafe { enum_phys(instance, &mut count, core::ptr::null_mut()) } == 0 && count > 0 {
            let capped = (count as usize).min(16);
            let mut handles = vec![core::ptr::null_mut(); capped];
            let mut actual = capped as u32;
            let enum_rc = unsafe { enum_phys(instance, &mut actual, handles.as_mut_ptr()) };
            // 0 = VK_SUCCESS, 5 = VK_INCOMPLETE (when capped < count)
            if enum_rc == 0 || enum_rc == 5 {
                for &phys in &handles[..(actual as usize)] {
                    if phys.is_null() {
                        continue;
                    }
                    let mut prop_buf = VkPhysicalDevicePropertiesBuf {
                        api_version: 0,
                        driver_version: 0,
                        vendor_id: 0,
                        device_id: 0,
                        device_type: 0,
                        device_name: [0u8; 256],
                        pipeline_cache_uuid: [0u8; 16],
                        _limits_and_sparse_pad: [0u64; 128],
                    };
                    unsafe { get_props(phys, &mut prop_buf) };
                    let nul_pos = prop_buf
                        .device_name
                        .iter()
                        .position(|&b| b == 0)
                        .unwrap_or(prop_buf.device_name.len());
                    let device_name =
                        String::from_utf8_lossy(&prop_buf.device_name[..nul_pos]).into_owned();

                    let mut qf_count: u32 = 0;
                    unsafe { get_queues(phys, &mut qf_count, core::ptr::null_mut()) };
                    let mut compute_families = 0u32;
                    let mut compute_queues = 0u32;
                    if qf_count > 0 {
                        let q_cap = (qf_count as usize).min(32);
                        let mut qfs = vec![VkQueueFamilyProperties::default(); q_cap];
                        let mut q_actual = q_cap as u32;
                        unsafe { get_queues(phys, &mut q_actual, qfs.as_mut_ptr()) };
                        for qf in &qfs[..(q_actual as usize)] {
                            if (qf.queue_flags & VK_QUEUE_COMPUTE_BIT) != 0 {
                                compute_families += 1;
                                compute_queues += qf.queue_count;
                            }
                        }
                    }

                    out.push(VulkanPhysicalDeviceInfo {
                        device_name,
                        vendor_id: prop_buf.vendor_id,
                        device_id: prop_buf.device_id,
                        device_type: vk_device_type_label(prop_buf.device_type).to_string(),
                        compute_queue_families: compute_families,
                        total_compute_queues: compute_queues,
                    });
                }
            }
        }
    }

    if let Some(p_destroy) = resolve(c"vkDestroyInstance", "vkDestroyInstance") {
        let destroy_fn: FnDestroyInstance = unsafe { core::mem::transmute(p_destroy) };
        unsafe { destroy_fn(instance, core::ptr::null()) };
    }

    out
}

/// Probe and invoke live Vulkan C-ABI version + physical compute device enumeration without any Vulkan SDK dependency.
pub fn probe_vulkan_live() -> Option<VulkanRuntimeInfo> {
    let policy =
        LibrarySearchPolicy::from_names(&["libvulkan.so.1", "libvulkan.so", "vulkan-1.dll"]);
    let lib = DynamicLibrary::open_policy(&policy).ok()?;
    let library_name = lib.name().to_string();

    // Vulkan 1.1+ exports `vkEnumerateInstanceVersion(uint32_t* pApiVersion) -> VkResult`
    if let Ok(sym) = lib.raw_symbol("vkEnumerateInstanceVersion") {
        type FnEnumVer = unsafe extern "C" fn(*mut u32) -> c_int;
        let func: FnEnumVer = unsafe { core::mem::transmute(sym.as_ptr()) };
        let mut raw_ver: u32 = 0;
        let rc = unsafe { func(&mut raw_ver as *mut u32) };
        if rc == 0 && raw_ver != 0 {
            let api_major = (raw_ver >> 22) & 0x7F;
            let api_minor = (raw_ver >> 12) & 0x3FF;
            let api_patch = raw_ver & 0xFFF;
            let physical_devices = enumerate_vulkan_physical_devices(&lib);
            return Some(VulkanRuntimeInfo {
                library_name,
                api_major,
                api_minor,
                api_patch,
                physical_devices,
            });
        }
    }

    // Fallback for Vulkan 1.0 loaders that only export vkCreateInstance
    if lib.raw_symbol("vkCreateInstance").is_ok() {
        let physical_devices = enumerate_vulkan_physical_devices(&lib);
        return Some(VulkanRuntimeInfo {
            library_name,
            api_major: 1,
            api_minor: 0,
            api_patch: 0,
            physical_devices,
        });
    }
    None
}

/// Probe and invoke live CUDA Driver & NVRTC version APIs without link-time CUDA Toolkit dependency.
pub fn probe_cuda_live() -> Option<CudaRuntimeInfo> {
    let policy = LibrarySearchPolicy::from_names(&["libcuda.so.1", "libcuda.so", "nvcuda.dll"]);
    let lib = DynamicLibrary::open_policy(&policy).ok()?;
    let driver_library = lib.name().to_string();

    type FnCuInit = unsafe extern "C" fn(u32) -> c_int;
    type FnCuIntOut = unsafe extern "C" fn(*mut c_int) -> c_int;

    let cu_init: FnCuInit = unsafe { core::mem::transmute(lib.raw_symbol("cuInit").ok()?.as_ptr()) };
    if unsafe { cu_init(0) } != 0 {
        return None;
    }

    let mut driver_version: c_int = 0;
    if let Ok(sym) = lib.raw_symbol("cuDriverGetVersion") {
        let f: FnCuIntOut = unsafe { core::mem::transmute(sym.as_ptr()) };
        let _ = unsafe { f(&mut driver_version as *mut c_int) };
    }

    let mut device_count: c_int = 0;
    if let Ok(sym) = lib.raw_symbol("cuDeviceGetCount") {
        let f: FnCuIntOut = unsafe { core::mem::transmute(sym.as_ptr()) };
        let _ = unsafe { f(&mut device_count as *mut c_int) };
    }

    let nvrtc_policy =
        LibrarySearchPolicy::from_names(&["libnvrtc.so.12", "libnvrtc.so.11.2", "libnvrtc.so"]);
    let nvrtc_version = DynamicLibrary::open_policy(&nvrtc_policy).ok().and_then(|nlib| {
        type FnNvrtcVer = unsafe extern "C" fn(*mut c_int, *mut c_int) -> c_int;
        let sym = nlib.raw_symbol("nvrtcVersion").ok()?;
        let f: FnNvrtcVer = unsafe { core::mem::transmute(sym.as_ptr()) };
        let (mut maj, mut min) = (0, 0);
        if unsafe { f(&mut maj, &mut min) } == 0 {
            Some((maj, min))
        } else {
            None
        }
    });

    Some(CudaRuntimeInfo {
        driver_library,
        driver_version,
        device_count,
        nvrtc_version,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_driver_probes_execute_safely_on_any_host() {
        if let Some(vk) = probe_vulkan_live() {
            assert!(vk.api_major >= 1);
            for dev in &vk.physical_devices {
                assert!(!dev.device_name.is_empty());
            }
        }
        let _cu = probe_cuda_live();
    }
}
