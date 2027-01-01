//! Live zero-SDK dynamic accelerator driver bridges (Vulkan & CUDA/NVRTC) via `axiom-pal`.
//!
//! Strictly whitelisted `unsafe` firewall file inside `axiom-hal`.

use axiom_pal::{DynamicLibrary, LibrarySearchPolicy};
use core::ffi::c_int;

/// Live Vulkan driver telemetry obtained via `dlopen("libvulkan.so.1")` + `vkEnumerateInstanceVersion`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanRuntimeInfo {
    pub library_name: String,
    pub api_major: u32,
    pub api_minor: u32,
    pub api_patch: u32,
}

/// Live CUDA + NVRTC driver telemetry obtained via `dlopen("libcuda.so.1")` + `cuDriverGetVersion`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CudaRuntimeInfo {
    pub driver_library: String,
    pub driver_version: i32,
    pub device_count: i32,
    pub nvrtc_version: Option<(i32, i32)>,
}

/// Probe and invoke live Vulkan C-ABI version query without any link-time Vulkan SDK dependency.
pub fn probe_vulkan_live() -> Option<VulkanRuntimeInfo> {
    let policy = LibrarySearchPolicy::from_names(&["libvulkan.so.1", "libvulkan.so", "vulkan-1.dll"]);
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
            return Some(VulkanRuntimeInfo {
                library_name,
                api_major,
                api_minor,
                api_patch,
            });
        }
    }

    // Fallback for Vulkan 1.0 loaders that only export vkCreateInstance
    if lib.raw_symbol("vkCreateInstance").is_ok() {
        return Some(VulkanRuntimeInfo {
            library_name,
            api_major: 1,
            api_minor: 0,
            api_patch: 0,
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
        let _vk = probe_vulkan_live();
        let _cu = probe_cuda_live();
    }
}
