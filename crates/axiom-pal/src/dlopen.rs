//! Dynamic shared-library loader (`dlopen`/`dlsym`/`dlclose`) and `ForkEpochStamp`.
//!
//! This module is one of the strictly whitelisted `unsafe` firewall files in AxiomDL.

use axiom_core::{AxiomError, AxiomResult};
use core::ffi::{c_char, c_int, c_void, CStr};
use core::ptr::NonNull;
use std::ffi::CString;
use std::path::PathBuf;

/// Search policy for OS-agnostic accelerator driver discovery (CUDA, ROCm, Vulkan, Metal).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LibrarySearchPolicy {
    pub candidate_names: Vec<String>,
    pub extra_search_dirs: Vec<PathBuf>,
}

impl LibrarySearchPolicy {
    pub fn from_names(names: &[&str]) -> Self {
        Self {
            candidate_names: names.iter().map(|s| (*s).to_string()).collect(),
            extra_search_dirs: Vec::new(),
        }
    }

    pub fn with_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.extra_search_dirs.push(dir.into());
        self
    }
}

/// Process-lifetime fork epoch stamp `(pid, generation)` guarding GPU contexts across `fork()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ForkEpochStamp {
    pub pid: u32,
    pub epoch: u64,
}

impl ForkEpochStamp {
    #[inline]
    pub fn current() -> Self {
        let pid = std::process::id();
        Self {
            pid,
            epoch: (pid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        }
    }

    #[inline]
    pub fn verify_current(self) -> AxiomResult<()> {
        let cur = Self::current();
        if cur.pid == self.pid && cur.epoch == self.epoch {
            Ok(())
        } else {
            Err(AxiomError::PalError(format!(
                "fork detected: context created in pid {} cannot be reused in pid {}",
                self.pid, cur.pid
            )))
        }
    }
}

#[cfg(unix)]
mod os_dl {
    use super::*;

    pub const RTLD_NOW: c_int = 0x2;
    pub const RTLD_LOCAL: c_int = 0x0;

    extern "C" {
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
        pub fn dlerror() -> *const c_char;
    }

    pub fn last_error() -> String {
        unsafe {
            let ptr = dlerror();
            if ptr.is_null() {
                "unknown dlerror".to_string()
            } else {
                CStr::from_ptr(ptr).to_string_lossy().into_owned()
            }
        }
    }
}

/// RAII handle to a dynamically loaded OS shared library (`.so`, `.dylib`, `.dll`).
#[derive(Debug)]
pub struct DynamicLibrary {
    name: String,
    #[cfg(unix)]
    handle: NonNull<c_void>,
    fork_stamp: ForkEpochStamp,
}

// Handles returned by dlopen are process-wide and safe to share once initialized.
#[cfg(unix)]
unsafe impl Send for DynamicLibrary {}
#[cfg(unix)]
unsafe impl Sync for DynamicLibrary {}

impl DynamicLibrary {
    /// Attempt to dynamically load a shared library by filename or path.
    pub fn open(name: &str) -> AxiomResult<Self> {
        #[cfg(unix)]
        {
            let cname = CString::new(name)
                .map_err(|e| AxiomError::PalError(format!("invalid library name '{name}': {e}")))?;
            let raw = unsafe { os_dl::dlopen(cname.as_ptr(), os_dl::RTLD_NOW | os_dl::RTLD_LOCAL) };
            match NonNull::new(raw) {
                Some(handle) => Ok(Self {
                    name: name.to_string(),
                    handle,
                    fork_stamp: ForkEpochStamp::current(),
                }),
                None => Err(AxiomError::PalError(format!(
                    "dlopen('{name}') failed: {}",
                    os_dl::last_error()
                ))),
            }
        }
        #[cfg(not(unix))]
        {
            Err(AxiomError::PalError(format!(
                "dynamic loading for '{name}' is not wired on this target OS"
            )))
        }
    }

    /// Try each candidate in a `LibrarySearchPolicy`, returning the first loaded library.
    pub fn open_policy(policy: &LibrarySearchPolicy) -> AxiomResult<Self> {
        let mut last_err = String::new();
        for name in &policy.candidate_names {
            match Self::open(name) {
                Ok(lib) => return Ok(lib),
                Err(AxiomError::PalError(msg)) => last_err = msg,
                Err(other) => return Err(other),
            }
            for dir in &policy.extra_search_dirs {
                let full = dir.join(name);
                if let Some(s) = full.to_str() {
                    if let Ok(lib) = Self::open(s) {
                        return Ok(lib);
                    }
                }
            }
        }
        Err(AxiomError::PalError(format!(
            "no candidate library matched {:?} (last error: {last_err})",
            policy.candidate_names
        )))
    }

    /// Library name that succeeded.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Look up a raw C symbol address, enforcing fork-epoch safety.
    pub fn raw_symbol(&self, symbol: &str) -> AxiomResult<NonNull<c_void>> {
        self.fork_stamp.verify_current()?;
        #[cfg(unix)]
        {
            let csym = CString::new(symbol)
                .map_err(|e| AxiomError::PalError(format!("invalid symbol '{symbol}': {e}")))?;
            let ptr = unsafe { os_dl::dlsym(self.handle.as_ptr(), csym.as_ptr()) };
            NonNull::new(ptr).ok_or_else(|| {
                AxiomError::PalError(format!(
                    "dlsym('{symbol}') in '{}' failed: {}",
                    self.name,
                    os_dl::last_error()
                ))
            })
        }
        #[cfg(not(unix))]
        {
            let _ = symbol;
            Err(AxiomError::PalError("unsupported OS for dlsym".to_string()))
        }
    }
}

#[cfg(unix)]
impl Drop for DynamicLibrary {
    fn drop(&mut self) {
        if self.fork_stamp.verify_current().is_ok() {
            unsafe {
                let _ = os_dl::dlclose(self.handle.as_ptr());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlopen_can_load_standard_libm_and_resolve_sqrt() {
        #[cfg(target_os = "linux")]
        {
            let policy = LibrarySearchPolicy::from_names(&["libm.so.6", "libm.so"]);
            let lib = DynamicLibrary::open_policy(&policy).expect("libm.so.6 should load on Linux");
            let sym = lib.raw_symbol("sqrt").expect("sqrt symbol should resolve");
            assert_ne!(sym.as_ptr() as usize, 0);
        }
    }

    #[test]
    fn dlopen_missing_library_returns_clean_pal_error() {
        let res = DynamicLibrary::open("libnonexistent_axiom_accel_999.so");
        assert!(matches!(res, Err(AxiomError::PalError(_))));
    }
}
