//! Dynamic shared-library loader (`dlopen`/`dlsym`/`dlclose`), lifetime-bound `Symbol<'lib>`,
//! and `ForkEpochStamp`.
//!
//! This module is one of the strictly whitelisted `unsafe` firewall files in AxiomDL.

use metml_core::{AxiomError, AxiomResult};
use core::ffi::{c_char, c_int, c_void, CStr};
use core::marker::PhantomData;
use core::ptr::NonNull;
use std::ffi::CString;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

static FORK_GENERATION: AtomicU64 = AtomicU64::new(1);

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
        let gen = FORK_GENERATION.load(Ordering::Acquire);
        let mixed = ((pid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ gen.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        Self { pid, epoch: mixed }
    }

    /// Explicitly bump the process fork generation (e.g. from a child-side fork hook or test).
    #[inline]
    pub fn advance_generation() -> u64 {
        FORK_GENERATION.fetch_add(1, Ordering::AcqRel) + 1
    }

    #[inline]
    pub fn verify_current(self) -> AxiomResult<()> {
        let cur = Self::current();
        if cur.pid == self.pid && cur.epoch == self.epoch {
            Ok(())
        } else {
            Err(AxiomError::PalError(format!(
                "fork/generation mismatch: context created in (pid={}, epoch={:#x}) cannot be reused in (pid={}, epoch={:#x})",
                self.pid, self.epoch, cur.pid, cur.epoch
            )))
        }
    }
}

/// Lifetime-bound symbol handle tying a resolved C symbol address to its parent `DynamicLibrary`.
///
/// Prevents use-after-`dlclose` at compile time via `PhantomData<&'lib DynamicLibrary>` and keeps
/// raw function-pointer extraction `unsafe`.
#[derive(Debug, Clone, Copy)]
pub struct Symbol<'lib> {
    ptr: NonNull<c_void>,
    _marker: PhantomData<&'lib DynamicLibrary>,
}

impl<'lib> Symbol<'lib> {
    /// Non-zero numeric symbol address (for safe diagnostics and non-null verification).
    #[inline]
    pub fn addr(self) -> usize {
        self.ptr.as_ptr() as usize
    }

    /// Extract the raw C symbol pointer for `transmute` inside an `unsafe` driver firewall.
    ///
    /// # Safety
    /// The caller must ensure the pointer is transmuted only to the exact C ABI signature exported
    /// by the target library and never copied into a longer lifetime than `'lib`.
    #[inline]
    pub unsafe fn as_raw_ptr(self) -> *mut c_void {
        self.ptr.as_ptr()
    }
}

#[cfg(unix)]
mod os_dl {
    use super::*;

    /// Serializes `dlopen`/`dlsym`/`dlclose` + `dlerror()` calls because POSIX `dlerror()` may
    /// share a non-thread-safe buffer across threads on non-glibc Unix targets.
    pub static DL_LOCK: Mutex<()> = Mutex::new(());

    #[cfg(target_vendor = "apple")]
    pub const RTLD_NOW: c_int = 0x2;
    #[cfg(target_vendor = "apple")]
    pub const RTLD_LOCAL: c_int = 0x4;

    #[cfg(not(target_vendor = "apple"))]
    pub const RTLD_NOW: c_int = 0x2;
    #[cfg(not(target_vendor = "apple"))]
    pub const RTLD_LOCAL: c_int = 0x0;

    extern "C" {
        pub fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        pub fn dlclose(handle: *mut c_void) -> c_int;
        pub fn dlerror() -> *const c_char;
    }

    /// Must be called while holding `DL_LOCK`.
    pub unsafe fn clear_error() {
        let _ = unsafe { dlerror() };
    }

    /// Must be called while holding `DL_LOCK`.
    pub unsafe fn take_error() -> Option<String> {
        let ptr = unsafe { dlerror() };
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned())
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

// Handles returned by dlopen are process-wide and synchronized through `os_dl::DL_LOCK`.
#[cfg(unix)]
unsafe impl Send for DynamicLibrary {}
#[cfg(unix)]
unsafe impl Sync for DynamicLibrary {}

impl DynamicLibrary {
    /// Attempt to dynamically load a shared library by filename or path.
    pub fn open(name: &str) -> AxiomResult<Self> {
        if name.is_empty() {
            return Err(AxiomError::PalError("library name must not be empty".to_string()));
        }
        #[cfg(unix)]
        {
            let cname = CString::new(name)
                .map_err(|e| AxiomError::PalError(format!("invalid library name '{name}': {e}")))?;
            let _guard = os_dl::DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let (raw, err_msg) = unsafe {
                os_dl::clear_error();
                let h = os_dl::dlopen(cname.as_ptr(), os_dl::RTLD_NOW | os_dl::RTLD_LOCAL);
                let err = if h.is_null() {
                    os_dl::take_error().unwrap_or_else(|| "unknown dlopen failure".to_string())
                } else {
                    String::new()
                };
                (h, err)
            };
            match NonNull::new(raw) {
                Some(handle) => Ok(Self {
                    name: name.to_string(),
                    handle,
                    fork_stamp: ForkEpochStamp::current(),
                }),
                None => Err(AxiomError::PalError(format!(
                    "dlopen('{name}') failed: {err_msg}"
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
                    match Self::open(s) {
                        Ok(lib) => return Ok(lib),
                        Err(AxiomError::PalError(msg)) => last_err = msg,
                        Err(other) => return Err(other),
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

    /// Look up a lifetime-bound C symbol handle, enforcing fork-epoch safety and POSIX `dlerror` protocol.
    pub fn raw_symbol<'lib>(&'lib self, symbol: &str) -> AxiomResult<Symbol<'lib>> {
        self.fork_stamp.verify_current()?;
        if symbol.is_empty() {
            return Err(AxiomError::PalError("symbol name must not be empty".to_string()));
        }
        #[cfg(unix)]
        {
            let csym = CString::new(symbol)
                .map_err(|e| AxiomError::PalError(format!("invalid symbol '{symbol}': {e}")))?;
            let _guard = os_dl::DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let (ptr, dl_err) = unsafe {
                os_dl::clear_error();
                let p = os_dl::dlsym(self.handle.as_ptr(), csym.as_ptr());
                let e = os_dl::take_error();
                (p, e)
            };
            if let Some(err) = dl_err {
                return Err(AxiomError::PalError(format!(
                    "dlsym('{symbol}') in '{}' failed: {err}",
                    self.name
                )));
            }
            let non_null = NonNull::new(ptr).ok_or_else(|| {
                AxiomError::PalError(format!(
                    "dlsym('{symbol}') in '{}' resolved to NULL address",
                    self.name
                ))
            })?;
            Ok(Symbol {
                ptr: non_null,
                _marker: PhantomData,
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
            let _guard = os_dl::DL_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            unsafe {
                let _ = os_dl::dlclose(self.handle.as_ptr());
            }
        }
    }
}

#[cfg(test)]
static DLOPEN_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dlopen_can_load_standard_libm_and_resolve_sqrt() {
        let _lock = DLOPEN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(target_os = "linux")]
        {
            let policy = LibrarySearchPolicy::from_names(&["libm.so.6", "libm.so"]);
            let lib =
                DynamicLibrary::open_policy(&policy).expect("libm.so.6 should load on Linux");
            let sym = lib.raw_symbol("sqrt").expect("sqrt symbol should resolve");
            assert_ne!(sym.addr(), 0);
            assert!(lib.raw_symbol("nonexistent_axiom_sym_xyz").is_err());
            assert!(lib.raw_symbol("").is_err());
        }
    }

    #[test]
    fn dlopen_missing_or_invalid_library_returns_clean_pal_error() {
        let _lock = DLOPEN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        assert!(matches!(
            DynamicLibrary::open("libnonexistent_axiom_accel_999.so"),
            Err(AxiomError::PalError(_))
        ));
        assert!(matches!(
            DynamicLibrary::open(""),
            Err(AxiomError::PalError(_))
        ));
        assert!(matches!(
            DynamicLibrary::open("bad\0name.so"),
            Err(AxiomError::PalError(_))
        ));
    }

    #[test]
    fn fork_epoch_advance_invalidates_older_stamp() {
        let _lock = DLOPEN_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let old = ForkEpochStamp::current();
        assert!(old.verify_current().is_ok());
        let _ = ForkEpochStamp::advance_generation();
        assert!(old.verify_current().is_err());
        let fresh = ForkEpochStamp::current();
        assert!(fresh.verify_current().is_ok());
    }
}
