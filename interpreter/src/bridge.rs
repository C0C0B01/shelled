//! Bridge between interpreted plugin code and the (signed, native) host.
//! Undefined symbols resolve to sentinel guest addresses (PC-hit dispatch
//! to host callbacks), real native addresses, Rust guest-libc, or null.

use std::collections::HashMap;
use std::ffi::CString;

use crate::memory::{to_guest, BRIDGE_OFFSET, NULL_SENTINEL_OFFSET};

/// Zero-copy view of the guest register file passed to host callbacks.
/// The pointers reference the interpreter's live state; callbacks mutate
/// guest registers/FP registers in place instead of copying the whole
/// register file out and back.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GuestRegs {
    /// Pointer to x0..x30 (31 u64s).
    pub x: *mut u64,
    /// Pointer to q0..q31 as 64 little-endian u64 halves.
    pub v: *mut u64,
    pub sp: *mut u64,
    pub pc: *mut u64,
    pub nzcv: *mut u32,
    pub _pad: u32,
}

unsafe impl Send for GuestRegs {}

impl GuestRegs {
    #[inline]
    pub unsafe fn x_val(&self, idx: usize) -> u64 {
        *self.x.add(idx)
    }
    #[inline]
    pub unsafe fn x_set(&mut self, idx: usize, val: u64) {
        *self.x.add(idx) = val;
    }
    #[inline]
    pub unsafe fn v_val(&self, reg: usize, half: usize) -> u64 {
        *self.v.add(reg * 2 + half)
    }
    #[inline]
    pub unsafe fn v_set(&mut self, reg: usize, half: usize, val: u64) {
        *self.v.add(reg * 2 + half) = val;
    }
}

pub type HostBridgeFn =
    extern "C" fn(ctx: *mut core::ffi::c_void, interp: *mut core::ffi::c_void, name: *const u8, regs: *mut GuestRegs) -> u64;
pub type HostLogFn = extern "C" fn(ctx: *mut core::ffi::c_void, ptr: *const u8, len: usize);
pub type HostClassResolverFn =
    extern "C" fn(ctx: *mut core::ffi::c_void, name: *const u8) -> u64;
pub type HostObjectClassFn = extern "C" fn(obj: u64) -> u64;

#[derive(Clone, Copy)]
pub enum BridgeKind {
    RustLibc,
    HostCallback { cb: HostBridgeFn, ctx: *mut core::ffi::c_void },
    NativeAddr(u64),
    Null,
}

unsafe impl Send for BridgeKind {}

pub struct SentinelEntry {
    pub name: String,
    pub cname: CString,
    pub kind: BridgeKind,
    /// True for `objc_msgSend` so the interpreter can try its guest-method
    /// inline cache before crossing the C bridge.
    pub fast_msg_send: bool,
    /// True when calling this bridge entry can change Objective-C method
    /// dispatch (swizzles / method additions), requiring cache invalidation.
    pub mutates_objc: bool,
    /// True for `objc_storeStrong`, which has a dedicated interpreter fast path.
    pub fast_store_strong: bool,
    /// True for `dispatch_once`, allowing a cached completed-predicate check.
    pub fast_dispatch_once: bool,
}

pub struct BridgeTable {
    by_name: HashMap<String, BridgeKind>,
    sentinel_by_name: HashMap<String, usize>,
    sentinels: Vec<SentinelEntry>,
    /// Direct name -> (callback, ctx, stable C name pointer) index.
    callbacks: HashMap<String, (HostBridgeFn, *mut core::ffi::c_void, *const u8)>,
    orig_hooks: Vec<u64>,
    /// Sorted (address, argc) for integer/pointer-only native symbols.
    gp_native: Vec<(u64, u8)>,
    gp_epoch: u32,
    /// Optional host helper returning `object_getClass(obj)` for the
    /// interpreter's guest-method objc_msgSend cache.
    pub host_object_class: Option<HostObjectClassFn>,
}

pub const FIRST_SENTINEL: usize = BRIDGE_OFFSET + 0x10;

impl BridgeTable {
    pub fn new() -> Self {
        BridgeTable {
            by_name: HashMap::new(),
            sentinel_by_name: HashMap::new(),
            sentinels: Vec::new(),
            callbacks: HashMap::new(),
            orig_hooks: Vec::new(),
            gp_native: Vec::new(),
            gp_epoch: 1,
            host_object_class: None,
        }
    }

    pub fn register(&mut self, name: &str, kind: BridgeKind) -> u64 {
        let key = normalize(name);
        let addr = match kind {
            BridgeKind::NativeAddr(a) => a,
            BridgeKind::Null => to_guest(NULL_SENTINEL_OFFSET),
            _ => {
                if let Some(&idx) = self.sentinel_by_name.get(&key) {
                    self.sentinels[idx].kind = kind;
                    self.sentinels[idx].fast_msg_send = key == "objc_msgSend";
                    self.sentinels[idx].mutates_objc = matches!(
                        key.as_str(),
                        "method_setImplementation"
                            | "method_exchangeImplementations"
                            | "class_replaceMethod"
                            | "class_addMethod"
                            | "LBHookMessage"
                            | "MSHookMessageEx"
                            | "shelled_internal_objc_class_add_method"
                            | "shelled_internal_objc_class_add_methods_batch"
                            | "shelled_internal_objc_register_class_batch"
                    );
                    self.sentinels[idx].fast_store_strong = key == "objc_storeStrong";
                    self.sentinels[idx].fast_dispatch_once = key == "dispatch_once";
                    if let BridgeKind::HostCallback { cb, ctx } = kind {
                        let cname_ptr = self.sentinels[idx].cname.as_ptr() as *const u8;
                        self.callbacks.insert(key.clone(), (cb, ctx, cname_ptr));
                    } else {
                        self.callbacks.remove(&key);
                    }
                    let off = FIRST_SENTINEL + idx * 16;
                    self.by_name.insert(key, kind);
                    return to_guest(off);
                }
                let idx = self.sentinels.len();
                let cname = CString::new(key.as_str()).unwrap_or_else(|_| CString::new("").unwrap());
                let fast_msg_send = key == "objc_msgSend";
                let mutates_objc = matches!(
                    key.as_str(),
                    "method_setImplementation"
                        | "method_exchangeImplementations"
                        | "class_replaceMethod"
                        | "class_addMethod"
                        | "LBHookMessage"
                        | "MSHookMessageEx"
                        | "shelled_internal_objc_class_add_method"
                        | "shelled_internal_objc_class_add_methods_batch"
                        | "shelled_internal_objc_register_class_batch"
                );
                self.sentinels.push(SentinelEntry {
                    name: key.clone(),
                    cname,
                    kind,
                    fast_msg_send,
                    mutates_objc,
                    fast_store_strong: key == "objc_storeStrong",
                    fast_dispatch_once: key == "dispatch_once",
                });
                self.sentinel_by_name.insert(key.clone(), idx);
                if let BridgeKind::HostCallback { cb, ctx } = kind {
                    let cname_ptr = self.sentinels[idx].cname.as_ptr() as *const u8;
                    self.callbacks.insert(key.clone(), (cb, ctx, cname_ptr));
                }
                self.by_name.insert(key, kind);
                return to_guest(FIRST_SENTINEL + idx * 16);
            }
        };
        match kind {
            BridgeKind::HostCallback { cb, ctx } => {
                let cname_ptr = self
                    .sentinel_by_name
                    .get(&key)
                    .and_then(|&i| self.sentinels.get(i))
                    .map(|e| e.cname.as_ptr() as *const u8)
                    .unwrap_or(std::ptr::null());
                self.callbacks.insert(key.clone(), (cb, ctx, cname_ptr));
            }
            _ => {
                self.callbacks.remove(&key);
            }
        }
        self.by_name.insert(key, kind);
        addr
    }

    #[inline]
    pub fn lookup(&self, name: &str) -> Option<&BridgeKind> {
        self.by_name.get(name.trim_start_matches('_'))
    }

    /// Guest-visible address for an already-registered bridge entry without
    /// mutating the table (used by the Mach-O bind resolver to avoid
    /// re-registering the same symbol for every slot).
    #[inline]
    pub fn addr_for(&self, name: &str) -> Option<u64> {
        let key = name.trim_start_matches('_');
        match self.by_name.get(key)? {
            BridgeKind::NativeAddr(a) => Some(*a),
            BridgeKind::Null => Some(to_guest(NULL_SENTINEL_OFFSET)),
            BridgeKind::HostCallback { .. } | BridgeKind::RustLibc => {
                let idx = *self.sentinel_by_name.get(key)?;
                Some(to_guest(FIRST_SENTINEL + idx * 16))
            }
        }
    }

    /// Look up a host callback plus its stable C name pointer without
    /// allocating a temporary CString.
    #[inline]
    pub fn callback_for(&self, name: &str) -> Option<(HostBridgeFn, *mut core::ffi::c_void, *const u8)> {
        self.callbacks.get(name.trim_start_matches('_')).copied()
    }

    pub fn mark_gp_native(&mut self, addr: u64) {
        self.mark_gp_native_argc(addr, 9);
    }

    pub fn mark_gp_native_argc(&mut self, addr: u64, argc: u8) {
        let argc = argc.min(9);
        match self.gp_native.binary_search_by_key(&addr, |&(a, _)| a) {
            Ok(i) => self.gp_native[i].1 = argc,
            Err(i) => self.gp_native.insert(i, (addr, argc)),
        }
        self.gp_epoch = self.gp_epoch.wrapping_add(1);
        if self.gp_epoch == 0 {
            self.gp_epoch = 1;
        }
    }

    #[inline]
    pub fn gp_epoch(&self) -> u32 {
        self.gp_epoch
    }

    /// Returns the known argument count for a GP-only native symbol.
    #[inline]
    pub fn gp_native_argc(&self, addr: u64) -> Option<u8> {
        self.gp_native
            .binary_search_by_key(&addr, |&(a, _)| a)
            .ok()
            .map(|i| self.gp_native[i].1)
    }

    /// Direct lookup of a sentinel entry by guest offset (no hashing).
    #[inline]
    pub fn sentinel(&self, offset: usize) -> Option<&SentinelEntry> {
        self.sentinel_index(offset)
            .and_then(|idx| self.sentinels.get(idx))
    }

    #[inline]
    pub fn sentinel_index(&self, offset: usize) -> Option<usize> {
        let rel = offset.checked_sub(FIRST_SENTINEL)?;
        if rel & 15 != 0 {
            return None;
        }
        let idx = rel >> 4;
        if idx < self.sentinels.len() { Some(idx) } else { None }
    }

    #[inline]
    pub fn sentinel_at(&self, idx: usize) -> Option<&SentinelEntry> {
        self.sentinels.get(idx)
    }

    pub fn register_orig(&mut self, native_imp: u64) -> u64 {
        let idx = self.orig_hooks.len();
        self.orig_hooks.push(native_imp);
        to_guest(crate::memory::ORIG_SENTINEL_BASE + idx * 16)
    }

    #[inline]
    pub fn orig_for_offset(&self, offset: usize) -> Option<u64> {
        let rel = offset.checked_sub(crate::memory::ORIG_SENTINEL_BASE)?;
        if rel % 16 != 0 {
            return None;
        }
        self.orig_hooks.get(rel / 16).copied()
    }
}

impl Default for BridgeTable {
    fn default() -> Self {
        Self::new()
    }
}

/// Strip all leading underscores (Mach-O adds one; C symbols like
/// `__memcpy_chk` have their own). Idempotent by design.
pub fn normalize(name: &str) -> String {
    normalized(name).to_string()
}

#[inline]
pub fn normalized(name: &str) -> &str {
    name.trim_start_matches('_')
}

pub const RUST_LIBC_SYMBOLS: &[&str] = &[
    "malloc", "calloc", "realloc", "free",
    "memcpy", "memcpy_chk", "memmove", "memmove_chk", "memset", "memset_chk",
    "memcmp", "memchr",
    "strlen", "strcmp", "strncmp", "strcpy", "strncpy", "strcat", "strncat", "strdup",
    "tlv_bootstrap",
    "printf", "fprintf", "puts", "snprintf", "vsnprintf",
    "qsort", "bsearch",
    "shelled_log",
];

pub const EXPECTED_HOST_SYMBOLS: &[&str] = &[
    "objc_getClass", "objc_lookUpClass", "sel_registerName", "sel_getUid",
    "objc_msgSend", "objc_msgSendSuper", "objc_msgSendSuper2", "objc_msgSend_stret",
    "MSHookMessageEx", "LBHookMessage", "MSHookFunction", "MSHookMemory", "LHHookFunctions",
    "class_getInstanceMethod", "class_getClassMethod",
    "method_getImplementation", "method_setImplementation", "method_exchangeImplementations",
    "object_getClass", "class_addMethod", "NSClassFromString",
    "dlopen", "dlsym", "dlclose", "dlerror",
];
