//! Shelled interpreter — C ABI for the iOS host app.

pub mod bridge;
pub mod interpreter;
pub mod macho;
pub mod memory;
pub mod objc;

use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};

use bridge::{
    BridgeKind, GuestRegs, HostBridgeFn, HostClassResolverFn, HostLogFn, HostObjectClassFn,
};
use interpreter::Interpreter;

use std::cell::Cell;
use std::sync::{Mutex, MutexGuard};

// Fallback lock used only by shelled_init/shelled_destroy and null handles.
static INTERP_LOCK: Mutex<()> = Mutex::new(());
thread_local! {
    static INTERP_DEPTH: Cell<u32> = Cell::new(0);
}

struct InterpGuard {
    _guard: Option<MutexGuard<'static, ()>>,
}

impl InterpGuard {
    /// Acquire the interpreter's per-instance lock. Independent
    /// interpreter instances no longer serialize against each other;
    /// reentrancy (nested host callbacks on the same thread) is detected
    /// with the per-thread depth counter and skips locking.
    ///
    /// Tradeoff: the C bridge layer's per-interp static caches are keyed by
    /// interpreter pointer, so two interpreters running concurrently on
    /// different threads can tear them. Real apps create one interpreter;
    /// the previous global lock serialized even that rare case.
    #[inline(always)]
    fn enter(handle: *mut c_void) -> Self {
        let already = INTERP_DEPTH.with(|d| {
            let v = d.get();
            d.set(v + 1);
            v > 0
        });
        if already {
            return InterpGuard { _guard: None };
        }
        if handle.is_null() {
            let guard = INTERP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            return InterpGuard {
                _guard: Some(guard),
            };
        }
        // SAFETY: the FFI handle contract guarantees the Interpreter is
        // alive for the duration of the call; the 'static lifetime is a
        // lifetime transmute over a borrow that is valid for this frame.
        let m: &'static Mutex<()> = unsafe {
            std::mem::transmute::<&Mutex<()>, &'static Mutex<()>>(
                &(*handle.cast::<Interpreter>()).lock,
            )
        };
        let guard = m.lock().unwrap_or_else(|e| e.into_inner());
        InterpGuard {
            _guard: Some(guard),
        }
    }

    /// Global lock for interpreter creation/destruction, which outlives a
    /// single instance's lock and must not race instance state creation.
    #[inline(always)]
    fn enter_global() -> Self {
        let already = INTERP_DEPTH.with(|d| {
            let v = d.get();
            d.set(v + 1);
            v > 0
        });
        if already {
            return InterpGuard { _guard: None };
        }
        let guard = INTERP_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        InterpGuard {
            _guard: Some(guard),
        }
    }
}

impl Drop for InterpGuard {
    fn drop(&mut self) {
        INTERP_DEPTH.with(|d| d.set(d.get().saturating_sub(1)));
    }
}

fn interp_mut<'a>(handle: *mut c_void) -> Option<&'a mut Interpreter> {
    if handle.is_null() {
        return None;
    }
    Some(unsafe { &mut *(handle as *mut Interpreter) })
}

fn cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    Some(
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned(),
    )
}

#[no_mangle]
pub extern "C" fn shelled_init() -> *mut c_void {
    let _guard = InterpGuard::enter_global();
    Box::into_raw(Box::new(Interpreter::new())) as *mut c_void
}

#[no_mangle]
pub extern "C" fn shelled_destroy(handle: *mut c_void) {
    let _guard = InterpGuard::enter_global();
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle as *mut Interpreter));
        }
    }
}

#[no_mangle]
pub extern "C" fn shelled_set_log_fn(handle: *mut c_void, cb: HostLogFn, ctx: *mut c_void) {
    let _guard = InterpGuard::enter(handle);
    if let Some(it) = interp_mut(handle) {
        it.set_log_fn(Some((cb, ctx)));
    }
}

/// Register a host callback invoked on every interpreter error. The runtime
/// uses this to surface guest failures (unsupported instructions, step
/// limits, host call faults) in the UI instead of failing silently.
#[no_mangle]
pub extern "C" fn shelled_set_error_fn(handle: *mut c_void, cb: HostLogFn, ctx: *mut c_void) {
    let _guard = InterpGuard::enter(handle);
    if let Some(it) = interp_mut(handle) {
        it.set_error_fn(Some((cb, ctx)));
    }
}

#[no_mangle]
pub extern "C" fn shelled_set_host_object_class_fn(
    handle: *mut c_void,
    cb: Option<HostObjectClassFn>,
) {
    let _guard = InterpGuard::enter(handle);
    if let Some(it) = interp_mut(handle) {
        it.bridge.host_object_class = cb;
    }
}

#[no_mangle]
pub extern "C" fn shelled_set_class_resolver(
    handle: *mut c_void,
    cb: HostClassResolverFn,
    ctx: *mut c_void,
) {
    let _guard = InterpGuard::enter(handle);
    if let Some(it) = interp_mut(handle) {
        it.set_class_resolver(Some((cb, ctx)));
    }
}

/// Register many host callbacks in one FFI call (avoids per-symbol lock
/// round-trips during cold runtime initialization).
#[no_mangle]
pub extern "C" fn shelled_register_callbacks_batch(
    handle: *mut c_void,
    names: *const *const c_char,
    count: usize,
    ctx: *mut c_void,
    cb: HostBridgeFn,
) -> c_int {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    if names.is_null() {
        return 0;
    }
    let mut registered = 0;
    for i in 0..count {
        let p = unsafe { *names.add(i) };
        if p.is_null() {
            continue;
        }
        let Ok(name) = unsafe { CStr::from_ptr(p) }.to_str() else {
            continue;
        };
        it.bridge
            .register(name, BridgeKind::HostCallback { cb, ctx });
        registered += 1;
    }
    registered
}

#[no_mangle]
pub extern "C" fn shelled_register_callback(
    handle: *mut c_void,
    name: *const c_char,
    ctx: *mut c_void,
    cb: HostBridgeFn,
) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    let Some(name) = cstr_to_string(name) else {
        return 0;
    };
    it.bridge
        .register(&name, BridgeKind::HostCallback { cb, ctx })
}

#[no_mangle]
pub extern "C" fn shelled_register_native_symbol(
    handle: *mut c_void,
    name: *const c_char,
    addr: u64,
) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    let Some(name) = cstr_to_string(name) else {
        return 0;
    };
    it.bridge.register(&name, BridgeKind::NativeAddr(addr))
}

/// Register a native symbol that only uses integer/pointer ABI (no FP or
/// small-struct return registers), allowing the GP-only host call path.
#[no_mangle]
pub extern "C" fn shelled_register_native_symbol_gp(
    handle: *mut c_void,
    name: *const c_char,
    addr: u64,
) -> u64 {
    shelled_register_native_symbol_gp_arity(handle, name, addr, 9)
}

/// GP-only native symbol with a known argument count: only those integer
/// arguments get guest-object translated on each call.
#[no_mangle]
pub extern "C" fn shelled_register_native_symbol_gp_arity(
    handle: *mut c_void,
    name: *const c_char,
    addr: u64,
    argc: u32,
) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    let Some(name) = cstr_to_string(name) else {
        return 0;
    };
    it.bridge.mark_gp_native_argc(addr, argc.min(9) as u8);
    it.bridge.register(&name, BridgeKind::NativeAddr(addr))
}

#[no_mangle]
pub extern "C" fn shelled_register_rust_libc(handle: *mut c_void, name: *const c_char) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    let Some(name) = cstr_to_string(name) else {
        return 0;
    };
    it.bridge.register(&name, BridgeKind::RustLibc)
}

#[no_mangle]
pub extern "C" fn shelled_register_orig(handle: *mut c_void, native_imp: u64) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    it.bridge.register_orig(native_imp)
}

/// Canonical cache key for loaded dylibs: the same file reachable through a
/// symlinked prefix (/var/... vs /private/var/...) must map to one image, or
/// the second load re-registers its ObjC classes into the host runtime and
/// objc_allocateClassPair fails on the duplicates.
fn dlopen_cache_key(path: &str) -> String {
    std::fs::canonicalize(path)
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|_| path.to_string())
}

/// `dlopen_by_path` stores 1-based image handles; convert to a 0-based index.
fn cached_image_index(it: &Interpreter, key: &str) -> Option<usize> {
    it.dlopen_by_path
        .get(key)
        .map(|&handle| (handle - 1) as usize)
}

fn remember_image_index(it: &mut Interpreter, key: String, idx: usize) {
    it.dlopen_by_path.insert(key, idx as u64 + 1);
}

/// `dlopen` semantics: load a dylib by path and run its constructors.
/// This is the ONLY way images enter the interpreter at runtime —
/// nothing is ever scanned for or auto-loaded. Repeated dlopen of the
/// same path returns the same handle without re-running constructors
/// (dyld semantics). Returns handle (image index + 1) or 0 with
/// `shelled_last_error` set.
#[no_mangle]
pub extern "C" fn shelled_dlopen(handle: *mut c_void, path: *const c_char, _flags: u64) -> u64 {
    // Resolve the cache key and read the file BEFORE taking the interpreter
    // lock so filesystem I/O does not block other guest executions.
    let Some(path) = cstr_to_string(path) else {
        let _guard = InterpGuard::enter(handle);
        if let Some(it) = interp_mut(handle) {
            it.set_error("dlopen: null path".to_string());
        }
        return 0;
    };
    let key = dlopen_cache_key(&path);
    let data = match std::fs::read(&path) {
        Ok(d) => d,
        Err(e) => {
            let _guard = InterpGuard::enter(handle);
            if let Some(it) = interp_mut(handle) {
                it.set_error(format!("dlopen({path}): {e}"));
            }
            return 0;
        }
    };
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    if let Some(idx) = cached_image_index(it, &key) {
        return idx as u64 + 1;
    }
    let t0 = std::time::Instant::now();
    let image = match macho::load_dylib(it, &path, &data) {
        Ok(img) => img,
        Err(e) => {
            it.set_error(format!("dlopen({path}): {e}"));
            return 0;
        }
    };
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let idx = it.images.len();
    let ctors = image.constructors.clone();
    it.images.push(image);
    let t1 = std::time::Instant::now();
    for ctor in ctors {
        if let Err(e) = it.call_function(ctor, &[0, 0]) {
            // Roll back the partially loaded image so later dlopen calls do
            // not observe a half-initialized module.
            it.images.pop();
            it.set_error(format!(
                "dlopen({path}): constructor at {ctor:#x} failed: {e}"
            ));
            return 0;
        }
    }
    let ctor_ms = t1.elapsed().as_secs_f64() * 1000.0;
    it.log_line(&format!(
        "dlopen {}: load {:.1}ms, ctors {:.1}ms, total {:.1}ms",
        path,
        load_ms,
        ctor_ms,
        t0.elapsed().as_secs_f64() * 1000.0
    ));
    remember_image_index(it, key, idx);
    (idx as u64) + 1
}

/// `dlsym` semantics: resolve an exported symbol in a dlopen'ed image
/// to its guest address (0 + last_error when missing).
#[no_mangle]
pub extern "C" fn shelled_dlsym_export(
    handle: *mut c_void,
    image: c_int,
    symbol: *const c_char,
) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    let Some(symbol) = cstr_to_string(symbol) else {
        it.set_error_silent("dlsym: null symbol".to_string());
        return 0;
    };
    let Some(img) = it.images.get(image as usize) else {
        it.set_error_silent("dlsym: bad handle".to_string());
        return 0;
    };
    match img
        .exports
        .get(&symbol)
        .copied()
        .or_else(|| img.exports.get(&format!("_{symbol}")).copied())
    {
        Some(addr) => addr,
        None => {
            it.set_error_silent(format!("dlsym: undefined symbol '{symbol}'"));
            0
        }
    }
}

#[no_mangle]
pub extern "C" fn shelled_dlsym_guest(handle: *mut c_void, symbol: *const c_char) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    let Some(symbol) = cstr_to_string(symbol) else {
        it.set_error_silent("dlsym: null symbol".to_string());
        return 0;
    };
    let underscored = format!("_{symbol}");
    for img in it.images.iter().rev() {
        if let Some(addr) = img
            .exports
            .get(&symbol)
            .copied()
            .or_else(|| img.exports.get(&underscored).copied())
        {
            return addr;
        }
    }
    it.set_error_silent(format!("dlsym: undefined symbol '{symbol}'"));
    0
}

/// `dlclose`: unloading an interpreted image safely is not supported
/// (hooks/trampolines may still reference it); no-op success.
#[no_mangle]
pub extern "C" fn shelled_dlclose(handle: *mut c_void, _image_handle: u64) -> c_int {
    let _guard = InterpGuard::enter(handle);
    let _ = handle;
    0
}

#[no_mangle]
pub extern "C" fn shelled_load_dylib(handle: *mut c_void, path: *const c_char) -> c_int {
    // Resolve the cache key and read the file before taking the interpreter
    // lock (see shelled_dlopen).
    let Some(path) = cstr_to_string(path) else {
        let _guard = InterpGuard::enter(handle);
        if let Some(it) = interp_mut(handle) {
            it.set_error("null path".to_string());
        }
        return -1;
    };
    let key = dlopen_cache_key(&path);
    let data = match std::fs::read(&path) {
        Ok(d) => d,
        Err(e) => {
            let _guard = InterpGuard::enter(handle);
            if let Some(it) = interp_mut(handle) {
                it.set_error(format!("cannot read {path}: {e}"));
            }
            return -1;
        }
    };
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return -1;
    };
    // Same image via a symlinked path must not register its ObjC classes twice.
    if let Some(idx) = cached_image_index(it, &key) {
        return idx as c_int;
    }
    match macho::load_dylib(it, &path, &data) {
        Ok(image) => {
            let idx = it.images.len();
            it.images.push(image);
            remember_image_index(it, key, idx);
            idx as c_int
        }
        Err(e) => {
            it.set_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn shelled_load_dylib_bytes(
    handle: *mut c_void,
    name: *const c_char,
    data: *const u8,
    len: usize,
) -> c_int {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return -1;
    };
    if data.is_null() {
        it.set_error("null data".to_string());
        return -1;
    }
    let slice = unsafe { std::slice::from_raw_parts(data, len) };
    let name = cstr_to_string(name).unwrap_or_else(|| "<memory>".to_string());
    match macho::load_dylib(it, &name, slice) {
        Ok(image) => {
            let idx = it.images.len();
            it.images.push(image);
            idx as c_int
        }
        Err(e) => {
            it.set_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn shelled_run_constructors(handle: *mut c_void, image: c_int) -> c_int {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return -1;
    };
    let Some(img) = it.images.get(image as usize) else {
        it.set_error("bad image index".to_string());
        return -1;
    };
    let ctors = img.constructors.clone();
    for ctor in ctors {
        if let Err(e) = it.call_function(ctor, &[0, 0]) {
            it.set_error(format!("constructor at {ctor:#x} failed: {e}"));
            return -1;
        }
    }
    0
}

#[no_mangle]
pub extern "C" fn shelled_call_export(
    handle: *mut c_void,
    image: c_int,
    symbol: *const c_char,
    args: *const u64,
    argc: usize,
    out: *mut u64,
) -> c_int {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return -1;
    };
    let Some(symbol) = cstr_to_string(symbol) else {
        it.set_error("null symbol".to_string());
        return -1;
    };
    let Some(img) = it.images.get(image as usize) else {
        it.set_error("bad image index".to_string());
        return -1;
    };
    let addr = img
        .exports
        .get(&symbol)
        .copied()
        .or_else(|| img.exports.get(&format!("_{symbol}")).copied());
    let Some(addr) = addr else {
        it.set_error(format!("image has no export '{symbol}'"));
        return -1;
    };
    let arg_slice = if args.is_null() || argc == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(args, argc.min(8)) }
    };
    match it.call_function(addr, arg_slice) {
        Ok(v) => {
            let v = crate::objc::translate_for_host(it, v);
            if !out.is_null() {
                unsafe { *out = v };
            }
            0
        }
        Err(e) => {
            it.set_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn shelled_invoke_guest_args(
    handle: *mut c_void,
    guest_addr: u64,
    args: *const u64,
    argc: usize,
) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    let slice = if args.is_null() || argc == 0 {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(args, argc.min(9)) }
    };
    match it.invoke_guest_full(guest_addr, slice, &[]) {
        Ok(res) => crate::objc::translate_for_host(it, res.x0),
        Err(e) => {
            it.set_error(e);
            0
        }
    }
}

/// Full-ABI guest call used by the arm64 trampolines: sets x0..x8 from
/// `xargs` (`xargc` entries) and q0..q7 from `qargs` (two u64 per q
/// register), invokes the guest, and stores x1 + q0 + q1 into `out_regs`
/// (5 u64s). Returns x0 (translated for host objects).
#[no_mangle]
pub extern "C" fn shelled_invoke_guest_args_fp(
    handle: *mut c_void,
    guest_addr: u64,
    xargs: *const u64,
    xargc: usize,
    qargs: *const u64,
    qargc: usize,
    out_regs: *mut u64,
) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    let result = it.invoke_guest_raw(guest_addr, xargs, xargc, qargs, qargc);
    match result {
        Ok(res) => {
            it.last_error = None;
            if !out_regs.is_null() {
                unsafe {
                    // out[0..1] unused (x0 returned, out[1] = x1),
                    // out[2..4] = q0, out[4..6] = q1, out[6..8] = q2,
                    // out[8..10] = q3.
                    *out_regs.offset(1) = res.x1;
                    *out_regs.offset(2) = res.v0 as u64;
                    *out_regs.offset(3) = (res.v0 >> 64) as u64;
                    *out_regs.offset(4) = res.v1 as u64;
                    *out_regs.offset(5) = (res.v1 >> 64) as u64;
                    *out_regs.offset(6) = res.v2 as u64;
                    *out_regs.offset(7) = (res.v2 >> 64) as u64;
                    *out_regs.offset(8) = res.v3 as u64;
                    *out_regs.offset(9) = (res.v3 >> 64) as u64;
                }
            }
            crate::objc::translate_for_host(it, res.x0)
        }
        Err(e) => {
            it.log_line(&format!("guest invoke {:#x} failed: {}", guest_addr, e));
            it.set_error(e);
            if !out_regs.is_null() {
                unsafe {
                    for i in 1..10 {
                        *out_regs.add(i) = 0;
                    }
                }
            }
            0
        }
    }
}

#[no_mangle]
pub extern "C" fn shelled_set_max_steps(handle: *mut c_void, steps: u64) {
    let _guard = InterpGuard::enter(handle);
    if let Some(it) = interp_mut(handle) {
        it.max_steps = steps;
    }
}

#[no_mangle]
pub extern "C" fn shelled_last_error(handle: *mut c_void) -> *const c_char {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return b"<null interpreter>\0".as_ptr() as *const c_char;
    };
    match &it.last_error {
        Some(e) => e.as_ptr(),
        None => b"\0".as_ptr() as *const c_char,
    }
}

#[no_mangle]
pub extern "C" fn shelled_guest_read_cstr(handle: *mut c_void, addr: u64) -> *const c_char {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return b"\0".as_ptr() as *const c_char;
    };
    match it.mem.read_cstr(addr) {
        Ok(s) => it.scratch(s),
        Err(e) => {
            it.set_error(e);
            b"\0".as_ptr() as *const c_char
        }
    }
}

#[no_mangle]
pub extern "C" fn shelled_guest_write_cstr(handle: *mut c_void, s: *const c_char) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    let Some(s) = cstr_to_string(s) else { return 0 };
    let mut bytes = s.into_bytes();
    bytes.push(0);
    let addr = match it.guest_alloc(bytes.len(), 8) {
        Ok(a) => a,
        Err(e) => {
            it.set_error(e);
            return 0;
        }
    };
    if let Err(e) = it.mem.write_bytes_at(addr, &bytes) {
        it.set_error(e);
        return 0;
    }
    addr
}

#[no_mangle]
pub extern "C" fn shelled_guest_read_bytes(
    handle: *mut c_void,
    addr: u64,
    buf: *mut u8,
    len: usize,
) -> c_int {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return -1;
    };
    if buf.is_null() {
        return -1;
    }
    let Some(off) = memory::to_offset(addr) else {
        it.set_error(format!("address {addr:#x} is not guest memory"));
        return -1;
    };
    match it.mem.read(off, len) {
        Ok(bytes) => {
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), buf, len) };
            0
        }
        Err(e) => {
            it.set_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn shelled_guest_write_bytes(
    handle: *mut c_void,
    addr: u64,
    buf: *const u8,
    len: usize,
) -> c_int {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return -1;
    };
    if buf.is_null() {
        return -1;
    }
    let slice = unsafe { std::slice::from_raw_parts(buf, len) };
    match it.mem.write_bytes_at(addr, slice) {
        Ok(()) => 0,
        Err(e) => {
            it.set_error(e);
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn shelled_guest_read_u64(handle: *mut c_void, addr: u64, out: *mut u64) -> c_int {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return -1;
    };
    match memory::to_offset(addr).and_then(|off| it.mem.read_u64(off).ok()) {
        Some(v) => {
            if !out.is_null() {
                unsafe { *out = v };
            }
            0
        }
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn shelled_guest_write_u64(handle: *mut c_void, addr: u64, v: u64) -> c_int {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return -1;
    };
    match memory::to_offset(addr) {
        Some(off) => match it.mem.write_u64(off, v) {
            Ok(()) => 0,
            Err(e) => {
                it.set_error(e);
                -1
            }
        },
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn shelled_guest_alloc(handle: *mut c_void, size: usize, align: usize) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    it.guest_alloc(size, align).unwrap_or(0)
}

#[no_mangle]
pub extern "C" fn shelled_image_export_count(handle: *mut c_void, image: c_int) -> c_int {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return -1;
    };
    match it.images.get(image as usize) {
        Some(img) => img.exports.len() as c_int,
        None => -1,
    }
}

#[no_mangle]
pub extern "C" fn shelled_image_export_name(
    handle: *mut c_void,
    image: c_int,
    index: c_int,
) -> *const c_char {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return b"\0".as_ptr() as *const c_char;
    };
    let Some(img) = it.images.get(image as usize) else {
        return b"\0".as_ptr() as *const c_char;
    };
    let keys: Vec<&String> = img.exports.keys().collect();
    match keys.get(index as usize) {
        Some(k) => {
            let owned = (*k).clone();
            it.scratch(owned)
        }
        None => b"\0".as_ptr() as *const c_char,
    }
}

#[no_mangle]
pub extern "C" fn shelled_free_string(_ptr: *mut c_char) {}

#[no_mangle]
pub extern "C" fn shelled_is_guest_addr(addr: u64) -> c_int {
    if memory::to_offset(addr).is_some() {
        1
    } else {
        0
    }
}

#[no_mangle]
pub extern "C" fn shelled_guest_base() -> u64 {
    memory::guest_base()
}

#[no_mangle]
pub extern "C" fn shelled_set_block_isa(handle: *mut c_void, kind: c_int, addr: u64) {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else { return };
    if kind >= 0 {
        it.note_block_isa(kind as usize, addr);
    }
}

#[no_mangle]
pub extern "C" fn shelled_guest_is_mapped(handle: *mut c_void) -> c_int {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    if it.mem.is_host_mapped() {
        1
    } else {
        0
    }
}

/// Translate a guest class/metaclass pointer to the host ObjC Class
/// allocated for it. Any other value (including host objects/classes) is
/// returned unchanged.
#[no_mangle]
pub extern "C" fn shelled_objc_resolve_class(handle: *mut c_void, ptr: u64) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return ptr;
    };
    it.objc_resolve_class_ptr(ptr)
}

/// Translate a guest cfstring/block pointer into the corresponding host
/// object (host NSString / host block); other values pass through.
#[no_mangle]
pub extern "C" fn shelled_objc_translate_addr(handle: *mut c_void, addr: u64) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return addr;
    };
    crate::objc::translate_for_host(it, addr)
}

/// Snapshot a guest block into durable guest memory and return
/// `(guest_block_ptr, guest_invoke_fn)`. Used by the bridge to build method
/// IMPs for `imp_implementationWithBlock` without a host block wrapper.
#[no_mangle]
pub extern "C" fn shelled_objc_snapshot_block(
    handle: *mut c_void,
    guest_block: u64,
    out_invoke: *mut u64,
) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    match crate::objc::snapshot_guest_block(it, guest_block) {
        Some((snap, invoke)) => {
            if !out_invoke.is_null() {
                unsafe {
                    *out_invoke = invoke;
                }
            }
            snap
        }
        None => 0,
    }
}

/// Translate an array of guest call arguments to host objects in one FFI
/// call. Non-guest values and non-cfstring/block pointers pass through.
#[no_mangle]
pub extern "C" fn shelled_objc_translate_args(handle: *mut c_void, args: *mut u64, count: usize) {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else { return };
    if args.is_null() {
        return;
    }
    for i in 0..count {
        let slot = unsafe { &mut *args.add(i) };
        let a = *slot;
        if memory::to_offset(a).is_some() {
            *slot = crate::objc::translate_for_host(it, a);
        }
    }
}

/// Raw backing buffer for guest memory (stable for the interpreter lifetime).
/// Internal fast path used by the host bridge while it already holds the
/// interpreter lock.
#[no_mangle]
pub extern "C" fn shelled_guest_mem_ptr(handle: *mut c_void) -> *mut u8 {
    let Some(it) = interp_mut(handle) else {
        return std::ptr::null_mut();
    };
    it.mem.raw_mut_ptr()
}

/// Stable pointer to the cfstring page bitset (for the host bridge's fast
/// C-string/cfstring classification). Writes words to *out_words.
#[no_mangle]
pub extern "C" fn shelled_cfstring_pages_ptr(
    handle: *mut c_void,
    out_words: *mut usize,
) -> *const u64 {
    let Some(it) = interp_mut(handle) else {
        return std::ptr::null();
    };
    if !out_words.is_null() {
        unsafe { *out_words = it.cfstring_pages.len() };
    }
    it.cfstring_pages.as_ptr()
}

/// Stable pointer to the guest ObjC class/metaclass page bitset.
#[no_mangle]
pub extern "C" fn shelled_class_pages_ptr(
    handle: *mut c_void,
    out_words: *mut usize,
) -> *const u64 {
    let Some(it) = interp_mut(handle) else {
        return std::ptr::null();
    };
    if !out_words.is_null() {
        unsafe { *out_words = it.objc_class_pages.len() };
    }
    it.objc_class_pages.as_ptr()
}

/// First call for a guest `dispatch_once_t` address returns 1 and records
/// it; subsequent calls return 0.
#[no_mangle]
pub extern "C" fn shelled_dispatch_once_begin(handle: *mut c_void, predicate: u64) -> c_int {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 1;
    };
    if it.dispatch_once_done.contains(&predicate) {
        0
    } else {
        it.dispatch_once_done.insert(predicate);
        it.mark_dispatch_once(predicate);
        1
    }
}

/// Host ObjC Class registered for a guest-defined class name, or 0.
#[no_mangle]
pub extern "C" fn shelled_objc_host_class_named(handle: *mut c_void, name: *const c_char) -> u64 {
    let _guard = InterpGuard::enter(handle);
    let Some(it) = interp_mut(handle) else {
        return 0;
    };
    let Some(name) = cstr_to_string(name) else {
        return 0;
    };
    it.objc_host_class_named(&name)
}

pub fn guest_regs_layout_size() -> usize {
    std::mem::size_of::<GuestRegs>()
}

pub fn make_cstring(s: &str) -> Option<CString> {
    CString::new(s).ok()
}
