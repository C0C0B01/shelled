//! Flat guest virtual memory. Guest addresses are `GUEST_BASE + offset`
//! into a single backing buffer. Host pointers (ObjC classes etc. obtained
//! via the bridge) pass through as opaque values, never dereferenced here.

// Guest memory tries a handful of fixed base addresses inside the older iOS
// arm64 user VA limit (64 GiB) while staying above typical host heap/shared
// cache mappings. Any single fixed address can occasionally collide with a
// host ASLR mapping, so choose dynamically and expose the selected base.
pub const DEFAULT_GUEST_BASE: u64 = 0x0000_0008_0000_0000;
pub const UNMAPPED_GUEST_BASE: u64 = 0x0000_1000_0000_0000;
const GUEST_BASE_CANDIDATES: &[u64] = &[
    0x0000_0008_0000_0000, // 32 GiB
    0x0000_000C_0000_0000, // 48 GiB
    0x0000_000A_0000_0000, // 40 GiB
    0x0000_000E_0000_0000, // 56 GiB
    0x0000_0006_0000_0000, // 24 GiB
    0x0000_0004_0000_0000, // 16 GiB
    0x0000_000F_0000_0000, // 60 GiB
    0x0000_0002_0000_0000, // 8 GiB
];
static GUEST_BASE_VALUE: AtomicU64 = AtomicU64::new(DEFAULT_GUEST_BASE);

#[inline(always)]
pub fn guest_base() -> u64 {
    GUEST_BASE_VALUE.load(Ordering::Relaxed)
}

#[inline(always)]
fn set_guest_base(base: u64) {
    GUEST_BASE_VALUE.store(base, Ordering::Release);
}

pub const MEM_SIZE: usize = 128 * 1024 * 1024;
pub const BRIDGE_OFFSET: usize = MEM_SIZE - 0x1_0000;
pub const STACK_SIZE: usize = 16 * 1024 * 1024;
pub const STACK_BOTTOM: usize = BRIDGE_OFFSET - STACK_SIZE;
pub const STACK_TOP: usize = BRIDGE_OFFSET;
pub const RETURN_SENTINEL_OFFSET: usize = BRIDGE_OFFSET + 0x8000;
pub const NULL_SENTINEL_OFFSET: usize = BRIDGE_OFFSET + 0xF000;
pub const ORIG_SENTINEL_BASE: usize = BRIDGE_OFFSET + 0x9000;

#[inline(always)]
pub fn to_guest(offset: usize) -> u64 {
    guest_base().wrapping_add(offset as u64)
}

#[inline(always)]
pub fn to_offset(addr: u64) -> Option<usize> {
    let base = guest_base();
    let off = addr.wrapping_sub(base) as usize;
    if off >= MEM_SIZE {
        return None;
    }
    Some(off)
}

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

static GUEST_BASE_CLAIMED: AtomicBool = AtomicBool::new(false);

enum Backing {
    Vec { _data: Vec<u8> },
    Mmap { ptr: *mut u8 },
}

pub struct GuestMemory {
    // MEM_SIZE plus a 16-byte guard band so any address accepted by
    // `to_offset` (off < MEM_SIZE) can be read/written for up to 16 bytes
    // without a second bounds check.
    backing: Backing,
    /// Cached backing pointer (stable for the lifetime of the allocation).
    raw: *mut u8,
    /// Guest base captured at construction. Identical to the global base
    /// in all realistic layouts (the global only changes when the first
    /// claimant is dropped while others are alive). Hot paths read this
    /// plain field instead of an atomic so the compiler can keep it in a
    /// register and CSE multiple translations per instruction.
    base: u64,
    /// Per-page write generation (4 KiB pages). Bumped by every guest write;
    /// decoded blocks record the generation of the pages they cover and
    /// are re-decoded when it changes, so self-modifying code (and any
    /// guest patching of code/GOT after first execution) runs fresh.
    code_gen: [u32; CODE_PAGES],
}

pub const CODE_PAGES: usize = MEM_SIZE >> 12;

#[cfg(target_os = "linux")]
mod sysmap {
    use core::ffi::c_void;
    extern "C" {
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut c_void;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
    const PROT_READ: i32 = 1;
    const PROT_WRITE: i32 = 2;
    const MAP_PRIVATE: i32 = 0x02;
    const MAP_ANON: i32 = 0x20;
    pub unsafe fn map_at(addr: u64, len: usize) -> Option<*mut u8> {
        let p = mmap(addr as *mut c_void, len, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANON, -1, 0);
        if p as usize == usize::MAX { None }
        else if p as u64 == addr { Some(p as *mut u8) }
        else {
            munmap(p, len);
            None
        }
    }
    pub unsafe fn map_anywhere(len: usize) -> Option<(*mut u8, u64)> {
        let p = mmap(std::ptr::null_mut(), len, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANON, -1, 0);
        if p as usize == usize::MAX { None } else { Some((p as *mut u8, p as u64)) }
    }
    pub unsafe fn unmap(ptr: *mut u8, len: usize) {
        munmap(ptr as *mut c_void, len);
    }
}

#[cfg(any(target_os = "ios", target_os = "macos", target_os = "tvos", target_os = "watchos", target_os = "visionos"))]
mod sysmap {
    extern "C" {
        #[link_name = "mach_task_self_"]
        static MACH_TASK_SELF: u32;
        fn mach_vm_allocate(target: u32, address: *mut u64, size: u64, flags: i32) -> i32;
        fn mach_vm_deallocate(target: u32, address: u64, size: u64) -> i32;
    }
    const KERN_SUCCESS: i32 = 0;
    pub unsafe fn map_at(addr: u64, len: usize) -> Option<*mut u8> {
        let mut a = addr;
        // VM_FLAGS_FIXED = 0: fail rather than overwrite an existing mapping.
        if mach_vm_allocate(MACH_TASK_SELF, &mut a, len as u64, 0) == KERN_SUCCESS
            && a == addr
        {
            Some(a as *mut u8)
        } else {
            if a != addr { let _ = mach_vm_deallocate(MACH_TASK_SELF, a, len as u64); }
            None
        }
    }
    pub unsafe fn map_anywhere(len: usize) -> Option<(*mut u8, u64)> {
        let mut a: u64 = 0;
        // VM_FLAGS_ANYWHERE = 1: let the kernel choose a free region. This
        // cannot collide with existing ASLR mappings, unlike fixed bases.
        if mach_vm_allocate(MACH_TASK_SELF, &mut a, len as u64, 1) == KERN_SUCCESS
            && a != 0
        {
            Some((a as *mut u8, a))
        } else {
            if a != 0 { let _ = mach_vm_deallocate(MACH_TASK_SELF, a, len as u64); }
            None
        }
    }
    pub unsafe fn unmap(ptr: *mut u8, len: usize) {
        let _ = mach_vm_deallocate(MACH_TASK_SELF, ptr as u64, len as u64);
    }
}

#[cfg(not(any(target_os = "linux", target_os = "ios", target_os = "macos", target_os = "tvos", target_os = "watchos", target_os = "visionos")))]
mod sysmap {
    pub unsafe fn map_at(_addr: u64, _len: usize) -> Option<*mut u8> { None }
    pub unsafe fn map_anywhere(_len: usize) -> Option<(*mut u8, u64)> { None }
    pub unsafe fn unmap(_ptr: *mut u8, _len: usize) {}
}

unsafe impl Send for GuestMemory {}

impl GuestMemory {
    pub fn new() -> Self {
        let total = MEM_SIZE + 16;
        // mach_vm_allocate requires a page-multiple size (16 KiB on iOS
        // arm64); MEM_SIZE + guard band is not aligned, so round the mapped
        // span up to 16 KiB pages while keeping the 16-byte guard band.
        let map_len = (total + 0x3fff) & !0x3fff;
        // Prefer mapping the guest address window at GUEST_BASE so host C
        // APIs, CoreFoundation, POSIX calls and callbacks can receive real
        // guest pointers without per-call marshalling. Only one interpreter
        // per process gets the fixed mapping; extra interpreters (mostly
        // tests) fall back to a private Vec.
        if !GUEST_BASE_CLAIMED.swap(true, Ordering::AcqRel) {
            for &candidate in GUEST_BASE_CANDIDATES {
                if let Some(ptr) = unsafe { sysmap::map_at(candidate, map_len) } {
                    set_guest_base(candidate);
                    return GuestMemory { backing: Backing::Mmap { ptr }, raw: ptr, base: candidate, code_gen: [0; CODE_PAGES] };
                }
            }
            // Fixed bases all collided with existing mappings (ASLR varies
            // per process). Ask the kernel for any free region; guest
            // addresses are still real mapped host addresses.
            if let Some((ptr, base)) = unsafe { sysmap::map_anywhere(map_len) } {
                set_guest_base(base);
                return GuestMemory { backing: Backing::Mmap { ptr }, raw: ptr, base, code_gen: [0; CODE_PAGES] };
            }
            // Last resort: use a high address that cannot collide with host
            // pointers for internal Vec-backed addresses.
            set_guest_base(UNMAPPED_GUEST_BASE);
            GUEST_BASE_CLAIMED.store(false, Ordering::Release);
        }
        let mut vec = vec![0u8; total];
        let raw = vec.as_mut_ptr();
        // The global base is process-stable in the common layout; reuse it
        // so the Vec-backed memory stays consistent with FFI classification.
        let base = guest_base();
        GuestMemory { backing: Backing::Vec { _data: vec }, raw, base, code_gen: [0; CODE_PAGES] }
    }

    #[inline(always)]
    pub fn is_host_mapped(&self) -> bool {
        matches!(self.backing, Backing::Mmap { .. })
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        MEM_SIZE
    }

    #[inline(always)]
    pub fn raw_ptr(&self) -> *const u8 {
        self.raw as *const u8
    }

    #[inline(always)]
    pub fn raw_mut_ptr(&mut self) -> *mut u8 {
        self.raw
    }

    /// Guest base for this instance (plain field, no atomic load).
    #[inline(always)]
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Offset → guest address without touching the global atomic.
    #[inline(always)]
    pub fn addr(&self, offset: usize) -> u64 {
        self.base.wrapping_add(offset as u64)
    }

    /// Guest address → offset without touching the global atomic.
    #[inline(always)]
    pub fn off(&self, addr: u64) -> Option<usize> {
        let off = addr.wrapping_sub(self.base) as usize;
        if off >= MEM_SIZE {
            return None;
        }
        Some(off)
    }

    /// Guest address -> offset, but only when the whole `[addr, addr+len)`
    /// range lies inside guest memory. Use this before any raw-pointer
    /// access so out-of-range accesses near the end of the window trap
    /// instead of relying on the backing allocation's guard band.
    #[inline(always)]
    pub fn off_len(&self, addr: u64, len: usize) -> Option<usize> {
        let off = self.off(addr)?;
        match off.checked_add(len) {
            Some(end) if end <= MEM_SIZE => Some(off),
            _ => None,
        }
    }

    #[inline(always)]
    pub fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.raw_ptr(), MEM_SIZE) }
    }

    #[inline(always)]
    pub fn bytes_mut(&mut self) -> &mut [u8] {
        let p = self.raw_mut_ptr();
        unsafe { std::slice::from_raw_parts_mut(p, MEM_SIZE) }
    }

    #[inline(always)]
    pub fn check_range(&self, offset: usize, len: usize) -> Result<(), String> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| format!("guest memory overflow at {offset:#x}+{len:#x}"))?;
        if end > MEM_SIZE {
            return Err(format!(
                "guest memory fault: {offset:#x}..{end:#x} outside {MEM_SIZE:#x} bytes"
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn read(&self, offset: usize, len: usize) -> Result<&[u8], String> {
        self.check_range(offset, len)?;
        Ok(&self.bytes()[offset..offset + len])
    }

    /// Generation of a page (indexed by page number).
    #[inline(always)]
    pub fn page_gen(&self, page: usize) -> u32 {
        self.code_gen[page & (CODE_PAGES - 1)]
    }

    /// Record a guest write over the given offset range, bumping affected
    /// page generations so cached decoded blocks covering those pages are
    /// invalidated on their next entry.
    #[inline(always)]
    pub fn note_write_range(&mut self, offset: usize, len: usize) {
        let first = offset >> 12;
        let last = (offset + len.max(1) - 1) >> 12;
        if first == last {
            let p = first & (CODE_PAGES - 1);
            self.code_gen[p] = self.code_gen[p].wrapping_add(1);
            return;
        }
        for p in first..=last {
            let i = p & (CODE_PAGES - 1);
            self.code_gen[i] = self.code_gen[i].wrapping_add(1);
        }
    }

    #[inline]
    pub fn write(&mut self, offset: usize, bytes: &[u8]) -> Result<(), String> {
        self.check_range(offset, bytes.len())?;
        self.bytes_mut()[offset..offset + bytes.len()].copy_from_slice(bytes);
        self.note_write_range(offset, bytes.len());
        Ok(())
    }

    #[inline(always)]
    pub fn read_u8(&self, offset: usize) -> Result<u8, String> {
        Ok(self.read(offset, 1)?[0])
    }

    #[inline(always)]
    pub fn read_u16(&self, offset: usize) -> Result<u16, String> {
        let b = self.read(offset, 2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    #[inline(always)]
    pub fn read_u32(&self, offset: usize) -> Result<u32, String> {
        let b = self.read(offset, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline(always)]
    pub fn read_u64(&self, offset: usize) -> Result<u64, String> {
        let b = self.read(offset, 8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    #[inline(always)]
    pub fn write_u16(&mut self, offset: usize, v: u16) -> Result<(), String> {
        self.write(offset, &v.to_le_bytes())
    }

    #[inline(always)]
    pub fn write_u32(&mut self, offset: usize, v: u32) -> Result<(), String> {
        self.write(offset, &v.to_le_bytes())
    }

    #[inline(always)]
    pub fn write_u64(&mut self, offset: usize, v: u64) -> Result<(), String> {
        self.write(offset, &v.to_le_bytes())
    }

    pub fn read_cstr(&self, guest_addr: u64) -> Result<String, String> {
        let offset = to_offset(guest_addr)
            .ok_or_else(|| format!("cstr address {guest_addr:#x} is not guest memory"))?;
        let max = (MEM_SIZE - offset).min(1 << 20);
        let slice = &self.bytes()[offset..offset + max];
        let end = slice
            .iter()
            .position(|&b| b == 0)
            .ok_or_else(|| "unterminated guest cstr".to_string())?;
        Ok(String::from_utf8_lossy(&slice[..end]).into_owned())
    }

    pub fn read_bytes_at(&self, guest_addr: u64, len: usize) -> Result<Vec<u8>, String> {
        let offset = to_offset(guest_addr)
            .ok_or_else(|| format!("address {guest_addr:#x} is not guest memory"))?;
        Ok(self.read(offset, len)?.to_vec())
    }

    pub fn write_bytes_at(&mut self, guest_addr: u64, bytes: &[u8]) -> Result<(), String> {
        let offset = to_offset(guest_addr)
            .ok_or_else(|| format!("address {guest_addr:#x} is not guest memory"))?;
        self.write(offset, bytes)
    }
}

impl Drop for GuestMemory {
    fn drop(&mut self) {
        if let Backing::Mmap { ptr } = self.backing {
            let map_len = (MEM_SIZE + 16 + 0x3fff) & !0x3fff;
            unsafe { sysmap::unmap(ptr, map_len); }
            GUEST_BASE_CLAIMED.store(false, Ordering::Release);
        }
    }
}

impl Default for GuestMemory {
    fn default() -> Self {
        Self::new()
    }
}
