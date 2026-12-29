//! Minimal Mach-O 64-bit loader for arm64 plugin dylibs: thin/fat,
//! LC_SEGMENT_64 placement, LC_SYMTAB, dyld bind/rebase opcodes (correct
//! mach-o/loader.h numbering), indirect symbol-pointer sections,
//! __mod_init_func collection. LC_DYLD_CHAINED_FIXUPS is rejected with
//! an actionable error (rebuild with -Wl,-no_fixup_chains).

use std::borrow::Cow;
use std::collections::HashMap;

use crate::bridge::{normalize, normalized, BridgeKind, RUST_LIBC_SYMBOLS};
use crate::interpreter::Interpreter;
use crate::memory::{to_guest, to_offset};

pub struct LoadedImage {
    pub name: String,
    pub exports: HashMap<String, u64>,
    pub constructors: Vec<u64>,
    pub size: usize,
}

const MH_MAGIC_64: u32 = 0xfeed_facf;
const FAT_MAGIC: u32 = 0xcafebabe;
const CPU_TYPE_ARM64: u32 = 0x0100_000c;
const LC_SEGMENT_64: u32 = 0x19;
const LC_SYMTAB: u32 = 0x2;
const LC_DYSYMTAB: u32 = 0xb;
const LC_DYLD_INFO: u32 = 0x20;
const LC_DYLD_INFO_ONLY: u32 = 0x22 | 0x8000_0000;
const LC_DYLD_CHAINED_FIXUPS: u32 = 0x8000_0034;
const LC_DYLD_EXPORTS_TRIE: u32 = 0x8000_0033;
const LC_MAIN: u32 = 0x8000_0028;
const S_LAZY_SYMBOL_POINTERS: u8 = 0x7;
const S_NON_LAZY_SYMBOL_POINTERS: u8 = 0x6;
const S_MOD_INIT_FUNC_POINTERS: u8 = 0x9;

#[derive(Clone, Debug)]
struct Segment {
    segname: String,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    sections: Vec<Section>,
}

#[derive(Clone, Debug)]
struct Section {
    sectname: String,
    addr: u64,
    size: u64,
    flags: u32,
    reserved1: u32,
}

struct Symtab<'a> {
    symbols: Vec<Sym>,
    indirect: Vec<u32>,
    strings: &'a [u8],
}

#[derive(Clone, Copy, Debug)]
struct Sym {
    name_off: u32,
    n_type: u8,
    n_desc: u16,
    n_value: u64,
}

fn sym_name<'a>(strings: &'a [u8], sym: &Sym) -> &'a str {
    let off = sym.name_off as usize;
    if off >= strings.len() {
        return "";
    }
    let end = strings[off..]
        .iter()
        .position(|&c| c == 0)
        .map(|p| off + p)
        .unwrap_or(strings.len());
    std::str::from_utf8(&strings[off..end]).unwrap_or("")
}

fn rd_u32(b: &[u8], off: usize) -> Result<u32, String> {
    b.get(off..off + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| "truncated Mach-O".to_string())
}
fn rd_u64(b: &[u8], off: usize) -> Result<u64, String> {
    b.get(off..off + 8)
        .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
        .ok_or_else(|| "truncated Mach-O".to_string())
}
fn rd_u16(b: &[u8], off: usize) -> Result<u16, String> {
    b.get(off..off + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or_else(|| "truncated Mach-O".to_string())
}
fn cstr_at(b: &[u8], off: usize) -> String {
    if off >= b.len() {
        return String::new();
    }
    let end = b[off..].iter().position(|&c| c == 0).map(|p| off + p).unwrap_or(b.len());
    String::from_utf8_lossy(&b[off..end]).into_owned()
}
fn fixed_str(b: &[u8], off: usize, len: usize) -> String {
    let slice = &b[off..off + len.min(b.len().saturating_sub(off))];
    let end = slice.iter().position(|&c| c == 0).unwrap_or(slice.len());
    String::from_utf8_lossy(&slice[..end]).into_owned()
}

fn thin_slice(data: &[u8]) -> Result<Cow<'_, [u8]>, String> {
    if data.len() < 4 {
        return Err("file too small to be a Mach-O".to_string());
    }
    let magic_be = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    if magic_be == FAT_MAGIC {
        if data.len() < 8 {
            return Err("truncated fat header".to_string());
        }
        let nfat = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
        for i in 0..nfat {
            let base = 8 + i * 20;
            if base + 20 > data.len() {
                break;
            }
            let cputype = u32::from_be_bytes([data[base], data[base + 1], data[base + 2], data[base + 3]]);
            let offset = u32::from_be_bytes([data[base + 8], data[base + 9], data[base + 10], data[base + 11]]) as usize;
            let size = u32::from_be_bytes([data[base + 12], data[base + 13], data[base + 14], data[base + 15]]) as usize;
            if cputype == CPU_TYPE_ARM64 {
                return data.get(offset..offset + size).map(Cow::Borrowed).ok_or_else(|| "fat slice out of range".to_string());
            }
        }
        return Err("fat Mach-O contains no arm64 slice".to_string());
    }
    Ok(Cow::Borrowed(data))
}

pub fn load_dylib(interp: &mut Interpreter, path_name: &str, raw_data: &[u8]) -> Result<LoadedImage, String> {
    let t_start = std::time::Instant::now();
    let data_cow = thin_slice(raw_data)?;
    let data: &[u8] = &data_cow;
    if data.len() < 32 {
        return Err("truncated Mach-O header".to_string());
    }
    let magic = rd_u32(&data, 0)?;
    if magic != MH_MAGIC_64 {
        return Err(format!("not a 64-bit Mach-O (magic {magic:#x}); 32-bit and big-endian plugins are unsupported"));
    }
    let cputype = rd_u32(&data, 4)?;
    if cputype != CPU_TYPE_ARM64 {
        return Err(format!("wrong CPU type {cputype:#x}; only arm64 plugins can be interpreted"));
    }
    let ncmds = rd_u32(&data, 16)? as usize;
    let sizeofcmds = rd_u32(&data, 20)? as usize;

    let mut segments: Vec<Segment> = Vec::new();
    let mut symtab_info: Option<(u32, u32, u32, u32)> = None;
    let mut dysymtab: Option<Dysymtab> = None;
    let mut dyld_info: Option<DyldInfo> = None;
    let mut chained_fixups: Option<(u32, u32)> = None;
    let mut exports_trie: Option<(u32, u32)> = None;

    let mut off = 32usize;
    let cmds_end = (32 + sizeofcmds).min(data.len());
    for _ in 0..ncmds {
        if off + 8 > cmds_end {
            break;
        }
        let cmd = rd_u32(&data, off)?;
        let cmdsize = rd_u32(&data, off + 4)? as usize;
        if cmdsize < 8 {
            return Err("corrupt load command size".to_string());
        }
        match cmd {
            LC_SEGMENT_64 => {
                let segname = fixed_str(&data, off + 8, 16);
                let vmaddr = rd_u64(&data, off + 24)?;
                let vmsize = rd_u64(&data, off + 32)?;
                let fileoff = rd_u64(&data, off + 40)?;
                let filesize = rd_u64(&data, off + 48)?;
                let nsects = rd_u32(&data, off + 64)? as usize;
                let mut sections = Vec::new();
                let mut soff = off + 72;
                for _ in 0..nsects {
                    if soff + 80 > data.len() {
                        break;
                    }
                    sections.push(Section {
                        sectname: fixed_str(&data, soff, 16),
                        addr: rd_u64(&data, soff + 32)?,
                        size: rd_u64(&data, soff + 40)?,
                        flags: rd_u32(&data, soff + 64)?,
                        reserved1: rd_u32(&data, soff + 68)?,
                    });
                    soff += 80;
                }
                segments.push(Segment { segname, vmaddr, vmsize, fileoff, filesize, sections });
            }
            LC_SYMTAB => {
                symtab_info = Some((
                    rd_u32(&data, off + 8)?,
                    rd_u32(&data, off + 12)?,
                    rd_u32(&data, off + 16)?,
                    rd_u32(&data, off + 20)?,
                ));
            }
            LC_DYSYMTAB => {
                dysymtab = Some(Dysymtab {
                    indirectsymoff: rd_u32(&data, off + 56)?,
                    nindirectsyms: rd_u32(&data, off + 60)?,
                });
            }
            LC_DYLD_INFO | LC_DYLD_INFO_ONLY => {
                dyld_info = Some(DyldInfo {
                    rebase_off: rd_u32(&data, off + 8)?,
                    rebase_size: rd_u32(&data, off + 12)?,
                    bind_off: rd_u32(&data, off + 16)?,
                    bind_size: rd_u32(&data, off + 20)?,
                    weak_bind_off: rd_u32(&data, off + 24)?,
                    weak_bind_size: rd_u32(&data, off + 28)?,
                    lazy_bind_off: rd_u32(&data, off + 32)?,
                    lazy_bind_size: rd_u32(&data, off + 36)?,
                });
            }
            LC_DYLD_CHAINED_FIXUPS => {
                chained_fixups = Some((rd_u32(&data, off + 8)?, rd_u32(&data, off + 12)?));
            }
            LC_DYLD_EXPORTS_TRIE => {
                exports_trie = Some((rd_u32(&data, off + 8)?, rd_u32(&data, off + 12)?));
            }
            _ => {}
        }
        off += cmdsize;
    }

    let symtab = if let Some((symoff, nsyms, stroff, strsize)) = symtab_info {
        let strings = data.get(stroff as usize..(stroff + strsize) as usize).unwrap_or(&[]);
        let mut symbols = Vec::with_capacity(nsyms as usize);
        for i in 0..nsyms as usize {
            let base = symoff as usize + i * 16;
            if base + 16 > data.len() {
                break;
            }
            let strx = rd_u32(&data, base)?;
            symbols.push(Sym {
                name_off: strx,
                n_type: data[base + 4],
                n_desc: rd_u16(&data, base + 6)?,
                n_value: rd_u64(&data, base + 8)?,
            });
        }
        let indirect = if let Some(d) = &dysymtab {
            (0..d.nindirectsyms as usize)
                .filter_map(|i| rd_u32(&data, d.indirectsymoff as usize + i * 4).ok())
                .collect()
        } else {
            Vec::new()
        };
        Some(Symtab { symbols, indirect, strings })
    } else {
        None
    };

    // Place each image after all previously loaded images and guest heap
    // allocations. The first image keeps slide 0 (existing tests and callers
    // expect its vmaddr == guest offset), subsequent images are slid so
    // multiple dlopen'ed plugins can coexist in one interpreter.
    let mut image_end = 0usize;
    for seg in &segments {
        if seg.segname == "__PAGEZERO" {
            continue;
        }
        let end = (seg.vmaddr + seg.vmsize) as usize;
        image_end = image_end.max(end);
    }
    if image_end == 0 {
        image_end = 0x1000;
    }
    let first_image = interp.image_slide_cursor == 0;
    let slide = if first_image {
        0usize
    } else {
        align_up(interp.heap_ptr.max(interp.image_slide_cursor).max(0x1000), 0x4000)
    };
    if slide.checked_add(image_end).map_or(true, |end| end >= crate::memory::STACK_BOTTOM) {
        return Err(format!(
            "not enough guest address space to load {} (slide {slide:#x}, image end {:#x})",
            path_name,
            slide.saturating_add(image_end)
        ));
    }
    // Reserve the image span before resolving/binding symbols: symbol
    // resolution may allocate guest strings via guest_alloc(), and those
    // allocations must land after the image rather than inside it.
    let mut heap_start = align_up(slide + image_end, 0x1000);
    if heap_start == 0 {
        heap_start = 0x1000;
    }
    if heap_start > interp.heap_ptr {
        interp.heap_ptr = heap_start;
    }
    if slide + image_end > interp.image_slide_cursor {
        interp.image_slide_cursor = slide + image_end;
    }

    for seg in &segments {
        if seg.segname == "__PAGEZERO" {
            continue;
        }
        let dst = slide + seg.vmaddr as usize;
        let src_start = seg.fileoff as usize;
        let src_end = src_start + seg.filesize as usize;
        if src_end > data.len() {
            return Err(format!("segment {} extends past end of file", seg.segname));
        }
        let slice = &data[src_start..src_end];
        if dst + slice.len() > crate::memory::MEM_SIZE {
            return Err(format!("segment {} ({} bytes at {dst:#x}) does not fit guest memory", seg.segname, slice.len()));
        }
        interp.mem.write(dst, slice)?;
        let tail_start = dst + slice.len();
        let tail_end = slide + (seg.vmaddr + seg.vmsize) as usize;
        if tail_end > tail_start && tail_end <= crate::memory::MEM_SIZE {
            interp.mem.bytes_mut()[tail_start..tail_end].fill(0);
        }
    }

    let segments_ms = t_start.elapsed().as_secs_f64() * 1000.0;
    let t_binding = std::time::Instant::now();

    // Borrow symbol names directly from the mapped file image. The same map
    // is reused for `dlsym` exports at the end of loading.
    let mut local_symbols: HashMap<&str, u64> = HashMap::with_capacity(
        symtab.as_ref().map(|s| s.symbols.len()).unwrap_or(0),
    );
    if let Some(st) = &symtab {
        for sym in &st.symbols {
            let is_section = sym.n_type & 0x0e == 0x0e;
            let is_external = sym.n_type & 0x01 != 0;
            if is_section && is_external && sym.n_value != 0 {
                let name = sym_name(st.strings, sym);
                if name.is_empty() {
                    continue;
                }
                let addr = to_guest(slide + sym.n_value as usize);
                local_symbols.entry(name).or_insert(addr);
                let norm = normalized(name);
                if norm != name {
                    local_symbols.entry(norm).or_insert(addr);
                }
            }
        }
    }

    let symtab_ref = symtab.as_ref();
    let mut resolve_cache: HashMap<String, u64> = HashMap::new();

    let mut resolve = |interp: &mut Interpreter, raw_name: &str, weak: bool| -> Result<u64, String> {
        let name = normalized(raw_name);
        if let Some(&addr) = resolve_cache.get(name) {
            return Ok(addr);
        }
        if RUST_LIBC_SYMBOLS.contains(&name) {
            let addr = if let Some(a) = interp.bridge.addr_for(name) {
                a
            } else {
                interp.bridge.register(name, BridgeKind::RustLibc)
            };
            resolve_cache.insert(name.to_string(), addr);
            return Ok(addr);
        }
        if interp.bridge.lookup(name).is_some() {
            if let Some(addr) = interp.bridge.addr_for(name) {
                resolve_cache.insert(name.to_string(), addr);
                return Ok(addr);
            }
        }
        if let Some(&addr) = local_symbols.get(raw_name).or_else(|| local_symbols.get(name)) {
            resolve_cache.insert(name.to_string(), addr);
            return Ok(addr);
        }
        for prefix in ["OBJC_CLASS_$_", "OBJC_METACLASS_$_"] {
            if let Some(cls_name) = name.strip_prefix(prefix) {
                if let Some(cls) = interp.resolve_objc_class(cls_name) {
                    let mut addr = cls;
                    if prefix == "OBJC_METACLASS_$_" {
                        let meta = if let Some(cb) = interp.bridge.host_object_class {
                            cb(cls)
                        } else {
                            interp
                                .invoke_internal_host("shelled_internal_objc_metaclass", &[cls])
                                .unwrap_or(0)
                        };
                        if meta != 0 {
                            addr = meta;
                        }
                    }
                    // Cache the resolved class/metaclass pointer under its
                    // Mach-O symbol name so repeated binds in this or later
                    // images skip the host resolver callback and hash lookups.
                    interp.bridge.register(name, BridgeKind::NativeAddr(addr));
                    resolve_cache.insert(name.to_string(), addr);
                    return Ok(addr);
                }
                if weak {
                    return Ok(0);
                }
                return Err(format!("ObjC class '{cls_name}' not found in host process"));
            }
        }
        // Fallback: resolve host C symbols visible in the process (tweak
        // dylibs, ValencedTweak helpers, system libraries). Strip exactly the
        // Mach-O underscore prefix so C names beginning with '_' (such as
        // __NSConcreteStackBlock -> _NSConcreteStackBlock) are looked up
        // correctly; try a couple of spellings for robustness.
        // Process-global dlsym results are cached across images: repeated
        // loads of the same imports skip the FFI dlsym round-trips entirely.
        if let Some(&addr) = interp.global_resolve_cache.get(name) {
            resolve_cache.insert(name.to_string(), addr);
            return Ok(addr);
        }
        let stripped = raw_name.strip_prefix('_').unwrap_or(raw_name);
        let mut tried: [&str; 3] = [""; 3];
        let mut ntried = 0usize;
        for cand in [stripped, raw_name, name] {
            if cand.is_empty() || tried[..ntried].iter().any(|&t| t == cand) {
                continue;
            }
            tried[ntried] = cand;
            ntried += 1;
            let cstr = interp.intern_guest_cstr(cand);
            if let Some(addr) = interp.invoke_internal_host("shelled_internal_host_dlsym", &[cstr]) {
                if addr != 0 {
                    interp.bridge.register(name, BridgeKind::NativeAddr(addr));
                    interp.global_resolve_cache.insert(name.to_string(), addr);
                    resolve_cache.insert(name.to_string(), addr);
                    return Ok(addr);
                }
            }
        }
        if weak {
            interp.bridge.register(name, BridgeKind::Null);
            let addr = to_guest(crate::memory::NULL_SENTINEL_OFFSET);
            resolve_cache.insert(name.to_string(), addr);
            return Ok(addr);
        }
        Err(format!(
            "unresolved symbol '{raw_name}': no bridge handler, native symbol, or ObjC class \
             provider registered for it. Register it from the host with \
             shelled_register_callback / shelled_register_native_symbol."
        ))
    };

    if let Some(info) = &dyld_info {
        let seg_by_index: Vec<&Segment> = segments.iter().filter(|s| s.segname != "__PAGEZERO").collect();
        if info.rebase_size > 0 {
            apply_rebase_opcodes(interp, &data, info.rebase_off, info.rebase_size, &seg_by_index, slide)?;
        }
        for (bind_off, bind_size, weak) in [
            (info.bind_off, info.bind_size, false),
            (info.weak_bind_off, info.weak_bind_size, true),
            (info.lazy_bind_off, info.lazy_bind_size, true),
        ] {
            if bind_size == 0 {
                continue;
            }
            let is_lazy = bind_off == info.lazy_bind_off && info.lazy_bind_size > 0;
            let mut state = BindState { symbol: String::new(), ty: 1u64, addend: 0i64, seg_index: 0usize, seg_offset: 0u64 };
            let bytes = data
                .get(bind_off as usize..(bind_off + bind_size) as usize)
                .ok_or("bind opcode stream out of range")?;
            let mut i = 0usize;
            while i < bytes.len() {
                let byte = bytes[i];
                i += 1;
                let opcode = byte >> 4;
                let imm = (byte & 0x0f) as u64;
                match opcode {
                    0x0 => {
                        if is_lazy {
                            continue;
                        }
                        break;
                    }
                    0x1 | 0x3 => {}
                    0x2 => {
                        let (_, n) = read_uleb128(&bytes[i..]);
                        i += n;
                    }
                    0x4 => {
                        let start = i;
                        while i < bytes.len() && bytes[i] != 0 {
                            i += 1;
                        }
                        let sym = String::from_utf8_lossy(&bytes[start..i]);
                        state.symbol.clear();
                        state.symbol.push_str(&sym);
                        i += 1;
                    }
                    0x5 => state.ty = imm,
                    0x6 => {
                        let (v, n) = read_sleb128(&bytes[i..]);
                        state.addend = v;
                        i += n;
                    }
                    0x7 => {
                        state.seg_index = imm as usize;
                        let (v, n) = read_uleb128(&bytes[i..]);
                        state.seg_offset = v;
                        i += n;
                    }
                    0x8 => {
                        let (v, n) = read_uleb128(&bytes[i..]);
                        // dyld encodes negative deltas as two's-complement uleb128.
                        state.seg_offset = state.seg_offset.wrapping_add(v);
                        i += n;
                    }
                    0x9 => {
                        do_bind(interp, &state, &seg_by_index, &mut resolve, weak, slide)?;
                        state.seg_offset = state.seg_offset.wrapping_add(8);
                    }
                    0xA => {
                        do_bind(interp, &state, &seg_by_index, &mut resolve, weak, slide)?;
                        let (v, n) = read_uleb128(&bytes[i..]);
                        state.seg_offset = state.seg_offset.wrapping_add(8).wrapping_add(v);
                        i += n;
                    }
                    0xB => {
                        do_bind(interp, &state, &seg_by_index, &mut resolve, weak, slide)?;
                        state.seg_offset = state.seg_offset.wrapping_add((imm + 1) * 8);
                    }
                    0xC => {
                        let (count, n1) = read_uleb128(&bytes[i..]);
                        i += n1;
                        let (skip, n2) = read_uleb128(&bytes[i..]);
                        i += n2;
                        for _ in 0..count {
                            do_bind(interp, &state, &seg_by_index, &mut resolve, weak, slide)?;
                            state.seg_offset = state.seg_offset.wrapping_add(8).wrapping_add(skip);
                        }
                    }
                    0xD => {
                        return Err("threaded bind opcodes are unsupported; rebuild the plugin with -Wl,-no_fixup_chains or an older deployment target".to_string());
                    }
                    _ => return Err(format!("unknown bind opcode {opcode:#x}")),
                }
            }
        }
    }

    if let Some((cf_off, cf_size)) = chained_fixups {
        apply_chained_fixups(interp, &data, cf_off, cf_size, &mut resolve, slide)?;
    }

    if let Some(st) = symtab_ref {
        for seg in &segments {
            for sec in &seg.sections {
                let sect_type = (sec.flags & 0xff) as u8;
                if sect_type == S_LAZY_SYMBOL_POINTERS || sect_type == S_NON_LAZY_SYMBOL_POINTERS {
                    let count = (sec.size / 8) as usize;
                    for j in 0..count {
                        let ind_idx = sec.reserved1 as usize + j;
                        let Some(&sym_idx) = st.indirect.get(ind_idx) else { continue };
                        let Some(sym) = st.symbols.get(sym_idx as usize) else { continue };
                        let slot_off = slide + sec.addr as usize + j * 8;
                        let current = interp.mem.read_u64(slot_off).unwrap_or(0);
                        if current != 0 {
                            continue;
                        }
                        let sym_name_str = sym_name(st.strings, sym);
                        if normalized(sym_name_str) == "dyld_stub_binder" {
                            continue;
                        }
                        let weak = sym.n_desc & 0x40 != 0;
                        match resolve(interp, sym_name_str, weak) {
                            Ok(addr) => {
                                let _ = interp.mem.write_u64(slot_off, addr);
                            }
                            Err(e) => {
                                if sect_type == S_LAZY_SYMBOL_POINTERS {
                                    interp.log_line(&format!("lazy symbol {} left unbound: {e}", sym_name_str));
                                } else {
                                    return Err(e);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let binding_ms = t_binding.elapsed().as_secs_f64() * 1000.0;
    let t_exports = std::time::Instant::now();
    let mut exports: HashMap<String, u64> = HashMap::with_capacity(local_symbols.len());
    for (name, addr) in &local_symbols {
        exports.insert((*name).to_string(), *addr);
    }
    if let Some((tout, tsize)) = exports_trie {
        if tsize > 0 {
            if let Some(bytes) = data.get(tout as usize..(tout + tsize) as usize) {
                parse_export_trie(bytes, slide, &mut exports);
            }
        }
    }
    if exports.is_empty() {
        let mut off2 = 32usize;
        for _ in 0..ncmds {
            if off2 + 8 > data.len() {
                break;
            }
            let cmd = rd_u32(&data, off2).unwrap_or(0);
            let cmdsize = rd_u32(&data, off2 + 4).unwrap_or(0) as usize;
            if cmd == LC_MAIN {
                if let Ok(entryoff) = rd_u64(&data, off2 + 8) {
                    exports.insert("__main".to_string(), to_guest(slide + entryoff as usize));
                }
            }
            if cmdsize == 0 {
                break;
            }
            off2 += cmdsize;
        }
    }

    let mut constructors: Vec<u64> = Vec::new();
    for seg in &segments {
        for sec in &seg.sections {
            if (sec.flags & 0xff) as u8 == S_MOD_INIT_FUNC_POINTERS {
                let count = (sec.size / 8) as usize;
                for j in 0..count {
                    if let Ok(v) = interp.mem.read_u64(slide + sec.addr as usize + j * 8) {
                        if v != 0 {
                            constructors.push(v);
                        }
                    }
                }
            }
        }
    }

    let exports_ms = t_exports.elapsed().as_secs_f64() * 1000.0;
    // Register guest image TLS metadata (`__thread_vars` descriptors and the
    // `__thread_data`/`__thread_bss` template) so guest TLV access resolves
    // through the interpreter instead of dyld's real __tlv_bootstrap.
    {
        let mut vars: Option<(u64, u64)> = None;
        let mut data: Option<(u64, u64)> = None;
        let mut bss_size: u64 = 0;
        for seg in &segments {
            if seg.segname == "__PAGEZERO" {
                continue;
            }
            for sec in &seg.sections {
                match sec.sectname.as_str() {
                    "__thread_vars" => vars = Some((sec.addr, sec.size)),
                    "__thread_data" => data = Some((sec.addr, sec.size)),
                    "__thread_bss" => bss_size = sec.size,
                    _ => {}
                }
            }
        }
        if let Some((vars_addr, vars_size)) = vars {
            let (data_addr, data_size) = data.unwrap_or((0, 0));
            let mut size = (data_size + bss_size) as usize;
            size = (size + 15) & !15;
            if size < 16 {
                size = 16;
            }
            let desc_lo = to_guest(slide + vars_addr as usize);
            let template_addr = if data_size > 0 {
                to_guest(slide + data_addr as usize)
            } else {
                0
            };
            // Ensure every descriptor's thunk points at our guest TLV
            // handler (never dyld's real __tlv_bootstrap, which would abort
            // on a guest-image descriptor).
            let tlv_stub = if let Some(a) = interp.bridge.addr_for("tlv_bootstrap") {
                a
            } else {
                interp.bridge.register("tlv_bootstrap", BridgeKind::RustLibc)
            };
            let desc_count = (vars_size / 24) as usize;
            for i in 0..desc_count {
                if let Some(off) = to_offset(desc_lo.wrapping_add((i * 24) as u64)) {
                    let _ = interp.mem.write_u64(off, tlv_stub);
                }
            }
            interp.register_tls_region(crate::interpreter::GuestTlsRegion {
                desc_lo,
                desc_hi: desc_lo.wrapping_add(vars_size),
                template_addr,
                template_len: data_size as usize,
                size,
            });
        }
    }
    let t_objc = std::time::Instant::now();
    // Parse and register ObjC metadata (classes, protocols, selrefs) now
    // that pointers are rebased/bound, before constructors run.
    let mut section_infos = Vec::new();
    for seg in &segments {
        if seg.segname == "__PAGEZERO" {
            continue;
        }
        for sec in &seg.sections {
            section_infos.push(crate::objc::SectionInfo {
                sectname: sec.sectname.clone(),
                guest_addr: to_guest(slide + sec.addr as usize),
                size: sec.size,
            });
        }
    }
    crate::objc::load_image(interp, &section_infos)?;
    let objc_ms = t_objc.elapsed().as_secs_f64() * 1000.0;
    interp.log_line(&format!(
        "load {}: segments {:.1}ms, bind {:.1}ms, exports {:.1}ms, objc {:.1}ms",
        path_name, segments_ms, binding_ms, exports_ms, objc_ms
    ));

    Ok(LoadedImage {
        name: path_name.to_string(),
        exports,
        constructors,
        size: data.len(),
    })
}

#[derive(Clone, Debug)]
struct Dysymtab {
    indirectsymoff: u32,
    nindirectsyms: u32,
}

#[derive(Clone, Debug)]
struct DyldInfo {
    rebase_off: u32,
    rebase_size: u32,
    bind_off: u32,
    bind_size: u32,
    weak_bind_off: u32,
    weak_bind_size: u32,
    lazy_bind_off: u32,
    lazy_bind_size: u32,
}

struct BindState {
    symbol: String,
    ty: u64,
    addend: i64,
    seg_index: usize,
    seg_offset: u64,
}

fn do_bind<F>(
    interp: &mut Interpreter,
    state: &BindState,
    segs: &[&Segment],
    resolve: &mut F,
    weak: bool,
    slide: usize,
) -> Result<(), String>
where
    F: FnMut(&mut Interpreter, &str, bool) -> Result<u64, String>,
{
    if normalized(&state.symbol) == "dyld_stub_binder" {
        return Ok(());
    }
    let seg = segs
        .get(state.seg_index)
        .ok_or_else(|| format!("bind segment index {} out of range", state.seg_index))?;
    let slot_off = slide + (seg.vmaddr + state.seg_offset) as usize;
    let value = resolve(interp, &state.symbol, weak)?;
    let value = value.wrapping_add(state.addend as u64);
    match state.ty {
        1 => interp.mem.write_u64(slot_off, value),
        2 => interp.mem.write_u32(slot_off, value as u32),
        3 => {
            let pc = to_guest(slot_off) as i64;
            let delta = value as i64 - pc;
            interp.mem.write_u32(slot_off, delta as u32)
        }
        t => Err(format!("unsupported bind type {t}")),
    }
}

fn apply_rebase_opcodes(
    interp: &mut Interpreter,
    data: &[u8],
    off: u32,
    size: u32,
    segs: &[&Segment],
    slide: usize,
) -> Result<(), String> {
    let bytes = data
        .get(off as usize..(off + size) as usize)
        .ok_or("rebase opcode stream out of range")?;
    let mut seg_index = 0usize;
    let mut seg_offset: u64 = 0;
    let mut ty: u64 = 1;
    let mut i = 0usize;
    while i < bytes.len() {
        let byte = bytes[i];
        i += 1;
        let opcode = byte >> 4;
        let imm = (byte & 0x0f) as u64;
        match opcode {
            0x0 => break,
            0x1 => ty = imm,
            0x2 => {
                seg_index = imm as usize;
                let (v, n) = read_uleb128(&bytes[i..]);
                seg_offset = v;
                i += n;
            }
            0x3 => {
                let (v, n) = read_uleb128(&bytes[i..]);
                seg_offset += v;
                i += n;
            }
            0x4 => seg_offset += imm * 8,
            0x5 => {
                for _ in 0..imm {
                    do_rebase(interp, segs, seg_index, seg_offset, ty, slide)?;
                    seg_offset += 8;
                }
            }
            0x6 => {
                let (count, n) = read_uleb128(&bytes[i..]);
                i += n;
                for _ in 0..count {
                    do_rebase(interp, segs, seg_index, seg_offset, ty, slide)?;
                    seg_offset += 8;
                }
            }
            0x7 => {
                do_rebase(interp, segs, seg_index, seg_offset, ty, slide)?;
                let (v, n) = read_uleb128(&bytes[i..]);
                seg_offset = seg_offset.wrapping_add(8).wrapping_add(v);
                i += n;
            }
            0x8 => {
                let (count, n1) = read_uleb128(&bytes[i..]);
                i += n1;
                let (skip, n2) = read_uleb128(&bytes[i..]);
                i += n2;
                for _ in 0..count {
                    do_rebase(interp, segs, seg_index, seg_offset, ty, slide)?;
                    seg_offset = seg_offset.wrapping_add(8).wrapping_add(skip);
                }
            }
            _ => return Err(format!("unknown rebase opcode {opcode:#x}")),
        }
    }
    Ok(())
}

fn do_rebase(
    interp: &mut Interpreter,
    segs: &[&Segment],
    seg_index: usize,
    seg_offset: u64,
    ty: u64,
    slide: usize,
) -> Result<(), String> {
    let seg = segs.get(seg_index).ok_or("rebase segment index out of range")?;
    let slot_off = slide + (seg.vmaddr + seg_offset) as usize;
    if ty == 1 {
        let v = interp.mem.read_u64(slot_off)?;
        interp.mem.write_u64(slot_off, to_guest(slide + v as usize))
    } else {
        Ok(())
    }
}


fn parse_export_trie(bytes: &[u8], slide: usize, exports: &mut HashMap<String, u64>) {
    fn walk(bytes: &[u8], node_off: usize, prefix: &str, slide: usize,
            exports: &mut HashMap<String, u64>, depth: usize) {
        if depth > 64 || node_off >= bytes.len() { return; }
        let mut p = node_off;
        let (term_size, n) = read_uleb128(&bytes[p..]);
        p += n;
        if term_size != 0 {
            let term_end = p.saturating_add(term_size as usize).min(bytes.len());
            if p < term_end {
                let (flags, n1) = read_uleb128(&bytes[p..term_end]);
                p += n1;
                if flags & 0x08 != 0 {
                    // Re-export: ordinal + optional import name; skip.
                } else {
                    let (addr, _n2) = read_uleb128(&bytes[p..term_end]);
                    if addr != 0 && !prefix.is_empty() {
                        let guest = to_guest(slide + addr as usize);
                        exports.insert(prefix.to_string(), guest);
                        exports.insert(normalize(prefix), guest);
                    }
                }
            }
            p = term_end;
        }
        if p >= bytes.len() { return; }
        let child_count = bytes[p];
        p += 1;
        for _ in 0..child_count {
            if p >= bytes.len() { break; }
            let start = p;
            while p < bytes.len() && bytes[p] != 0 { p += 1; }
            let edge = String::from_utf8_lossy(&bytes[start..p]).into_owned();
            if p < bytes.len() { p += 1; } else { break; }
            if p >= bytes.len() { break; }
            let (child_off, n3) = read_uleb128(&bytes[p..]);
            p += n3;
            let mut full = String::with_capacity(prefix.len() + edge.len());
            full.push_str(prefix);
            full.push_str(&edge);
            walk(bytes, child_off as usize, &full, slide, exports, depth + 1);
        }
    }
    walk(bytes, 0, "", slide, exports, 0);
}

fn apply_chained_fixups<F>(
    interp: &mut Interpreter,
    data: &[u8],
    cf_off: u32,
    cf_size: u32,
    resolve: &mut F,
    slide: usize,
) -> Result<(), String>
where
    F: FnMut(&mut Interpreter, &str, bool) -> Result<u64, String>,
{
    let base = cf_off as usize;
    let end = base.checked_add(cf_size as usize).ok_or("chained fixups overflow")?;
    if end > data.len() || cf_size < 32 {
        return Err("truncated LC_DYLD_CHAINED_FIXUPS".to_string());
    }
    let fixups_version = rd_u32(data, base)?;
    if fixups_version != 0 {
        return Err(format!("unsupported chained fixups version {fixups_version}"));
    }
    let starts_off = rd_u32(data, base + 4)? as usize;
    let imports_off = rd_u32(data, base + 8)? as usize;
    let symbols_off = rd_u32(data, base + 12)? as usize;
    let imports_count = rd_u32(data, base + 16)? as usize;
    let imports_format = rd_u32(data, base + 20)?;
    let symbols_format = rd_u32(data, base + 24)?;
    if symbols_format != 0 {
        return Err(format!("compressed chained-fixup symbol table format {symbols_format} unsupported"));
    }
    // Parse imports.
    struct ChainedImport { name: String, weak: bool, addend: i64 }
    let mut imports: Vec<ChainedImport> = Vec::with_capacity(imports_count);
    let sym_base = base.checked_add(symbols_off).ok_or("chained symbols overflow")?;
    if sym_base > data.len() { return Err("chained symbols out of range".to_string()); }
    let imp_base = base.checked_add(imports_off).ok_or("chained imports overflow")?;
    for i in 0..imports_count {
        let (lib_ordinal, weak, name_off, addend) = match imports_format {
            1 => {
                let o = imp_base + i * 4;
                let v = rd_u32(data, o)?;
                ((v & 0xFF) as u64, (v & 0x100) != 0, (v >> 9) as usize, 0i64)
            }
            2 => {
                let o = imp_base + i * 8;
                let v = rd_u32(data, o)?;
                let a = rd_u32(data, o + 4)? as i32 as i64;
                ((v & 0xFF) as u64, (v & 0x100) != 0, (v >> 9) as usize, a)
            }
            3 => {
                let o = imp_base + i * 16;
                let v = rd_u64(data, o)?;
                let a = rd_u64(data, o + 8)? as i64;
                ((v & 0xFFFF) as u64, (v & 0x10000) != 0,
                 ((v >> 32) & 0xFFFF_FFFF) as usize, a)
            }
            f => return Err(format!("unsupported chained imports format {f}")),
        };
        let _ = lib_ordinal;
        let name = cstr_at(data, sym_base + name_off);
        imports.push(ChainedImport { name, weak, addend });
    }

    // Resolve every import exactly once before walking the pointer chains:
    // large arm64 images can hold 10^4-10^5 chained slots sharing a handful
    // of imports, so per-slot resolution (hash lookups + possible host
    // dlsym round-trips) dominates the fixup pass otherwise.
    let mut resolved_imports: Vec<u64> = Vec::with_capacity(imports.len());
    for imp in &imports {
        let addr = resolve(interp, &imp.name, imp.weak)?;
        resolved_imports.push(addr.wrapping_add(imp.addend as u64));
    }

    let starts_base = base + starts_off;
    let seg_count = rd_u32(data, starts_base)? as usize;
    if starts_base + 4 + seg_count * 4 > data.len() {
        return Err("chained starts_in_image out of range".to_string());
    }
    for seg_idx in 0..seg_count {
        let seg_info_rel = rd_u32(data, starts_base + 4 + seg_idx * 4)? as usize;
        if seg_info_rel == 0 { continue; }
        let si = starts_base + seg_info_rel;
        if si + 22 > data.len() { return Err("chained starts_in_segment out of range".to_string()); }
        let _size = rd_u32(data, si)?;
        let page_size = rd_u16(data, si + 4)? as usize;
        let pointer_format = rd_u16(data, si + 6)?;
        let segment_offset = rd_u64(data, si + 8)? as usize;
        let _max_valid = rd_u32(data, si + 16)?;
        let page_count = rd_u16(data, si + 20)? as usize;
        let page_array = si + 22;
        if page_array + page_count * 2 > data.len() { return Err("chained page_start out of range".to_string()); }
        if pointer_format != 2 && pointer_format != 6 {
            return Err(format!("unsupported chained pointer format {pointer_format} (arm64e/auth formats not supported)"));
        }
        for page_idx in 0..page_count {
            let ps = rd_u16(data, page_array + page_idx * 2)?;
            if ps == 0xFFFF { continue; }
            // Collect chain starts into a stack buffer; multi-start lists
            // longer than the buffer fall back to a heap Vec (rare).
            let mut starts_buf = [0usize; 128];
            let mut starts_len = 0usize;
            let mut starts_vec: Option<Vec<usize>> = None;
            macro_rules! push_start {
                ($v:expr) => {{
                    if let Some(vec) = &mut starts_vec {
                        vec.push($v);
                    } else if starts_len < starts_buf.len() {
                        starts_buf[starts_len] = $v;
                        starts_len += 1;
                    } else {
                        starts_vec = Some(starts_buf[..starts_len].to_vec());
                        starts_vec.as_mut().unwrap().push($v);
                    }
                }};
            }
            if ps & 0x8000 == 0 {
                push_start!(ps as usize);
            } else {
                let multi_idx = (ps & 0x7FFF) as usize;
                let ov = page_array + page_count * 2 + multi_idx * 2;
                let mut k = 0usize;
                loop {
                    if ov + k * 2 + 2 > data.len() || k > 4096 { break; }
                    let v = rd_u16(data, ov + k * 2)?;
                    push_start!((v & 0x7FFF) as usize);
                    k += 1;
                    if v & 0x8000 != 0 { break; }
                }
            }
            let starts_slice: &[usize] = if let Some(vec) = &starts_vec {
                vec.as_slice()
            } else {
                &starts_buf[..starts_len]
            };
            for &start in starts_slice {
                let mut slot_off = segment_offset
                    .wrapping_add(page_idx.wrapping_mul(page_size))
                    .wrapping_add(start);
                let mut guard = 0usize;
                loop {
                    guard += 1;
                    if guard > 1_000_000 { return Err("chained fixup loop detected".to_string()); }
                    let guest_slot = slide + slot_off;
                    if guest_slot + 8 > crate::memory::MEM_SIZE {
                        return Err("chained fixup slot outside guest memory".to_string());
                    }
                    // One bounds check, then raw unaligned access (guard
                    // band covers the 8-byte read/write). guest_slot is a
                    // guest offset (slide is an offset).
                    let p = unsafe { interp.mem.raw_mut_ptr().add(guest_slot) };
                    let raw = unsafe { u64::from_le(std::ptr::read_unaligned(p as *const u64)) };
                    let next = ((raw >> 51) & 0xFFF) as usize;
                    let is_bind = (raw >> 63) != 0;
                    if is_bind {
                        let ordinal = (raw & 0xFF_FFFF) as usize;
                        let addend8 = ((raw >> 24) & 0xFF) as i64;
                        let base_val = resolved_imports.get(ordinal)
                            .copied()
                            .ok_or_else(|| format!("chained import ordinal {ordinal} out of range"))?;
                        let value = base_val.wrapping_add(addend8 as u64);
                        unsafe { std::ptr::write_unaligned(p as *mut u64, value.to_le()) };
                    } else {
                        let target = (raw & 0x0000_000F_FFFF_FFFF) as usize;
                        let high8 = ((raw >> 36) & 0xFF) as u64;
                        let mut value = interp.mem.addr(slide + target);
                        if high8 != 0 {
                            value = (value & 0x00FF_FFFF_FFFF_FFFF) | (high8 << 56);
                        }
                        unsafe { std::ptr::write_unaligned(p as *mut u64, value.to_le()) };
                    }
                    if next == 0 { break; }
                    slot_off = slot_off.wrapping_add(next * 4);
                }
            }
        }
    }
    Ok(())
}

pub fn read_uleb128(b: &[u8]) -> (u64, usize) {
    let mut result: u64 = 0;
    let mut shift = 0;
    let mut i = 0;
    while i < b.len() && i < 10 {
        let byte = b[i];
        result |= ((byte & 0x7f) as u64) << shift;
        i += 1;
        if byte & 0x80 == 0 {
            break;
        }
        shift += 7;
    }
    (result, i)
}

pub fn read_sleb128(b: &[u8]) -> (i64, usize) {
    let mut result: i64 = 0;
    let mut shift = 0;
    let mut i = 0;
    while i < b.len() && i < 10 {
        let byte = b[i];
        result |= ((byte & 0x7f) as i64) << shift;
        shift += 7;
        i += 1;
        if byte & 0x80 == 0 {
            if shift < 64 && (byte & 0x40) != 0 {
                result |= -1i64 << shift;
            }
            break;
        }
    }
    (result, i)
}

pub fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}
