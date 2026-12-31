//! Guest Objective-C image support.
//!
//! Parses the ObjC metadata clang emits into `__objc_classlist`,
//! `__objc_catlist`, `__objc_selrefs`, and `__objc_const`, then asks the
//! host ObjC runtime (through the bridge) to allocate/register the
//! classes, protocols, methods, and ivars. Guest `objc_msgSend` receivers
//! that are guest class/metaclass structs are translated to the real host
//! Class pointers by `shelled_objc_resolve_class`.
//!
//! Guest classes are real host classes whose method IMPs are native
//! trampolines back into the interpreter (`shelled_make_hook_imp`), so
//! host code can send normal ObjC messages to plugin objects (for example
//! Valenced calling `[plugin start:scope]` after `ValencedPluginMain`).
//!
//! Guest constant strings and blocks are materialized as host objects at
//! host-call boundaries; ivar accesses to host objects read/write host memory
//! directly. FP and struct method signatures are supported by the bridge.

use std::collections::HashMap;

use crate::interpreter::Interpreter;
use crate::memory::to_offset;

#[derive(Clone, Debug)]
pub struct ObjCMethod {
    pub selector: String,
    pub types: String,
    pub imp: u64,
}

#[derive(Clone, Debug)]
pub struct ObjCProperty {
    pub name: String,
    pub attributes: String,
}

#[derive(Clone, Debug)]
pub struct ObjCIvar {
    pub name: String,
    pub types: String,
    pub size: u32,
    pub alignment: u32,
    pub offset: u32,
}

#[derive(Clone, Debug)]
pub struct ObjCProtocol {
    pub name: String,
    pub protocols: Vec<String>,
    pub instance_methods: Vec<ObjCMethod>,
    pub class_methods: Vec<ObjCMethod>,
    pub optional_instance_methods: Vec<ObjCMethod>,
    pub optional_class_methods: Vec<ObjCMethod>,
    pub instance_properties: Vec<ObjCProperty>,
    pub class_properties: Vec<ObjCProperty>,
}

#[derive(Clone, Debug)]
pub struct ObjCClass {
    pub name: String,
    pub guest_addr: u64,
    pub meta_addr: u64,
    pub super_ptr: u64,
    pub instance_size: u32,
    pub instance_methods: Vec<ObjCMethod>,
    pub class_methods: Vec<ObjCMethod>,
    pub protocol_names: Vec<String>,
    pub ivars: Vec<ObjCIvar>,
    pub properties: Vec<ObjCProperty>,
    pub class_properties: Vec<ObjCProperty>,
    pub host_class: u64,
    pub host_meta: u64,
    pub registered: bool,
    pub registering: bool,
}

#[derive(Clone, Debug)]
struct ObjCCategory {
    pub name: String,
    pub class_ptr: u64,
    pub instance_methods: Vec<ObjCMethod>,
    pub class_methods: Vec<ObjCMethod>,
    pub protocol_names: Vec<String>,
    pub instance_properties: Vec<ObjCProperty>,
    pub class_properties: Vec<ObjCProperty>,
}

#[repr(C)]
struct ShelledBatchMethod {
    selector: *const std::os::raw::c_char,
    types: *const std::os::raw::c_char,
    imp: u64,
    sel_out: u64,
    flags: u32,
    _pad: u32,
}

#[repr(C)]
struct ShelledBatchIvar {
    name: *const std::os::raw::c_char,
    types: *const std::os::raw::c_char,
    size: u64,
    alignment: u64,
}

#[repr(C)]
struct ShelledBatchClass {
    name: *const std::os::raw::c_char,
    super_class: u64,
    instance_size: u64,
    methods: *mut ShelledBatchMethod,
    method_count: u64,
    ivars: *const ShelledBatchIvar,
    ivar_count: u64,
    protocols: *const u64,
    protocol_count: u64,
}

#[repr(C)]
struct ShelledBatchProtocolMethod {
    selector: *const std::os::raw::c_char,
    types: *const std::os::raw::c_char,
    flags: u32,
    _pad: u32,
}

/// One Mach-O section as seen by the loader.
#[derive(Clone, Debug)]
pub struct SectionInfo {
    pub sectname: String,
    pub guest_addr: u64,
    pub size: u64,
}

struct Ranges {
    selrefs: Option<(u64, u64)>,
}

// ---- guest memory helpers -------------------------------------------------

fn read_u32(it: &Interpreter, addr: u64) -> Option<u32> {
    let off = to_offset(addr)?;
    it.mem.read_u32(off).ok()
}

fn read_u64(it: &Interpreter, addr: u64) -> Option<u64> {
    let off = to_offset(addr)?;
    it.mem.read_u64(off).ok()
}

fn read_cstr(it: &Interpreter, addr: u64) -> Option<String> {
    to_offset(addr)?;
    it.mem.read_cstr(addr).ok()
}

pub fn alloc_guest_cstr(it: &mut Interpreter, s: &str) -> u64 {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0);
    match it.guest_alloc(bytes.len(), 8) {
        Ok(addr) => {
            if it.mem.write_bytes_at(addr, &bytes).is_ok() {
                addr
            } else {
                0
            }
        }
        Err(_) => 0,
    }
}

fn find_section<'a>(sections: &'a [SectionInfo], name: &str) -> Option<&'a SectionInfo> {
    sections.iter().find(|s| s.sectname == name)
}

// ---- metadata parsing -----------------------------------------------------

/// Resolve a selector name pointer from a method list.
///
/// `direct` is true when the pointer is the selector name string itself
/// (relative lists with direct selectors, or big lists before the runtime
/// rewrites them). Otherwise `addr` is a slot in `__objc_selrefs` whose
/// 8-byte value points at the selector name string.
fn selector_name(it: &Interpreter, addr: u64, selrefs: Option<(u64, u64)>, direct: bool) -> String {
    let in_selrefs = selrefs
        .map(|(start, end)| addr >= start && addr < end)
        .unwrap_or(false)
        || !direct;
    if in_selrefs {
        if let Some(v) = read_u64(it, addr) {
            if to_offset(v).is_some() {
                if let Some(name) = read_cstr(it, v) {
                    if !name.is_empty() {
                        return name;
                    }
                }
            }
        }
    }
    if let Some(name) = read_cstr(it, addr) {
        return name;
    }
    // Last resort: maybe the slot already holds a host SEL pointer. The
    // selector name is not recoverable from guest memory in that case.
    String::new()
}

fn parse_method_list(
    it: &Interpreter,
    list_addr: u64,
    selrefs: Option<(u64, u64)>,
    protocol_only: bool,
) -> Vec<ObjCMethod> {
    let mut out = Vec::new();
    if to_offset(list_addr).is_none() {
        return out;
    }
    let Some(header) = read_u32(it, list_addr) else { return out };
    let count = read_u32(it, list_addr + 4).unwrap_or(0) as usize;
    let relative = header & 0x8000_0000 != 0;
    let direct_selectors = header & 0x4000_0000 != 0;
    let entsize = (header & 0xFFFF) as u64;
    let entsize = if relative {
        if entsize < 12 { 12 } else { entsize }
    } else if entsize < 24 {
        24
    } else {
        entsize
    };
    let mut entry = list_addr + 8;
    for _ in 0..count.min(4096) {
        if relative {
            let name_rel = read_u32(it, entry).unwrap_or(0) as i32 as i64;
            let types_rel = read_u32(it, entry + 4).unwrap_or(0) as i32 as i64;
            let imp_rel = read_u32(it, entry + 8).unwrap_or(0) as i32 as i64;
            let name_addr = (entry as i64 + name_rel) as u64;
            let types_addr = (entry as i64 + 4 + types_rel) as u64;
            let imp_addr = if protocol_only {
                0
            } else {
                (entry as i64 + 8 + imp_rel) as u64
            };
            let selector = selector_name(it, name_addr, selrefs, direct_selectors);
            let types = read_cstr(it, types_addr).unwrap_or_default();
            if !selector.is_empty() {
                out.push(ObjCMethod {
                    selector,
                    types,
                    imp: if protocol_only { 0 } else { imp_addr },
                });
            }
        } else {
            let name_addr = read_u64(it, entry).unwrap_or(0);
            let types_addr = read_u64(it, entry + 8).unwrap_or(0);
            let imp_addr = if protocol_only { 0 } else { read_u64(it, entry + 16).unwrap_or(0) };
            let selector = selector_name(it, name_addr, selrefs, true);
            let types = read_cstr(it, types_addr).unwrap_or_default();
            if !selector.is_empty() {
                out.push(ObjCMethod {
                    selector,
                    types,
                    imp: if protocol_only { 0 } else { imp_addr },
                });
            }
        }
        entry += entsize;
    }
    out
}

fn parse_property_list(it: &Interpreter, list_addr: u64) -> Vec<ObjCProperty> {
    let mut out = Vec::new();
    if to_offset(list_addr).is_none() {
        return out;
    }
    let entsize = read_u32(it, list_addr).unwrap_or(0) as u64;
    let count = read_u32(it, list_addr + 4).unwrap_or(0) as usize;
    if entsize < 16 {
        return out;
    }
    let mut entry = list_addr + 8;
    for _ in 0..count.min(4096) {
        let name_addr = read_u64(it, entry).unwrap_or(0);
        let attrs_addr = read_u64(it, entry + 8).unwrap_or(0);
        let name = read_cstr(it, name_addr).unwrap_or_default();
        let attributes = read_cstr(it, attrs_addr).unwrap_or_default();
        if !name.is_empty() {
            out.push(ObjCProperty { name, attributes });
        }
        entry += entsize;
    }
    out
}

fn parse_ivar_list(it: &Interpreter, list_addr: u64) -> Vec<ObjCIvar> {
    let mut out = Vec::new();
    if to_offset(list_addr).is_none() {
        return out;
    }
    let entsize = read_u32(it, list_addr).unwrap_or(0) as u64;
    let count = read_u32(it, list_addr + 4).unwrap_or(0) as usize;
    let entsize = if entsize < 32 { 32 } else { entsize };
    let mut entry = list_addr + 8;
    for _ in 0..count.min(1024) {
        let offset_ptr = read_u64(it, entry).unwrap_or(0);
        let name_addr = read_u64(it, entry + 8).unwrap_or(0);
        let type_addr = read_u64(it, entry + 16).unwrap_or(0);
        let alignment = read_u32(it, entry + 24).unwrap_or(0);
        let size = read_u32(it, entry + 28).unwrap_or(0);
        let offset = read_u32(it, offset_ptr).unwrap_or(0);
        let name = read_cstr(it, name_addr).unwrap_or_default();
        let types = read_cstr(it, type_addr).unwrap_or_default();
        if !name.is_empty() {
            out.push(ObjCIvar { name, types, size, alignment, offset });
        }
        entry += entsize;
    }
    out
}

fn parse_protocol(
    it: &Interpreter,
    proto_addr: u64,
    selrefs: Option<(u64, u64)>,
    all: &mut HashMap<String, ObjCProtocol>,
    order: &mut Vec<String>,
) -> Option<String> {
    if to_offset(proto_addr).is_none() {
        return None;
    }
    let name_addr = read_u64(it, proto_addr + 8)?;
    let name = read_cstr(it, name_addr)?;
    if name.is_empty() {
        return None;
    }
    if all.contains_key(&name) {
        return Some(name);
    }
    // Insert a placeholder first so recursive protocol graphs terminate.
    all.insert(
        name.clone(),
        ObjCProtocol {
            name: name.clone(),
            protocols: Vec::new(),
            instance_methods: Vec::new(),
            class_methods: Vec::new(),
            optional_instance_methods: Vec::new(),
            optional_class_methods: Vec::new(),
            instance_properties: Vec::new(),
            class_properties: Vec::new(),
        },
    );

    let mut adopted = Vec::new();
    let proto_list = read_u64(it, proto_addr + 16).unwrap_or(0);
    for p in parse_protocol_list_raw(it, proto_list) {
        if let Some(n) = parse_protocol(it, p, selrefs, all, order) {
            adopted.push(n);
        }
    }

    let instance_methods =
        parse_method_list(it, read_u64(it, proto_addr + 24).unwrap_or(0), selrefs, true);
    let class_methods =
        parse_method_list(it, read_u64(it, proto_addr + 32).unwrap_or(0), selrefs, true);
    let optional_instance_methods =
        parse_method_list(it, read_u64(it, proto_addr + 40).unwrap_or(0), selrefs, true);
    let optional_class_methods =
        parse_method_list(it, read_u64(it, proto_addr + 48).unwrap_or(0), selrefs, true);
    let instance_properties = parse_property_list(it, read_u64(it, proto_addr + 56).unwrap_or(0));
    let class_properties = parse_property_list(it, read_u64(it, proto_addr + 88).unwrap_or(0));

    all.insert(
        name.clone(),
        ObjCProtocol {
            name: name.clone(),
            protocols: adopted,
            instance_methods,
            class_methods,
            optional_instance_methods,
            optional_class_methods,
            instance_properties,
            class_properties,
        },
    );
    order.push(name.clone());
    Some(name)
}

fn parse_protocol_list_raw(it: &Interpreter, list_addr: u64) -> Vec<u64> {
    let mut out = Vec::new();
    if to_offset(list_addr).is_none() {
        return out;
    }
    let count = read_u64(it, list_addr).unwrap_or(0) as usize;
    for i in 0..count.min(1024) {
        let p = read_u64(it, list_addr + 8 + (i as u64) * 8).unwrap_or(0);
        if to_offset(p).is_some() {
            out.push(p);
        }
    }
    out
}

fn parse_protocol_list(
    it: &Interpreter,
    list_addr: u64,
    selrefs: Option<(u64, u64)>,
    all: &mut HashMap<String, ObjCProtocol>,
    order: &mut Vec<String>,
) -> Vec<String> {
    let mut names = Vec::new();
    for p in parse_protocol_list_raw(it, list_addr) {
        if let Some(n) = parse_protocol(it, p, selrefs, all, order) {
            names.push(n);
        }
    }
    names
}

struct ClassRo {
    instance_size: u32,
    name: String,
    methods: Vec<ObjCMethod>,
    protocols: Vec<String>,
    ivars: Vec<ObjCIvar>,
    properties: Vec<ObjCProperty>,
}

fn parse_class_ro(
    it: &Interpreter,
    ro_addr: u64,
    selrefs: Option<(u64, u64)>,
    proto_map: &mut HashMap<String, ObjCProtocol>,
    proto_order: &mut Vec<String>,
    is_meta: bool,
) -> Option<ClassRo> {
    if to_offset(ro_addr).is_none() {
        return None;
    }
    let instance_size = read_u32(it, ro_addr + 8)?;
    let name_addr = read_u64(it, ro_addr + 24)?;
    let name = read_cstr(it, name_addr)?;
    let base_methods = read_u64(it, ro_addr + 32).unwrap_or(0);
    let base_protocols = read_u64(it, ro_addr + 40).unwrap_or(0);
    let ivars = if is_meta {
        Vec::new()
    } else {
        parse_ivar_list(it, read_u64(it, ro_addr + 48).unwrap_or(0))
    };
    let properties = parse_property_list(it, read_u64(it, ro_addr + 64).unwrap_or(0));
    let methods = parse_method_list(it, base_methods, selrefs, false);
    let protocols = parse_protocol_list(it, base_protocols, selrefs, proto_map, proto_order);
    Some(ClassRo { instance_size, name, methods, protocols, ivars, properties })
}

fn parse_class(
    it: &Interpreter,
    class_addr: u64,
    selrefs: Option<(u64, u64)>,
    proto_map: &mut HashMap<String, ObjCProtocol>,
    proto_order: &mut Vec<String>,
) -> Option<ObjCClass> {
    if to_offset(class_addr).is_none() {
        return None;
    }
    let meta_addr = read_u64(it, class_addr).unwrap_or(0);
    let super_ptr = read_u64(it, class_addr + 8).unwrap_or(0);
    let data = read_u64(it, class_addr + 32).unwrap_or(0) & !7u64;
    let ro = parse_class_ro(it, data, selrefs, proto_map, proto_order, false)?;
    let mut class_methods = Vec::new();
    let mut meta_protocols = Vec::new();
    let mut class_properties = Vec::new();
    if to_offset(meta_addr).is_some() {
        let meta_data = read_u64(it, meta_addr + 32).unwrap_or(0) & !7u64;
        if let Some(meta_ro) =
            parse_class_ro(it, meta_data, selrefs, proto_map, proto_order, true)
        {
            class_methods = meta_ro.methods;
            meta_protocols = meta_ro.protocols;
            class_properties = meta_ro.properties;
        }
    }
    let mut protocol_names = ro.protocols;
    for p in meta_protocols {
        if !protocol_names.contains(&p) {
            protocol_names.push(p);
        }
    }
    Some(ObjCClass {
        name: ro.name,
        guest_addr: class_addr,
        meta_addr,
        super_ptr,
        instance_size: ro.instance_size,
        instance_methods: ro.methods,
        class_methods,
        protocol_names,
        ivars: ro.ivars,
        properties: ro.properties,
        class_properties,
        host_class: 0,
        host_meta: 0,
        registered: false,
        registering: false,
    })
}

fn parse_category(
    it: &Interpreter,
    cat_addr: u64,
    selrefs: Option<(u64, u64)>,
    proto_map: &mut HashMap<String, ObjCProtocol>,
    proto_order: &mut Vec<String>,
) -> Option<ObjCCategory> {
    if to_offset(cat_addr).is_none() {
        return None;
    }
    let name = read_cstr(it, read_u64(it, cat_addr).unwrap_or(0)).unwrap_or_default();
    let class_ptr = read_u64(it, cat_addr + 8).unwrap_or(0);
    if class_ptr == 0 {
        return None;
    }
    let instance_methods =
        parse_method_list(it, read_u64(it, cat_addr + 16).unwrap_or(0), selrefs, false);
    let class_methods =
        parse_method_list(it, read_u64(it, cat_addr + 24).unwrap_or(0), selrefs, false);
    let protocol_names = parse_protocol_list(
        it,
        read_u64(it, cat_addr + 32).unwrap_or(0),
        selrefs,
        proto_map,
        proto_order,
    );
    let instance_properties = parse_property_list(it, read_u64(it, cat_addr + 40).unwrap_or(0));
    let class_properties = parse_property_list(it, read_u64(it, cat_addr + 48).unwrap_or(0));
    Some(ObjCCategory {
        name,
        class_ptr,
        instance_methods,
        class_methods,
        protocol_names,
        instance_properties,
        class_properties,
    })
}

// ---- per-image loading ----------------------------------------------------

/// Parse and register the ObjC metadata of a freshly loaded image. Called
/// by `macho::load_dylib` after rebase/bind, before constructors run.
pub fn load_image(interp: &mut Interpreter, sections: &[SectionInfo]) -> Result<(), String> {
    let has_host_objc = interp
        .bridge
        .lookup("shelled_internal_objc_sel_register")
        .is_some();
    let selrefs = find_section(sections, "__objc_selrefs").map(|s| (s.guest_addr, s.guest_addr + s.size));
    let ranges = Ranges { selrefs };

    let mut proto_map: HashMap<String, ObjCProtocol> = HashMap::new();
    let mut proto_order: Vec<String> = Vec::new();
    let mut new_classes: Vec<ObjCClass> = Vec::new();
    let mut new_categories: Vec<ObjCCategory> = Vec::new();

    // Standalone protocol definitions are listed in __objc_protolist; they
    // may not be adopted by any class/category, so parse them directly.
    if let Some(list) = find_section(sections, "__objc_protolist") {
        for i in 0..(list.size / 8) {
            let slot = list.guest_addr + i * 8;
            let proto_addr = read_u64(interp, slot).unwrap_or(0);
            if proto_addr != 0 {
                let _ = parse_protocol(
                    interp,
                    proto_addr,
                    ranges.selrefs,
                    &mut proto_map,
                    &mut proto_order,
                );
            }
        }
    }

    if let Some(list) = find_section(sections, "__objc_classlist") {
        for i in 0..(list.size / 8) {
            let slot = list.guest_addr + i * 8;
            let class_addr = read_u64(interp, slot).unwrap_or(0);
            if let Some(cls) =
                parse_class(interp, class_addr, ranges.selrefs, &mut proto_map, &mut proto_order)
            {
                new_classes.push(cls);
            }
        }
    }
    if let Some(list) = find_section(sections, "__objc_catlist") {
        for i in 0..(list.size / 8) {
            let slot = list.guest_addr + i * 8;
            let cat_addr = read_u64(interp, slot).unwrap_or(0);
            if let Some(cat) =
                parse_category(interp, cat_addr, ranges.selrefs, &mut proto_map, &mut proto_order)
            {
                new_categories.push(cat);
            }
        }
    }

    // Fix up __objc_selrefs so guest `@selector(...)` yields a real host
    // SEL usable by objc_msgSend. Must happen after parsing method lists,
    // which read selector names through these slots.
    if has_host_objc {
        if let Some(selrefs_range) = ranges.selrefs {
            let batch_sel = interp
                .bridge
                .callback_for("shelled_internal_objc_sel_register_batch")
                .is_some();
            if batch_sel {
                // Collect unique guest selector-name pointers and register
                // them in one bridge call, avoiding per-selector FFI crossings
                // and temporary NSString allocations.
                let mut slots: Vec<(u64, u32)> = Vec::new();
                let mut names: Vec<u64> = Vec::new();
                let mut seen: HashMap<u64, u32> = HashMap::new();
                let mut slot = selrefs_range.0;
                while slot + 8 <= selrefs_range.1 {
                    let v = read_u64(interp, slot).unwrap_or(0);
                    if to_offset(v).is_some() {
                        let idx = match seen.get(&v) {
                            Some(&idx) => idx,
                            None => {
                                let idx = names.len() as u32;
                                seen.insert(v, idx);
                                names.push(v);
                                idx
                            }
                        };
                        slots.push((slot, idx));
                    }
                    slot += 8;
                }
                if !names.is_empty() {
                    let mut sels = vec![0u64; names.len()];
                    let _ = interp.invoke_internal_host(
                        "shelled_internal_objc_sel_register_batch",
                        &[
                            names.as_ptr() as u64,
                            sels.as_mut_ptr() as u64,
                            names.len() as u64,
                        ],
                    );
                    for (slot, idx) in slots {
                        let sel = unsafe { std::ptr::read_volatile(sels.as_ptr().add(idx as usize)) };
                        if sel != 0 {
                            let _ = interp.mem.write_u64(to_offset(slot).unwrap(), sel);
                        }
                    }
                }
            } else {
                let mut sel_cache: HashMap<u64, u64> = HashMap::new();
                let mut slot = selrefs_range.0;
                while slot + 8 <= selrefs_range.1 {
                    let v = read_u64(interp, slot).unwrap_or(0);
                    if to_offset(v).is_some() {
                        let sel = if let Some(&cached) = sel_cache.get(&v) {
                            cached
                        } else {
                            let mut registered = 0u64;
                            if let Some(name) = read_cstr(interp, v) {
                                if !name.is_empty() {
                                    let cstr = interp.intern_host_cstr(&name) as u64;
                                    if let Some(sel) = interp.invoke_internal_host(
                                        "shelled_internal_objc_sel_register",
                                        &[cstr],
                                    ) {
                                        registered = sel;
                                    }
                                }
                            }
                            sel_cache.insert(v, registered);
                            registered
                        };
                        if sel != 0 {
                            let _ = interp.mem.write_u64(to_offset(slot).unwrap(), sel);
                        }
                    }
                    slot += 8;
                }
            }
        }
    }

    // Materialize guest constant strings (`__cfstring`) as real host
    // NSStrings; references to the guest structs are translated at every
    // guest->host boundary.
    if interp.bridge.lookup("shelled_internal_objc_make_string").is_some() {
        let batch_strings = interp
            .bridge
            .callback_for("shelled_internal_objc_make_strings_batch")
            .is_some();
        if batch_strings {
            let mut entries: Vec<u64> = Vec::new();
            let mut cstrs: Vec<u64> = Vec::new();
            let mut flags: Vec<u64> = Vec::new();
            let mut lengths: Vec<u64> = Vec::new();
            for sec in sections.iter().filter(|s| s.sectname == "__cfstring") {
                let count = sec.size / 32;
                for j in 0..count {
                    let entry = sec.guest_addr + j * 32;
                    let cstr_ptr = read_u64(interp, entry + 16).unwrap_or(0);
                    if to_offset(cstr_ptr).is_none() {
                        continue;
                    }
                    entries.push(entry);
                    cstrs.push(cstr_ptr);
                    flags.push(read_u64(interp, entry + 8).unwrap_or(0));
                    lengths.push(read_u64(interp, entry + 24).unwrap_or(0));
                }
            }
            if !entries.is_empty() {
                let mut hosts = vec![0u64; entries.len()];
                let _ = interp.invoke_internal_host(
                    "shelled_internal_objc_make_strings_batch",
                    &[
                        cstrs.as_ptr() as u64,
                        flags.as_ptr() as u64,
                        lengths.as_ptr() as u64,
                        hosts.as_mut_ptr() as u64,
                        entries.len() as u64,
                    ],
                );
                for i in 0..entries.len() {
                    let host = unsafe { std::ptr::read_volatile(hosts.as_ptr().add(i)) };
                    if host != 0 {
                        let entry = entries[i];
                        interp.cfstrings.insert(entry, host);
                        interp.mark_cfstring_page(entry);
                        interp.cache_translation(entry, host);
                    }
                }
            }
        } else {
            for sec in sections.iter().filter(|s| s.sectname == "__cfstring") {
                let count = sec.size / 32;
                for j in 0..count {
                    let entry = sec.guest_addr + j * 32;
                    let cstr_ptr = read_u64(interp, entry + 16).unwrap_or(0);
                    if to_offset(cstr_ptr).is_none() {
                        continue;
                    }
                    if read_cstr(interp, cstr_ptr).is_none() {
                        continue;
                    }
                    let flags = read_u64(interp, entry + 8).unwrap_or(0);
                    let length = read_u64(interp, entry + 24).unwrap_or(0);
                    if let Some(host) = interp.invoke_internal_host(
                        "shelled_internal_objc_make_string",
                        &[cstr_ptr, flags, length],
                    ) {
                        if host != 0 {
                            interp.cfstrings.insert(entry, host);
                            interp.mark_cfstring_page(entry);
                            interp.cache_translation(entry, host);
                        }
                    }
                }
            }
        }
    }

    if new_classes.is_empty() && new_categories.is_empty() {
        return Ok(());
    }

    // Keep parsed classes (even when the host has no ObjC bridge) so
    // future images can resolve them by name/address.
    let base = interp.objc_classes.len();
    interp.objc_classes.extend(new_classes);

    if !has_host_objc {
        return Ok(());
    }

    // Pre-resolve all protocol names referenced by this image in one bridge
    // crossing instead of one per protocol adoption.
    if interp
        .bridge
        .callback_for("shelled_internal_objc_get_protocols_batch")
        .is_some()
    {
        let mut wanted: std::collections::HashSet<String> = std::collections::HashSet::new();
        for n in &proto_order {
            wanted.insert(n.clone());
        }
        for c in &interp.objc_classes[base..] {
            for n in &c.protocol_names {
                wanted.insert(n.clone());
            }
        }
        for c in &new_categories {
            for n in &c.protocol_names {
                wanted.insert(n.clone());
            }
        }
        let missing: Vec<String> = wanted
            .into_iter()
            .filter(|n| !interp.objc_protocols.contains_key(n))
            .collect();
        if !missing.is_empty() {
            let mut names: Vec<u64> = Vec::with_capacity(missing.len());
            for n in &missing {
                names.push(interp.intern_host_cstr(n) as u64);
            }
            let mut out = vec![0u64; missing.len()];
            let _ = interp.invoke_internal_host(
                "shelled_internal_objc_get_protocols_batch",
                &[
                    names.as_mut_ptr() as u64,
                    out.as_mut_ptr() as u64,
                    missing.len() as u64,
                ],
            );
            for (i, n) in missing.into_iter().enumerate() {
                if out[i] != 0 {
                    interp.objc_protocols.insert(n, out[i]);
                }
            }
        }
    }

    for name in &proto_order {
        if let Some(proto) = proto_map.get(name).cloned() {
            register_protocol(interp, &proto, &proto_map)?;
        }
    }

    for idx in base..interp.objc_classes.len() {
        register_class(interp, idx)?;
    }

    for cat in &new_categories {
        register_category(interp, cat)?;
    }

    Ok(())
}

#[repr(C)]
struct ShelledPropAttr {
    name: *const std::os::raw::c_char,
    value: *const std::os::raw::c_char,
}

#[repr(C)]
struct ShelledBatchProperty {
    name: *const std::os::raw::c_char,
    attrs: *const ShelledPropAttr,
    attr_count: u64,
}

fn split_property_components(s: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut depth = 0i32;
    let mut in_quote = false;
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if in_quote {
            if b == b'\\' && i + 1 < bytes.len() {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_quote = false;
            }
        } else {
            match b {
                b'"' => in_quote = true,
                b'{' | b'(' | b'[' => depth += 1,
                b'}' | b')' | b']' => depth -= 1,
                b',' if depth <= 0 => {
                    out.push(&s[start..i]);
                    start = i + 1;
                }
                _ => {}
            }
        }
        i += 1;
    }
    if start < s.len() {
        out.push(&s[start..]);
    }
    out
}

fn property_attr_descs(interp: &mut Interpreter, attrs: &str) -> Vec<ShelledPropAttr> {
    let mut out = Vec::new();
    for comp in split_property_components(attrs) {
        if comp.is_empty() {
            continue;
        }
        let mut it = comp.char_indices();
        let Some((_, code)) = it.next() else { continue };
        let name = code.to_string();
        let value = &comp[code.len_utf8()..];
        let n = interp.intern_host_cstr(&name) as *const std::os::raw::c_char;
        let v = interp.intern_host_cstr(value) as *const std::os::raw::c_char;
        out.push(ShelledPropAttr { name: n, value: v });
    }
    out
}

fn add_class_properties(interp: &mut Interpreter, host_cls: u64, props: &[ObjCProperty]) {
    if host_cls == 0 || props.is_empty() {
        return;
    }
    if interp
        .bridge
        .callback_for("shelled_internal_objc_class_add_properties_batch")
        .is_some()
    {
        let mut attr_storage: Vec<Vec<ShelledPropAttr>> = Vec::with_capacity(props.len());
        let mut descs: Vec<ShelledBatchProperty> = Vec::with_capacity(props.len());
        for p in props {
            if p.name.is_empty() {
                continue;
            }
            let name = interp.intern_host_cstr(&p.name);
            let attrs = property_attr_descs(interp, &p.attributes);
            let attr_count = attrs.len() as u64;
            attr_storage.push(attrs);
            let attrs_ref = attr_storage.last().unwrap();
            descs.push(ShelledBatchProperty {
                name,
                attrs: if attrs_ref.is_empty() {
                    std::ptr::null()
                } else {
                    attrs_ref.as_ptr()
                },
                attr_count,
            });
        }
        if !descs.is_empty() {
            let _ = interp.invoke_internal_host(
                "shelled_internal_objc_class_add_properties_batch",
                &[
                    host_cls,
                    descs.as_ptr() as u64,
                    descs.len() as u64,
                ],
            );
        }
        return;
    }
    for p in props {
        if p.name.is_empty() || host_cls == 0 {
            continue;
        }
        let name = interp.intern_host_cstr(&p.name);
        let attrs = property_attr_descs(interp, &p.attributes);
        let _ = interp.invoke_internal_host(
            "shelled_internal_objc_class_add_property",
            &[
                host_cls,
                name as u64,
                if attrs.is_empty() { 0 } else { attrs.as_ptr() as u64 },
                attrs.len() as u64,
            ],
        );
    }
}

fn add_protocol_properties(
    interp: &mut Interpreter,
    host_proto: u64,
    props: &[ObjCProperty],
    is_instance: bool,
) {
    if host_proto == 0 || props.is_empty() {
        return;
    }
    if interp
        .bridge
        .callback_for("shelled_internal_objc_protocol_add_properties_batch")
        .is_some()
    {
        let mut attr_storage: Vec<Vec<ShelledPropAttr>> = Vec::with_capacity(props.len());
        let mut descs: Vec<ShelledBatchProperty> = Vec::with_capacity(props.len());
        for p in props {
            if p.name.is_empty() {
                continue;
            }
            let name = interp.intern_host_cstr(&p.name);
            let attrs = property_attr_descs(interp, &p.attributes);
            let attr_count = attrs.len() as u64;
            attr_storage.push(attrs);
            let attrs_ref = attr_storage.last().unwrap();
            descs.push(ShelledBatchProperty {
                name,
                attrs: if attrs_ref.is_empty() {
                    std::ptr::null()
                } else {
                    attrs_ref.as_ptr()
                },
                attr_count,
            });
        }
        if !descs.is_empty() {
            let _ = interp.invoke_internal_host(
                "shelled_internal_objc_protocol_add_properties_batch",
                &[
                    host_proto,
                    descs.as_ptr() as u64,
                    descs.len() as u64,
                    is_instance as u64,
                ],
            );
        }
        return;
    }
    for p in props {
        if p.name.is_empty() || host_proto == 0 {
            continue;
        }
        let name = interp.intern_host_cstr(&p.name);
        let attrs = property_attr_descs(interp, &p.attributes);
        let _ = interp.invoke_internal_host(
            "shelled_internal_objc_protocol_add_property",
            &[
                host_proto,
                name as u64,
                if attrs.is_empty() { 0 } else { attrs.as_ptr() as u64 },
                attrs.len() as u64,
                is_instance as u64,
            ],
        );
    }
}

fn host_protocol_for_name(interp: &mut Interpreter, name: &str) -> u64 {
    if let Some(&p) = interp.objc_protocols.get(name) {
        return p;
    }
    let cstr = interp.intern_host_cstr(name) as u64;
    let host = interp
        .invoke_internal_host("shelled_internal_objc_get_protocol", &[cstr])
        .unwrap_or(0);
    if host != 0 {
        interp.objc_protocols.insert(name.to_string(), host);
    }
    host
}

fn register_protocol(
    interp: &mut Interpreter,
    proto: &ObjCProtocol,
    all: &HashMap<String, ObjCProtocol>,
) -> Result<u64, String> {
    let mut visiting: std::collections::HashSet<String> = std::collections::HashSet::new();
    register_protocol_inner(interp, proto, all, &mut visiting)
}

fn register_protocol_inner(
    interp: &mut Interpreter,
    proto: &ObjCProtocol,
    all: &HashMap<String, ObjCProtocol>,
    visiting: &mut std::collections::HashSet<String>,
) -> Result<u64, String> {
    if let Some(&p) = interp.objc_protocols.get(&proto.name) {
        return Ok(p);
    }
    if !visiting.insert(proto.name.clone()) {
        // Cyclic protocol adoption: ignore the back-edge.
        return Ok(0);
    }
    let result = (|| -> Result<u64, String> {
    let existing = host_protocol_for_name(interp, &proto.name);
    if existing != 0 {
        return Ok(existing);
    }
    // Protocols incorporated by this one must already be registered.
    let mut adopted_host = Vec::new();
    for pname in &proto.protocols {
        let host = if all.contains_key(pname) {
            match all.get(pname) {
                Some(sub) if !std::ptr::eq(sub, proto) => {
                    register_protocol_inner(interp, sub, all, visiting)?
                }
                _ => 0,
            }
        } else {
            host_protocol_for_name(interp, pname)
        };
        if host != 0 {
            adopted_host.push(host);
        }
    }

    let name_cstr = interp.intern_host_cstr(&proto.name) as u64;
    let Some(host_proto) =
        interp.invoke_internal_host("shelled_internal_objc_allocate_protocol", &[name_cstr])
    else {
        return Ok(0);
    };
    if host_proto == 0 {
        return Err(format!("objc_allocateProtocol failed for '{}'", proto.name));
    }
    for p in adopted_host {
        let _ = interp.invoke_internal_host(
            "shelled_internal_objc_protocol_add_protocol",
            &[host_proto, p],
        );
    }
    let method_groups: [(&Vec<ObjCMethod>, u64, u64); 4] = [
        (&proto.instance_methods, 1, 1),
        (&proto.class_methods, 1, 0),
        (&proto.optional_instance_methods, 0, 1),
        (&proto.optional_class_methods, 0, 0),
    ];
    if interp
        .bridge
        .callback_for("shelled_internal_objc_protocol_add_methods_batch")
        .is_some()
    {
        let mut descs: Vec<ShelledBatchProtocolMethod> = Vec::new();
        for (methods, required, is_instance) in method_groups {
            for m in methods {
                let sel = interp.intern_host_cstr(&m.selector);
                let types = interp.intern_host_cstr(&m.types);
                let flags = (is_instance as u32) | ((required as u32) << 1);
                descs.push(ShelledBatchProtocolMethod { selector: sel, types, flags, _pad: 0 });
            }
        }
        let _ = interp.invoke_internal_host(
            "shelled_internal_objc_protocol_add_methods_batch",
            &[
                host_proto,
                if descs.is_empty() { 0 } else { descs.as_ptr() as u64 },
                descs.len() as u64,
            ],
        );
    } else {
        for (methods, required, is_instance) in method_groups {
            for m in methods {
                let sel = interp.intern_host_cstr(&m.selector) as u64;
                let types = interp.intern_host_cstr(&m.types) as u64;
                let _ = interp.invoke_internal_host(
                    "shelled_internal_objc_protocol_add_method",
                    &[host_proto, sel, types, required, is_instance],
                );
            }
        }
    }
    add_protocol_properties(interp, host_proto, &proto.instance_properties, true);
    add_protocol_properties(interp, host_proto, &proto.class_properties, false);
    let _ = interp.invoke_internal_host("shelled_internal_objc_register_protocol", &[host_proto]);
    interp
        .objc_protocols
        .insert(proto.name.clone(), host_proto);
    Ok(host_proto)
    })();
    visiting.remove(&proto.name);
    result
}

fn register_class(interp: &mut Interpreter, idx: usize) -> Result<(), String> {
    if idx >= interp.objc_classes.len() {
        return Ok(());
    }
    if interp.objc_classes[idx].registered || interp.objc_classes[idx].host_class != 0 {
        return Ok(());
    }
    if interp.objc_classes[idx].registering {
        return Err(format!(
            "cyclic superclass relationship involving '{}'",
            interp.objc_classes[idx].name
        ));
    }
    interp.objc_classes[idx].registering = true;
    let cls = interp.objc_classes[idx].clone();

    // Resolve the superclass to a host Class pointer.
    let mut super_host = cls.super_ptr;
    if to_offset(cls.super_ptr).is_some() {
        let super_idx = interp
            .objc_classes
            .iter()
            .position(|c| c.guest_addr == cls.super_ptr);
        match super_idx {
            Some(si) => {
                register_class(interp, si)?;
                super_host = interp.objc_classes[si].host_class;
                if super_host == 0 {
                    interp.objc_classes[idx].registering = false;
                    return Err(format!(
                        "superclass of '{}' could not be registered",
                        cls.name
                    ));
                }
            }
            None => {
                interp.objc_classes[idx].registering = false;
                return Err(format!(
                    "superclass of '{}' ({:#x}) is not a host class or loaded guest class",
                    cls.name, cls.super_ptr
                ));
            }
        }
    }

    if interp
        .bridge
        .callback_for("shelled_internal_objc_register_class_batch")
        .is_some()
    {
        let name_ptr = interp.intern_host_cstr(&cls.name);

        let mut method_descs: Vec<ShelledBatchMethod> = Vec::new();
        for (methods, is_class) in [
            (&cls.instance_methods, 0u32),
            (&cls.class_methods, 1u32),
        ] {
            for m in methods {
                if m.imp == 0 {
                    continue;
                }
                let sel = interp.intern_host_cstr(&m.selector);
                let types = interp.intern_host_cstr(&m.types);
                // Guest-method fast path passes only registers x0..x8/q0..q7;
                // avoid caching unusually wide selectors that may use stack args.
                let colon_count = m.selector.bytes().filter(|&b| b == b':').count();
                let stack_flag = if colon_count > 6 { 4u32 } else { 0u32 };
                method_descs.push(ShelledBatchMethod {
                    selector: sel,
                    types,
                    imp: m.imp,
                    sel_out: 0,
                    flags: is_class | stack_flag,
                    _pad: 0,
                });
            }
        }

        let mut ivar_descs: Vec<ShelledBatchIvar> = Vec::new();
        for iv in &cls.ivars {
            let name = interp.intern_host_cstr(&iv.name);
            let types = interp.intern_host_cstr(&iv.types);
            ivar_descs.push(ShelledBatchIvar {
                name,
                types,
                size: iv.size as u64,
                alignment: iv.alignment as u64,
            });
        }

        let mut protocol_ptrs: Vec<u64> = Vec::new();
        for pname in &cls.protocol_names {
            let host_proto = host_protocol_for_name(interp, pname);
            if host_proto != 0 {
                protocol_ptrs.push(host_proto);
            }
        }

        let desc = ShelledBatchClass {
            name: name_ptr,
            super_class: super_host,
            instance_size: cls.instance_size as u64,
            methods: if method_descs.is_empty() {
                std::ptr::null_mut()
            } else {
                method_descs.as_mut_ptr()
            },
            method_count: method_descs.len() as u64,
            ivars: if ivar_descs.is_empty() {
                std::ptr::null()
            } else {
                ivar_descs.as_ptr()
            },
            ivar_count: ivar_descs.len() as u64,
            protocols: if protocol_ptrs.is_empty() {
                std::ptr::null()
            } else {
                protocol_ptrs.as_ptr()
            },
            protocol_count: protocol_ptrs.len() as u64,
        };
        let mut host_meta = 0u64;
        let host_cls = interp
            .invoke_internal_host(
                "shelled_internal_objc_register_class_batch",
                &[
                    &desc as *const ShelledBatchClass as u64,
                    &mut host_meta as *mut u64 as u64,
                ],
            )
            .unwrap_or(0);
        if host_cls == 0 {
            interp.objc_classes[idx].registering = false;
            return Err(format!("objc_allocateClassPair failed for '{}'", cls.name));
        }
        for m in &method_descs {
            if m.sel_out == 0 || (m.flags & 2) == 0 || (m.flags & 4) != 0 || to_offset(m.imp).is_none() {
                continue;
            }
            let target = if m.flags & 1 != 0 { host_meta } else { host_cls };
            if target != 0 {
                interp.cache_guest_method(target, m.sel_out, m.imp);
            }
        }
        let guest_addr = interp.objc_classes[idx].guest_addr;
        let meta_addr = interp.objc_classes[idx].meta_addr;
        let entry = &mut interp.objc_classes[idx];
        entry.host_class = host_cls;
        entry.host_meta = host_meta;
        entry.registered = true;
        entry.registering = false;
        let name = entry.name.clone();
        interp.objc_class_by_ptr.insert(guest_addr, host_cls);
        interp.mark_class_page(guest_addr);
        if host_meta != 0 {
            interp.objc_class_by_ptr.insert(meta_addr, host_meta);
            interp.mark_class_page(meta_addr);
        }
        interp.objc_class_by_name.insert(name, host_cls);
        if super_host != 0 && super_host != host_cls {
            interp.guest_class_super.insert(host_cls, super_host);
        }
        if host_meta != 0 && super_host != 0 {
            let super_meta = interp
                .bridge
                .host_object_class
                .map(|cb| cb(super_host))
                .unwrap_or(0);
            if super_meta != 0 && super_meta != host_meta {
                interp.guest_class_super.insert(host_meta, super_meta);
            }
        }
        add_class_properties(interp, host_cls, &cls.properties);
        if host_meta != 0 {
            add_class_properties(interp, host_meta, &cls.class_properties);
        }
        return Ok(());
    }

    let name_cstr = interp.intern_host_cstr(&cls.name) as u64;
    let Some(host_cls) = interp.invoke_internal_host(
        "shelled_internal_objc_register_class",
        &[name_cstr, super_host, cls.instance_size as u64],
    ) else {
        interp.objc_classes[idx].registering = false;
        return Ok(());
    };
    if host_cls == 0 {
        interp.objc_classes[idx].registering = false;
        return Err(format!("objc_allocateClassPair failed for '{}'", cls.name));
    }

    for (methods, is_class) in [
        (&cls.instance_methods, 0u64),
        (&cls.class_methods, 1u64),
    ] {
        for m in methods {
            if m.imp == 0 {
                continue;
            }
            let sel = interp.intern_host_cstr(&m.selector) as u64;
            let types = interp.intern_host_cstr(&m.types) as u64;
            let _ = interp.invoke_internal_host(
                "shelled_internal_objc_class_add_method",
                &[host_cls, sel, types, m.imp, is_class],
            );
        }
    }
    for iv in &cls.ivars {
        let iv_name = interp.intern_host_cstr(&iv.name) as u64;
        let iv_types = interp.intern_host_cstr(&iv.types) as u64;
        let _ = interp.invoke_internal_host(
            "shelled_internal_objc_class_add_ivar",
            &[host_cls, iv_name, iv.size as u64, iv.alignment as u64, iv_types],
        );
    }

    let _ = interp.invoke_internal_host("shelled_internal_objc_register_class_pair", &[host_cls]);

    for pname in &cls.protocol_names {
        let host_proto = host_protocol_for_name(interp, pname);
        if host_proto != 0 {
            let _ = interp.invoke_internal_host(
                "shelled_internal_objc_class_add_protocol",
                &[host_cls, host_proto],
            );
        }
    }

    let host_meta = interp
        .invoke_internal_host("shelled_internal_objc_metaclass", &[host_cls])
        .unwrap_or(0);

    let guest_addr = interp.objc_classes[idx].guest_addr;
    let meta_addr = interp.objc_classes[idx].meta_addr;
    let entry = &mut interp.objc_classes[idx];
    entry.host_class = host_cls;
    entry.host_meta = host_meta;
    entry.registered = true;
    entry.registering = false;
    let name = entry.name.clone();
    interp.objc_class_by_ptr.insert(guest_addr, host_cls);
    interp.mark_class_page(guest_addr);
    if host_meta != 0 {
        interp.objc_class_by_ptr.insert(meta_addr, host_meta);
        interp.mark_class_page(meta_addr);
    }
    interp.objc_class_by_name.insert(name, host_cls);
    if super_host != 0 && super_host != host_cls {
        interp.guest_class_super.insert(host_cls, super_host);
    }
    if host_meta != 0 && super_host != 0 {
        let super_meta = interp
            .bridge
            .host_object_class
            .map(|cb| cb(super_host))
            .unwrap_or(0);
        if super_meta != 0 && super_meta != host_meta {
            interp.guest_class_super.insert(host_meta, super_meta);
        }
    }
    add_class_properties(interp, host_cls, &cls.properties);
    if host_meta != 0 {
        add_class_properties(interp, host_meta, &cls.class_properties);
    }
    Ok(())
}

fn register_category(interp: &mut Interpreter, cat: &ObjCCategory) -> Result<(), String> {
    let mut host_cls = cat.class_ptr;
    if to_offset(cat.class_ptr).is_some() {
        let found = interp
            .objc_classes
            .iter()
            .find(|c| c.registered && (c.guest_addr == cat.class_ptr || c.meta_addr == cat.class_ptr));
        match found {
            Some(c) => host_cls = c.host_class,
            None => return Err(format!("category '{}' targets unknown guest class {:#x}", cat.name, cat.class_ptr)),
        }
    }
    if host_cls == 0 {
        return Ok(());
    }
    if interp
        .bridge
        .callback_for("shelled_internal_objc_class_add_methods_batch")
        .is_some()
    {
        let mut descs: Vec<ShelledBatchMethod> = Vec::new();
        for (methods, is_class) in [
            (&cat.instance_methods, 0u32),
            (&cat.class_methods, 1u32),
        ] {
            for m in methods {
                if m.imp == 0 {
                    continue;
                }
                let sel = interp.intern_host_cstr(&m.selector);
                let types = interp.intern_host_cstr(&m.types);
                let colon_count = m.selector.bytes().filter(|&b| b == b':').count();
                let stack_flag = if colon_count > 6 { 4u32 } else { 0u32 };
                descs.push(ShelledBatchMethod {
                    selector: sel,
                    types,
                    imp: m.imp,
                    sel_out: 0,
                    flags: is_class | stack_flag,
                    _pad: 0,
                });
            }
        }
        let _ = interp.invoke_internal_host(
            "shelled_internal_objc_class_add_methods_batch",
            &[
                host_cls,
                if descs.is_empty() { 0 } else { descs.as_mut_ptr() as u64 },
                descs.len() as u64,
            ],
        );
        // Cache only methods added to a guest class (host-class swizzles are
        // outside Shelled's control and must keep the normal ObjC path).
        if to_offset(cat.class_ptr).is_some() {
            let need_meta = descs
                .iter()
                .any(|m| m.sel_out != 0 && (m.flags & 3) == 3 && to_offset(m.imp).is_some());
            let host_meta = if need_meta {
                interp
                    .invoke_internal_host("shelled_internal_objc_metaclass", &[host_cls])
                    .unwrap_or(0)
            } else {
                0
            };
            for m in &descs {
                if m.sel_out == 0 || (m.flags & 2) == 0 || (m.flags & 4) != 0 || to_offset(m.imp).is_none() {
                    continue;
                }
                let target = if m.flags & 1 != 0 { host_meta } else { host_cls };
                if target != 0 {
                    interp.cache_guest_method(target, m.sel_out, m.imp);
                }
            }
        }
    } else {
        for (methods, is_class) in [
            (&cat.instance_methods, 0u64),
            (&cat.class_methods, 1u64),
        ] {
            for m in methods {
                if m.imp == 0 {
                    continue;
                }
                let sel = interp.intern_host_cstr(&m.selector) as u64;
                let types = interp.intern_host_cstr(&m.types) as u64;
                let _ = interp.invoke_internal_host(
                    "shelled_internal_objc_class_add_method",
                    &[host_cls, sel, types, m.imp, is_class],
                );
            }
        }
    }
    for pname in &cat.protocol_names {
        let host_proto = host_protocol_for_name(interp, pname);
        if host_proto != 0 {
            let _ = interp.invoke_internal_host(
                "shelled_internal_objc_class_add_protocol",
                &[host_cls, host_proto],
            );
        }
    }
    add_class_properties(interp, host_cls, &cat.instance_properties);
    if !cat.class_properties.is_empty() {
        let host_meta = interp
            .invoke_internal_host("shelled_internal_objc_metaclass", &[host_cls])
            .unwrap_or(0);
        if host_meta != 0 {
            add_class_properties(interp, host_meta, &cat.class_properties);
        }
    }
    Ok(())
}

/// Guest class pointers (the in-image `class_t` / metaclass `class_t`)
/// map to the real host Class objects registered for them.
pub fn resolve_guest_class_ptr(interp: &Interpreter, ptr: u64) -> Option<u64> {
    interp.objc_class_by_ptr.get(&ptr).copied()
}

/// Host Class registered for a guest-defined class name, if any.
pub fn host_class_named(interp: &Interpreter, name: &str) -> Option<u64> {
    interp.objc_class_by_name.get(name).copied()
}

// ---- guest constant strings + blocks --------------------------------------

const BLOCK_IS_NOESCAPE: u32 = 1 << 23;
const BLOCK_HAS_COPY_DISPOSE: u32 = 1 << 25;
const BLOCK_IS_GLOBAL: u32 = 1 << 28;
const BLOCK_HAS_SIGNATURE: u32 = 1 << 30;
const BLOCK_HAS_EXTENDED_LAYOUT: u32 = 1 << 31;

// Block_byref layout (Block_private.h), used when promoting `__block`
// captures in block snapshots.
const BLOCK_BYREF_NEEDS_FREE: u32 = 1 << 24;
const BLOCK_BYREF_HAS_COPY_DISPOSE: u32 = 1 << 25;
const BLOCK_BYREF_LAYOUT_MASK: u32 = 0xf << 28;
const BLOCK_BYREF_LAYOUT_EXTENDED: u32 = 1 << 28;
const BLOCK_REFCOUNT_MASK: u32 = 0xfffe;

// Generic block helper kinds stored in bits 14..15 of the descriptor's
// in-descriptor flags word.
const BLOCK_GENERIC_HELPER_INLINE: u32 = 2;
const BLOCK_GENERIC_HELPER_OUTOFLINE: u32 = 3;

const BLOCK_HEADER_SIZE: usize = 32;
const BYREF_FORWARDING_OFFSET: usize = 8;
const BYREF_FLAGS_OFFSET: usize = 16;
const BYREF_KEEP_OFFSET: usize = 24;

struct GuestBlockInfo {
    invoke: u64,
    size: u64,
    copy: u64,
    is_global: bool,
    flags: u32,
    desc: u64,
}

fn guest_block_info(it: &Interpreter, addr: u64) -> Option<GuestBlockInfo> {
    let off = to_offset(addr)?;
    if off + 32 > it.mem.len() {
        return None;
    }
    // Raw reads after the single bounds check: this runs for every guest
    // pointer argument that is not already a known cfstring/block.
    let base = unsafe { it.mem.raw_ptr().add(off) };
    let flags = unsafe { u32::from_le(std::ptr::read_unaligned(base.add(8) as *const u32)) };
    let isa = unsafe { u64::from_le(std::ptr::read_unaligned(base as *const u64)) };
    let isa_kind = it.block_isa_kind(isa);
    if isa != 0 && to_offset(isa).is_some() {
        return None;
    }
    if isa_kind == 0 {
        // Unknown isa (host not configured or unusual block class): fall
        // back to structural flag validation. Reject random data quickly.
        if flags & (BLOCK_IS_GLOBAL | BLOCK_HAS_COPY_DISPOSE | BLOCK_HAS_SIGNATURE) == 0 {
            return None;
        }
        // Low 23 bits hold refcount/flags; bit 23 is BLOCK_IS_NOESCAPE,
        // which clang sets (with IS_GLOBAL for copy semantics) on capturing
        // stack blocks passed to NS_NOESCAPE parameters.
        if flags & !BLOCK_IS_NOESCAPE & 0x00FF_FFFF != 0 {
            return None;
        }
    }
    let invoke = unsafe { u64::from_le(std::ptr::read_unaligned(base.add(16) as *const u64)) };
    let desc = unsafe { u64::from_le(std::ptr::read_unaligned(base.add(24) as *const u64)) };
    if to_offset(invoke).is_none() {
        return None;
    }
    let desc_off = to_offset(desc)?;
    if desc_off + 16 > it.mem.len() {
        return None;
    }
    let desc_base = unsafe { it.mem.raw_ptr().add(desc_off) };
    let size = unsafe { u64::from_le(std::ptr::read_unaligned(desc_base.add(8) as *const u64)) };
    if !(32..=(1 << 20)).contains(&size) {
        return None;
    }
    if off.checked_add(size as usize)? > it.mem.len() {
        return None;
    }
    let copy = if flags & BLOCK_HAS_COPY_DISPOSE != 0 && desc_off + 24 <= it.mem.len() {
        unsafe { u64::from_le(std::ptr::read_unaligned(desc_base.add(16) as *const u64)) }
    } else {
        0
    };
    let is_global = if isa_kind == 2 {
        // Clang emits NSConcreteGlobalBlock as the isa for NOESCAPE stack
        // blocks that capture runtime values (with BLOCK_IS_NOESCAPE set).
        // Those are transient stack blocks, not durable globals.
        flags & BLOCK_IS_NOESCAPE == 0
    } else if isa_kind != 0 {
        // Stack/malloc/auto/finalizing blocks are never durable globals;
        // NOESCAPE stack blocks also carry the GLOBAL compatibility bit.
        false
    } else {
        flags & BLOCK_IS_GLOBAL != 0 && flags & BLOCK_IS_NOESCAPE == 0
    };
    Some(GuestBlockInfo { invoke, size, copy, is_global, flags, desc })
}

/// Cheap fingerprint of the first 32 bytes of a guest address (block header
/// shape: isa/flags/reserved/invoke/descriptor). Used to validate the
/// negative translation cache for plain guest pointers.
#[inline]
fn header_fingerprint(it: &Interpreter, off: usize) -> Option<u64> {
    if off.checked_add(32)? > it.mem.len() {
        return None;
    }
    let base = unsafe { it.mem.raw_ptr().add(off) };
    let a = unsafe { u64::from_le(std::ptr::read_unaligned(base as *const u64)) };
    let b = unsafe { u64::from_le(std::ptr::read_unaligned(base.add(8) as *const u64)) };
    let c = unsafe { u64::from_le(std::ptr::read_unaligned(base.add(16) as *const u64)) };
    let d = unsafe { u64::from_le(std::ptr::read_unaligned(base.add(24) as *const u64)) };
    let mut h = a
        ^ b.rotate_left(13)
        ^ c.rotate_left(29)
        ^ d.rotate_left(47);
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    Some(h ^ (h >> 32))
}

/// Translate a guest pointer argument on its way into the host: guest
/// constant strings become host NSStrings, guest blocks become host blocks
/// wrapping a durable snapshot of the guest block. Anything else passes
/// through unchanged.
pub fn translate_for_host(it: &mut Interpreter, addr: u64) -> u64 {
    // Host pointers can never be guest cfstrings/blocks: avoid hash lookups
    // for the common case of passing host objects/classes around.
    let Some(off) = to_offset(addr) else {
        return addr;
    };
    let cached = it.lookup_translation(addr);
    if cached != 0 {
        return cached;
    }
    // Cfstrings and blocks are pointer-aligned; unaligned guest addresses
    // are plain C strings/buffers.
    if off & 7 != 0 {
        return addr;
    }
    // Plain guest pointers (C strings, buffers, structs) dominate. Check
    // the negative cache first (validated by the header fingerprint) so
    // they skip the page bitsets and structural block probe entirely.
    let fp = header_fingerprint(it, off);
    if let (Some(cur), Some(prev)) = (fp, it.lookup_plain_neg(addr)) {
        if cur == prev {
            return addr;
        }
    }
    if it.has_cfstring_page(addr) {
        if let Some(&s) = it.cfstrings.get(&addr) {
            it.cache_translation(addr, s);
            return s;
        }
    }
    if it.has_global_block_page(addr) {
        if let Some(&b) = it.host_blocks.get(&addr) {
            it.cache_translation(addr, b);
            return b;
        }
    }
    if it.has_class_page(addr) {
        if let Some(&cls) = it.objc_class_by_ptr.get(&addr) {
            it.cache_translation(addr, cls);
            return cls;
        }
    }
    let Some(info) = guest_block_info(it, addr) else {
        if let Some(cur) = fp {
            if !it.has_cfstring_page(addr)
                && !it.has_class_page(addr)
                && !it.has_global_block_page(addr)
            {
                it.cache_plain_neg(addr, cur);
            }
        }
        return addr;
    };
    let size = info.size as usize;
    // Blocks with a copy/dispose helper or generic-helper byref captures get
    // captures promoted to durable heap copies when snapshotted. Reusing a
    // cached snapshot at the same stack address would then point at the
    // previous call's promoted byrefs instead of the caller's fresh stack
    // byrefs, so always take a fresh snapshot for those. Copy-less blocks
    // with only plain captures can reuse byte-identical snapshots safely.
    let byref_offsets = if info.copy == 0 {
        generic_byref_offsets(it, &info)
    } else {
        Vec::new()
    };
    let cacheable = info.copy == 0 && byref_offsets.is_empty();
    let slot = {
        let mut h = addr.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ info.invoke.wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ (info.size << 32);
        h ^= h >> 29;
        (h as usize) & (BLOCK_CACHE_SLOTS - 1)
    };
    if cacheable {
        if let Some(entry) = it.block_cache.entries[slot].as_ref() {
            if entry.guest_addr == addr && entry.invoke == info.invoke && entry.size == size {
                let cur = &it.mem.bytes()[off..off + size];
                if entry.bytes.as_slice() == cur {
                    let host = entry.host;
                    if info.is_global {
                        it.cache_translation(addr, host);
                    }
                    return host;
                }
            }
        }
    }
    let bytes = if cacheable {
        match it.mem.read(off, size) {
            Ok(b) => Some(b.to_vec()),
            Err(_) => return addr,
        }
    } else {
        if off.checked_add(size).map_or(true, |e| e > it.mem.len()) {
            return addr;
        }
        None
    };
    let snap = match it.guest_alloc(size, 16) {
        Ok(a) => a,
        Err(_) => return addr,
    };
    match &bytes {
        Some(b) => {
            if it.mem.write_bytes_at(snap, b).is_err() {
                return addr;
            }
        }
        None => {
            let Some(snap_off) = to_offset(snap) else { return addr };
            if snap_off.checked_add(size).map_or(true, |e| e > it.mem.len()) {
                return addr;
            }
            unsafe {
                let src = it.mem.raw_ptr().add(off);
                let dst = it.mem.raw_mut_ptr().add(snap_off);
                std::ptr::copy_nonoverlapping(src, dst, size);
            }
        }
    }
    fixup_block_snapshot(it, snap, addr, &info, &byref_offsets);
    let make = it.invoke_internal_host("shelled_internal_objc_make_block", &[snap, info.invoke]);
    match make {
        Some(host) if host != 0 => {
            if info.is_global {
                it.host_blocks.insert(addr, host);
                it.mark_global_block_page(addr);
                it.cache_translation(addr, host);
            } else if cacheable {
                it.block_cache.entries[slot] = Some(BlockCacheEntry {
                    guest_addr: addr,
                    invoke: info.invoke,
                    size,
                    bytes: bytes.unwrap_or_default(),
                    host,
                });
            }
            host
        }
        _ => addr,
    }
}

/// Materialize a durable guest-side snapshot of a guest block for use as an
/// `imp_implementationWithBlock` method implementation. Returns
/// `(guest_block_for_invoke, guest_invoke_fn)`.
pub fn snapshot_guest_block(it: &mut Interpreter, addr: u64) -> Option<(u64, u64)> {
    let off = to_offset(addr)?;
    let info = guest_block_info(it, addr)?;
    if info.is_global {
        return Some((addr, info.invoke));
    }
    let size = info.size as usize;
    if off.checked_add(size).map_or(true, |e| e > it.mem.len()) {
        return None;
    }
    let snap = it.guest_alloc(size, 16).ok()?;
    let snap_off = to_offset(snap)?;
    if snap_off.checked_add(size).map_or(true, |e| e > it.mem.len()) {
        return None;
    }
    unsafe {
        let src = it.mem.raw_ptr().add(off);
        let dst = it.mem.raw_mut_ptr().add(snap_off);
        std::ptr::copy_nonoverlapping(src, dst, size);
    }
    let byref_offsets = if info.copy == 0 {
        generic_byref_offsets(it, &info)
    } else {
        Vec::new()
    };
    fixup_block_snapshot(it, snap, addr, &info, &byref_offsets);
    Some((snap, info.invoke))
}

/// Runs the capture fixups from `_Block_copy` on a freshly copied guest
/// block snapshot: the custom copy helper when present, otherwise equivalent
/// promotion of `__block` captures normally handled by generic helpers.
fn fixup_block_snapshot(
    it: &mut Interpreter,
    snap: u64,
    addr: u64,
    info: &GuestBlockInfo,
    byref_offsets: &[usize],
) {
    if info.copy != 0 && to_offset(info.copy).is_some() {
        let _ = it.invoke_guest_full(info.copy, &[snap, addr], &[]);
        return;
    }
    let size = info.size as usize;
    for &off in byref_offsets {
        if off + 8 <= size {
            promote_byref_capture(it, snap + off as u64);
        }
    }
}

/// Promotes one `__block` byref capture slot in a snapshot, mirroring
/// libclosure's `_Block_byref_copy` (bridge.m has the C-side equivalent,
/// `shelled_byref_copy`).
fn promote_byref_capture(it: &mut Interpreter, slot: u64) {
    let Some(slot_off) = to_offset(slot) else { return };
    let Ok(src) = it.mem.read_u64(slot_off) else { return };
    let Some(src_off) = to_offset(src) else { return };
    let Ok(forwarding) = it.mem.read_u64(src_off + BYREF_FORWARDING_OFFSET) else { return };
    let Some(fwd_off) = to_offset(forwarding) else { return };
    let Ok(fwd_about) = it.mem.read_u64(fwd_off + BYREF_FLAGS_OFFSET) else { return };
    let fwd_flags = fwd_about as u32;
    let refcount = fwd_flags & BLOCK_REFCOUNT_MASK;

    if refcount != 0 {
        // Already heap-resident: take a reference when owned, latching at
        // the mask value like libclosure's `latching_incr_int`.
        if fwd_flags & BLOCK_BYREF_NEEDS_FREE != 0 && refcount != BLOCK_REFCOUNT_MASK {
            let bumped = (fwd_about & !0xffff_ffff) | (fwd_flags + 2) as u64;
            let _ = it.mem.write_u64(fwd_off + BYREF_FLAGS_OFFSET, bumped);
        }
        let _ = it.mem.write_u64(slot_off, forwarding);
        return;
    }

    // Stack-resident byref: copy it to guest heap storage and patch the
    // header (isa = NULL, forwarding = self, flags gain NEEDS_FREE and an
    // initial logical refcount of 2, stored as 4).
    let Ok(src_about) = it.mem.read_u64(src_off + BYREF_FLAGS_OFFSET) else { return };
    let src_flags = src_about as u32;
    let size = (src_about >> 32) as usize;
    let needed = if src_flags & BLOCK_BYREF_HAS_COPY_DISPOSE != 0 {
        let extended = src_flags & BLOCK_BYREF_LAYOUT_MASK == BLOCK_BYREF_LAYOUT_EXTENDED;
        BYREF_KEEP_OFFSET + 16 + if extended { 8 } else { 0 }
    } else {
        BYREF_FLAGS_OFFSET + 8
    };
    if size < needed || size > (1 << 20) {
        return;
    }
    let Ok(copy) = it.guest_alloc(size, 16) else { return };
    let Some(copy_off) = to_offset(copy) else { return };
    let Ok(bytes) = it.mem.read(src_off, size) else { return };
    let mut buf = bytes.to_vec();
    buf[0..8].fill(0);
    buf[8..16].copy_from_slice(&copy.to_le_bytes());
    let new_flags = src_flags | BLOCK_BYREF_NEEDS_FREE | 4;
    let header = ((size as u64) << 32) | new_flags as u64;
    buf[BYREF_FLAGS_OFFSET..BYREF_FLAGS_OFFSET + 8].copy_from_slice(&header.to_le_bytes());
    if it.mem.write(copy_off, &buf).is_err() {
        return;
    }
    // Point the stack original at the heap copy before running the keep
    // helper, which resolves the capture through the forwarding pointer.
    let _ = it.mem.write_u64(src_off + BYREF_FORWARDING_OFFSET, copy);
    let _ = it.mem.write_u64(slot_off, copy);
    if src_flags & BLOCK_BYREF_HAS_COPY_DISPOSE != 0 {
        if let Ok(keep) = it.mem.read_u64(copy_off + BYREF_KEEP_OFFSET) {
            if keep != 0 && to_offset(keep).is_some() {
                let _ = it.invoke_guest_full(keep, &[copy, src], &[]);
            }
        }
    }
}

/// Reads the extended block layout description (`Block_descriptor_3`).
fn block_extended_layout(it: &Interpreter, info: &GuestBlockInfo) -> Option<u64> {
    if info.flags & BLOCK_HAS_EXTENDED_LAYOUT == 0 {
        return None;
    }
    // Layout follows Block_descriptor_1 (reserved, size) and the optional
    // Block_descriptor_2 (copy, dispose), inside Block_descriptor_3
    // (signature, layout).
    let desc_off = to_offset(info.desc)?;
    let mut desc3 = desc_off.checked_add(16)?;
    if info.flags & BLOCK_HAS_COPY_DISPOSE != 0 {
        desc3 = desc3.checked_add(16)?;
    }
    it.mem.read_u64(desc3.checked_add(8)?).ok()
}

/// Appends the block-relative offsets of byref captures described by an
/// out-of-line layout byte string. `byref_opcode` is 4 for the extended
/// layout encoding and 5 for out-of-line generic helper info. Each byte is
/// `0xPN` with P = opcode and N = count - 1; opcode 1 skips bytes, all
/// other opcodes consume pointer words, and opcode 0 ends the layout.
fn collect_byref_offsets(
    it: &Interpreter,
    mut p_off: usize,
    byref_opcode: u8,
    size: usize,
    out: &mut Vec<usize>,
) {
    let mut offset = BLOCK_HEADER_SIZE;
    while offset < size {
        let Ok(byte) = it.mem.read(p_off, 1).map(|s| s[0]) else { break };
        p_off += 1;
        let opcode = byte >> 4;
        if opcode == 0 {
            break;
        }
        let count = (byte & 0xf) as usize + 1;
        if opcode == byref_opcode {
            out.extend((0..count).map(|i| offset + i * 8));
            offset += count * 8;
        } else if opcode == 1 {
            offset += count;
        } else {
            offset += count * 8;
        }
    }
}

/// Collects `__block` byref capture offsets for a block whose descriptor
/// relies on generic block helpers (no custom copy helper).
fn generic_byref_offsets(it: &Interpreter, info: &GuestBlockInfo) -> Vec<usize> {
    let mut offsets = Vec::new();
    let size = info.size as usize;
    if let Some(layout) = block_extended_layout(it, info) {
        if layout < 0x1000 {
            // Compact encoding 0xXYZ: X strong, Y byref, Z weak pointers.
            let strong = ((layout >> 8) & 0xf) as usize;
            let byref = ((layout >> 4) & 0xf) as usize;
            offsets.extend((0..byref).map(|i| BLOCK_HEADER_SIZE + (strong + i) * 8));
            return offsets;
        }
        if let Some(layout_off) = to_offset(layout) {
            collect_byref_offsets(it, layout_off, 4, size, &mut offsets);
            return offsets;
        }
    }

    // Newer descriptors carry generic helper info in the word just before
    // the descriptor address point, with the helper kind in bits 14..15 of
    // the in-descriptor flags (`Block_descriptor_1::reserved`).
    let Some(desc_off) = to_offset(info.desc) else { return offsets };
    if desc_off < 8 {
        return offsets;
    }
    let (Ok(in_desc_flags), Ok(helper_info)) =
        (it.mem.read_u32(desc_off), it.mem.read_u64(desc_off - 8))
    else {
        return offsets;
    };
    match (in_desc_flags >> 14) & 3 {
        BLOCK_GENERIC_HELPER_INLINE => {
            // Inline helper info: 4-bit counts for consecutive strong,
            // block, byref and weak pointer captures.
            let strong = ((helper_info >> 8) & 0xf) as usize;
            let blocks = ((helper_info >> 12) & 0xf) as usize;
            let byref = ((helper_info >> 16) & 0xf) as usize;
            offsets.extend(
                (0..byref).map(|i| BLOCK_HEADER_SIZE + (strong + blocks + i) * 8),
            );
        }
        BLOCK_GENERIC_HELPER_OUTOFLINE => {
            // One reserved leading byte, then (opcode, count - 1) bytes
            // using the generic helper opcodes (5 = byref).
            if let Some(helper_off) = to_offset(helper_info) {
                collect_byref_offsets(it, helper_off + 1, 5, size, &mut offsets);
            }
        }
        _ => {}
    }
    offsets
}

pub const BLOCK_CACHE_SLOTS: usize = 512;

pub struct BlockCacheEntry {
    guest_addr: u64,
    invoke: u64,
    size: usize,
    bytes: Vec<u8>,
    host: u64,
}

pub struct BlockSnapshotCache {
    entries: Vec<Option<BlockCacheEntry>>,
}

impl Default for BlockSnapshotCache {
    fn default() -> Self {
        let mut entries = Vec::with_capacity(BLOCK_CACHE_SLOTS);
        for _ in 0..BLOCK_CACHE_SLOTS {
            entries.push(None);
        }
        BlockSnapshotCache { entries }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::to_guest;

    fn write_test_block(it: &mut Interpreter, addr: u64, isa: u64, flags: u32) {
        let off = to_offset(addr).unwrap();
        let desc_addr = to_guest(0x30000);
        let desc_off = to_offset(desc_addr).unwrap();
        let invoke = to_guest(0x1000);
        let mut bytes = [0u8; 32];
        bytes[0..8].copy_from_slice(&isa.to_le_bytes());
        bytes[8..12].copy_from_slice(&flags.to_le_bytes());
        bytes[16..24].copy_from_slice(&invoke.to_le_bytes());
        bytes[24..32].copy_from_slice(&desc_addr.to_le_bytes());
        it.mem.write(off, &bytes).unwrap();
        let mut desc = [0u8; 32];
        desc[8..16].copy_from_slice(&0x40u64.to_le_bytes());
        it.mem.write(desc_off, &desc).unwrap();
    }

    #[test]
    fn noescape_global_isa_blocks_are_not_durable_globals() {
        let mut it = Interpreter::new();
        let stack_isa = 0x1111_0000u64;
        let global_isa = 0x2222_0000u64;
        it.note_block_isa(0, stack_isa);
        it.note_block_isa(1, global_isa);

        let addr = to_guest(0x20000);
        // Capturing NOESCAPE stack block: NSConcreteGlobalBlock isa +
        // BLOCK_IS_GLOBAL|BLOCK_IS_NOESCAPE|BLOCK_HAS_SIGNATURE|EXTENDED_LAYOUT.
        write_test_block(&mut it, addr, global_isa, 0xD080_0000);
        let info = guest_block_info(&it, addr).expect("block info");
        assert!(!info.is_global, "NOESCAPE block must not be treated as durable global");

        // A true global block (NSConcreteGlobalBlock, no NOESCAPE) stays global.
        write_test_block(&mut it, addr, global_isa, 0x5000_0000);
        let info = guest_block_info(&it, addr).expect("block info");
        assert!(info.is_global);

        // A stack-isa block is never global even with the compatibility bit.
        write_test_block(&mut it, addr, stack_isa, 0x5000_0000);
        let info = guest_block_info(&it, addr).expect("block info");
        assert!(!info.is_global);
    }

    #[test]
    fn splits_property_attribute_strings() {
        assert_eq!(
            split_property_components("Td,N,V_width"),
            vec!["Td", "N", "V_width"]
        );
        assert_eq!(
            split_property_components("T@\"NSString\",C,N,V_name"),
            vec!["T@\"NSString\"", "C", "N", "V_name"]
        );
        assert_eq!(
            split_property_components("T{CGRect={CGPoint=dd}{CGSize=dd}},N,V_frame"),
            vec!["T{CGRect={CGPoint=dd}{CGSize=dd}}", "N", "V_frame"]
        );
    }
}
