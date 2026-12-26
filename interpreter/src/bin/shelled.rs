use std::borrow::Cow;
use std::fs::{self, File};
use std::io::{self, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{SystemTime, UNIX_EPOCH};

use clap::{ArgAction, Parser};
use flate2::read::GzDecoder;
use tar::Archive;

mod embedded {
    include!(concat!(env!("OUT_DIR"), "/embedded_assets.rs"));
}

const LC_SEGMENT_64: u32 = 0x19;
const LC_LOAD_DYLIB: u32 = 0xC;
const LC_LOAD_WEAK_DYLIB: u32 = 0x18 | 0x8000_0000;
const LC_REEXPORT_DYLIB: u32 = 0x1F | 0x8000_0000;
const LC_LOAD_UPWARD_DYLIB: u32 = 0x23 | 0x8000_0000;
const FAT_MAGIC_64: u32 = 0xCAFE_BABF;
/// Canonical in-bundle path for the injected ElleKit dylib. The vendored
/// upstream ElleKit's libellekit ships with LC_ID_DYLIB `/usr/local/lib/libellekit.dylib`; we
/// rewrite that plus every tweak dependency on CydiaSubstrate / libsubstrate /
/// libellekit / libhooker / libblackjack to this @rpath name, so stock iOS
/// resolves everything to the single embedded ElleKit inside Frameworks/.
const LIBELLEKIT_INSTALL_NAME: &str = "@rpath/libellekit.dylib";
const RUNTIME_INSTALL_NAME: &str = "@executable_path/Frameworks/ShelledRuntime.dylib";
const LC_ID_DYLIB: u32 = 0xD;
const LC_RPATH: u32 = 0x8000_001C;
const MH_MAGIC_64: u32 = 0xFEED_FACF;
const FAT_MAGIC: u32 = 0xCAFE_BABE;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;

#[derive(Parser)]
#[command(
    name = "shelled",
    version,
    about = "Patch an iOS app IPA with Shelled and tweaks"
)]
struct Cli {
    /// Input .ipa
    #[arg(long)]
    ipa: PathBuf,
    /// Tweak .deb package(s) to inject
    #[arg(long, required = true, num_args = 1.., value_name = "DEB")]
    deb: Vec<PathBuf>,
    /// Output .ipa (default: <input>-shelled.ipa)
    #[arg(long)]
    out: Option<PathBuf>,
    /// App extension bundle (.appex) to embed (repeatable)
    #[arg(long = "extension", action = ArgAction::Append, value_name = "APPEX")]
    extensions: Vec<PathBuf>,
    /// Override embedded ShelledRuntime.dylib
    #[arg(long)]
    runtime: Option<PathBuf>,
    /// Override embedded libellekit.dylib
    #[arg(long)]
    ellekit: Option<PathBuf>,
    /// Set CFBundleIdentifier in Info.plist
    #[arg(long = "bundle-id")]
    bundle_id: Option<String>,
    /// Set CFBundleDisplayName/CFBundleName in Info.plist
    #[arg(long = "display-name")]
    display_name: Option<String>,
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    match patch_ipa(cli) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

fn resolve_asset(
    override_path: Option<&Path>,
    embedded_bytes: Option<&'static [u8]>,
    flag: &str,
) -> Result<Cow<'static, [u8]>, String> {
    if let Some(path) = override_path {
        let bytes = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
        return Ok(Cow::Owned(bytes));
    }
    embedded_bytes.map(Cow::Borrowed).ok_or_else(|| {
        format!(
            "{flag} is not embedded in this build; pass {flag} <path> or rebuild with \
             ./gradlew linkRuntime fetchElleKit"
        )
    })
}

fn patch_ipa(cli: Cli) -> Result<(), String> {
    if !cli.ipa.is_file() {
        return Err(format!("IPA not found: {}", cli.ipa.display()));
    }
    for deb in &cli.deb {
        if !deb.is_file() {
            return Err(format!("deb not found: {}", deb.display()));
        }
    }
    for ext in &cli.extensions {
        if !ext.is_dir() {
            return Err(format!("extension bundle not found: {}", ext.display()));
        }
    }
    let runtime = resolve_asset(cli.runtime.as_deref(), embedded::RUNTIME_DYLIB, "--runtime")?;
    let ellekit = resolve_asset(cli.ellekit.as_deref(), embedded::ELLEKIT_DYLIB, "--ellekit")?;

    let out = cli.out.clone().unwrap_or_else(|| {
        let stem = cli
            .ipa
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("app");
        cli.ipa.with_file_name(format!("{stem}-shelled.ipa"))
    });

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!("shelled-{}-{stamp}", std::process::id()));
    fs::create_dir_all(&tmp).map_err(|e| format!("create temp dir: {e}"))?;
    let result = patch_ipa_inner(&cli, &runtime, &ellekit, &out, &tmp);
    let _ = fs::remove_dir_all(&tmp);
    result
}

fn patch_ipa_inner(
    cli: &Cli,
    runtime: &[u8],
    ellekit: &[u8],
    out: &Path,
    root: &Path,
) -> Result<(), String> {
    extract_ipa(&cli.ipa, root)?;

    let payload = root.join("Payload");
    let apps: Vec<PathBuf> = fs::read_dir(&payload)
        .map_err(|e| format!("read {}: {e}", payload.display()))?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir() && p.extension().map_or(false, |x| x == "app"))
        .collect();
    if apps.len() != 1 {
        return Err(format!(
            "expected exactly one Payload/*.app, found {}",
            apps.len()
        ));
    }
    let app = &apps[0];

    let info_path = app.join("Info.plist");
    let mut info = plist::Value::from_file(&info_path)
        .map_err(|e| format!("read {}: {e}", info_path.display()))?;

    let old_bundle_id = info
        .as_dictionary()
        .and_then(|d| d.get("CFBundleIdentifier"))
        .and_then(|v| v.as_string())
        .map(str::to_string);

    let exe_name = {
        let dict = info
            .as_dictionary_mut()
            .ok_or_else(|| "Info.plist root is not a dictionary".to_string())?;
        let exe_name = dict
            .get("CFBundleExecutable")
            .and_then(|v| v.as_string())
            .ok_or_else(|| "Info.plist has no CFBundleExecutable".to_string())?
            .to_string();

        if let Some(bundle_id) = &cli.bundle_id {
            dict.insert(
                "CFBundleIdentifier".to_string(),
                plist::Value::String(bundle_id.clone()),
            );
        }
        if let Some(display_name) = &cli.display_name {
            dict.insert(
                "CFBundleDisplayName".to_string(),
                plist::Value::String(display_name.clone()),
            );
            dict.insert(
                "CFBundleName".to_string(),
                plist::Value::String(display_name.clone()),
            );
        }
        exe_name
    };

    if cli.bundle_id.is_some() || cli.display_name.is_some() {
        info.to_file_xml(&info_path)
            .map_err(|e| format!("write {}: {e}", info_path.display()))?;
    }

    let exe = app.join(&exe_name);
    if !exe.is_file() {
        return Err(format!("executable {} not found", exe.display()));
    }

    // Stage all tweak dylibs/support files from the deb packages plus Shelled's
    // runtime and ElleKit into one frameworks directory.
    let frameworks_stage = root.join("frameworks-stage");
    fs::create_dir_all(&frameworks_stage)
        .map_err(|e| format!("mkdir {}: {e}", frameworks_stage.display()))?;
    for (i, deb) in cli.deb.iter().enumerate() {
        extract_deb_tweaks(deb, &frameworks_stage, &root.join(format!("deb-{i}")))?;
    }
    fs::write(frameworks_stage.join("libellekit.dylib"), ellekit)
        .map_err(|e| format!("write libellekit.dylib: {e}"))?;
    fs::write(frameworks_stage.join("ShelledRuntime.dylib"), runtime)
        .map_err(|e| format!("write ShelledRuntime.dylib: {e}"))?;

    // Embed any app extensions before rewriting nested bundle IDs.
    for ext in &cli.extensions {
        embed_extension(app, ext)?;
    }
    if let Some(new_id) = &cli.bundle_id {
        rewrite_extension_bundles(app, old_bundle_id.as_deref().unwrap_or(""), new_id)?;
    }

    let frameworks_dst = app.join("Frameworks");
    fs::create_dir_all(&frameworks_dst).map_err(|e| format!("mkdir Frameworks: {e}"))?;
    copy_tree(&frameworks_stage, &frameworks_dst, "Frameworks", true)?;
    rewrite_framework_dependencies(&frameworks_dst)?;

    let mut staged_files = Vec::new();
    collect_files(&frameworks_stage, &mut staged_files)?;
    let mut tweak_dylibs = Vec::new();
    for path in staged_files {
        if path.extension().and_then(|e| e.to_str()) != Some("dylib") {
            continue;
        }
        let rel = path
            .strip_prefix(&frameworks_stage)
            .unwrap_or(&path)
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        if rel == "libellekit.dylib" || rel == "ShelledRuntime.dylib" {
            continue;
        }
        tweak_dylibs.push(rel);
    }
    tweak_dylibs.sort();
    let mut loads = vec![
        LIBELLEKIT_INSTALL_NAME.to_string(),
        RUNTIME_INSTALL_NAME.to_string(),
    ];
    for rel in &tweak_dylibs {
        loads.push(format!("@executable_path/Frameworks/{rel}"));
    }
    let rpaths = vec!["@executable_path/Frameworks".to_string()];

    let (slices, added_rpaths) = patch_macho(&exe, &loads, &rpaths)?;
    println!(
        "patched {exe_name}: +{} LC_LOAD_DYLIB, +{} LC_RPATH ({slices} arm64 slice(s))",
        loads.len(),
        added_rpaths
    );
    for load in &loads {
        println!("  load {load}");
    }

    out.parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(fs::create_dir_all)
        .transpose()
        .map_err(|e| format!("mkdir {}: {e}", out.display()))?;

    zip_payload(root, out, &exe)?;
    let size = fs::metadata(out).map(|m| m.len()).unwrap_or(0);
    println!("wrote {} ({size} bytes)", out.display());
    Ok(())
}

// --- .deb (ar + tar) extraction --------------------------------------------

fn parse_ar(data: &[u8]) -> Result<Vec<(String, Vec<u8>)>, String> {
    if !data.starts_with(b"!<arch>\n") {
        return Err("deb is not an ar archive".to_string());
    }
    let mut pos = 8usize;
    let mut members = Vec::new();
    while pos < data.len() {
        if data[pos..]
            .iter()
            .all(|&b| b == b'\n' || b == b' ' || b == 0)
        {
            break;
        }
        if pos + 60 > data.len() {
            return Err("truncated ar member header".to_string());
        }
        let hdr = &data[pos..pos + 60];
        if &hdr[58..60] != b"`\n" {
            return Err("invalid ar member header".to_string());
        }
        let mut name = String::from_utf8_lossy(&hdr[0..16]).trim_end().to_string();
        let size_field = String::from_utf8_lossy(&hdr[48..58]);
        let mut size: usize = size_field
            .trim()
            .parse()
            .map_err(|e| format!("invalid ar member size '{size_field}': {e}"))?;
        pos += 60;
        if name.starts_with("#1/") {
            let name_len: usize = name[3..]
                .parse()
                .map_err(|e| format!("invalid BSD ar name length: {e}"))?;
            if pos + name_len > data.len() || name_len > size {
                return Err("truncated BSD ar member name".to_string());
            }
            name = String::from_utf8_lossy(&data[pos..pos + name_len])
                .trim_end_matches('\0')
                .to_string();
            pos += name_len;
            size -= name_len;
        }
        if pos + size > data.len() {
            return Err(format!("truncated ar member {name}"));
        }
        let name = name.trim_end_matches('/').to_string();
        members.push((name, data[pos..pos + size].to_vec()));
        pos += size;
        if pos % 2 == 1 {
            pos += 1;
        }
    }
    Ok(members)
}

fn decompress_deb_data(member_name: &str, data: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    if member_name.ends_with(".gz") {
        GzDecoder::new(data)
            .read_to_end(&mut out)
            .map_err(|e| format!("gzip decompress {member_name}: {e}"))?;
    } else if member_name.ends_with(".xz") {
        lzma_rs::xz_decompress(&mut Cursor::new(data), &mut out)
            .map_err(|e| format!("xz decompress {member_name}: {e}"))?;
    } else if member_name.ends_with(".lzma") {
        lzma_rs::lzma_decompress(&mut Cursor::new(data), &mut out)
            .map_err(|e| format!("lzma decompress {member_name}: {e}"))?;
    } else if member_name.ends_with(".tar") {
        out.extend_from_slice(data);
    } else {
        return Err(format!("unsupported deb data compression: {member_name}"));
    }
    Ok(out)
}

fn find_dirs_named(dir: &Path, target: &str, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut entries: Vec<fs::DirEntry> = fs::read_dir(dir)
        .map_err(|e| format!("read {}: {e}", dir.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("read {}: {e}", dir.display()))?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let path = entry.path();
        if path.is_dir() {
            if entry.file_name().to_string_lossy() == target {
                out.push(path.clone());
            }
            find_dirs_named(&path, target, out)?;
        }
    }
    Ok(())
}

fn extract_deb_tweaks(deb: &Path, frameworks_stage: &Path, tmp: &Path) -> Result<(), String> {
    let data = fs::read(deb).map_err(|e| format!("read {}: {e}", deb.display()))?;
    let members = parse_ar(&data)?;
    let (data_name, data_bytes) = members
        .into_iter()
        .find(|(name, _)| name.starts_with("data.tar"))
        .ok_or_else(|| format!("{}: no data.tar member in deb", deb.display()))?;
    let tar_bytes = decompress_deb_data(&data_name, &data_bytes)?;

    fs::create_dir_all(tmp).map_err(|e| format!("mkdir {}: {e}", tmp.display()))?;
    let mut archive = Archive::new(Cursor::new(tar_bytes));
    let entries = archive
        .entries()
        .map_err(|e| format!("read {} data tar: {e}", deb.display()))?;
    for entry in entries {
        let mut entry = entry.map_err(|e| format!("read {} data tar entry: {e}", deb.display()))?;
        let unpacked = entry
            .unpack_in(tmp)
            .map_err(|e| format!("extract {} entry: {e}", deb.display()))?;
        if !unpacked {
            return Err(format!("{}: unsafe tar entry path", deb.display()));
        }
    }

    let mut lib_dirs = Vec::new();
    find_dirs_named(tmp, "DynamicLibraries", &mut lib_dirs)?;
    if lib_dirs.is_empty() {
        return Err(format!(
            "{}: no MobileSubstrate/DynamicLibraries directory found",
            deb.display()
        ));
    }
    println!(
        "deb {}: {} DynamicLibraries dir(s)",
        deb.display(),
        lib_dirs.len()
    );
    for dir in lib_dirs {
        copy_tree(&dir, frameworks_stage, "Frameworks", false)?;
    }
    Ok(())
}

fn embed_extension(app: &Path, ext: &Path) -> Result<(), String> {
    let name = ext
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid extension path {}", ext.display()))?;
    let plug_ins = app.join("PlugIns");
    fs::create_dir_all(&plug_ins).map_err(|e| format!("mkdir PlugIns: {e}"))?;
    let dst = plug_ins.join(name);
    if dst.exists() {
        fs::remove_dir_all(&dst).map_err(|e| format!("remove {}: {e}", dst.display()))?;
    }
    copy_tree(ext, &dst, &format!("PlugIns/{name}"), true)?;
    Ok(())
}

fn copy_tree(src: &Path, dst: &Path, label: &str, log: bool) -> Result<(), String> {
    let mut entries: Vec<fs::DirEntry> = fs::read_dir(src)
        .map_err(|e| format!("read {}: {e}", src.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("read {}: {e}", src.display()))?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let from = entry.path();
        let to = dst.join(entry.file_name());
        if from.is_dir() {
            fs::create_dir_all(&to).map_err(|e| format!("mkdir {}: {e}", to.display()))?;
            copy_tree(&from, &to, label, log)?;
        } else if from.is_file() {
            if let Some(parent) = to.parent() {
                fs::create_dir_all(parent)
                    .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
            }
            fs::copy(&from, &to)
                .map_err(|e| format!("copy {} -> {}: {e}", from.display(), to.display()))?;
            if log {
                let rel = from.strip_prefix(src).unwrap_or(&from);
                println!("  {label}/{}", rel.display());
            }
        } else if from.is_symlink() {
            let target =
                fs::read_link(&from).map_err(|e| format!("readlink {}: {e}", from.display()))?;
            if to.exists() {
                let _ = fs::remove_file(&to);
            }
            #[cfg(unix)]
            std::os::unix::fs::symlink(&target, &to)
                .map_err(|e| format!("symlink {} -> {}: {e}", to.display(), target.display()))?;
            if log {
                let rel = from.strip_prefix(src).unwrap_or(&from);
                println!("  {label}/{} -> {}", rel.display(), target.display());
            }
        }
    }
    Ok(())
}

// --- Extension bundle ID rewriting -----------------------------------------

fn is_binary_plist(path: &Path) -> bool {
    let mut f = match File::open(path) {
        Ok(f) => f,
        Err(_) => return false,
    };
    let mut magic = [0u8; 6];
    matches!(f.read_exact(&mut magic), Ok(())) && &magic == b"bplist"
}

fn write_plist_preserve(path: &Path, value: &plist::Value, binary: bool) -> Result<(), String> {
    if binary {
        value
            .to_file_binary(path)
            .map_err(|e| format!("write {}: {e}", path.display()))
    } else {
        value
            .to_file_xml(path)
            .map_err(|e| format!("write {}: {e}", path.display()))
    }
}

fn replace_bundle_prefix(value: &str, old: &str, new: &str) -> Option<String> {
    if old.is_empty() {
        if value == new || value.starts_with(&format!("{new}.")) {
            return Some(value.to_string());
        }
        return None;
    }
    if value == old {
        return Some(new.to_string());
    }
    if let Some(rest) = value.strip_prefix(old) {
        if rest.starts_with('.') {
            return Some(format!("{new}{rest}"));
        }
    }
    if value == new || value.starts_with(&format!("{new}.")) {
        return Some(value.to_string());
    }
    None
}

fn derive_extension_bundle_id(ext_id: &str, old_parent: &str, new_parent: &str) -> String {
    if let Some(mut replaced) = replace_bundle_prefix(ext_id, old_parent, new_parent) {
        let prefix = format!("{new_parent}.");
        if replaced.starts_with(&prefix) {
            return replaced;
        }
        if replaced == new_parent {
            replaced.push_str(".Extension");
            return replaced;
        }
    }
    let suffix = ext_id
        .rsplit('.')
        .next()
        .filter(|s| !s.is_empty())
        .unwrap_or("Extension");
    format!("{new_parent}.{suffix}")
}

fn rename_bundle_refs(value: &mut plist::Value, old_id: &str, new_id: &str, changed: &mut bool) {
    match value {
        plist::Value::Dictionary(dict) => {
            for (key, val) in dict.iter_mut() {
                let lower = key.to_ascii_lowercase();
                if lower.contains("bundleidentifier") && key != "CFBundleIdentifier" {
                    if let Some(s) = val.as_string() {
                        if let Some(new_s) = replace_bundle_prefix(s, old_id, new_id) {
                            if new_s != s {
                                *val = plist::Value::String(new_s);
                                *changed = true;
                            }
                            continue;
                        }
                    }
                }
                rename_bundle_refs(val, old_id, new_id, changed);
            }
        }
        plist::Value::Array(items) => {
            for item in items {
                rename_bundle_refs(item, old_id, new_id, changed);
            }
        }
        _ => {}
    }
}

fn collect_extension_plists(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let mut entries: Vec<fs::DirEntry> = fs::read_dir(dir)
        .map_err(|e| format!("read {}: {e}", dir.display()))?
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("read {}: {e}", dir.display()))?;
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let ft = entry
            .file_type()
            .map_err(|e| format!("stat {}: {e}", entry.path().display()))?;
        if !ft.is_dir() {
            continue;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        if matches!(name.as_str(), "Frameworks" | "_CodeSignature" | "SC_Info") {
            continue;
        }
        let lower = name.to_ascii_lowercase();
        if lower.ends_with(".bundle")
            || lower.ends_with(".framework")
            || lower.ends_with(".xcassets")
            || lower.ends_with(".storyboardc")
            || lower.ends_with(".nib")
            || lower.ends_with(".momd")
            || lower.ends_with(".lproj")
        {
            continue;
        }
        let path = entry.path();
        if lower.ends_with(".appex") || lower.ends_with(".app") || lower.ends_with(".extension") {
            let info = path.join("Info.plist");
            if info.is_file() {
                out.push(info);
            }
        }
        collect_extension_plists(&path, out)?;
    }
    Ok(())
}

fn rewrite_extension_bundles(app: &Path, old_id: &str, new_id: &str) -> Result<(), String> {
    let mut plists = Vec::new();
    collect_extension_plists(app, &mut plists)?;
    plists.sort();
    let mut count = 0usize;
    for info_path in plists {
        let mut value = plist::Value::from_file(&info_path)
            .map_err(|e| format!("read {}: {e}", info_path.display()))?;
        let binary = is_binary_plist(&info_path);
        let rel = info_path.strip_prefix(app).unwrap_or(&info_path);
        let mut changed = false;
        {
            let Some(dict) = value.as_dictionary_mut() else {
                continue;
            };
            if let Some(old_ext) = dict
                .get("CFBundleIdentifier")
                .and_then(|v| v.as_string())
                .map(str::to_string)
            {
                let new_ext = derive_extension_bundle_id(&old_ext, old_id, new_id);
                if new_ext != old_ext {
                    dict.insert(
                        "CFBundleIdentifier".to_string(),
                        plist::Value::String(new_ext.clone()),
                    );
                    println!(
                        "  {}: CFBundleIdentifier {old_ext} -> {new_ext}",
                        rel.display()
                    );
                    changed = true;
                }
            }
        }
        rename_bundle_refs(&mut value, old_id, new_id, &mut changed);
        if changed {
            write_plist_preserve(&info_path, &value, binary)?;
            count += 1;
        }
    }
    if count > 0 {
        println!("rewrote {count} nested extension bundle id(s) for parent {new_id}");
    }
    Ok(())
}

// --- Hooking-library dependency rewriting (all -> embedded ElleKit) --------

fn should_rewrite_dependency(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("cydiasubstrate")
        || lower.contains("libsubstrate")
        || lower.contains("libellekit")
        || lower.contains("libhooker")
        || lower.contains("libblackjack")
}

fn macho_slice_ranges(data: &[u8]) -> Vec<(usize, usize)> {
    if data.len() < 8 {
        return Vec::new();
    }
    let le = u32::from_le_bytes([data[0], data[1], data[2], data[3]]);
    let be = u32::from_be_bytes([data[0], data[1], data[2], data[3]]);
    if le == MH_MAGIC_64 {
        return vec![(0, data.len())];
    }
    if be == FAT_MAGIC {
        let nfat = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
        let mut out = Vec::new();
        for i in 0..nfat {
            let entry = 8 + i * 20;
            if entry + 20 > data.len() {
                break;
            }
            let off = u32::from_be_bytes([
                data[entry + 8],
                data[entry + 9],
                data[entry + 10],
                data[entry + 11],
            ]) as usize;
            let size = u32::from_be_bytes([
                data[entry + 12],
                data[entry + 13],
                data[entry + 14],
                data[entry + 15],
            ]) as usize;
            if off + size <= data.len() {
                out.push((off, size));
            }
        }
        return out;
    }
    if be == FAT_MAGIC_64 {
        let nfat = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
        let mut out = Vec::new();
        for i in 0..nfat {
            let entry = 8 + i * 32;
            if entry + 32 > data.len() {
                break;
            }
            let off = u64::from_be_bytes(data[entry + 8..entry + 16].try_into().unwrap()) as usize;
            let size =
                u64::from_be_bytes(data[entry + 16..entry + 24].try_into().unwrap()) as usize;
            if off.checked_add(size).map_or(false, |e| e <= data.len()) {
                out.push((off, size));
            }
        }
        return out;
    }
    Vec::new()
}

fn rewrite_dep_slice(
    data: &mut [u8],
    base: usize,
    size: usize,
    changed: &mut Vec<(String, String)>,
) -> Result<(), String> {
    let rd_u32 = |d: &[u8], off: usize| -> Result<u32, String> {
        d.get(off..off + 4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            .ok_or_else(|| "truncated Mach-O load command".to_string())
    };
    if size < 32 || base + size > data.len() {
        return Ok(());
    }
    let magic = rd_u32(data, base)?;
    if magic != MH_MAGIC_64 {
        return Ok(());
    }
    let ncmds = rd_u32(data, base + 16)? as usize;
    let sizeofcmds = rd_u32(data, base + 20)? as usize;
    let cmds_end = (base + 32 + sizeofcmds).min(base + size).min(data.len());
    let mut pos = base + 32;
    for _ in 0..ncmds {
        if pos + 8 > cmds_end {
            break;
        }
        let cmd = rd_u32(data, pos)?;
        let cmdsize = rd_u32(data, pos + 4)? as usize;
        if cmdsize < 8 || pos + cmdsize > cmds_end {
            return Err(format!("corrupt load command at {pos:#x}"));
        }
        if matches!(
            cmd,
            LC_LOAD_DYLIB
                | LC_LOAD_WEAK_DYLIB
                | LC_LOAD_UPWARD_DYLIB
                | LC_REEXPORT_DYLIB
                | LC_ID_DYLIB
        ) {
            let name_off = rd_u32(data, pos + 8)? as usize;
            if name_off >= 24 && name_off < cmdsize {
                let start = pos + name_off;
                let region = &data[start..pos + cmdsize];
                let nul = region.iter().position(|&b| b == 0).unwrap_or(region.len());
                let old = String::from_utf8_lossy(&region[..nul]).into_owned();
                if should_rewrite_dependency(&old) && old != LIBELLEKIT_INSTALL_NAME {
                    let new = LIBELLEKIT_INSTALL_NAME;
                    let capacity = cmdsize - name_off;
                    if new.len() + 1 > capacity {
                        return Err(format!(
                            "not enough room to rewrite dependency '{old}' -> '{new}'"
                        ));
                    }
                    data[start..start + new.len()].copy_from_slice(new.as_bytes());
                    for b in &mut data[start + new.len()..pos + cmdsize] {
                        *b = 0;
                    }
                    if !changed.iter().any(|(o, _)| o == &old) {
                        changed.push((old, new.to_string()));
                    }
                }
            }
        }
        pos += cmdsize;
    }
    Ok(())
}

fn rewrite_framework_dependencies(dir: &Path) -> Result<(), String> {
    let mut files = Vec::new();
    collect_files(dir, &mut files)?;
    files.sort();
    for path in files {
        let mut data = fs::read(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let slices = macho_slice_ranges(&data);
        if slices.is_empty() {
            continue;
        }
        let mut changed = Vec::new();
        for (base, size) in slices {
            rewrite_dep_slice(&mut data, base, size, &mut changed)?;
        }
        if !changed.is_empty() {
            fs::write(&path, &data).map_err(|e| format!("write {}: {e}", path.display()))?;
            let rel = path.strip_prefix(dir).unwrap_or(&path);
            for (old, new) in changed {
                println!("  Frameworks/{}: dependency {old} -> {new}", rel.display());
            }
        }
    }
    Ok(())
}

fn extract_ipa(ipa: &Path, root: &Path) -> Result<(), String> {
    let file = File::open(ipa).map_err(|e| format!("open {}: {e}", ipa.display()))?;
    let mut archive = zip::ZipArchive::new(file).map_err(|e| format!("{e}"))?;
    for i in 0..archive.len() {
        let mut entry = archive.by_index(i).map_err(|e| format!("{e}"))?;
        let Some(rel) = entry.enclosed_name() else {
            continue;
        };
        let out_path = root.join(&rel);
        if entry.is_dir() {
            fs::create_dir_all(&out_path)
                .map_err(|e| format!("mkdir {}: {e}", out_path.display()))?;
            continue;
        }
        if let Some(parent) = out_path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
        let mut out =
            File::create(&out_path).map_err(|e| format!("create {}: {e}", out_path.display()))?;
        io::copy(&mut entry, &mut out)
            .map_err(|e| format!("extract {}: {e}", out_path.display()))?;
        #[cfg(unix)]
        if let Some(mode) = entry.unix_mode() {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&out_path, fs::Permissions::from_mode(mode));
        }
    }
    Ok(())
}

fn zip_payload(root: &Path, out: &Path, exe: &Path) -> Result<(), String> {
    let payload = root.join("Payload");
    let mut files: Vec<PathBuf> = Vec::new();
    collect_files(&payload, &mut files)?;
    files.sort();

    let exe_rel = exe.strip_prefix(root).unwrap_or(exe).to_path_buf();
    let file = File::create(out).map_err(|e| format!("create {}: {e}", out.display()))?;
    let mut writer = zip::ZipWriter::new(file);

    for path in files {
        let rel = path.strip_prefix(root).unwrap_or(&path);
        let rel_name = rel
            .components()
            .map(|c| c.as_os_str().to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
        let is_exe = rel == exe_rel || ext == "dylib" || ext.is_empty();
        let mode = if is_exe { 0o755 } else { 0o644 };
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated)
            .unix_permissions(mode);
        writer
            .start_file(&rel_name, options)
            .map_err(|e| format!("zip {rel_name}: {e}"))?;
        let mut f = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        writer
            .write_all(&buf)
            .map_err(|e| format!("write {rel_name}: {e}"))?;
    }
    writer.finish().map_err(|e| format!("finish zip: {e}"))?;
    Ok(())
}

fn collect_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    for entry in fs::read_dir(dir).map_err(|e| format!("read {}: {e}", dir.display()))? {
        let entry = entry.map_err(|e| format!("{e}"))?;
        let path = entry.path();
        if path.is_dir() {
            collect_files(&path, out)?;
        } else if path.is_file() {
            out.push(path);
        }
    }
    Ok(())
}

// --- Mach-O load-command injection -----------------------------------------

fn align8(n: usize) -> usize {
    (n + 7) & !7
}

fn make_load_dylib(path: &str) -> Vec<u8> {
    let raw = path.as_bytes();
    let cmdsize = align8(24 + raw.len() + 1);
    let mut buf = vec![0u8; cmdsize];
    buf[0..4].copy_from_slice(&LC_LOAD_DYLIB.to_le_bytes());
    buf[4..8].copy_from_slice(&(cmdsize as u32).to_le_bytes());
    buf[8..12].copy_from_slice(&24u32.to_le_bytes());
    buf[12..16].copy_from_slice(&2u32.to_le_bytes());
    // timestamp=0, current_version=0, compatibility_version=0 (already zero)
    buf[24..24 + raw.len()].copy_from_slice(raw);
    buf
}

fn make_rpath(path: &str) -> Vec<u8> {
    let raw = path.as_bytes();
    let cmdsize = align8(12 + raw.len() + 1);
    let mut buf = vec![0u8; cmdsize];
    buf[0..4].copy_from_slice(&LC_RPATH.to_le_bytes());
    buf[4..8].copy_from_slice(&(cmdsize as u32).to_le_bytes());
    buf[8..12].copy_from_slice(&12u32.to_le_bytes());
    buf[12..12 + raw.len()].copy_from_slice(raw);
    buf
}

fn patch_macho(
    path: &Path,
    load_paths: &[String],
    rpaths: &[String],
) -> Result<(usize, usize), String> {
    let mut data = fs::read(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let mut slices = 0usize;
    let mut added_rpaths = 0usize;

    if data.len() >= 8 && u32::from_be_bytes([data[0], data[1], data[2], data[3]]) == FAT_MAGIC {
        let nfat = u32::from_be_bytes([data[4], data[5], data[6], data[7]]) as usize;
        for i in 0..nfat {
            let entry = 8 + i * 20;
            if entry + 20 > data.len() {
                break;
            }
            let cputype = u32::from_be_bytes([
                data[entry],
                data[entry + 1],
                data[entry + 2],
                data[entry + 3],
            ]);
            let off = u32::from_be_bytes([
                data[entry + 8],
                data[entry + 9],
                data[entry + 10],
                data[entry + 11],
            ]) as usize;
            if cputype == CPU_TYPE_ARM64 {
                added_rpaths += patch_slice(&mut data, off, load_paths, rpaths)?;
                slices += 1;
            }
        }
    } else {
        (slices, added_rpaths) = (1, patch_slice(&mut data, 0, load_paths, rpaths)?);
    }

    fs::write(path, &data).map_err(|e| format!("write {}: {e}", path.display()))?;
    Ok((slices, added_rpaths))
}

fn patch_slice(
    data: &mut [u8],
    base: usize,
    load_paths: &[String],
    rpaths: &[String],
) -> Result<usize, String> {
    let rd_u32 = |d: &[u8], off: usize| -> Result<u32, String> {
        d.get(off..off + 4)
            .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
            .ok_or_else(|| "truncated Mach-O header".to_string())
    };
    let magic = rd_u32(data, base)?;
    if magic != MH_MAGIC_64 {
        return Err(format!(
            "slice at {base:#x} is not a 64-bit Mach-O (magic {magic:#x})"
        ));
    }
    let ncmds = rd_u32(data, base + 16)? as usize;
    let sizeofcmds = rd_u32(data, base + 20)? as usize;

    let cmds_off = base + 32;
    let mut pos = cmds_off;
    let mut min_section_off: Option<usize> = None;
    let mut existing_rpaths: Vec<String> = Vec::new();
    for _ in 0..ncmds {
        let cmd = rd_u32(data, pos)?;
        let cmdsize = rd_u32(data, pos + 4)? as usize;
        if cmd == LC_RPATH {
            let path_off = rd_u32(data, pos + 8)? as usize;
            if path_off < cmdsize {
                let start = pos + path_off;
                let region = &data[start..pos + cmdsize];
                let nul = region.iter().position(|&b| b == 0).unwrap_or(region.len());
                existing_rpaths.push(String::from_utf8_lossy(&region[..nul]).into_owned());
            }
        }
        if cmd == LC_SEGMENT_64 {
            let nsects = rd_u32(data, pos + 64)? as usize;
            for i in 0..nsects {
                let sec = pos + 72 + i * 80;
                let off = rd_u32(data, sec + 48)? as usize;
                let size = data
                    .get(sec + 40..sec + 48)
                    .map(|s| u64::from_le_bytes(s.try_into().unwrap()))
                    .unwrap_or(0);
                if off != 0 && size != 0 {
                    min_section_off = Some(match min_section_off {
                        Some(cur) => cur.min(off),
                        None => off,
                    });
                }
            }
        }
        if cmdsize == 0 {
            break;
        }
        pos += cmdsize;
    }

    let header_end = cmds_off + sizeofcmds;
    let min_section_off =
        min_section_off.ok_or_else(|| "no sections found; refusing to patch".to_string())?;
    let slack_end = base + min_section_off;

    let mut blobs: Vec<Vec<u8>> = load_paths.iter().map(|p| make_load_dylib(p)).collect();
    let mut added_rpaths = 0usize;
    for rpath in rpaths {
        if !existing_rpaths.iter().any(|r| r == rpath) {
            blobs.push(make_rpath(rpath));
            added_rpaths += 1;
        }
    }
    let needed: usize = blobs.iter().map(|b| b.len()).sum();
    if slack_end < header_end || needed > slack_end - header_end {
        return Err(format!(
            "not enough header slack to inject {} load command(s): need {needed} bytes, have {} (increase header slack or trim injected dylibs)",
            blobs.len(),
            slack_end.saturating_sub(header_end)
        ));
    }
    if data
        .get(header_end..header_end + needed)
        .map_or(true, |s| s.iter().any(|&b| b != 0))
    {
        return Err("header slack is not zeroed; refusing to overwrite unknown data".to_string());
    }

    let mut cursor = header_end;
    for blob in &blobs {
        data[cursor..cursor + blob.len()].copy_from_slice(blob);
        cursor += blob.len();
    }
    let new_ncmds = (ncmds + blobs.len()) as u32;
    let new_sizeofcmds = (sizeofcmds + needed) as u32;
    data[base + 16..base + 20].copy_from_slice(&new_ncmds.to_le_bytes());
    data[base + 20..base + 24].copy_from_slice(&new_sizeofcmds.to_le_bytes());
    Ok(added_rpaths)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;

    fn temp_dir(tag: &str) -> PathBuf {
        let stamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("shelled-test-{tag}-{}-{stamp}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn push_ar_member(out: &mut Vec<u8>, name: &str, data: &[u8]) {
        let name_field = format!("{:<16}", format!("{name}/"));
        assert_eq!(name_field.len(), 16);
        let header = format!(
            "{name_field}{:<12}{:<6}{:<6}{:<8}{:<10}`\n",
            "0",
            "0",
            "0",
            "100644",
            data.len()
        );
        assert_eq!(header.len(), 60);
        out.extend_from_slice(header.as_bytes());
        out.extend_from_slice(data);
        if data.len() % 2 == 1 {
            out.push(b'\n');
        }
    }

    fn make_deb(path: &Path, dylibs: &[(&str, &[u8])]) {
        let mut tar_data = Vec::new();
        {
            let mut builder = tar::Builder::new(&mut tar_data);
            for (name, bytes) in dylibs {
                let mut header = tar::Header::new_gnu();
                header.set_size(bytes.len() as u64);
                header.set_mode(0o644);
                header.set_cksum();
                builder
                    .append_data(
                        &mut header,
                        format!("var/jb/Library/MobileSubstrate/DynamicLibraries/{name}"),
                        *bytes,
                    )
                    .unwrap();
            }
            builder.finish().unwrap();
        }
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(&tar_data).unwrap();
        let gz = gz.finish().unwrap();
        let mut deb = Vec::new();
        deb.extend_from_slice(b"!<arch>\n");
        push_ar_member(&mut deb, "debian-binary", b"2.0\n");
        push_ar_member(&mut deb, "data.tar.gz", &gz);
        fs::write(path, deb).unwrap();
    }

    fn minimal_macho() -> Vec<u8> {
        let mut data = vec![0u8; 0x300];
        data[0..4].copy_from_slice(&MH_MAGIC_64.to_le_bytes());
        data[4..8].copy_from_slice(&CPU_TYPE_ARM64.to_le_bytes());
        data[8..12].copy_from_slice(&0u32.to_le_bytes());
        data[12..16].copy_from_slice(&2u32.to_le_bytes());
        data[16..20].copy_from_slice(&1u32.to_le_bytes());
        data[20..24].copy_from_slice(&152u32.to_le_bytes());
        // LC_SEGMENT_64 __TEXT with one section at file offset 0x200.
        let cmd = 32usize;
        data[cmd..cmd + 4].copy_from_slice(&LC_SEGMENT_64.to_le_bytes());
        data[cmd + 4..cmd + 8].copy_from_slice(&152u32.to_le_bytes());
        data[cmd + 8..cmd + 14].copy_from_slice(b"__TEXT");
        data[cmd + 24..cmd + 32].copy_from_slice(&0x1000u64.to_le_bytes());
        data[cmd + 32..cmd + 40].copy_from_slice(&0x1000u64.to_le_bytes());
        data[cmd + 48..cmd + 56].copy_from_slice(&0x200u64.to_le_bytes());
        data[cmd + 56..cmd + 60].copy_from_slice(&5u32.to_le_bytes());
        data[cmd + 60..cmd + 64].copy_from_slice(&5u32.to_le_bytes());
        data[cmd + 64..cmd + 68].copy_from_slice(&1u32.to_le_bytes());
        let sec = cmd + 72;
        data[sec + 16..sec + 22].copy_from_slice(b"__TEXT");
        data[sec + 40..sec + 48].copy_from_slice(&0x10u64.to_le_bytes());
        data[sec + 48..sec + 52].copy_from_slice(&0x200u32.to_le_bytes());
        data
    }

    fn make_ipa(path: &Path, exe: &[u8]) {
        let file = File::create(path).unwrap();
        let mut zip = zip::ZipWriter::new(file);
        let opts = zip::write::SimpleFileOptions::default();
        let info = r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.test.app</string>
<key>CFBundleExecutable</key><string>Test</string>
<key>CFBundleDisplayName</key><string>Test</string>
<key>CFBundleName</key><string>Test</string>
</dict></plist>"#;
        zip.start_file("Payload/Test.app/Test", opts).unwrap();
        zip.write_all(exe).unwrap();
        zip.start_file("Payload/Test.app/Info.plist", opts).unwrap();
        zip.write_all(info.as_bytes()).unwrap();
        zip.finish().unwrap();
    }

    fn zip_names(path: &Path) -> Vec<String> {
        let mut zip = zip::ZipArchive::new(File::open(path).unwrap()).unwrap();
        (0..zip.len())
            .map(|i| zip.by_index(i).unwrap().name().to_string())
            .collect()
    }

    #[test]
    fn extracts_tweaks_from_gzip_deb() {
        let dir = temp_dir("deb");
        let deb = dir.join("Tweak.deb");
        make_deb(&deb, &[("Tweak.dylib", b"tweak-bytes")]);
        let stage = dir.join("stage");
        fs::create_dir_all(&stage).unwrap();
        extract_deb_tweaks(&deb, &stage, &dir.join("deb-tmp")).unwrap();
        assert_eq!(fs::read(stage.join("Tweak.dylib")).unwrap(), b"tweak-bytes");
        let _ = fs::remove_dir_all(dir);
    }

    #[test]
    fn patches_ipa_with_multiple_debs_and_extension() {
        let dir = temp_dir("ipa");
        let deb1 = dir.join("One.deb");
        let deb2 = dir.join("Two.deb");
        make_deb(&deb1, &[("TweakA.dylib", b"a")]);
        make_deb(&deb2, &[("TweakB.dylib", b"b")]);
        let ipa = dir.join("App.ipa");
        make_ipa(&ipa, &minimal_macho());
        let runtime = dir.join("ShelledRuntime.dylib");
        let ellekit = dir.join("libellekit.dylib");
        fs::write(&runtime, b"runtime").unwrap();
        fs::write(&ellekit, b"ellekit").unwrap();
        let ext = dir.join("Test.appex");
        fs::create_dir_all(&ext).unwrap();
        fs::write(
            ext.join("Info.plist"),
            r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>com.test.app.TestExt</string>
<key>CFBundleExecutable</key><string>TestExt</string>
</dict></plist>"#,
        )
        .unwrap();
        fs::write(ext.join("TestExt"), b"ext").unwrap();
        let out = dir.join("Out.ipa");

        let cli = Cli {
            ipa,
            deb: vec![deb1, deb2],
            out: Some(out.clone()),
            extensions: vec![ext],
            runtime: Some(runtime),
            ellekit: Some(ellekit),
            bundle_id: Some("com.test.new".to_string()),
            display_name: None,
        };
        patch_ipa(cli).unwrap();

        let names = zip_names(&out);
        assert!(names.contains(&"Payload/Test.app/Frameworks/TweakA.dylib".to_string()));
        assert!(names.contains(&"Payload/Test.app/Frameworks/TweakB.dylib".to_string()));
        assert!(names.contains(&"Payload/Test.app/Frameworks/ShelledRuntime.dylib".to_string()));
        assert!(names.contains(&"Payload/Test.app/Frameworks/libellekit.dylib".to_string()));
        assert!(names.contains(&"Payload/Test.app/PlugIns/Test.appex/Info.plist".to_string()));

        let mut zip = zip::ZipArchive::new(File::open(&out).unwrap()).unwrap();
        let mut exe = Vec::new();
        zip.by_name("Payload/Test.app/Test")
            .unwrap()
            .read_to_end(&mut exe)
            .unwrap();
        for needle in [
            "@rpath/libellekit.dylib",
            "@executable_path/Frameworks/ShelledRuntime.dylib",
            "@executable_path/Frameworks/TweakA.dylib",
            "@executable_path/Frameworks/TweakB.dylib",
            "@executable_path/Frameworks",
        ] {
            assert!(
                exe.windows(needle.len()).any(|w| w == needle.as_bytes()),
                "missing {needle}"
            );
        }
        let mut ext_plist = String::new();
        zip.by_name("Payload/Test.app/PlugIns/Test.appex/Info.plist")
            .unwrap()
            .read_to_string(&mut ext_plist)
            .unwrap();
        assert!(ext_plist.contains("com.test.new.TestExt"), "{ext_plist}");
        let _ = fs::remove_dir_all(dir);
    }
}
