use std::borrow::Cow;
use std::fs::{self, File};
use std::io::{Cursor, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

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

/// A file destined for the output zip (Frameworks/PlugIns contents).
struct NewEntry {
    name: String,
    data: Vec<u8>,
    mode: u32,
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (a.canonicalize(), b.canonicalize()) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

/// Choose compression for an added entry: incompressible media is stored,
/// everything else gets the fastest deflate level (patch latency > size).
fn entry_options(mode: u32, rel_name: &str) -> zip::write::SimpleFileOptions {
    let ext = std::path::Path::new(rel_name)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let stored = matches!(
        ext.as_str(),
        "png"
            | "jpg"
            | "jpeg"
            | "gif"
            | "webp"
            | "heic"
            | "heif"
            | "mp4"
            | "m4v"
            | "mov"
            | "m4a"
            | "aac"
            | "mp3"
            | "wav"
            | "pdf"
            | "zst"
            | "xz"
            | "gz"
            | "bz2"
            | "woff2"
            | "car"
            | "nib"
            | "storyboardc"
            | "ttf"
            | "otf"
    );
    let options = zip::write::SimpleFileOptions::default()
        .unix_permissions(mode)
        .compression_level(if stored { None } else { Some(1) });
    if stored {
        options.compression_method(zip::CompressionMethod::Stored)
    } else {
        options.compression_method(zip::CompressionMethod::Deflated)
    }
}

/// Executable-bit heuristic matching the previous packer: executables,
/// dylibs and extensionless files get 755, everything else 644.
fn entry_mode(rel_name: &str, is_dylib: bool) -> u32 {
    let ext = std::path::Path::new(rel_name)
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("");
    if is_dylib || ext == "dylib" || ext.is_empty() {
        0o755
    } else {
        0o644
    }
}

/// Serialize a plist preserving the source format (binary stays binary,
/// XML stays XML) instead of always expanding to XML.
fn serialize_plist(value: &plist::Value, binary: bool) -> Result<Vec<u8>, String> {
    let mut buf = Vec::new();
    let res = if binary {
        plist::to_writer_binary(&mut buf, value)
    } else {
        plist::to_writer_xml(&mut buf, value)
    };
    res.map_err(|e| format!("serialize plist: {e}"))?;
    Ok(buf)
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
    if same_file(&cli.ipa, &out) {
        return Err(format!(
            "--out {} would overwrite the input IPA; choose a different path",
            out.display()
        ));
    }
    patch_ipa_inner(&cli, &runtime, &ellekit, &out)
}

fn patch_ipa_inner(cli: &Cli, runtime: &[u8], ellekit: &[u8], out: &Path) -> Result<(), String> {
    use zip::write::SimpleFileOptions;
    use zip::ZipWriter;

    // Streaming zip-to-zip transform: untouched entries are raw-copied
    // (no inflate/deflate/CRC), only Info.plist and the main executable are
    // patched, and new Frameworks/PlugIns entries are appended.
    let src_file = File::open(&cli.ipa).map_err(|e| format!("open {}: {e}", cli.ipa.display()))?;
    let mut archive = zip::ZipArchive::new(src_file).map_err(|e| format!("read ipa zip: {e}"))?;

    // Locate the app bundle: exactly one Payload/<X>.app with an Info.plist.
    let mut info_entry: Option<String> = None;
    let mut app_dir: Option<String> = None;
    for i in 0..archive.len() {
        let name = archive
            .by_index_raw(i)
            .map_err(|e| format!("read zip entry: {e}"))?
            .name()
            .to_string();
        if let Some(rest) = name.strip_prefix("Payload/") {
            let mut parts = rest.splitn(2, '/');
            let app = parts.next().unwrap_or("");
            let file = parts.next().unwrap_or("");
            if !app.is_empty() && app.ends_with(".app") && file == "Info.plist" {
                if info_entry.is_some() {
                    return Err(format!(
                        "multiple app bundles found (Payload/{app}); expected exactly one"
                    ));
                }
                info_entry = Some(name.clone());
                app_dir = Some(format!("Payload/{app}/"));
            }
        }
    }
    let Some(info_entry) = info_entry else {
        return Err("no Payload/*.app/Info.plist found in the IPA".to_string());
    };
    let app_dir = app_dir.unwrap();

    let mut nested_info_entries: Vec<String> = Vec::new();
    for i in 0..archive.len() {
        let name = archive
            .by_index_raw(i)
            .map_err(|e| format!("read zip entry: {e}"))?
            .name()
            .to_string();
        if is_nested_bundle_info_plist(&app_dir, &name) {
            nested_info_entries.push(name);
        }
    }

    // Parse the app Info.plist, capture the executable name and rewrite
    // bundle id / display name in memory (format preserved).
    let info_bytes = {
        let mut zf = archive
            .by_name(&info_entry)
            .map_err(|e| format!("read {info_entry}: {e}"))?;
        let mut buf = Vec::with_capacity(zf.size() as usize);
        zf.read_to_end(&mut buf)
            .map_err(|e| format!("read {info_entry}: {e}"))?;
        buf
    };
    let info_binary = info_bytes.starts_with(b"bplist");
    let mut info: plist::Value = plist::Value::from_reader(Cursor::new(&info_bytes))
        .map_err(|e| format!("parse {info_entry}: {e}"))?;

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
    let patched_info_bytes =
        serialize_plist(&info, info_binary).map_err(|e| format!("re-serialize Info.plist: {e}"))?;
    let exe_entry = format!("{app_dir}{exe_name}");

    // Collect injected Frameworks content in memory: deb tweaks + the
    // embedded runtime and ElleKit, with dependency rewriting applied.
    let fw_prefix = format!("{app_dir}Frameworks/");
    let mut fw_files: Vec<NewEntry> = Vec::new();
    for deb in cli.deb.iter() {
        extract_deb_tweaks(deb, &fw_prefix, &mut fw_files)?;
    }
    fw_files.push(NewEntry {
        name: format!("{fw_prefix}libellekit.dylib"),
        data: ellekit.to_vec(),
        mode: 0o755,
    });
    fw_files.push(NewEntry {
        name: format!("{fw_prefix}ShelledRuntime.dylib"),
        data: runtime.to_vec(),
        mode: 0o755,
    });
    for entry in &mut fw_files {
        rewrite_deps_in_memory(&mut entry.data, &entry.name)?;
    }
    let mut tweak_names: Vec<String> = fw_files
        .iter()
        .map(|e| {
            e.name
                .strip_prefix(&fw_prefix)
                .unwrap_or(&e.name)
                .to_string()
        })
        .filter(|rel| {
            rel.ends_with(".dylib") && rel != "libellekit.dylib" && rel != "ShelledRuntime.dylib"
        })
        .collect();
    tweak_names.sort();

    // New entries override same-named source entries (the input may already
    // have been patched once); dedupe within the set too, last one wins.
    use std::collections::HashSet;
    let mut seen = HashSet::new();
    fw_files.retain(|e| seen.insert(e.name.clone()));

    let mut loads = vec![
        LIBELLEKIT_INSTALL_NAME.to_string(),
        RUNTIME_INSTALL_NAME.to_string(),
    ];
    for rel in &tweak_names {
        loads.push(format!("@executable_path/Frameworks/{rel}"));
    }
    let rpaths = vec!["@executable_path/Frameworks".to_string()];

    // Collect extension bundles (files under PlugIns/<name>/) in memory,
    // rewriting their bundle ids when a new parent bundle id was requested.
    let mut ext_files: Vec<NewEntry> = Vec::new();
    for ext in &cli.extensions {
        let ext_name = ext
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| format!("invalid extension path {}", ext.display()))?;
        let prefix = format!("{app_dir}PlugIns/{ext_name}/");
        collect_extension_entries(
            ext,
            &prefix,
            cli.bundle_id.as_deref(),
            old_bundle_id.as_deref().unwrap_or(""),
            &mut ext_files,
        )?;
    }

    // Combined override set: later additions replace same-named source
    // entries and each other (re-patching an already-patched IPA).
    let mut new_names: HashSet<String> = HashSet::new();
    for e in &fw_files {
        new_names.insert(e.name.clone());
    }
    let mut seen_ext = HashSet::new();
    ext_files.retain(|e| seen_ext.insert(e.name.clone()) && !new_names.contains(&e.name));
    for e in &ext_files {
        new_names.insert(e.name.clone());
    }

    // Read the main executable and patch its load commands in memory.
    let exe_patched = {
        let mut zf = archive
            .by_name(&exe_entry)
            .map_err(|e| format!("read {exe_entry}: {e}"))?;
        let mut data = Vec::with_capacity(zf.size() as usize);
        zf.read_to_end(&mut data)
            .map_err(|e| format!("read {exe_entry}: {e}"))?;
        data
    };
    let mut exe_data = exe_patched;
    let (slices, added_rpaths) = patch_macho_mem(&mut exe_data, &loads, &rpaths)?;
    println!(
        "patched {exe_name}: +{} LC_LOAD_DYLIB, +{} LC_RPATH ({slices} arm64 slice(s))",
        loads.len(),
        added_rpaths
    );
    for load in &loads {
        println!("  load {load}");
    }

    let mut patched_nested_plists: std::collections::HashMap<String, Vec<u8>> =
        std::collections::HashMap::new();
    if let Some(new_id) = &cli.bundle_id {
        if old_bundle_id.as_deref() != Some(new_id.as_str()) {
            let old_id = old_bundle_id.as_deref().unwrap_or("");
            let mut rewrote = 0usize;
            for name in &nested_info_entries {
                let bytes = {
                    let mut zf = archive
                        .by_name(name)
                        .map_err(|e| format!("read {name}: {e}"))?;
                    let mut buf = Vec::with_capacity(zf.size() as usize);
                    zf.read_to_end(&mut buf)
                        .map_err(|e| format!("read {name}: {e}"))?;
                    buf
                };
                let label = name.strip_prefix(&app_dir).unwrap_or(name);
                if let Some(data) = rewrite_plist_bundle_id_bytes(&bytes, old_id, new_id, label)? {
                    patched_nested_plists.insert(name.clone(), data);
                    rewrote += 1;
                }
            }
            if rewrote > 0 {
                println!("rewrote {rewrote} nested extension bundle id(s) for parent {new_id}");
            }
        }
    }

    // --- Write the output zip ---
    let out_file = File::create(out).map_err(|e| format!("create {}: {e}", out.display()))?;
    let mut writer = ZipWriter::new(out_file);

    for i in 0..archive.len() {
        let mut zf = archive
            .by_index(i)
            .map_err(|e| format!("read zip entry {i}: {e}"))?;
        let name = zf.name().to_string();
        if name == info_entry {
            let mut opts = SimpleFileOptions::default()
                .compression_method(zip::CompressionMethod::Deflated)
                .compression_level(Some(1));
            if let Some(mode) = zf.unix_mode() {
                opts = opts.unix_permissions(mode);
            }
            writer
                .start_file(&name, opts)
                .map_err(|e| format!("zip {name}: {e}"))?;
            writer
                .write_all(&patched_info_bytes)
                .map_err(|e| format!("zip write {name}: {e}"))?;
        } else if name == exe_entry {
            writer
                .start_file(&name, entry_options(0o755, &name))
                .map_err(|e| format!("zip {name}: {e}"))?;
            writer
                .write_all(&exe_data)
                .map_err(|e| format!("zip write {name}: {e}"))?;
        } else {
            if new_names.contains(&name) {
                continue;
            }
            if let Some(data) = patched_nested_plists.get(&name) {
                let mut opts = SimpleFileOptions::default()
                    .compression_method(zip::CompressionMethod::Deflated)
                    .compression_level(Some(1));
                if let Some(mode) = zf.unix_mode() {
                    opts = opts.unix_permissions(mode);
                }
                writer
                    .start_file(&name, opts)
                    .map_err(|e| format!("zip {name}: {e}"))?;
                writer
                    .write_all(data)
                    .map_err(|e| format!("zip write {name}: {e}"))?;
            } else {
                writer
                    .raw_copy_file(zf)
                    .map_err(|e| format!("raw copy {name}: {e}"))?;
            }
        }
    }
    for entry in fw_files.iter() {
        writer
            .start_file(&entry.name, entry_options(entry.mode, &entry.name))
            .map_err(|e| format!("zip {}: {e}", entry.name))?;
        writer
            .write_all(&entry.data)
            .map_err(|e| format!("zip write {}: {e}", entry.name))?;
    }
    for entry in ext_files.iter() {
        writer
            .start_file(&entry.name, entry_options(entry.mode, &entry.name))
            .map_err(|e| format!("zip {}: {e}", entry.name))?;
        writer
            .write_all(&entry.data)
            .map_err(|e| format!("zip write {}: {e}", entry.name))?;
    }
    writer.finish().map_err(|e| format!("finish zip: {e}"))?;
    let size = fs::metadata(out).map(|m| m.len()).unwrap_or(0);
    println!("wrote {} ({size} bytes)", out.display());
    Ok(())
}

/// Rewrite Mach-O dependency strings to the embedded ElleKit install name
/// for an in-memory dylib (thin or fat).
fn rewrite_deps_in_memory(data: &mut [u8], label: &str) -> Result<(), String> {
    let slices = macho_slice_ranges(data);
    if slices.is_empty() {
        return Ok(()); // not a Mach-O (bundle resource etc.)
    }
    let mut changed = Vec::new();
    for (base, size) in slices {
        rewrite_dep_slice(data, base, size, &mut changed)?;
    }
    if !changed.is_empty() {
        for (old, new) in changed {
            println!("  {label}: dependency {old} -> {new}");
        }
    }
    Ok(())
}

// --- .deb (ar + tar) extraction --------------------------------------------

/// Locate the `data.tar*` member of an ar archive by scanning member
/// headers with seeks, returning (name, data offset, data size). Nothing
/// is copied: members are skipped in place.
fn find_ar_data_member(file: &mut File) -> Result<Option<(String, u64, u64)>, String> {
    let mut magic = [0u8; 8];
    file.read_exact(&mut magic)
        .map_err(|e| format!("read ar magic: {e}"))?;
    if &magic != b"!<arch>\n" {
        return Err("deb is not an ar archive".to_string());
    }
    let mut pos = 8u64;
    let len = file.metadata().map_err(|e| format!("stat deb: {e}"))?.len();
    let mut buf = [0u8; 60];
    while pos < len {
        if file.seek(SeekFrom::Start(pos)).is_err() {
            break;
        }
        // A padding/terminator block ends the scan.
        let mut probe = [0u8; 1];
        match file.read_exact(&mut probe) {
            Ok(()) => {}
            Err(_) => break,
        }
        if !(probe[0] == b'\n' || probe[0] == b' ' || probe[0] == 0) {
            // Real member header starts here.
            file.seek(SeekFrom::Start(pos))
                .map_err(|e| format!("seek deb: {e}"))?;
        } else {
            break;
        }
        if pos + 60 > len {
            return Err("truncated ar member header".to_string());
        }
        file.read_exact(&mut buf)
            .map_err(|e| format!("read ar header: {e}"))?;
        if &buf[58..60] != b"`\n" {
            return Err("invalid ar member header".to_string());
        }
        let mut name = String::from_utf8_lossy(&buf[0..16]).trim_end().to_string();
        let size_field = String::from_utf8_lossy(&buf[48..58]).to_string();
        let mut size: u64 = size_field
            .trim()
            .parse()
            .map_err(|e| format!("invalid ar member size '{size_field}': {e}"))?;
        pos += 60;
        if name.starts_with("#1/") {
            let name_len: usize = name[3..]
                .parse()
                .map_err(|e| format!("invalid BSD ar name length: {e}"))?;
            if pos + name_len as u64 > len || name_len as u64 > size {
                return Err("truncated BSD ar member name".to_string());
            }
            let mut name_buf = vec![0u8; name_len];
            file.read_exact(&mut name_buf)
                .map_err(|e| format!("read ar name: {e}"))?;
            name = String::from_utf8_lossy(&name_buf)
                .trim_end_matches('\0')
                .to_string();
            pos += name_len as u64;
            size -= name_len as u64;
        }
        let name = name.trim_end_matches('/').to_string();
        if name.starts_with("data.tar") {
            return Ok(Some((name, pos, size)));
        }
        pos += size;
        if pos % 2 == 1 {
            pos += 1;
        }
    }
    Ok(None)
}

fn extract_deb_tweaks(
    deb: &Path,
    entry_prefix: &str,
    out: &mut Vec<NewEntry>,
) -> Result<(), String> {
    let mut file = File::open(deb).map_err(|e| format!("open {}: {e}", deb.display()))?;
    let (data_name, off, size) = find_ar_data_member(&mut file)?
        .ok_or_else(|| format!("{}: no data.tar member in deb", deb.display()))?;

    // Position at the data member payload. Stream the tar: gzip/tar decode
    // directly from the file; xz needs an in-memory buffer for the
    // decompressed tar (tweak debs are small), but no temp unpack tree
    // either way.
    file.seek(SeekFrom::Start(off))
        .map_err(|e| format!("seek deb: {e}"))?;
    let tar_stream: Box<dyn Read> = if data_name.ends_with(".gz") {
        Box::new(GzDecoder::new(Read::by_ref(&mut file).take(size)))
    } else if data_name.ends_with(".xz") {
        let mut out = Vec::new();
        let mut member = Cursor::new({
            let mut buf = Vec::with_capacity(size as usize);
            Read::by_ref(&mut file)
                .take(size)
                .read_to_end(&mut buf)
                .map_err(|e| format!("read {data_name}: {e}"))?;
            buf
        });
        lzma_rs::xz_decompress(&mut member, &mut out)
            .map_err(|e| format!("xz decompress {data_name}: {e}"))?;
        Box::new(Cursor::new(out))
    } else if data_name.ends_with(".lzma") {
        let mut out = Vec::new();
        let mut member = Cursor::new({
            let mut buf = Vec::with_capacity(size as usize);
            Read::by_ref(&mut file)
                .take(size)
                .read_to_end(&mut buf)
                .map_err(|e| format!("read {data_name}: {e}"))?;
            buf
        });
        lzma_rs::lzma_decompress(&mut member, &mut out)
            .map_err(|e| format!("lzma decompress {data_name}: {e}"))?;
        Box::new(Cursor::new(out))
    } else if data_name.ends_with(".tar") {
        Box::new(Read::by_ref(&mut file).take(size))
    } else {
        return Err(format!("unsupported deb data compression: {data_name}"));
    };

    // Collect only entries under a DynamicLibraries directory; contents of
    // DynamicLibraries/* merge at the prefix root, matching the previous
    // full-unpack + copy_tree behavior.
    let mut archive = Archive::new(tar_stream);
    let entries = archive
        .entries()
        .map_err(|e| format!("read {} data tar: {e}", deb.display()))?;
    let mut mapped_entries = 0usize;
    for entry in entries {
        let mut entry = entry.map_err(|e| format!("read {} data tar entry: {e}", deb.display()))?;
        let path = entry
            .path()
            .map_err(|e| format!("read tar entry path: {e}"))?
            .into_owned();
        // Path-safety: reject absolute and traversal components outright.
        let mut unsafe_path = path.is_absolute();
        for comp in path.components() {
            if matches!(comp, std::path::Component::ParentDir) {
                unsafe_path = true;
            }
        }
        if unsafe_path {
            return Err(format!("{}: unsafe tar entry path {path:?}", deb.display()));
        }
        // Find the DynamicLibraries component and remap everything after it.
        let mut saw_lib_dir = false;
        let mut rel: Vec<std::ffi::OsString> = Vec::new();
        for comp in Path::new(&path).components() {
            if saw_lib_dir {
                rel.push(comp.as_os_str().to_os_string());
            } else if comp.as_os_str() == "DynamicLibraries" {
                saw_lib_dir = true;
            }
        }
        if !saw_lib_dir {
            continue;
        }
        let rel_name = rel
            .iter()
            .map(|s| s.to_string_lossy().into_owned())
            .collect::<Vec<_>>()
            .join("/");
        if rel_name.is_empty() {
            continue; // the DynamicLibraries directory itself
        }
        let ty = entry.header().entry_type();
        if ty.is_dir() {
            continue; // files only; parents are implicit in the zip layout
        }
        if ty.is_symlink() {
            return Err(format!(
                "{}: symlink tar entries are not supported in memory ({path:?})",
                deb.display()
            ));
        }
        let mut data = Vec::new();
        entry
            .read_to_end(&mut data)
            .map_err(|e| format!("read {} tar entry {path:?}: {e}", deb.display()))?;
        let mode = entry.header().mode().ok().unwrap_or(0o644) & 0o777;
        out.push(NewEntry {
            name: format!("{entry_prefix}{rel_name}"),
            data,
            mode: if mode & 0o111 != 0 {
                mode
            } else {
                entry_mode(&rel_name, false)
            },
        });
        mapped_entries += 1;
    }
    if mapped_entries == 0 {
        return Err(format!(
            "{}: no MobileSubstrate/DynamicLibraries directory found",
            deb.display()
        ));
    }
    println!(
        "deb {}: {mapped_entries} DynamicLibraries entries",
        deb.display()
    );
    Ok(())
}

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

/// Walk an extension bundle directory into in-memory zip entries under
/// `prefix`. Matches the previous extract-then-rewrite flow: any
/// Info.plist directly inside the extension root or a nested .appex/.app/
/// .extension directory has its bundle id rewritten when `new_parent_id`
/// is given; symlinks are copied by following the target (like fs::copy).
fn collect_extension_entries(
    ext: &Path,
    prefix: &str,
    new_parent_id: Option<&str>,
    old_parent_id: &str,
    out: &mut Vec<NewEntry>,
) -> Result<(), String> {
    fn walk(
        dir: &Path,
        dir_name: &str,
        rel: &str,
        prefix: &str,
        new_parent_id: Option<&str>,
        old_parent_id: &str,
        out: &mut Vec<NewEntry>,
        rewrote: &mut usize,
    ) -> Result<(), String> {
        let lower_dir = dir_name.to_ascii_lowercase();
        let is_ext_container = lower_dir.ends_with(".appex")
            || lower_dir.ends_with(".app")
            || lower_dir.ends_with(".extension");
        // Directories whose own Info.plist should be rewritten.
        let mut skip_info_plist = false;
        if is_ext_container && new_parent_id.is_some() {
            let info = dir.join("Info.plist");
            if info.is_file() {
                if rewrite_ext_plist_entry(
                    &info,
                    prefix,
                    &format!("{rel}Info.plist"),
                    new_parent_id.unwrap(),
                    old_parent_id,
                    out,
                )? {
                    *rewrote += 1;
                }
                skip_info_plist = true;
            }
        }
        let mut entries: Vec<fs::DirEntry> = fs::read_dir(dir)
            .map_err(|e| format!("read {}: {e}", dir.display()))?
            .collect::<Result<Vec<_>, _>>()
            .map_err(|e| format!("read {}: {e}", dir.display()))?;
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let name = entry.file_name().to_string_lossy().into_owned();
            if skip_info_plist && name == "Info.plist" {
                continue;
            }
            let child_rel = format!("{rel}{name}");
            let full = dir.join(&name);
            let raw_symlink = fs::symlink_metadata(&full)
                .map_err(|e| format!("stat {}: {e}", full.display()))?
                .file_type()
                .is_symlink();
            if raw_symlink {
                // Match the previous fs::copy behavior: store the target's
                // content as a regular file.
                let data = fs::read(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
                out.push(NewEntry {
                    name: format!("{prefix}{child_rel}"),
                    data,
                    mode: entry_mode(&child_rel, false),
                });
            } else if full.is_dir() {
                walk(
                    &full,
                    &name,
                    &format!("{child_rel}/"),
                    prefix,
                    new_parent_id,
                    old_parent_id,
                    out,
                    rewrote,
                )?;
            } else if full.is_file() {
                let data = fs::read(&full).map_err(|e| format!("read {}: {e}", full.display()))?;
                out.push(NewEntry {
                    name: format!("{prefix}{child_rel}"),
                    data,
                    mode: entry_mode(&child_rel, false),
                });
            }
        }
        Ok(())
    }
    let ext_name = ext
        .file_name()
        .and_then(|s| s.to_str())
        .ok_or_else(|| format!("invalid extension path {}", ext.display()))?;
    let mut rewrote = 0usize;
    walk(
        ext,
        ext_name,
        "",
        prefix,
        new_parent_id,
        old_parent_id,
        out,
        &mut rewrote,
    )?;
    if rewrote > 0 {
        println!(
            "rewrote {rewrote} nested extension bundle id(s) for parent {:?}",
            new_parent_id.unwrap_or("")
        );
    }
    Ok(())
}

fn is_nested_bundle_info_plist(app_dir: &str, entry_name: &str) -> bool {
    let Some(rest) = entry_name.strip_prefix(app_dir) else {
        return false;
    };
    if rest == "Info.plist" || rest.starts_with("Frameworks/") {
        return false;
    }
    let parts: Vec<&str> = rest.split('/').collect();
    if parts.len() < 2 || parts[parts.len() - 1] != "Info.plist" {
        return false;
    }
    let bundle_dir = parts[parts.len() - 2].to_ascii_lowercase();
    bundle_dir.ends_with(".appex")
        || bundle_dir.ends_with(".app")
        || bundle_dir.ends_with(".extension")
}

fn rewrite_plist_bundle_id_bytes(
    bytes: &[u8],
    old_parent_id: &str,
    new_parent_id: &str,
    label: &str,
) -> Result<Option<Vec<u8>>, String> {
    let binary = bytes.starts_with(b"bplist");
    let mut value =
        plist::Value::from_reader(Cursor::new(bytes)).map_err(|e| format!("parse {label}: {e}"))?;
    let mut changed = false;
    {
        let Some(dict) = value.as_dictionary_mut() else {
            return Ok(None);
        };
        if let Some(old_ext) = dict
            .get("CFBundleIdentifier")
            .and_then(|v| v.as_string())
            .map(str::to_string)
        {
            let new_ext = derive_extension_bundle_id(&old_ext, old_parent_id, new_parent_id);
            if new_ext != old_ext {
                dict.insert(
                    "CFBundleIdentifier".to_string(),
                    plist::Value::String(new_ext.clone()),
                );
                println!("  {label}: CFBundleIdentifier {old_ext} -> {new_ext}");
                changed = true;
            }
        }
    }
    rename_bundle_refs(&mut value, old_parent_id, new_parent_id, &mut changed);
    if !changed {
        return Ok(None);
    }
    Ok(Some(serialize_plist(&value, binary)?))
}

fn rewrite_ext_plist_entry(
    info_path: &Path,
    prefix: &str,
    rel: &str,
    new_parent_id: &str,
    old_parent_id: &str,
    out: &mut Vec<NewEntry>,
) -> Result<bool, String> {
    let bytes = fs::read(info_path).map_err(|e| format!("read {}: {e}", info_path.display()))?;
    let data = match rewrite_plist_bundle_id_bytes(&bytes, old_parent_id, new_parent_id, rel)? {
        Some(data) => data,
        None => {
            out.push(NewEntry {
                name: format!("{prefix}{rel}"),
                data: bytes,
                mode: 0o644,
            });
            return Ok(false);
        }
    };
    out.push(NewEntry {
        name: format!("{prefix}{rel}"),
        data,
        mode: 0o644,
    });
    Ok(true)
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

/// Patch one thin slice in place with read_at/write_at, touching only the
/// header, load commands and the zeroed slack region between the end of the
/// load commands and the first section.
fn align8(n: usize) -> usize {
    (n + 7) & !7
}

/// In-memory Mach-O load-command injection (used for zip entries, which
/// have no file handle). Thin and fat aware.
fn patch_macho_mem(
    data: &mut Vec<u8>,
    load_paths: &[String],
    rpaths: &[String],
) -> Result<(usize, usize), String> {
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
                added_rpaths += patch_slice_mem(data, off, load_paths, rpaths)?;
                slices += 1;
            }
        }
    } else {
        (slices, added_rpaths) = (1, patch_slice_mem(data, 0, load_paths, rpaths)?);
    }
    Ok((slices, added_rpaths))
}

fn patch_slice_mem(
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
        if cmdsize < 8 || pos + cmdsize > base + 32 + sizeofcmds {
            return Err("corrupt load command".to_string());
        }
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
    use std::time::{SystemTime, UNIX_EPOCH};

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
        let mut entries = Vec::new();
        extract_deb_tweaks(&deb, "Payload/App.app/Frameworks/", &mut entries).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "Payload/App.app/Frameworks/Tweak.dylib");
        assert_eq!(entries[0].data, b"tweak-bytes");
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
