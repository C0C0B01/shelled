plugins {
    base
}

val homeDir = System.getProperty("user.home")
val cargoBin = "$homeDir/.cargo/bin"

fun sdkVersionParts(name: String): List<Int> =
    Regex("iPhoneOS([0-9.]+)\\.sdk").find(name)?.groupValues?.get(1)
        ?.split('.')?.mapNotNull(String::toIntOrNull) ?: listOf(0)

fun findSdkOrNull(): File? {
    val envSdk = providers.environmentVariable("SDKROOT").orNull
    if (!envSdk.isNullOrBlank() && File(envSdk).isDirectory) return File(envSdk)
    val theos = providers.environmentVariable("THEOS").orNull?.takeIf { it.isNotBlank() }
        ?.let(::File) ?: File(homeDir, "theos")
    val sdkRoot = theos.resolve("sdks")
    return sdkRoot.listFiles()
        ?.filter { it.isDirectory && it.name.startsWith("iPhoneOS") && it.name.endsWith(".sdk") }
        ?.maxWithOrNull { a, b ->
            val pa = sdkVersionParts(a.name)
            val pb = sdkVersionParts(b.name)
            var result = 0
            for (i in 0 until maxOf(pa.size, pb.size)) {
                result = pa.getOrElse(i) { 0 }.compareTo(pb.getOrElse(i) { 0 })
                if (result != 0) break
            }
            result
        }
}

val sdkDir: File by lazy {
    findSdkOrNull()
        ?: error("No iPhoneOS SDK found. Set SDKROOT to an iPhoneOS*.sdk directory or install theos SDKs under \$THEOS/sdks or ~/theos/sdks.")
}
val sdkVersion: String by lazy {
    Regex("iPhoneOS([0-9.]+)\\.sdk").find(sdkDir.name)?.groupValues?.get(1) ?: "16.5"
}

val cargoVersion: String by lazy {
    Regex("^version\\s*=\\s*\"([^\"]+)\"", RegexOption.MULTILINE)
        .find(file("interpreter/Cargo.toml").readText())
        ?.groupValues?.get(1) ?: "0.0.0"
}
val shelledVersion: String
    get() = providers.gradleProperty("shelledVersion").orNull?.takeIf { it.isNotBlank() } ?: cargoVersion

// Keep in sync with libellekit.dylib's deployment target (14.0).
val shelledMinOs: String
    get() = providers.gradleProperty("shelledMinOs").orNull?.takeIf { it.isNotBlank() } ?: "14.0"

val clang = providers.environmentVariable("CLANG").orNull ?: "clang"
val ld64 = providers.environmentVariable("LD64").orNull ?: "ld64.lld"
val buildIosDir = layout.buildDirectory.dir("ios")
val hostObjDir = buildIosDir.map { it.dir("obj") }

val rustLib = layout.projectDirectory.file("ios/Vendor/libshelled_interpreter.a")
val elleKitCacheDir = layout.buildDirectory.dir("cache/ellekit")
val elleKitDylib = elleKitCacheDir.map { it.file("libellekit.dylib") }
val elleKitPackagesUrl = "https://ellekit.space/Packages"

fun execTaskEnv(task: Exec) {
    task.environment("PATH", "$cargoBin:${System.getenv("PATH") ?: ""}")
    val sdk = providers.environmentVariable("SDKROOT").orNull?.takeIf { it.isNotBlank() }
        ?: findSdkOrNull()?.absolutePath
    if (sdk != null) task.environment("SDKROOT", sdk)
}

val fetchElleKit = tasks.register("fetchElleKit") {
    group = "build"
    description = "Fetch the latest ElleKit dylib from the official repo and cache it under build/cache/ellekit."
    outputs.upToDateWhen { false }
    doLast {
        val cache = elleKitCacheDir.get().asFile
        cache.mkdirs()
        val indexFile = cache.resolve("Packages")
        val indexText: String = try {
            val conn = java.net.URI(elleKitPackagesUrl).toURL().openConnection()
            conn.connectTimeout = 15000
            conn.readTimeout = 30000
            conn.setRequestProperty("User-Agent", "shelled-build")
            conn.getInputStream().use { it.readBytes().toString(Charsets.UTF_8) }.also {
                indexFile.writeText(it)
            }
        } catch (e: Exception) {
            if (!indexFile.isFile) {
                throw GradleException(
                    "Failed to fetch ElleKit package index from $elleKitPackagesUrl: ${e.message}",
                    e,
                )
            }
            logger.warn("[shelled] ElleKit index fetch failed; using cached ${indexFile.absolutePath}")
            indexFile.readText()
        }

        data class ElleKitPkg(val version: String, val filename: String, val sha256: String)
        val packages = indexText.split(Regex("\\r?\\n\\s*\\r?\\n")).mapNotNull { block ->
            val fields = block.lineSequence()
                .filter { it.contains(": ") }
                .associate { line ->
                    val idx = line.indexOf(": ")
                    line.substring(0, idx).trim() to line.substring(idx + 2).trim()
                }
            if (fields["Package"] == "ellekit" &&
                fields["Architecture"] == "iphoneos-arm64" &&
                fields["Version"] != null &&
                fields["Filename"] != null
            ) {
                ElleKitPkg(fields["Version"]!!, fields["Filename"]!!, fields["SHA256"] ?: "")
            } else {
                null
            }
        }
        if (packages.isEmpty()) {
            throw GradleException("No iphoneos-arm64 ellekit package found in $elleKitPackagesUrl")
        }
        fun versionParts(v: String): List<Int> =
            Regex("\\d+").findAll(v).map { it.value.toInt() }.toList()
        fun compareVersions(a: String, b: String): Int {
            val pa = versionParts(a)
            val pb = versionParts(b)
            for (i in 0 until maxOf(pa.size, pb.size)) {
                val x = pa.getOrElse(i) { 0 }
                val y = pb.getOrElse(i) { 0 }
                if (x != y) return x.compareTo(y)
            }
            return a.compareTo(b)
        }
        val latest = packages.maxWithOrNull(Comparator { a, b -> compareVersions(a.version, b.version) })!!

        fun sha256(file: File): String {
            val md = java.security.MessageDigest.getInstance("SHA-256")
            file.inputStream().use { input ->
                val buf = ByteArray(65536)
                while (true) {
                    val n = input.read(buf)
                    if (n <= 0) break
                    md.update(buf, 0, n)
                }
            }
            return md.digest().joinToString("") { "%02x".format(it.toInt() and 0xff) }
        }

        val debName = latest.filename.substringAfterLast('/')
        val debFile = cache.resolve(debName)
        if (!debFile.isFile || (latest.sha256.isNotEmpty() && sha256(debFile) != latest.sha256)) {
            logger.lifecycle("Downloading ElleKit ${latest.version} ($debName)")
            val url = "https://ellekit.space/" + latest.filename.removePrefix("/")
            val conn = java.net.URI(url).toURL().openConnection()
            conn.connectTimeout = 15000
            conn.readTimeout = 60000
            conn.setRequestProperty("User-Agent", "shelled-build")
            val tmp = cache.resolve("$debName.part")
            conn.getInputStream().use { input -> tmp.outputStream().use { input.copyTo(it) } }
            if (latest.sha256.isNotEmpty()) {
                val actual = sha256(tmp)
                if (!actual.equals(latest.sha256, ignoreCase = true)) {
                    tmp.delete()
                    throw GradleException("ElleKit deb SHA256 mismatch for $url (got $actual, expected ${latest.sha256})")
                }
            }
            if (debFile.exists()) debFile.delete()
            if (!tmp.renameTo(debFile)) {
                tmp.copyTo(debFile, overwrite = true)
                tmp.delete()
            }
        }

        val versionFile = cache.resolve("version.txt")
        val cacheKey = latest.version + ":" + latest.sha256
        val outDylib = elleKitDylib.get().asFile
        if (!outDylib.isFile || !versionFile.isFile || versionFile.readText().trim() != cacheKey) {
            val extractDir = cache.resolve("extract")
            val pb = ProcessBuilder(
                "bash", "-c",
                """
                set -e
                rm -rf "${'$'}EXTRACT_DIR"
                mkdir -p "${'$'}EXTRACT_DIR"
                cd "${'$'}EXTRACT_DIR"
                ar x "${'$'}DEB_FILE"
                tar -xf data.tar.*
                DYLIB="${'$'}(find . -name libellekit.dylib -type f | head -1)"
                test -n "${'$'}DYLIB"
                cp "${'$'}DYLIB" "${'$'}OUT_DYLIB.tmp"
                mv "${'$'}OUT_DYLIB.tmp" "${'$'}OUT_DYLIB"
                """.trimIndent(),
            )
            pb.environment()["EXTRACT_DIR"] = extractDir.absolutePath
            pb.environment()["DEB_FILE"] = debFile.absolutePath
            pb.environment()["OUT_DYLIB"] = outDylib.absolutePath
            pb.redirectErrorStream(true)
            val proc = pb.start()
            val output = proc.inputStream.bufferedReader().use { it.readText() }
            val code = proc.waitFor()
            if (code != 0) {
                throw GradleException("Failed to extract libellekit.dylib from $debName: $output")
            }
            versionFile.writeText(cacheKey + "\n")
        }
        logger.lifecycle("ElleKit ${latest.version} ready: ${outDylib.absolutePath}")
    }
}

val configureRust = tasks.register<Exec>("configureRust") {
    group = "build"
    description = "Ensure the default Rust toolchain has the aarch64-apple-ios target."
    execTaskEnv(this)
    // Only adds the build target; never changes or replaces the user's toolchain.
    commandLine("bash", "-c", "rustup target add aarch64-apple-ios")
}

val cargoBuildIos = tasks.register<Exec>("cargoBuildIos") {
    group = "build"
    description = "Cross-compile the Rust interpreter for aarch64-apple-ios."
    dependsOn(configureRust)
    execTaskEnv(this)
    environment("CARGO_TARGET_AARCH64_APPLE_IOS_RUSTFLAGS", "-C target-cpu=apple-a10")
    // Run through a shell so `cargo` is resolved against the PATH set by execTaskEnv (rustup's default
    // toolchain, the one configureRust adds the target to).
    commandLine(
        "bash", "-c",
        "exec cargo build --release --lib --target aarch64-apple-ios --manifest-path \"\$1\"",
        "sh", layout.projectDirectory.file("interpreter/Cargo.toml").asFile.absolutePath,
    )
    inputs.dir(layout.projectDirectory.dir("interpreter/src"))
    inputs.file(layout.projectDirectory.file("interpreter/Cargo.toml"))
    outputs.file(rustLib)
}

val stageRustLib = tasks.register<Copy>("stageRustLib") {
    group = "build"
    description = "Stage libshelled_interpreter.a where clang links it."
    dependsOn(cargoBuildIos)
    from(layout.projectDirectory.dir("interpreter/target/aarch64-apple-ios/release")) {
        include("libshelled_interpreter.a")
    }
    into(layout.projectDirectory.dir("ios/Vendor"))
}

val cargoTest = tasks.register<Exec>("cargoTest") {
    group = "verification"
    description = "Run interpreter unit tests on the host."
    execTaskEnv(this)
    commandLine("cargo", "test", "--manifest-path", "interpreter/Cargo.toml")
}

fun clangCompileTask(
    name: String,
    source: String,
    objName: String,
    extraFlags: List<String> = emptyList(),
): TaskProvider<Exec> =
    tasks.register<Exec>(name) {
        group = "build"
        description = "Compile $source with clang for arm64-apple-ios."
        execTaskEnv(this)
        doFirst { hostObjDir.get().asFile.mkdirs() }
        commandLine(
            listOf(
                clang, "-target", "arm64-apple-ios$shelledMinOs", "-isysroot", sdkDir.absolutePath,
                "-fobjc-arc", "-O3", "-mcpu=apple-a10",
                "-fomit-frame-pointer", "-fno-stack-protector", "-falign-functions=16",
                // Public shelled.h lives in the repo-root include/ dir; the bridge dir holds only shelled_bridge.h.
                "-I", "include",
                "-I", "ios/Sources/CShelledBridge/include",
                "-c", source,
                "-o", hostObjDir.get().file("$objName.o").asFile.absolutePath,
            ) + extraFlags
        )
        inputs.file(layout.projectDirectory.file(source))
        outputs.file(hostObjDir.get().file("$objName.o"))
    }

val compileBridge = clangCompileTask(
    "compileBridge",
    "ios/Sources/CShelledBridge/bridge.m",
    "bridge",
    extraFlags = listOf("-fvisibility=hidden"),
)
compileBridge.configure {
    inputs.file(layout.projectDirectory.file("ios/Sources/CShelledBridge/trampolines.inc"))
    inputs.file(layout.projectDirectory.file("ios/Sources/CShelledBridge/block_trampolines.inc"))
}
val compileRuntime = clangCompileTask(
    "compileRuntime",
    "ios/Sources/ShelledRuntime.m",
    "ShelledRuntime",
    extraFlags = listOf("-DSHELLED_VERSION=\"$shelledVersion\""),
)

val shelledRuntimeDylib = buildIosDir.map { it.file("ShelledRuntime.dylib") }

val linkRuntime = tasks.register<Exec>("linkRuntime") {
    group = "build"
    description = "Link the ShelledRuntime dylib (interpreter + bridge) injected into patched apps."
    dependsOn(stageRustLib, compileBridge, compileRuntime, fetchElleKit)
    execTaskEnv(this)
    doFirst { hostObjDir.get().asFile.mkdirs(); buildIosDir.get().asFile.mkdirs() }
    inputs.files(
        hostObjDir.get().file("bridge.o"),
        hostObjDir.get().file("ShelledRuntime.o"),
        rustLib,
    )
    outputs.file(shelledRuntimeDylib)
    commandLine(
        listOf(
            ld64, "-arch", "arm64", "-platform_version", "ios", shelledMinOs, sdkVersion,
            "-dylib", "-dead_strip",
            "-syslibroot", sdkDir.absolutePath,
            "-install_name", "@rpath/ShelledRuntime.dylib",
            "-o", shelledRuntimeDylib.get().asFile.absolutePath,
            hostObjDir.get().file("bridge.o").asFile.absolutePath,
            hostObjDir.get().file("ShelledRuntime.o").asFile.absolutePath,
            "-L", layout.projectDirectory.dir("ios/Vendor").asFile.absolutePath,
            "-lshelled_interpreter",
            "-L", elleKitCacheDir.get().asFile.absolutePath,
            "-lellekit",
            "-L", "${sdkDir.absolutePath}/usr/lib", "-lobjc", "-lSystem",
            "-framework", "Foundation",
            "-framework", "UIKit",
        )
    )
}

val shelledToolBin = layout.projectDirectory.file("interpreter/target/release/shelled")
val shelledRuntimeOverride = providers.gradleProperty("shelledRuntimeDylib")
val shelledEllekitOverride = providers.gradleProperty("shelledEllekitDylib")

val cargoBuildTool = tasks.register<Exec>("cargoBuildTool") {
    group = "build"
    description = "Build the self-contained shelled CLI (embeds ShelledRuntime + ElleKit)."
    if (!shelledRuntimeOverride.isPresent) {
        dependsOn(linkRuntime)
    } else if (!shelledEllekitOverride.isPresent) {
        dependsOn(fetchElleKit)
    }
    val runtimeFile = shelledRuntimeOverride.orNull?.let(::File) ?: shelledRuntimeDylib.get().asFile
    val ellekitFile = shelledEllekitOverride.orNull?.let(::File) ?: elleKitDylib.get().asFile
    execTaskEnv(this)
    environment("SHELLED_RUNTIME_DYLIB", runtimeFile.absolutePath)
    environment("SHELLED_ELLEKIT_DYLIB", ellekitFile.absolutePath)
    commandLine(
        "cargo", "build", "--release", "--manifest-path", "interpreter/Cargo.toml",
        "--bin", "shelled",
    )
    inputs.dir(layout.projectDirectory.dir("interpreter/src"))
    inputs.file(layout.projectDirectory.file("interpreter/Cargo.toml"))
    inputs.file(layout.projectDirectory.file("interpreter/build.rs"))
    inputs.file(runtimeFile)
    inputs.file(ellekitFile)
    outputs.file(shelledToolBin)
}

tasks.named("check") { dependsOn(cargoTest) }

tasks.register<Delete>("cleanAll") {
    group = "build"
    description = "Delete all build outputs, the staged Rust lib and cargo target."
    delete(
        layout.buildDirectory,
        layout.projectDirectory.dir("interpreter/target"),
        rustLib,
    )
}
