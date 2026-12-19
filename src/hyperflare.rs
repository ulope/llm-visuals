//! Hyperflare, NVIDIA's local inference server (`flare run CORE`; its Rust
//! runtime is called Helios).
//!
//! The live numbers come from `GET /metrics`, which Hyperflare serves without
//! the API key. It negotiates JSON or Prometheus text from `Accept`, so the
//! poller asks for `?format=prometheus`: the text carries the request
//! histograms and gauges the JSON snapshot leaves out. Its token counters move
//! per model step, as vLLM's do, so they are read into [`VllmCounters`] and the
//! vLLM adapter reconstructs the request the dashboard follows. What vLLM has
//! no name for rides along in [`Status`]: whether the server is asleep,
//! requests waiting for a slot, and the weight bytes one decode step reads as
//! the core declares them.
//!
//! `GET /v1/models` gives the context window (`max_model_len`), and its
//! `flare` object, which no other server sends, says the server is Hyperflare,
//! whether it takes images and how long a prefill chunk is.
//!
//! The model itself is a prepared core: a directory (`model.safetensors` plus
//! `weights/layer-NNN.safetensors`, `weights/misc.safetensors`, …) or one
//! packed `.safetensors` file whose tensors are named the same way
//! (`weights.layer-000`). Its layer count and weight bytes come from those
//! names and sizes; the architecture beyond that is in the source checkpoint's
//! `config.json`, read when the Hugging Face cache holds it.

use crate::gguf::TensorSummary;
use crate::observe::{http_get, HttpAuth};
use crate::strata::ExpertTiers;
use crate::vllm::VllmCounters;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

/// Where `flare run` listens without `--port` or `[server] port`.
pub const DEFAULT_PORT: u16 = 8000;

// ---------------------------------------------------------------------------
// The process
// ---------------------------------------------------------------------------

/// What a serving command line says.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Launch {
    /// `flare run CORE`: a core file or directory, `MODEL[@VERSION]` from the
    /// local model cache, or a Hugging Face repository. `ignition debug-serve
    /// MODEL`: a recipe alias, Hub id or checkpoint directory.
    pub model: Option<String>,
    /// `--config PATH`, a global option before the subcommand.
    pub config: Option<String>,
    /// `--core-cache` (or its aliases `--model-cache`, `--package-cache`).
    pub core_cache: Option<String>,
    /// `--bind ADDR:PORT`, as the published cores' container examples write it.
    pub bind: Option<(String, u16)>,
    /// Whether `--port` was given.
    pub named_port: bool,
    /// Whether `--host` was given.
    pub named_host: bool,
    /// `ignition debug-serve`, the preparation tool's development server.
    pub ignition: bool,
}

/// `flare run` switches that take no value. Every other `--flag` without
/// `=` takes the next token, so the positional core is found among them.
const SWITCHES: &[&str] = &[
    "--no-advertise",
    "--roce-ring",
    "--roce-chain",
    "--roce-proxy",
    "--roce-hairpin",
    "--prestaged",
    "--wake-on-request",
    "--no-wake-on-request",
    "--bypass-performance-check",
    "--no-scheduler-cost-cache",
    "--verify-weights",
    "--roce-switch-only",
    "--embedding-table-resident-scales",
    "--no-embedding-table-resident-scales",
    "--no-embedding-table-prefetch",
    "--mtp-adaptive-verification",
    "--no-mtp-adaptive-verification",
    "--offline",
    // Bare means on; a value needs `=`.
    "--prefix-cache-drain-on-shutdown",
    // `ignition debug-serve`.
    "--no-mtp",
];

/// The serving process: `flare run CORE` (rank zero of a multi-host core
/// included), or `ignition debug-serve`. Not the peer ranks (`--rank N`,
/// N > 0), which serve no HTTP, nor `--stage-only`, which exits before the
/// GPUs, nor `flare orbit run`, the controller that starts the ranks
/// elsewhere, nor a `--help`.
pub fn launch(cmdline: &str) -> Option<Launch> {
    let toks = crate::engines::tokens(cmdline);
    let prog = crate::engines::program(&toks)?;
    let (ignition, subcommand) = match prog.as_str() {
        "flare" => (false, "run"),
        "ignition" | "ignition-core" | "ignition.cli" => (true, "debug-serve"),
        _ => return None,
    };
    let mut out = Launch {
        ignition,
        ..Default::default()
    };
    // Global options come before the subcommand; under an interpreter the
    // script (or `-m module`) comes first.
    let start = toks
        .iter()
        .position(|t| {
            let b = crate::engines::base(t);
            b == prog || b.strip_suffix(".py") == Some(prog.as_str())
        })
        .map_or(1, |i| i + 1);
    let mut i = start;
    while i < toks.len() {
        let t = toks[i];
        if let Some(v) = t.strip_prefix("--config=") {
            out.config = Some(v.to_string());
        } else if t == "--config" {
            out.config = toks.get(i + 1).map(|v| v.to_string());
            i += 1;
        } else if !t.starts_with('-') {
            break;
        }
        i += 1;
    }
    if toks.get(i).copied() != Some(subcommand) {
        return None;
    }
    i += 1;
    while i < toks.len() {
        let t = toks[i];
        let (key, inline) = match t.split_once('=') {
            Some((k, v)) if t.starts_with("--") => (k, Some(v)),
            _ => (t, None),
        };
        if !key.starts_with('-') {
            if out.model.is_none() {
                out.model = Some(t.to_string());
            }
            i += 1;
            continue;
        }
        if matches!(key, "--help" | "-h" | "--stage-only") {
            return None;
        }
        let takes_value = inline.is_none() && !SWITCHES.contains(&key);
        let value = inline.map(str::to_string).or_else(|| {
            toks.get(i + 1)
                .filter(|v| takes_value && !v.starts_with("--"))
                .map(|v| v.to_string())
        });
        match key {
            "--rank" if value.as_deref().is_some_and(|r| r != "0") => return None,
            "--config" => out.config = value.clone(),
            "--core-cache" | "--model-cache" | "--package-cache" => out.core_cache = value.clone(),
            "--port" => out.named_port = true,
            "--host" => out.named_host = true,
            "--bind" => {
                out.bind = value.as_deref().and_then(|v| {
                    let (host, port) = v.rsplit_once(':')?;
                    let host = host.trim_start_matches('[').trim_end_matches(']');
                    Some((host.to_string(), port.parse().ok()?))
                })
            }
            _ => {}
        }
        if takes_value && value.is_some() {
            i += 1;
        }
        i += 1;
    }
    Some(out)
}

pub fn is_server(cmdline: &str) -> bool {
    launch(cmdline).is_some()
}

/// The name the dashboard shows for a core reference until the server's own
/// card names it: the model identity of a model-cache entry
/// (`…/models/<key>/<entry>`, whose directory is only a build stamp such as
/// `gb300-tp1-202612181721`), the core's directory for
/// `…/NAME/model.safetensors`, the file stem for any other file, the
/// repository or model name otherwise (without `@VERSION`).
pub fn display_name(reference: &str) -> String {
    let r = reference.trim_end_matches(['/', '\\']);
    if let Some(identity) = entry_identity(Path::new(r)) {
        return identity;
    }
    let r = match r.rsplit_once('@') {
        Some((model, version)) if !version.contains(['/', '\\']) => model,
        _ => r,
    };
    let p = Path::new(r);
    let stem = p.file_stem().map(|s| s.to_string_lossy().into_owned());
    if r.ends_with(".safetensors") {
        if stem.as_deref() == Some("model") {
            if let Some(dir) = p.parent().and_then(|d| d.file_name()) {
                return dir.to_string_lossy().into_owned();
            }
        }
        return stem.unwrap_or_else(|| r.to_string());
    }
    crate::engines::model_display_name(r)
}

// ---------------------------------------------------------------------------
// config.toml
// ---------------------------------------------------------------------------

/// The parts of `~/.config/flare/config.toml` a running server took its
/// listener and key from.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Config {
    pub host: Option<String>,
    pub port: Option<u16>,
    pub api_key: Option<String>,
    pub api_key_file: Option<String>,
    /// `[paths] core_cache`, or its older name `package_cache`.
    pub core_cache: Option<String>,
}

/// Read the keys line by line: `[section]`, then `key = value` with a
/// string, an integer or a trailing `# comment`.
pub fn parse_config(text: &str) -> Config {
    let mut cfg = Config::default();
    let mut section = String::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') {
            section = line
                .trim_start_matches('[')
                .split(']')
                .next()
                .unwrap_or("")
                .trim()
                .to_string();
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let value = toml_value(value);
        let Some(value) = value.filter(|v| !v.is_empty()) else {
            continue;
        };
        match (section.as_str(), key.trim()) {
            ("server", "host") => cfg.host = Some(value),
            ("server", "port") => cfg.port = value.parse().ok(),
            ("server", "api_key") => cfg.api_key = Some(value),
            ("server", "api_key_file") => cfg.api_key_file = Some(value),
            ("paths", "core_cache") => cfg.core_cache = Some(value),
            ("paths", "package_cache") if cfg.core_cache.is_none() => cfg.core_cache = Some(value),
            _ => {}
        }
    }
    cfg
}

/// A TOML scalar: a basic or literal string, or a bare value up to a comment.
fn toml_value(raw: &str) -> Option<String> {
    let raw = raw.trim();
    if let Some(rest) = raw.strip_prefix('"') {
        let mut out = String::new();
        let mut chars = rest.chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => return Some(out),
                '\\' => match chars.next()? {
                    'n' => out.push('\n'),
                    't' => out.push('\t'),
                    other => out.push(other),
                },
                c => out.push(c),
            }
        }
        return None;
    }
    if let Some(rest) = raw.strip_prefix('\'') {
        return rest.split('\'').next().map(str::to_string);
    }
    Some(raw.split('#').next().unwrap_or("").trim().to_string())
}

/// `~` is the server's home; a relative path is the server's working
/// directory's.
pub fn expand(path: &str, home: &Path, cwd: Option<&Path>) -> PathBuf {
    if path == "~" {
        return home.to_path_buf();
    }
    if let Some(rest) = path.strip_prefix("~/") {
        return home.join(rest);
    }
    let p = PathBuf::from(path);
    match cwd {
        Some(dir) if p.is_relative() => dir.join(p),
        _ => p,
    }
}

/// The configuration file the server read: `--config`, else
/// `~/.config/flare/config.toml`.
pub fn config_path(launch: &Launch, home: &Path, cwd: Option<&Path>) -> PathBuf {
    match &launch.config {
        Some(p) => expand(p, home, cwd),
        None => home.join(".config/flare/config.toml"),
    }
}

/// A small regular file read as configuration; nothing for anything else.
pub fn read_config(path: &Path) -> Config {
    let small = std::fs::metadata(path).is_ok_and(|m| m.is_file() && m.len() <= 1 << 20);
    small
        .then(|| std::fs::read_to_string(path).ok())
        .flatten()
        .map(|t| parse_config(&t))
        .unwrap_or_default()
}

// ---------------------------------------------------------------------------
// The core on disk
// ---------------------------------------------------------------------------

/// The model cache's directory name for a model identity: `_` escaped
/// first, then every byte outside `[A-Za-z0-9.-]` as `_XX` (Helios's
/// `core::cache::model_key`).
pub fn model_key(identity: &str) -> String {
    let mut key = String::with_capacity(identity.len());
    for b in identity.bytes() {
        if b.is_ascii_alphanumeric() || b == b'.' || b == b'-' {
            key.push(b as char);
        } else {
            key.push_str(&format!("_{b:02X}"));
        }
    }
    key
}

/// The model identity a cache key encodes: the inverse of [`model_key`]; a
/// name that does not round-trip is no key.
pub fn model_identity(key: &str) -> Option<String> {
    let b = key.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'_' {
            let hex = std::str::from_utf8(b.get(i + 1..i + 3)?).ok()?;
            out.push(u8::from_str_radix(hex, 16).ok()?);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    let identity = String::from_utf8(out).ok()?;
    (!identity.is_empty() && model_key(&identity) == key).then_some(identity)
}

/// The model identity of a published cache entry, `…/models/<key>/<entry>`
/// or its `model.safetensors`.
pub fn entry_identity(path: &Path) -> Option<String> {
    let entry = if path.file_name().is_some_and(|n| n == "model.safetensors") {
        path.parent()?
    } else {
        path
    };
    let key_dir = entry.parent()?;
    if key_dir.parent()?.file_name()? != "models" {
        return None;
    }
    model_identity(key_dir.file_name()?.to_str()?)
}

/// The model cache root: `--core-cache`, else `[paths] core_cache`, else
/// `~/.cache/flare/cores`, else the older `~/.cache/flare/packages`.
pub fn cache_root(launch: &Launch, cfg: &Config, home: &Path, cwd: Option<&Path>) -> PathBuf {
    if let Some(p) = launch.core_cache.as_deref().or(cfg.core_cache.as_deref()) {
        return expand(p, home, cwd);
    }
    let cores = home.join(".cache/flare/cores");
    let packages = home.join(".cache/flare/packages");
    if !cores.exists() && packages.exists() {
        packages
    } else {
        cores
    }
}

/// The published cache entry for `MODEL[@VERSION]`: the version named, or
/// the one `refs/<key>` selects.
pub fn cache_entry(cache: &Path, reference: &str) -> Option<PathBuf> {
    let (model, version) = match reference.rsplit_once('@') {
        Some((m, v)) if !v.is_empty() && !v.contains('/') => (m, Some(v.to_string())),
        _ => (reference, None),
    };
    if model.is_empty() {
        return None;
    }
    let key = model_key(model);
    let entry = match version {
        Some(v) => v,
        None => std::fs::read_to_string(cache.join("refs").join(&key))
            .ok()?
            .trim()
            .to_string(),
    };
    if entry.is_empty() || entry.contains(['/', '\\']) || entry == ".." {
        return None;
    }
    let dir = cache.join("models").join(key).join(entry);
    dir.join("model.safetensors").is_file().then_some(dir)
}

/// The core a reference names on this machine: a path that exists (relative
/// to the server's working directory), else a published cache entry. A
/// Hugging Face repository resolves to an entry only by the model identity
/// the server reports (see [`Card::root`]).
pub fn resolve_core(reference: &str, cwd: Option<&Path>, cache: &Path) -> Option<PathBuf> {
    let p = PathBuf::from(reference);
    let p = match cwd {
        Some(dir) if p.is_relative() => dir.join(p),
        _ => p,
    };
    if p.exists() {
        return Some(p);
    }
    cache_entry(cache, reference)
}

/// What the core's file names and sizes say about the model.
#[derive(Debug, Clone, Default)]
pub struct CoreSummary {
    /// One `layer-NNN` payload per transformer layer.
    pub n_layers: usize,
    /// Weight bytes the GPUs hold: the canonical layer payloads and `misc`
    /// (embeddings, head, shared tables). The n-gram embedding tables and
    /// the tiered expert extents stay in RAM or on disk and are left out.
    /// File sizes, so `estimated`: a deployment with its own layout of the
    /// same weights holds about as much.
    pub tensors: TensorSummary,
}

/// The core directory a path names: the directory itself, or the directory
/// of a `model.safetensors` primary whose companions sit beside it.
fn core_dir(path: &Path) -> Option<PathBuf> {
    if path.is_dir() {
        return Some(path.to_path_buf());
    }
    let dir = path.parent()?;
    dir.join("weights").is_dir().then(|| dir.to_path_buf())
}

/// `layer-NNN` from a payload's name (`layer-007.safetensors`,
/// `weights.layer-007`).
fn layer_index(name: &str) -> Option<usize> {
    let n = name.strip_prefix("layer-")?;
    let n = n.strip_suffix(".safetensors").unwrap_or(n);
    (!n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
        .then(|| n.parse().ok())
        .flatten()
        .filter(|&i| i < 4096)
}

fn add_block(t: &mut TensorSummary, index: usize, bytes: u64) {
    if t.block_bytes.len() <= index {
        t.block_bytes.resize(index + 1, 0);
    }
    t.block_bytes[index] += bytes;
    t.total_bytes += bytes;
    t.n_tensors += 1;
}

/// Sum the `layer-NNN` and `misc` payloads of one weights directory.
fn scan_weights(dir: &Path, t: &mut TensorSummary) -> bool {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return false;
    };
    let mut any = false;
    for e in entries.flatten() {
        let name = e.file_name().to_string_lossy().into_owned();
        // A cache entry's companions are hard links; a Hub snapshot's are
        // symbolic links into `blobs/`. Either way the target's size.
        let Ok(meta) = std::fs::metadata(e.path()) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        if let Some(i) = layer_index(&name) {
            add_block(t, i, meta.len());
            any = true;
        } else if name == "misc.safetensors" {
            t.total_bytes += meta.len();
            t.n_tensors += 1;
        }
    }
    any
}

/// Layer count and weight bytes of the core at `path`, read from its
/// payload names; `None` when it has no `layer-NNN` payloads.
pub fn read_core(path: &Path) -> Option<CoreSummary> {
    let mut t = TensorSummary {
        estimated: true,
        ..Default::default()
    };
    if let Some(dir) = core_dir(path) {
        let weights = dir.join("weights");
        if !scan_weights(&weights, &mut t) {
            // A core whose smallest deployment is TP2 keeps its canonical
            // weights per rank, one directory down: every rank's share.
            let mut ranks: Vec<PathBuf> = std::fs::read_dir(&weights)
                .ok()?
                .flatten()
                .filter(|e| e.file_name().to_string_lossy().starts_with("rank-"))
                .map(|e| e.path())
                .collect();
            ranks.sort();
            for r in ranks {
                scan_weights(&r, &mut t);
            }
        }
    } else if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
        // Packed: every payload is a tensor of the one file.
        for (name, size) in crate::safetensors::read_shard(path).ok()? {
            let Some(payload) = name.strip_prefix("weights.") else {
                continue;
            };
            if let Some(i) = layer_index(payload) {
                add_block(&mut t, i, size);
            } else if payload == "misc" {
                t.total_bytes += size;
                t.n_tensors += 1;
            }
        }
    }
    (!t.block_bytes.is_empty()).then(|| CoreSummary {
        n_layers: t.block_bytes.len(),
        tensors: t,
    })
}

// ---------------------------------------------------------------------------
// The core's prepared-weight catalog
// ---------------------------------------------------------------------------

/// What the core's own catalog of its prepared weights says about the model.
/// Ignition records every weight view it prepared (`RankBody.prepared_weights`,
/// usually zstd-compressed) with its name, shape and bytes, for combining and
/// re-exporting cores. Helios serves without it; a core may lack it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Catalog {
    /// Routed experts per MoE layer: the leading axis of the routed expert
    /// weights (`weights.layers[N].routed.gate_up[0]` is `[384, …]` in
    /// DeepSeek V4.1 Flash, `…moe.experts._impl.w1_fp4` `[512, …]` in
    /// Qwen3.8 Flash Next), else the router's rows. 0 when it shows none.
    pub n_experts: usize,
    /// The model layers whose experts live in host memory and are copied
    /// in by the expert mover (`weights.layers[N].host_tier…`), ascending:
    /// the mover numbers its layers by their place in this list.
    pub dynamic_layers: Vec<usize>,
}

/// `N` from a `…layers[N]…` weight path.
fn layer_of(name: &str) -> Option<usize> {
    let rest = &name[name.find("layers[")? + 7..];
    rest[..rest.find(']')?].parse().ok()
}

/// Decoded metadata larger than this is not a catalog.
const MAX_METADATA_BYTES: u64 = 512 << 20;

/// One protobuf field: its number and its varint or length-delimited value.
enum Field<'a> {
    Varint(u64),
    Bytes(&'a [u8]),
}

/// The fields of one protobuf message, in order. Stops at the first byte it
/// cannot read: a truncated or foreign message yields what came before.
struct Fields<'a> {
    b: &'a [u8],
}

fn varint(b: &[u8]) -> Option<(u64, usize)> {
    let mut v = 0u64;
    for (i, &byte) in b.iter().enumerate().take(10) {
        v |= u64::from(byte & 0x7f) << (7 * i);
        if byte < 0x80 {
            return Some((v, i + 1));
        }
    }
    None
}

impl<'a> Iterator for Fields<'a> {
    type Item = (u64, Field<'a>);

    fn next(&mut self) -> Option<Self::Item> {
        let (key, n) = varint(self.b)?;
        let rest = &self.b[n..];
        let (field, consumed) = match key & 7 {
            0 => {
                let (v, m) = varint(rest)?;
                (Field::Varint(v), m)
            }
            1 => (Field::Varint(0), 8),
            5 => (Field::Varint(0), 4),
            2 => {
                let (len, m) = varint(rest)?;
                let end = m.checked_add(usize::try_from(len).ok()?)?;
                (Field::Bytes(rest.get(m..end)?), end)
            }
            _ => return None,
        };
        self.b = rest.get(consumed..)?;
        Some((key >> 3, field))
    }
}

fn fields(b: &[u8]) -> Fields<'_> {
    Fields { b }
}

/// A repeated `uint64`, packed or not.
fn push_u64s(out: &mut Vec<u64>, f: &Field) {
    match f {
        Field::Varint(v) => out.push(*v),
        Field::Bytes(mut b) => {
            while let Some((v, n)) = varint(b) {
                out.push(v);
                b = &b[n..];
            }
        }
    }
}

fn unzstd(frame: &[u8], declared: u64) -> Option<Vec<u8>> {
    use std::io::Read;
    if declared > MAX_METADATA_BYTES {
        return None;
    }
    let mut dec = ruzstd::decoding::StreamingDecoder::new(frame).ok()?;
    let mut out = Vec::with_capacity(declared as usize);
    (&mut dec)
        .take(MAX_METADATA_BYTES + 1)
        .read_to_end(&mut out)
        .ok()?;
    (out.len() as u64 <= MAX_METADATA_BYTES).then_some(out)
}

/// The tensors of a safetensors file, by name: their byte ranges after the
/// header.
fn tensor_ranges(path: &Path) -> Option<(std::fs::File, u64, Vec<(String, u64, u64)>)> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).ok()?;
    let mut len = [0u8; 8];
    f.read_exact(&mut len).ok()?;
    let n = u64::from_le_bytes(len);
    if !(2..=64 << 20).contains(&n) {
        return None;
    }
    let mut header = vec![0u8; n as usize];
    f.read_exact(&mut header).ok()?;
    let v: serde_json::Value = serde_json::from_slice(&header).ok()?;
    let ranges = v
        .as_object()?
        .iter()
        .filter_map(|(name, meta)| {
            let o = meta.get("data_offsets")?.as_array()?;
            Some((name.clone(), o.first()?.as_u64()?, o.get(1)?.as_u64()?))
        })
        .collect();
    Some((f, 8 + n, ranges))
}

fn read_tensor(
    f: &mut std::fs::File,
    base: u64,
    ranges: &[(String, u64, u64)],
    name: &str,
) -> Option<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let (_, start, end) = ranges.iter().find(|(n, _, _)| n == name)?;
    let len = end.checked_sub(*start)?;
    if len > MAX_METADATA_BYTES {
        return None;
    }
    f.seek(SeekFrom::Start(base + start)).ok()?;
    let mut out = vec![0u8; len as usize];
    f.read_exact(&mut out).ok()?;
    Some(out)
}

/// One rank's catalog bytes from its `RankBody`, decompressed.
fn rank_catalog(body: &[u8]) -> Option<Vec<u8>> {
    let mut plain = None;
    for (n, f) in fields(body) {
        match (n, f) {
            (16, Field::Bytes(b)) => plain = Some(b.to_vec()),
            (17, Field::Bytes(c)) => {
                let (mut frame, mut decoded) = (None, 0);
                for (m, g) in fields(c) {
                    match (m, g) {
                        (1, Field::Bytes(z)) => frame = Some(z),
                        (2, Field::Varint(d)) => decoded = d,
                        _ => {}
                    }
                }
                return unzstd(frame?, decoded);
            }
            _ => {}
        }
    }
    plain
}

/// The expert count and bytes one rank's catalog shows.
fn read_catalog_views(catalog: &[u8]) -> Catalog {
    let mut experts: Vec<u64> = Vec::new();
    let mut routers: Vec<u64> = Vec::new();
    let mut dynamic: Vec<usize> = Vec::new();
    let mut tiered = |name: &str| {
        if name.contains("host_tier") {
            dynamic.extend(layer_of(name));
        }
    };
    for (n, f) in fields(catalog) {
        // Views the catalog cannot retain are still named.
        if let (3, Field::Bytes(name)) = (n, &f) {
            tiered(std::str::from_utf8(name).unwrap_or(""));
            continue;
        }
        let (2, Field::Bytes(view)) = (n, f) else {
            continue;
        };
        let (mut name, mut group, mut shape) = ("", "", Vec::new());
        for (m, g) in fields(view) {
            match (m, &g) {
                (1, Field::Bytes(s)) => name = std::str::from_utf8(s).unwrap_or(""),
                (2, Field::Bytes(s)) => group = std::str::from_utf8(s).unwrap_or(""),
                (5, _) => push_u64s(&mut shape, &g),
                _ => {}
            }
        }
        tiered(name);
        let routed = (name.contains("experts") || name.contains(".routed."))
            && !name.contains("shared")
            && !name.contains("draft");
        if routed && group.starts_with("layer-") && shape.len() >= 3 && shape[0] > 1 {
            experts.push(shape[0]);
        } else if shape.len() == 2
            && !name.contains("draft")
            && (name.ends_with("router")
                || name.ends_with("mlp.gate.weight")
                || name.ends_with("mlp.weight"))
            && shape[0] > 1
        {
            routers.push(shape[0]);
        }
    }
    let mode = |xs: &mut Vec<u64>| {
        xs.sort_unstable();
        xs.chunk_by(|a, b| a == b)
            .max_by_key(|run| run.len())
            .map_or(0, |run| run[0] as usize)
    };
    let n_experts = match mode(&mut experts) {
        0 => mode(&mut routers),
        n => n,
    };
    dynamic.sort_unstable();
    dynamic.dedup();
    Catalog {
        n_experts,
        dynamic_layers: dynamic,
    }
}

/// The catalog of the core at `path` (a core directory, its primary or a
/// packed core): the first rank whose catalog shows the experts. `None` when
/// the core has no catalog or the file is not a core.
pub fn read_catalog(path: &Path) -> Option<Catalog> {
    let primary = match core_dir(path) {
        Some(dir) => dir.join("model.safetensors"),
        None => path.to_path_buf(),
    };
    let (mut f, base, ranges) = tensor_ranges(&primary)?;
    let manifest = read_tensor(&mut f, base, &ranges, "flare.manifest")?;
    let mut found: Option<Catalog> = None;
    for (n, rank) in fields(&manifest) {
        let (7, Field::Bytes(rank)) = (n, rank) else {
            continue;
        };
        // A rank's body is inline, or a zstd frame of its own tensor.
        let (mut body, mut external) = (None, None);
        for (m, g) in fields(rank) {
            match (m, g) {
                (3, Field::Bytes(b)) if !b.is_empty() => body = Some(b.to_vec()),
                (5, Field::Bytes(e)) => external = Some(e),
                _ => {}
            }
        }
        let body = match (body, external) {
            (Some(b), _) => b,
            (None, Some(e)) => {
                let (mut sha, mut decoded) = (None, 0);
                for (m, g) in fields(e) {
                    match (m, g) {
                        (1, Field::Bytes(s)) => sha = Some(s),
                        (3, Field::Varint(d)) => decoded = d,
                        _ => {}
                    }
                }
                let hex: String = sha?.iter().map(|b| format!("{b:02x}")).collect();
                let frame = read_tensor(&mut f, base, &ranges, &format!("flare.body.{hex}"))?;
                unzstd(&frame, decoded)?
            }
            _ => continue,
        };
        let Some(catalog) = rank_catalog(&body) else {
            continue;
        };
        let c = read_catalog_views(&catalog);
        if c.n_experts > 0 {
            return Some(c);
        }
        found.get_or_insert(c);
    }
    found
}

// ---------------------------------------------------------------------------
// GET /v1/models
// ---------------------------------------------------------------------------

/// The one model card Hyperflare serves.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Card {
    /// The advertised name (`--served-model-name`, else the core's alias).
    pub id: String,
    /// The loaded model's identity, which also names its cache entry.
    pub root: Option<String>,
    /// Prompt plus output tokens a request may hold.
    pub max_model_len: Option<usize>,
    pub max_concurrency: Option<usize>,
    /// Prompt tokens per prefill step.
    pub prefill_chunk: Option<usize>,
    /// The core takes images.
    pub vision: bool,
}

/// Parse `/v1/models`. `None` unless its first card carries the `flare`
/// object, so another server's list never matches.
pub fn parse_card(body: &str) -> Option<Card> {
    let v: serde_json::Value = serde_json::from_str(body).ok()?;
    let first = v.get("data")?.as_array()?.first()?;
    let flare = first.get("flare")?.as_object()?;
    let num = |o: Option<&serde_json::Value>| o.and_then(|x| x.as_u64()).map(|n| n as usize);
    let has_image = |o: Option<&serde_json::Value>| {
        o.and_then(|m| m.as_array())
            .is_some_and(|a| a.iter().any(|m| m.as_str() == Some("image")))
    };
    Some(Card {
        id: first.get("id")?.as_str()?.to_string(),
        root: first
            .get("root")
            .and_then(|r| r.as_str())
            .filter(|r| !r.is_empty())
            .map(str::to_string),
        max_model_len: num(first.get("max_model_len")).filter(|&n| n > 0),
        max_concurrency: num(flare.get("max_concurrency")).filter(|&n| n > 0),
        prefill_chunk: num(flare.get("prefill_chunk_size")).filter(|&n| n > 0),
        vision: has_image(flare.get("input_modalities"))
            || has_image(first.pointer("/architecture/input_modalities")),
    })
}

pub async fn poll_card(host: &str, port: u16, auth: &HttpAuth) -> Option<Card> {
    let body = http_get(host, port, "/v1/models", auth).await.ok()?;
    parse_card(&body)
}

// ---------------------------------------------------------------------------
// GET /metrics
// ---------------------------------------------------------------------------

/// Hyperflare's own state beside the counters the vLLM adapter reads.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Status {
    /// The server released its GPU memory (`POST /v1/sleep`, or
    /// `--sleep-on-idle`); the next request, or `POST /v1/wake_up`, wakes it.
    pub sleeping: bool,
    /// Requests waiting for their first model slot.
    pub pending: u64,
    /// Requests waiting to be readmitted after preemption.
    pub parked: u64,
    /// Model slots running a request.
    pub active: u64,
    /// Model slots in all: running, free and retiring.
    pub slots: u64,
    /// Weight bytes one decode step reads for one request, as the core
    /// declares; 0 when it declares none.
    pub decode_weight_bytes: u64,
    /// Most draft tokens a request round proposes (0: speculation off).
    pub draft_depth: usize,
    /// Prompt tokens per prefill step, from `/v1/models`.
    pub prefill_chunk: usize,
    /// Weights the server copied from host RAM to its GPUs, GB/s, as its own
    /// counters say: the expert mover's bytes and the async transfers' host
    /// to device bytes (cores that tier their experts in host memory).
    /// `None` when it reports no such copies.
    pub ram_stream_gb_s: Option<f32>,
}

/// One scrape.
#[derive(Debug, Clone, Default)]
pub struct Scrape {
    pub counters: VllmCounters,
    pub status: Status,
    /// The `sm103_expert_mover` persistent worker's counters, on cores that
    /// tier their experts through one: swaps, bytes copied, RCU waits,
    /// skipped (already resident), last expert, HBM hits, misses, enqueues.
    pub mover: Option<[u64; 8]>,
    /// Bytes of weights copied from host RAM to the GPUs since start: the
    /// expert mover's and the async transfers' (`host_to_dev`). `None` when
    /// the core moves none.
    pub host_to_device_bytes: Option<u64>,
    /// Completed speculative graphs, all batch sizes and widths: one pass
    /// verifies the whole batch (the `VERIFY` steps of Hyperflare's own
    /// dashboard). `None` before the first.
    pub speculative_rounds: Option<u64>,
}

const MOVER: &str = "sm103_expert_mover";

/// One label's value from a `{k="v",…}` block (values carry no `"`).
fn label<'a>(labels: &'a str, key: &str) -> Option<&'a str> {
    labels
        .split(',')
        .find_map(|kv| kv.trim().strip_prefix(key)?.strip_prefix("=\""))
        .and_then(|v| v.split('"').next())
}

/// Parse the Prometheus text. `None` unless it is Hyperflare's (it names
/// `flare_generated_tokens_total`).
pub fn parse_metrics(body: &str) -> Option<Scrape> {
    let mut s = Scrape::default();
    let c = &mut s.counters;
    let st = &mut s.status;
    let mut saw_tokens = false;
    let (mut free, mut retiring) = (0u64, 0u64);
    let mut mover = [0u64; 8];
    let mut mover_seen = 0usize;
    let mut host_to_device: Option<u64> = None;
    for line in body.lines() {
        let Some(rest) = line.strip_prefix("flare_") else {
            continue;
        };
        let Some((head, value)) = rest.trim_end().rsplit_once(' ') else {
            continue;
        };
        let Ok(v) = value.parse::<f64>() else {
            continue;
        };
        if !v.is_finite() {
            continue;
        }
        let (name, labels) = match head.split_once('{') {
            Some((n, l)) => (n, l.trim_end_matches('}')),
            None => (head, ""),
        };
        let n = v.max(0.0) as u64;
        match name {
            "prefill_tokens_total" => {
                c.prompt_total = v;
                saw_tokens = true;
            }
            "generated_tokens_total" => {
                c.generation_total = v;
                saw_tokens = true;
            }
            // Prefix-cache hits: tokens a GPU checkpoint covered at
            // admission, and tokens restored from the host store beyond it.
            // Neither is in the prefill counter.
            "cache_reused_tokens_total" | "host_cache_reused_tokens_total" => {
                c.cached_total += v;
                c.prefix_hits_total += v;
            }
            "cache_lookup_tokens_total" => c.prefix_queries_total = v,
            "active_requests" => {
                c.running = v;
                st.active = n;
            }
            "free_request_slots" => free = n,
            "retiring_request_slots" => retiring = n,
            "pending_requests" => st.pending = n,
            "parked_requests" => st.parked = n,
            // Every request ends in exactly one of these three; one that
            // failed before it ran had no tokens to show.
            "requests_completed_total" | "requests_cancelled_total" => c.succeeded += v,
            "time_to_first_token_seconds_sum" => c.ttft_sum = v,
            "time_to_first_token_seconds_count" => c.ttft_count = v,
            // One interval per committing step after the first token: the
            // request's decode span, as vLLM's sum is.
            "inter_token_latency_seconds_sum" => c.itl_sum = v,
            // Per request round, the arithmetic of Hyperflare's own
            // dashboard: acceptance is accepted drafts per drafting round.
            "verification_draft_tokens_total" => c.spec_draft_tokens = v,
            "accepted_draft_tokens_total" => c.spec_accepted = v,
            "draft_request_rounds_total" => c.spec_drafts = v,
            "speculative_draft_tokens" => st.draft_depth = n as usize,
            "speculative_rounds_total" => {
                s.speculative_rounds = Some(s.speculative_rounds.unwrap_or(0).saturating_add(n));
            }
            "kv_cache_usage_ratio" => c.kv_usage_perc = Some(v.clamp(0.0, 1.0)),
            "decode_weight_bytes" => st.decode_weight_bytes = n,
            "sleeping" => st.sleeping = v > 0.5,
            // Copy Engine bytes from the pinned host pool into the device
            // pool, per channel and rank (expert extents of tiered cores).
            "async_transfer_bytes_host_to_dev_total" => {
                let b: u64 = value.parse().unwrap_or(n);
                host_to_device = Some(host_to_device.unwrap_or(0).saturating_add(b));
            }
            "persistent_worker_counter" if label(labels, "worker") == Some(MOVER) => {
                if let Some(i) = label(labels, "index").and_then(|i| i.parse::<usize>().ok()) {
                    if i < mover.len() {
                        // Exact: a packed counter does not survive f64.
                        mover[i] = value.parse().unwrap_or(n);
                        mover_seen += 1;
                    }
                }
            }
            _ => {}
        }
    }
    if !saw_tokens {
        return None;
    }
    st.slots = st.active + free + retiring;
    c.spec_positions = (0..st.draft_depth as u32).collect();
    if mover_seen >= mover.len() {
        s.mover = Some(mover);
        host_to_device = Some(host_to_device.unwrap_or(0).saturating_add(mover[1]));
    }
    s.host_to_device_bytes = host_to_device;
    Some(s)
}

/// A `/metrics` answer that is Hyperflare's: its Prometheus text, or the JSON
/// snapshot it sends to an `Accept` that ranks JSON first.
pub fn is_metrics(body: &str) -> bool {
    if body.contains("flare_generated_tokens_total") {
        return true;
    }
    body.trim_start().starts_with('{')
        && serde_json::from_str::<serde_json::Value>(body).is_ok_and(|v| {
            v.get("learned_drafter").is_some() && v.get("verification_rounds").is_some()
        })
}

/// `GET /metrics?format=prometheus` (the bare path answers JSON to an
/// `Accept` that ranks it first).
pub async fn poll_metrics(host: &str, port: u16, auth: &HttpAuth) -> Option<Scrape> {
    let body = http_get(host, port, "/metrics?format=prometheus", auth)
        .await
        .ok()?;
    parse_metrics(&body)
}

// ---------------------------------------------------------------------------
// Host RAM to GPU
// ---------------------------------------------------------------------------

/// The rate of [`Scrape::host_to_device_bytes`] over windows of a second or
/// more, so a 200 ms poll does not flicker with each copy burst.
#[derive(Debug, Default)]
pub struct StreamWindow {
    last: Option<(Instant, u64)>,
    gb_s: f32,
}

impl StreamWindow {
    pub fn observe(&mut self, bytes: Option<u64>, now: Instant) -> Option<f32> {
        let Some(bytes) = bytes else {
            self.last = None;
            return None;
        };
        let Some((t0, b0)) = self.last else {
            self.last = Some((now, bytes));
            return Some(self.gb_s);
        };
        let dt = now.duration_since(t0).as_secs_f64();
        if dt >= 1.0 {
            // A drop is a restart (or a wake from sleep): start over.
            if bytes >= b0 {
                self.gb_s = ((bytes - b0) as f64 / dt / 1e9) as f32;
            }
            self.last = Some((now, bytes));
        }
        Some(self.gb_s)
    }
}

// ---------------------------------------------------------------------------
// Expert mover
// ---------------------------------------------------------------------------

/// An expert the mover copied into GPU memory: real routing evidence (it was
/// routed, or predicted to be, while in host memory), though only a sample:
/// the mover keeps just its last swap, so a poll sees one of however many
/// happened since the one before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Swap {
    /// Model layer (the mover's own numbering mapped through the core's
    /// dynamic layers).
    pub layer: usize,
    pub expert: usize,
    /// The mover's swap count when it was taken: tells one sample from the next.
    pub seq: u64,
    /// Swaps since the previous sample, this one included.
    pub since: u64,
}

/// Turns the mover's last-swap counter into [`Swap`]s.
#[derive(Debug, Default)]
pub struct SwapTracker {
    prev: Option<u64>,
}

impl SwapTracker {
    /// A new sample when the mover swapped since the last scrape and its
    /// layer can be placed: `dynamic` is [`Catalog::dynamic_layers`].
    pub fn observe(&mut self, mover: Option<[u64; 8]>, dynamic: &[usize]) -> Option<Swap> {
        let m = mover?;
        let (swaps, packed) = (m[0], m[4]);
        let prev = self.prev.replace(swaps);
        // The first scrape is a baseline; a drop is a restart.
        let since = swaps.checked_sub(prev?).filter(|&d| d > 0)?;
        let layer = *dynamic.get((packed >> 32) as usize)?;
        Some(Swap {
            layer,
            expert: (packed & 0xFFFF_FFFF) as usize,
            seq: swaps,
            since,
        })
    }
}

/// The expert mover's hit rate over the last second or more, in the shape
/// of Maya's expert tiers: the share of routed experts found in HBM, and
/// the experts it swapped in per generated token.
#[derive(Debug, Default)]
pub struct MoverWindow {
    last: Option<(Instant, [u64; 8], f64)>,
    tiers: Option<ExpertTiers>,
}

/// History kept for the panel's sparkline.
const HIT_HISTORY: usize = 120;

impl MoverWindow {
    pub fn observe(&mut self, s: &Scrape, now: Instant) -> Option<ExpertTiers> {
        let Some(m) = s.mover else {
            self.last = None;
            return None;
        };
        let generated = s.counters.generation_total;
        let Some((t0, prev, gen0)) = self.last else {
            self.last = Some((now, m, generated));
            return self.tiers.clone();
        };
        if now.duration_since(t0) < Duration::from_secs(1) {
            return self.tiers.clone();
        }
        self.last = Some((now, m, generated));
        // Every counter but the packed last expert only grows; a drop is a
        // restart, and the next window starts here.
        if [0, 1, 2, 3, 5, 6, 7].iter().any(|&i| m[i] < prev[i]) {
            return self.tiers.clone();
        }
        let hits = m[5] - prev[5];
        let misses = m[6] - prev[6];
        if hits + misses == 0 {
            return self.tiers.clone();
        }
        let hit = hits as f32 / (hits + misses) as f32;
        let tokens = generated - gen0;
        let t = self.tiers.get_or_insert_with(ExpertTiers::default);
        t.vram_hit = Some(hit);
        t.promo = (tokens > 0.5).then(|| (m[0] - prev[0]) as f32 / tokens as f32);
        t.hit_history.push(hit);
        if t.hit_history.len() > HIT_HISTORY {
            t.hit_history.remove(0);
        }
        self.tiers.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> String {
        std::fs::read_to_string(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/fixtures/hyperflare-metrics.prom"
        ))
        .unwrap()
    }

    #[test]
    fn launch_finds_the_core_and_skips_what_does_not_serve() {
        let l = launch("flare run local-inference-lab/Qwen3.8-Flash-Next-FLARE --gpus 0").unwrap();
        assert_eq!(
            l.model.as_deref(),
            Some("local-inference-lab/Qwen3.8-Flash-Next-FLARE")
        );
        assert!(!l.ignition && !l.named_port);
        // Flags before the core, a switch, a hyphenated value, a global --config.
        let l = launch(
            "/usr/local/bin/flare --config /etc/flare.toml run --no-advertise --memory-limit -30G \
             --gpus 0,1 /data/models/model.safetensors --host 0.0.0.0 --port 8080",
        )
        .unwrap();
        assert_eq!(l.model.as_deref(), Some("/data/models/model.safetensors"));
        assert_eq!(l.config.as_deref(), Some("/etc/flare.toml"));
        assert!(l.named_port && l.named_host);
        // The container examples bind with one flag.
        let l = launch("flare run org/m --cache-dir /cache --bind 0.0.0.0:8000").unwrap();
        assert_eq!(l.bind, Some(("0.0.0.0".to_string(), 8000)));
        // Rank zero of a multi-host core serves; its peers do not.
        assert!(launch("flare run m.safetensors --rank 0 --rendezvous a:29600").is_some());
        assert!(launch("flare run --rank 1 --rendezvous spark1:29600").is_none());
        assert!(launch("flare run m.safetensors --stage-only --hosts b").is_none());
        // Not servers: the controller, the agent, a download, the monitor, help.
        assert!(launch("flare orbit run org/m --cluster sparks").is_none());
        assert!(launch("flare agent").is_none());
        assert!(launch("flare download org/m").is_none());
        assert!(launch("flare parallax --url http://127.0.0.1:8000").is_none());
        assert!(launch("flare run --help").is_none());
        assert!(launch("/usr/bin/flareon run x").is_none());
        // The preparation tool's development server.
        let l =
            launch("/venv/bin/python3 /venv/bin/ignition debug-serve qwen3.8 --port 8001").unwrap();
        assert!(l.ignition);
        assert_eq!(l.model.as_deref(), Some("qwen3.8"));
        assert!(launch("python -m ignition debug-serve /ckpt").is_some());
        assert!(launch("ignition export qwen3.8").is_none());
        assert!(launch("C:\\Flare\\flare.exe run C:\\m\\model.safetensors").is_some());
    }

    #[test]
    fn display_names() {
        assert_eq!(display_name("/data/q38/model.safetensors"), "q38");
        assert_eq!(display_name("/data/q38-tp2.safetensors"), "q38-tp2");
        assert_eq!(
            display_name("org/Qwen3.8-Flash-Next-FLARE"),
            "Qwen3.8-Flash-Next-FLARE"
        );
        assert_eq!(display_name("qwen3.8@gb10-tp1-202612010000"), "qwen3.8");
        // A cache entry is named by its build; the model is its key.
        let entry = "/home/u/.cache/flare/cores/models/DeepSeek-V4.1-Flash-1214-SM103-CSF/gb300-tp1-202612181721";
        assert_eq!(display_name(entry), "DeepSeek-V4.1-Flash-1214-SM103-CSF");
        assert_eq!(
            display_name(&format!("{entry}/model.safetensors")),
            "DeepSeek-V4.1-Flash-1214-SM103-CSF"
        );
        assert_eq!(display_name("/c/models/org_2Fq_5F8/gb10-tp1-1/"), "org/q_8");
        assert_eq!(model_identity("org_2Fq_5F8").as_deref(), Some("org/q_8"));
        // Not keys: a bare `_`, a lower-case escape, a byte left unescaped.
        assert_eq!(model_identity("a_2"), None);
        assert_eq!(model_identity("a_2f"), None);
        assert_eq!(model_identity("a b"), None);
    }

    #[test]
    fn config_server_and_paths() {
        let cfg = parse_config(
            "# Flare\n[server]\nhost = \"0.0.0.0\"   # all interfaces\nport = 8123\n\
             api_key = 'k e y'\n\n[paths]\npackage_cache = \"~/old\"\ncore_cache = \"/m/cores\"\n\
             [models.qwen]\nport = 1\n",
        );
        assert_eq!(cfg.host.as_deref(), Some("0.0.0.0"));
        assert_eq!(cfg.port, Some(8123));
        assert_eq!(cfg.api_key.as_deref(), Some("k e y"));
        assert_eq!(cfg.core_cache.as_deref(), Some("/m/cores"));
        let home = Path::new("/home/u");
        assert_eq!(
            config_path(&Launch::default(), home, None),
            PathBuf::from("/home/u/.config/flare/config.toml")
        );
        let l = Launch {
            config: Some("cfg/flare.toml".into()),
            ..Default::default()
        };
        assert_eq!(
            config_path(&l, home, Some(Path::new("/srv"))),
            PathBuf::from("/srv/cfg/flare.toml")
        );
        assert_eq!(model_key("org/Model_1"), "org_2FModel_5F1");
    }

    #[test]
    fn core_layers_and_weights_from_payload_names() {
        let root =
            std::env::temp_dir().join(format!("llmv-hyperflare-core-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let entry = root
            .join("models")
            .join(model_key("org/q"))
            .join("gb10-tp1-1");
        let w = entry.join("weights");
        std::fs::create_dir_all(w.join("tp2/rank-0")).unwrap();
        std::fs::write(entry.join("model.safetensors"), b"x").unwrap();
        for (name, len) in [
            ("layer-000.safetensors", 100),
            ("layer-001.safetensors", 120),
            ("layer-002.safetensors", 100),
            ("misc.safetensors", 50),
            // In RAM or on disk, not on the GPUs.
            ("engram-0-weights.safetensors", 900),
            ("extents-tiered_moe-seg-0.safetensors", 700),
        ] {
            std::fs::write(w.join(name), vec![0u8; len]).unwrap();
        }
        // Another deployment's layout of the same weights.
        std::fs::write(w.join("tp2/rank-0/layer-000.safetensors"), vec![0u8; 60]).unwrap();
        let core = read_core(&entry.join("model.safetensors")).unwrap();
        assert_eq!(core.n_layers, 3);
        assert_eq!(core.tensors.block_bytes, vec![100, 120, 100]);
        assert_eq!(core.tensors.total_bytes, 370);
        assert!(core.tensors.estimated);
        // Found through the cache by MODEL, by MODEL@VERSION and by its ref.
        std::fs::create_dir_all(root.join("refs")).unwrap();
        std::fs::write(root.join("refs").join(model_key("org/q")), "gb10-tp1-1\n").unwrap();
        assert_eq!(cache_entry(&root, "org/q"), Some(entry.clone()));
        assert_eq!(cache_entry(&root, "org/q@gb10-tp1-1"), Some(entry.clone()));
        assert_eq!(cache_entry(&root, "org/q@other"), None);
        assert_eq!(resolve_core("org/q", None, &root), Some(entry.clone()));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn packed_core_layers_from_tensor_names() {
        let dir =
            std::env::temp_dir().join(format!("llmv-hyperflare-packed-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("q38.safetensors");
        let header = concat!(
            "{\"__metadata__\":{\"format\":\"flare-payload\"},",
            "\"flare.manifest\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[0,4]},",
            "\"weights.misc\":{\"dtype\":\"U8\",\"shape\":[6],\"data_offsets\":[4,10]},",
            "\"weights.layer-000\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[10,18]},",
            "\"weights.layer-001\":{\"dtype\":\"U8\",\"shape\":[8],\"data_offsets\":[18,26]},",
            "\"deployments.gb10-tp1.rank-0.graphs\":{\"dtype\":\"U8\",\"shape\":[4],\"data_offsets\":[26,30]}}"
        );
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend(vec![0u8; 30]);
        std::fs::write(&path, bytes).unwrap();
        let core = read_core(&path).unwrap();
        assert_eq!(core.n_layers, 2);
        assert_eq!(core.tensors.total_bytes, 22);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Protobuf encoding, enough for the catalog's messages.
    fn pb_varint(mut v: u64, out: &mut Vec<u8>) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                return;
            }
            out.push(b | 0x80);
        }
    }
    fn pb_bytes(field: u64, b: &[u8], out: &mut Vec<u8>) {
        pb_varint(field << 3 | 2, out);
        pb_varint(b.len() as u64, out);
        out.extend_from_slice(b);
    }
    fn pb_u64(field: u64, v: u64, out: &mut Vec<u8>) {
        pb_varint(field << 3, out);
        pb_varint(v, out);
    }
    fn view(name: &str, group: &str, shape: &[u64]) -> Vec<u8> {
        let mut v = Vec::new();
        pb_bytes(1, name.as_bytes(), &mut v);
        pb_bytes(2, group.as_bytes(), &mut v);
        let mut packed = Vec::new();
        for d in shape {
            pb_varint(*d, &mut packed);
        }
        pb_bytes(5, &packed, &mut v);
        pb_u64(10, shape.iter().product(), &mut v);
        v
    }
    fn zstd(b: &[u8]) -> Vec<u8> {
        ruzstd::encoding::compress_to_vec(b, ruzstd::encoding::CompressionLevel::Fastest)
    }
    /// A primary `model.safetensors` holding `tensors`.
    fn primary(path: &Path, tensors: &[(&str, Vec<u8>)]) {
        let mut header = String::from("{\"__metadata__\":{\"format\":\"flare-payload\"}");
        let mut off = 0;
        for (name, b) in tensors {
            header.push_str(&format!(
                ",\"{name}\":{{\"dtype\":\"U8\",\"shape\":[{}],\"data_offsets\":[{off},{}]}}",
                b.len(),
                off + b.len()
            ));
            off += b.len();
        }
        header.push('}');
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        for (_, b) in tensors {
            out.extend_from_slice(b);
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn catalog_gives_the_experts_per_layer() {
        let dir = std::env::temp_dir().join(format!("llmv-catalog-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        // DeepSeek's layout: routed expert views, shared and draft experts beside.
        let mut catalog = Vec::new();
        for v in [
            view(
                "weights.draft_experts[0].routed.gate_up[0]",
                "misc",
                &[128, 4608, 2560],
            ),
            view(
                "weights.layers[0].routed.gate_up[0]",
                "layer-000",
                &[384, 4608, 2560],
            ),
            view(
                "weights.layers[0].routed.down[0]",
                "layer-000",
                &[384, 5120, 1152],
            ),
            view(
                "weights.layers[0].shared.gate_up[0]",
                "layer-000",
                &[4608, 5120],
            ),
            view(
                "weights.layers[1].routed.gate_up[0]",
                "layer-001",
                &[384, 4608, 2560],
            ),
            view(
                "weights.model.model.layers.0.mlp.weight",
                "misc",
                &[384, 5120],
            ),
        ] {
            pb_bytes(2, &v, &mut catalog);
        }
        // The rank body carries it compressed; the rank is inline.
        let mut compressed = Vec::new();
        pb_bytes(1, &zstd(&catalog), &mut compressed);
        pb_u64(2, catalog.len() as u64, &mut compressed);
        let mut rank_body = Vec::new();
        pb_u64(1, 0, &mut rank_body);
        pb_bytes(17, &compressed, &mut rank_body);
        let mut signed = Vec::new();
        pb_bytes(3, &rank_body, &mut signed);
        let mut manifest = Vec::new();
        pb_u64(1, 2, &mut manifest);
        pb_bytes(7, &signed, &mut manifest);
        let core = dir.join("ds.safetensors");
        primary(&core, &[("flare.manifest", manifest)]);
        assert_eq!(
            read_catalog(&core),
            Some(Catalog {
                n_experts: 384,
                dynamic_layers: vec![]
            })
        );

        // Qwen's layout behind an external rank body, plain catalog; a pool
        // deployment whose expert views are absent still has its router.
        let mut catalog = Vec::new();
        pb_bytes(
            2,
            &view("weights.layers[0].moe.router", "layer-000", &[512, 2560]),
            &mut catalog,
        );
        // Host-tier layers are named among the views it could not retain.
        for name in [
            "weights.layers[11].host_tier.weights.gate_up[1]",
            "weights.layers[2].host_tier.weights.down[1]",
            "weights.layers[2].host_tier.weights.gate_up[1]",
            "weights.layers[0].routed.gate_up[1]",
        ] {
            pb_bytes(3, name.as_bytes(), &mut catalog);
        }
        let mut rank_body = Vec::new();
        pb_bytes(16, &catalog, &mut rank_body);
        let frame = zstd(&rank_body);
        let sha = [0xabu8; 32];
        let mut external = Vec::new();
        pb_bytes(1, &sha, &mut external);
        pb_u64(2, frame.len() as u64, &mut external);
        pb_u64(3, rank_body.len() as u64, &mut external);
        let mut signed = Vec::new();
        pb_bytes(5, &external, &mut signed);
        let mut manifest = Vec::new();
        pb_bytes(7, &signed, &mut manifest);
        let qwen = dir.join("qwen");
        std::fs::create_dir_all(qwen.join("weights")).unwrap();
        primary(
            &qwen.join("model.safetensors"),
            &[
                ("flare.manifest", manifest),
                (&format!("flare.body.{}", "ab".repeat(32)), frame),
            ],
        );
        assert_eq!(
            read_catalog(&qwen),
            Some(Catalog {
                n_experts: 512,
                dynamic_layers: vec![2, 11]
            })
        );

        // No catalog at all (the gb202 DeepSeek cores): nothing to read.
        let mut signed = Vec::new();
        pb_bytes(3, &[8, 0], &mut signed);
        let mut manifest = Vec::new();
        pb_bytes(7, &signed, &mut manifest);
        let bare = dir.join("bare.safetensors");
        primary(&bare, &[("flare.manifest", manifest)]);
        assert_eq!(read_catalog(&bare), None);
        // Not a core.
        primary(&bare, &[("weights", vec![1, 2, 3])]);
        assert_eq!(read_catalog(&bare), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[ignore = "reads a real core's model.safetensors named by HYPERFLARE_CORE"]
    fn real_core_catalog() {
        let path = std::env::var("HYPERFLARE_CORE").unwrap();
        let c = read_catalog(Path::new(&path));
        eprintln!("{path}: {c:?}");
        if let Ok(n) = std::env::var("HYPERFLARE_EXPERTS") {
            // 0: a core without a catalog (or one that shows no experts).
            assert_eq!(c.map_or(0, |c| c.n_experts), n.parse::<usize>().unwrap());
        }
    }

    #[test]
    fn card_needs_the_flare_object() {
        let body = r#"{"object":"list","data":[{"id":"qwen","object":"model","owned_by":"local",
            "root":"Qwen/Qwen3.8-Flash-Next","max_model_len":262144,
            "architecture":{"modality":"text+image->text","input_modalities":["text","image"]},
            "flare":{"vocab_size":151936,"max_concurrency":16,"prefill_chunk_size":2048,
                     "input_modalities":["text","image"],"output_modalities":["text"]}}]}"#;
        let c = parse_card(body).unwrap();
        assert_eq!(c.id, "qwen");
        assert_eq!(c.root.as_deref(), Some("Qwen/Qwen3.8-Flash-Next"));
        assert_eq!(c.max_model_len, Some(262144));
        assert_eq!(c.max_concurrency, Some(16));
        assert_eq!(c.prefill_chunk, Some(2048));
        assert!(c.vision);
        let vllm = r#"{"data":[{"id":"m","owned_by":"vllm","max_model_len":8192}]}"#;
        assert!(parse_card(vllm).is_none());
    }

    #[test]
    fn metrics_fixture() {
        let s = parse_metrics(&fixture()).unwrap();
        let c = &s.counters;
        assert_eq!(c.prompt_total, 41_872.0);
        assert_eq!(c.generation_total, 18_311.0);
        // GPU checkpoint hits plus host-store restores.
        assert_eq!(c.cached_total, 96_256.0 + 4_096.0);
        assert_eq!(c.prefix_queries_total, 131_072.0);
        assert!(!c.prompt_includes_cached);
        assert_eq!(c.running, 1.0);
        assert_eq!(c.succeeded, 37.0 + 2.0);
        assert_eq!(c.ttft_count, 37.0);
        assert!((c.ttft_sum - 21.5).abs() < 1e-9);
        assert!((c.itl_sum - 412.75).abs() < 1e-9);
        assert_eq!(c.spec_draft_tokens, 30_210.0);
        assert_eq!(c.spec_accepted, 12_840.0);
        assert_eq!(c.spec_drafts, 6_042.0);
        assert_eq!(c.spec_positions.len(), 5);
        assert_eq!(c.kv_usage_perc, Some(0.0625));
        let st = &s.status;
        assert_eq!(st.active, 1);
        assert_eq!(st.slots, 16);
        assert_eq!(st.pending, 2);
        assert_eq!(st.parked, 0);
        assert_eq!(st.decode_weight_bytes, 3_221_225_472);
        assert!(!st.sleeping);
        assert_eq!(s.mover, None);
        assert_eq!(s.host_to_device_bytes, None);
        // The vLLM adapter reads it: an MTP panel, the prompt with its prefix.
        let (stats, spec) = crate::vllm::VllmAdapter::new().observe(c);
        assert_eq!(stats.spec_types, "mtp");
        assert_eq!(stats.spec_depth, 5);
        let spec = spec.unwrap();
        assert_eq!(spec.verify_steps, 6_042);
        assert_eq!(spec.accepted, 12_840);
        assert!(parse_metrics("vllm:generation_tokens_total 3\n").is_none());
        assert!(parse_metrics("{\"generated_tokens\":3}").is_none());
    }

    #[test]
    fn sleeping_and_the_expert_mover() {
        let body = concat!(
            "flare_generated_tokens_total 100\n",
            "flare_prefill_tokens_total 10\n",
            "flare_sleeping 1\n",
            "flare_persistent_worker_active{worker=\"sm103_expert_mover\"} 1\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"0\"} 10\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"1\"} 4096\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"2\"} 0\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"3\"} 0\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"4\"} 18446744073709551615\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"5\"} 900\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"6\"} 100\n",
            "flare_persistent_worker_counter{worker=\"sm103_expert_mover\",index=\"7\"} 50\n",
        );
        let s = parse_metrics(body).unwrap();
        assert!(s.status.sleeping);
        let m = s.mover.unwrap();
        assert_eq!(m[4], u64::MAX);
        // The mover's copied bytes are host RAM read into HBM.
        assert_eq!(s.host_to_device_bytes, Some(4096));
        let mut w = MoverWindow::default();
        let t0 = Instant::now();
        assert!(w.observe(&s, t0).is_none());
        let mut next = s.clone();
        next.counters.generation_total = 140.0;
        next.mover = Some([30, 8192, 0, 0, 7, 1_260, 140, 80]);
        let tiers = w.observe(&next, t0 + Duration::from_secs(2)).unwrap();
        // 360 hits and 40 misses in the window; 20 swaps over 40 tokens.
        assert_eq!(tiers.vram_hit, Some(0.9));
        assert_eq!(tiers.promo, Some(0.5));
        assert_eq!(tiers.hit_history, vec![0.9]);
    }

    #[test]
    fn swaps_are_placed_on_model_layers() {
        // The mover's layer 1 is the second dynamic layer: model layer 11.
        let dynamic = [2, 11, 16];
        let mover = |swaps: u64, layer: u64, expert: u64| {
            Some([swaps, 0, 0, 0, layer << 32 | expert, 0, 0, 0])
        };
        let mut t = SwapTracker::default();
        assert_eq!(t.observe(mover(10, 1, 213), &dynamic), None, "baseline");
        assert_eq!(t.observe(mover(10, 1, 213), &dynamic), None, "no new swap");
        assert_eq!(
            t.observe(mover(25, 1, 213), &dynamic),
            Some(Swap {
                layer: 11,
                expert: 213,
                seq: 25,
                since: 15
            })
        );
        // A layer the core does not list cannot be placed.
        assert_eq!(t.observe(mover(26, 7, 3), &dynamic), None);
        // A restart rewinds the count: a new baseline.
        assert_eq!(t.observe(mover(2, 0, 5), &dynamic), None);
        assert_eq!(
            t.observe(mover(3, 0, 5), &dynamic).map(|s| s.layer),
            Some(2)
        );
        assert_eq!(t.observe(None, &dynamic), None);
    }

    #[test]
    fn host_to_device_stream() {
        let body = concat!(
            "flare_generated_tokens_total 1\n",
            "flare_async_transfer_bytes_host_to_dev_total{channel=\"tiered_moe\",rank=\"0\"} 3000000000\n",
            "flare_async_transfer_bytes_host_to_dev_total{channel=\"tiered_moe\",rank=\"1\"} 1000000000\n",
            "flare_async_transfer_bytes_disk_to_dev_total{channel=\"tiered_moe\",rank=\"0\"} 7\n",
        );
        let s = parse_metrics(body).unwrap();
        assert_eq!(s.host_to_device_bytes, Some(4_000_000_000));
        let mut w = StreamWindow::default();
        let t0 = Instant::now();
        assert_eq!(w.observe(s.host_to_device_bytes, t0), Some(0.0));
        // Too soon to say: the last rate holds.
        assert_eq!(
            w.observe(Some(4_500_000_000), t0 + Duration::from_millis(300)),
            Some(0.0)
        );
        assert_eq!(
            w.observe(Some(9_000_000_000), t0 + Duration::from_secs(2)),
            Some(2.5)
        );
        assert_eq!(w.observe(None, t0 + Duration::from_secs(3)), None);
    }
}
