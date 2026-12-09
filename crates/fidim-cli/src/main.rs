use std::path::PathBuf;
use std::time::Duration;

use anyhow::{bail, Context};
use clap::{Parser, Subcommand};
use fidim_core::config::Config;
use fidim_core::discovery::{self, Build};
use fidim_core::launch;
use fidim_core::platform::{Platform, HostPlatform};
use fidim_core::preflight::{self, Outcome};
use fidim_core::profile::{self, Profile};
use fidim_core::supervise::{self, Health};
use fidim_core::{export, gguf};

mod models;
mod router_serve;

#[derive(Parser)]
#[command(name = "fidim", version = fidim_core::build_info::LONG, about = "llama.cpp build/config manager")]
struct Cli {
    /// Emit JSON instead of tables.
    #[arg(long, global = true)]
    json: bool,
    #[command(subcommand)]
    command: Cmd,
}

#[derive(Subcommand)]
enum SelfUpdateCmd {
    /// Compare this build with the newest release of Llama FIDIM. Downloads nothing.
    Check,
    /// Get the newest release (or --tag), check its SHA-256, then replace the
    /// installed files and reopen the desktop app. With --source, build a
    /// checkout instead and install what it built.
    Install {
        /// A release tag, e.g. v0.3.0 (default: the newest with a Windows zip).
        #[arg(long)]
        tag: Option<String>,
        /// Build from a checkout of this repository (cargo, then pnpm tauri
        /// build) instead of downloading a release.
        #[arg(long)]
        source: bool,
        /// With --source: the checkout (default: config.fidim_source).
        #[arg(long, value_name = "DIR")]
        source_dir: Option<PathBuf>,
        /// Download or build and verify only; print the staged folder and
        /// replace nothing.
        #[arg(long)]
        stage_only: bool,
        /// Leave the desktop app closed afterwards.
        #[arg(long)]
        no_relaunch: bool,
        /// Install into this folder (default: the folder this fidim.exe runs from).
        #[arg(long, value_name = "DIR")]
        install_dir: Option<PathBuf>,
    },
    /// Replace the installed files from a staged folder. Install starts this
    /// from the staged copy of fidim.exe; not for use by hand.
    #[command(hide = true)]
    Apply {
        #[arg(long)]
        stage: PathBuf,
        #[arg(long)]
        install_dir: PathBuf,
        /// Wait for this process to exit first (the copy that started the update).
        #[arg(long)]
        wait_pid: Option<u32>,
        /// Reopen the desktop app when done.
        #[arg(long)]
        relaunch: bool,
    },
}

#[derive(Subcommand)]
enum RouterCmd {
    /// Show the router config and rendered preset file.
    Show,
    /// Add a profile as a member (its alias becomes the model id).
    Add {
        profile_id: String,
        #[arg(long)]
        load_on_startup: bool,
    },
    /// Remove a member.
    Remove { profile_id: String },
    /// Change router settings.
    Set {
        #[arg(long)]
        port: Option<u16>,
        #[arg(long)]
        models_max: Option<u32>,
        #[arg(long)]
        autoload: Option<bool>,
        /// Build directory, or `newest`.
        #[arg(long)]
        build: Option<String>,
    },
    /// Write the preset file, take the port over, launch, wait for readiness.
    Launch {
        #[arg(long, default_value = "120")]
        ready_timeout: u64,
    },
    /// Restart the router and every model it serves (SGLang: each running
    /// member is relaunched, then the router).
    Restart {
        #[arg(long, default_value = "900")]
        ready_timeout: u64,
    },
    /// Stop the router (and its model instances).
    Stop,
    /// Models the running router knows, with load state.
    Status,
    /// Load a model on the running router.
    Load { model_id: String },
    /// Unload a model from the running router.
    Unload { model_id: String },
    /// One OpenAI-compatible port in front of several SGLang servers, with
    /// a llama-server-shaped live view (/slots, /metrics, /models) for the
    /// Running tab. Routes by the JSON `model` field; runs until killed.
    /// (The Rust port of assets/sglang/model_router.py.)
    Serve {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long, default_value = "1234")]
        port: u16,
        /// A backend: model=http://host:port (repeat for each).
        #[arg(long, value_name = "MODEL=URL")]
        route: Vec<String>,
        /// Another name for a route: alias=model (repeat for each).
        #[arg(long, value_name = "ALIAS=MODEL")]
        alias: Vec<String>,
        /// The route for requests whose model is unknown or missing.
        #[arg(long, value_name = "MODEL")]
        default: String,
        /// Remote pool members (default: ~/.fidim/router-remotes.json when it exists).
        #[arg(long, value_name = "FILE")]
        remotes_file: Option<PathBuf>,
    },
}

#[derive(Subcommand)]
enum Cmd {
    /// Scan configured roots for builds and models.
    Scan,
    /// Enumerate GPUs fresh: stable keys, indices, VRAM, displays.
    Devices {
        #[arg(long)]
        build: Option<String>,
    },
    /// List saved profiles with validation findings.
    Profiles,
    /// List ROCm runtimes (HIP SDK, installed from AMD, LM Studio, manual) a profile can name.
    Runtimes,
    /// ROCm runtimes from AMD: list what is installable, install one, remove one.
    Rocm {
        #[command(subcommand)]
        cmd: RocmCmd,
    },
    /// Put the folder holding this fidim.exe on your user PATH (or take it
    /// off), so `fidim` works in every new terminal.
    Path {
        /// The folder to act on instead (an absolute path; it need not exist).
        #[arg(long, global = true)]
        dir: Option<PathBuf>,
        #[command(subcommand)]
        cmd: PathCmd,
    },
    /// The model author's published sampling defaults (Hugging Face generation_config.json).
    CreatorDefaults { model_path: PathBuf },
    /// Parse one GGUF header and report what the scanner would see (and how long it took).
    Gguf { path: PathBuf },
    /// One-shot live view: phase, progress and throughput of every running server.
    Live,
    /// One OpenAI-compatible port serving every member profile (llama-server router mode).
    Router {
        #[command(subcommand)]
        cmd: RouterCmd,
    },
    /// The SGLang engine: find installs (venvs with sglang importable) or create one.
    Sglang {
        #[command(subcommand)]
        cmd: SglangCmd,
    },
    /// (internal) keep a server's VRAM resident: 1-token request every --interval s until --server-pid exits.
    #[command(hide = true)]
    Keepalive {
        #[arg(long, default_value = "127.0.0.1")]
        host: String,
        #[arg(long)]
        port: u16,
        #[arg(long, default_value = "5")]
        interval: u32,
        #[arg(long)]
        server_pid: u32,
    },
    /// Run the pre-flight sequence for a profile without launching.
    Check { profile_id: String },
    /// Pre-flight then launch a profile; waits for readiness.
    Launch {
        profile_id: String,
        /// Proceed past Block findings (the confirmation that names the risk).
        #[arg(long)]
        override_blocks: bool,
        /// Seconds to wait for /v1/models before declaring failure.
        #[arg(long, default_value = "300")]
        ready_timeout: u64,
    },
    /// Stop a running server by profile id or port.
    Stop { target: String },
    /// Show running servers (re-attaches from state files).
    Status {
        /// Also probe generation with a 1-token completion.
        #[arg(long)]
        deep: bool,
    },
    /// Export a profile as a standalone script.
    Export {
        profile_id: String,
        /// sh, bat or ps1 (default: sh on Linux, bat on Windows).
        #[arg(long)]
        format: Option<String>,
        /// Output path (default: <profile>.<ext> in the current directory).
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Print the log path and last lines for a run.
    Logs {
        target: String,
        #[arg(long, default_value = "40")]
        tail: usize,
    },
    /// Benchmark a running server and store the baseline on its profile.
    Bench {
        profile_id: String,
        /// Concurrent streams (default: the profile's slot count).
        #[arg(long)]
        concurrency: Option<u32>,
        /// Decode length per measured request.
        #[arg(long, default_value = "256")]
        tokens: u32,
        #[arg(long, default_value = "2")]
        warmups: u32,
        /// Skip writing the baseline (measure and print only).
        #[arg(long)]
        no_save: bool,
    },
    /// Check upstream llama.cpp releases; optionally install, promote, roll back.
    /// Never launches a server or loads a model.
    Update {
        /// Download + verify the prebuilt Windows ROCm build (latest, or --tag).
        #[arg(long)]
        install: bool,
        /// Build from source with config.source_build_script instead of prebuilt;
        /// with --remote/--ref, build any git ref (a fork, a pull request, a commit).
        #[arg(long)]
        source: bool,
        /// With --source: the git remote to build from, e.g.
        /// https://github.com/ifm-ai/llama.cpp (runs that repository's code).
        #[arg(long)]
        remote: Option<String>,
        /// With --remote: a branch, a tag, pull/<n>/head, or a full commit (a
        /// name that is both a branch and a tag means the branch; write
        /// refs/tags/<name> for the tag).
        #[arg(long = "ref", value_name = "REF")]
        git_ref: Option<String>,
        /// With --remote: a name for the build (default from the remote and ref,
        /// e.g. "ifm-ai K2Horizon fork").
        #[arg(long)]
        label: Option<String>,
        /// Re-point profiles onto the installed build (default scope: profiles
        /// on the previous newest build; --all for every unpinned profile).
        #[arg(long)]
        promote: bool,
        #[arg(long)]
        all: bool,
        /// Undo the most recent promotion.
        #[arg(long)]
        rollback: bool,
        /// Specific release tag (default: latest).
        #[arg(long)]
        tag: Option<String>,
        /// `upstream` (ggml-org/llama.cpp) or `unsloth` (unslothai/llama.cpp,
        /// the fork that carries the DiffusionGemma runner).
        #[arg(long, default_value = "upstream")]
        channel: String,
        /// GPU target of the Unsloth zip (e.g. gfx120X, gfx1151; default:
        /// config.rocm_family, else guessed from the cards), or of a --remote
        /// build (e.g. gfx1201; default: what hipInfo reports for the cards).
        #[arg(long)]
        gfx: Option<String>,
        /// Unsloth channel: the build with Llama FIDIM's runner patch
        /// (dgpatch5) laid over it, from the overlay published for the
        /// release. Installs beside the plain build as <tag>-unsloth-dgpatch5.
        #[arg(long)]
        overlay: bool,
        /// Like --overlay, from a local overlay instead: the folder
        /// packaging/dg-overlay/scripts/build-local.ps1 writes, or its zip
        /// with fidim-overlay.json beside it.
        #[arg(long, value_name = "PATH")]
        overlay_from: Option<PathBuf>,
        /// With --overlay/--overlay-from: an already downloaded Unsloth zip to
        /// use instead of downloading it; checked the same way.
        #[arg(long, value_name = "ZIP")]
        base_zip: Option<PathBuf>,
    },
    /// Get a model from Hugging Face: search, look at a repo (its files,
    /// what fits the cards, which build loads it), then download it and the
    /// build it needs and create a profile. Never launches a model.
    Models {
        #[command(subcommand)]
        cmd: models::ModelsCmd,
    },
    /// Update Llama FIDIM itself (the CLI, the DiffusionGemma server and the
    /// desktop app) in the folder they run from, from a GitHub release or a
    /// checkout of this repository.
    SelfUpdate {
        #[command(subcommand)]
        cmd: SelfUpdateCmd,
    },
    /// Check the toolchain a source build needs: Visual Studio C++ tools, git,
    /// CMake, Ninja, the HIP SDK, and a test compile for the GPU target.
    Toolchain {
        /// GPU target for the test compile (default: what hipInfo reports).
        #[arg(long)]
        gfx: Option<String>,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    // PATH edits need no config: they work before the first run and with a
    // config that no longer parses.
    if let Cmd::Path { dir, cmd } = &cli.command {
        return cmd_path(dir.as_deref(), cmd, cli.json);
    }
    let cfg = Config::load_or_init().context("loading Llama FIDIM config")?;
    let platform = HostPlatform;
    match cli.command {
        Cmd::Scan => cmd_scan(&cfg, cli.json),
        Cmd::Devices { build } => cmd_devices(&cfg, build.as_deref(), cli.json),
        Cmd::Profiles => cmd_profiles(&cfg, cli.json),
        Cmd::Runtimes => cmd_runtimes(&cfg, cli.json),
        Cmd::Keepalive { host, port, interval, server_pid } => {
            supervise::run_keepalive(&host, port, interval, server_pid);
            Ok(())
        }
        Cmd::Live => cmd_live(&cfg, cli.json),
        Cmd::Router { cmd } => cmd_router(&cfg, cli.json, cmd),
        Cmd::Sglang { cmd } => {
            let mut cfg = cfg.clone();
            cmd_sglang(&mut cfg, cli.json, cmd)
        }
        Cmd::Gguf { path } => {
            let t = std::time::Instant::now();
            let h = gguf::read_header(&path)?;
            let ms = t.elapsed().as_millis();
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&h)?);
            } else {
                println!(
                    "{} ms  {}  arch={} layers={} ctx={} ft={} keys={} sampling(temp={:?} top_k={:?} top_p={:?}) repo={:?}",
                    ms,
                    path.display(),
                    h.architecture.as_deref().unwrap_or("?"),
                    h.block_count.unwrap_or(0),
                    h.context_length.unwrap_or(0),
                    h.file_type.unwrap_or(0),
                    h.metadata.len(),
                    h.sampling_temp,
                    h.sampling_top_k,
                    h.sampling_top_p,
                    h.source_repo
                );
            }
            Ok(())
        }
        Cmd::CreatorDefaults { model_path } => {
            let d = fidim_core::hf::creator_defaults(&cfg, &model_path)?;
            if cli.json {
                println!("{}", serde_json::to_string_pretty(&d)?);
            } else {
                println!("{}  ({}{})", d.repo, if d.from_cache { "cached, " } else { "" }, d.url);
                let f = |v: Option<f64>| v.map(|x| x.to_string()).unwrap_or_else(|| "-".into());
                println!("  temperature {}  top_p {}  top_k {}  min_p {}  repetition_penalty {}",
                    f(d.temperature), f(d.top_p), d.top_k.map(|k| k.to_string()).unwrap_or_else(|| "-".into()),
                    f(d.min_p), f(d.repetition_penalty));
            }
            Ok(())
        }
        Cmd::Check { profile_id } => cmd_check(&cfg, &platform, &profile_id, cli.json),
        Cmd::Launch { profile_id, override_blocks, ready_timeout } => {
            cmd_launch(&cfg, &platform, &profile_id, override_blocks, ready_timeout)
        }
        Cmd::Stop { target } => cmd_stop(&cfg, &target),
        Cmd::Status { deep } => cmd_status(&cfg, deep, cli.json),
        Cmd::Export { profile_id, format, out } => {
            cmd_export(&cfg, &platform, &profile_id, format.as_deref(), out)
        }
        Cmd::Logs { target, tail } => cmd_logs(&cfg, &target, tail),
        Cmd::Bench { profile_id, concurrency, tokens, warmups, no_save } => {
            cmd_bench(&cfg, &platform, &profile_id, concurrency, tokens, warmups, no_save)
        }
        Cmd::Rocm { cmd } => cmd_rocm(&cfg, cli.json, cmd),
        Cmd::Path { .. } => unreachable!("handled before the config loads"),
        Cmd::Update { install, source, remote, git_ref, label, promote, all, rollback, tag, channel, gfx, overlay, overlay_from, base_zip } => {
            if let Some(remote) = remote {
                if !source {
                    bail!("--remote builds from source: add --source");
                }
                if install
                    || promote
                    || all
                    || rollback
                    || tag.is_some()
                    || channel != "upstream"
                    || overlay
                    || overlay_from.is_some()
                    || base_zip.is_some()
                {
                    bail!(
                        "--remote builds one git ref; it does not combine with --install, --promote, --all, \
                         --rollback, --tag, --channel, --overlay, --overlay-from or --base-zip (a git build is never \
                         promoted: pick it in the profile editor)"
                    );
                }
                let git_ref = git_ref.context("--remote needs --ref <branch|pull/N/head|commit>")?;
                return cmd_update_ref(&cfg, cli.json, &remote, &git_ref, label, gfx);
            }
            if git_ref.is_some() || label.is_some() {
                bail!("--ref and --label go with --source --remote <url>");
            }
            let overlay = match overlay_from {
                Some(p) => Some(fidim_core::overlay::OverlaySource::Local(p)),
                None => overlay.then_some(fidim_core::overlay::OverlaySource::Published),
            };
            cmd_update(&cfg, cli.json, install, source, promote, all, rollback, tag, &channel, gfx, overlay, base_zip)
        }
        Cmd::Toolchain { gfx } => cmd_toolchain(&cfg, cli.json, gfx),
        Cmd::SelfUpdate { cmd } => cmd_self_update(&cfg, cli.json, cmd),
        Cmd::Models { cmd } => models::cmd_models(&cfg, cli.json, cmd),
    }
}

/// The GPU target(s) of this machine's discrete cards: hipInfo, else the
/// card names.
fn detect_gpu_targets(cfg: &Config) -> Option<String> {
    fidim_core::wizard::machine_gpu_targets(cfg)
}

fn cmd_self_update(cfg: &Config, json: bool, cmd: SelfUpdateCmd) -> anyhow::Result<()> {
    use fidim_core::selfupdate as su;
    match cmd {
        SelfUpdateCmd::Check => {
            let c = su::check(cfg)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&c)?);
                return Ok(());
            }
            println!("this build : {}  ({})", c.current.long, c.current.install_dir.display());
            match &c.latest {
                Some(l) => println!("newest     : {}  published {}  {}", l.tag, l.published_at.get(..10).unwrap_or(&l.published_at), l.html_url),
                None => println!("newest     : (no release with a Windows zip)"),
            }
            if c.update_available {
                println!("update available: run `fidim self-update install`");
            } else if let Some(n) = &c.note {
                println!("{n}");
            }
            match (&c.source_dir, c.source_ok) {
                (Some(d), true) => println!("checkout   : {}  (`fidim self-update install --source` builds it)", d.display()),
                (Some(d), false) => println!("checkout   : {} is not a checkout of Llama FIDIM", d.display()),
                (None, _) => {}
            }
            for s in &c.staged {
                println!("staged     : {}  {}", s.version, s.dir.display());
            }
            if let Some(h) = c.history.first() {
                println!("last update: {} -> {} ({}){}", h.from, h.to, h.source, if h.ok { "" } else { " FAILED" });
            }
        }
        SelfUpdateCmd::Install { tag, source, source_dir, stage_only, no_relaunch, install_dir } => {
            let current = su::current()?;
            let install_dir = install_dir.unwrap_or_else(|| current.install_dir.clone());
            let mut progress = |line: String| println!("{line}");
            let staged = if source {
                let dir = source_dir
                    .or_else(|| cfg.fidim_source.clone())
                    .context("no checkout to build: pass --source-dir or set config.fidim_source")?;
                su::stage_from_checkout(&dir, &mut progress)?
            } else {
                let rel = match &tag {
                    Some(t) => su::app_release_by_tag(t)?,
                    None => su::latest_app_release()?.context(format!("{} has no release with a Windows zip", su::REPO))?,
                };
                if tag.is_none() && !su::check(cfg)?.update_available {
                    println!("note: {} is not newer than this build ({}); installing it anyway", rel.tag, current.long);
                }
                su::stage_release(&rel, &mut progress)?
            };
            if stage_only {
                if json {
                    println!("{}", serde_json::to_string_pretty(&staged)?);
                } else {
                    println!("staged {} in {}  (nothing replaced)", staged.version, staged.dir.display());
                }
                return Ok(());
            }
            let pid = su::spawn_apply(&staged.dir, &install_dir, Some(std::process::id()), !no_relaunch)?;
            let log = su::updates_dir().join("apply.log");
            if json {
                println!("{}", serde_json::json!({ "staged": staged, "install_dir": install_dir, "updater_pid": pid, "log": log }));
            } else {
                println!(
                    "updater started (pid {pid}); it replaces {} with {} as soon as this process exits{}. Log: {}",
                    install_dir.display(),
                    staged.version,
                    if no_relaunch { "" } else { ", then reopens the desktop app" },
                    log.display()
                );
            }
        }
        SelfUpdateCmd::Apply { stage, install_dir, wait_pid, relaunch } => {
            let mut log = |line: String| {
                println!("{line}");
                su::append_log(&line);
            };
            let r = su::apply(&stage, &install_dir, wait_pid, relaunch, &mut log)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&r)?);
            } else {
                println!("installed {} over {} in {}", r.to, r.from, r.install_dir.display());
            }
        }
    }
    Ok(())
}

fn cmd_toolchain(cfg: &Config, json: bool, gfx: Option<String>) -> anyhow::Result<()> {
    let gfx = match gfx {
        Some(g) => g,
        None => detect_gpu_targets(cfg)
            .and_then(|g| g.split(',').next().map(str::to_string))
            .context("could not tell this machine's GPU target: pass --gfx (e.g. gfx1201)")?,
    };
    let tc = fidim_core::toolchain::detect(cfg);
    let findings = fidim_core::toolchain::doctor_with(&tc, &gfx);
    if json {
        println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "gfx": gfx, "toolchain": tc, "findings": findings }))?);
        return Ok(());
    }
    for f in &findings {
        println!("{}", f.with_fix());
    }
    if findings.iter().any(|f| f.blocks()) {
        bail!("the toolchain cannot build llama.cpp for {gfx} yet (see the fixes above)");
    }
    println!("\nready to build llama.cpp from source for {gfx} (`fidim update --source --remote <url> --ref <ref>`).");
    Ok(())
}

/// `fidim update --source --remote <url> --ref <ref>`: pin the ref to a
/// commit, then compile it into its own build directory. Nothing is
/// promoted or launched.
fn cmd_update_ref(
    cfg: &Config,
    json: bool,
    remote: &str,
    git_ref: &str,
    label: Option<String>,
    gfx: Option<String>,
) -> anyhow::Result<()> {
    use fidim_core::update::{self, SourceRef};
    use std::sync::atomic::AtomicBool;

    let remote = remote.trim().trim_end_matches('/').to_string();
    // The full ref name (refs/heads/..., refs/tags/...), so the build
    // fetches exactly what was pinned.
    let (git_ref, sha) = update::pin_ref(&remote, git_ref.trim())?;
    let label = label.map(|l| l.trim().to_string()).filter(|l| !l.is_empty());
    let src = SourceRef {
        label: label.unwrap_or_else(|| SourceRef::default_label(&remote, &git_ref)),
        remote_url: remote,
        git_ref,
        sha,
    };
    src.validate()?;
    let gpus = match gfx {
        Some(g) => g,
        None => detect_gpu_targets(cfg).context("could not tell this machine's GPU target: pass --gfx (e.g. gfx1201)")?,
    };
    let gpus = update::normalize_gpu_targets(&gpus)?;
    let dir = update::source_install_dir(cfg, &src)?;
    if !json {
        println!("building       : {}", src.git_source().display());
        println!("from           : {} {} @ {}", src.remote_url, src.git_ref, src.sha);
        println!("gpu targets    : {gpus}");
        println!("install dir    : {}", dir.display());
        println!("this compiles and later runs code from {}; nothing is launched here.", src.remote_url);
    }
    let cancel = AtomicBool::new(false);
    let mut last_step = String::new();
    let mut last_done = 0u32;
    let mut progress = |p: update::BuildProgress| {
        if json {
            return;
        }
        if p.step != last_step {
            last_step = p.step.clone();
            println!("== {}", p.step);
        }
        match (p.done, p.total) {
            // Ninja prints one line per edge: show every 5%.
            (Some(d), Some(t)) => {
                if d == t || d < last_done || (d - last_done) * 20 >= t {
                    last_done = d;
                    println!("  [{d}/{t}] {}%", d * 100 / t);
                }
            }
            // The compilers' own warnings run to thousands of lines; a
            // failure's last lines come back in the error anyway.
            _ if p.step == "build" && !(p.line.contains("error") || p.line.contains("FAILED")) => {}
            _ => println!("  {}", p.line),
        }
    };
    let started = std::time::Instant::now();
    let r = update::build_from_ref(cfg, &src, &gpus, &mut progress, &cancel)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&r)?);
        return Ok(());
    }
    let v = &r.verify;
    println!(
        "{} {} at {} in {:.1} min — binary reports {}; HIP {}",
        if r.skipped_existing { "already built:" } else { "built" },
        r.tag,
        r.dir.display(),
        started.elapsed().as_secs_f64() / 60.0,
        v.version.as_deref().unwrap_or("?"),
        if v.hip_ok { "OK" } else { "NOT LOADED" }
    );
    for d in &v.devices {
        println!("    {}{}  {}  {} MiB", d.backend, d.index, d.name, d.total_mib);
    }
    if !v.detail.is_empty() {
        println!("    {}", v.detail.trim().replace('\n', "\n    "));
    }
    println!("never promoted automatically: pick it for a profile in the editor (its --version build number is the ref's own count, not an upstream release).");
    Ok(())
}

// -------------------------------------------------------------- runtimes ----

#[derive(Subcommand, Debug)]
enum RocmCmd {
    /// Versions installable from AMD's release and nightly channels, newest first.
    List {
        /// GPU family for nightlies (default: config.rocm_family, else gfx120X-all).
        #[arg(long)]
        family: Option<String>,
    },
    /// Download and unpack a version into <install root>\rocm\<version>.
    Install {
        version: String,
        #[arg(long)]
        family: Option<String>,
    },
    /// Delete an installed version (never the default).
    Remove { version: String },
}

fn cmd_rocm(cfg: &Config, json: bool, cmd: RocmCmd) -> anyhow::Result<()> {
    use fidim_core::rocm;
    let fam = |f: Option<String>| f.or_else(|| cfg.rocm_family.clone()).unwrap_or_else(|| "gfx120X-all".to_string());
    match cmd {
        RocmCmd::List { family } => {
            let family = fam(family);
            let (list, problems) = rocm::available(&family)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "family": family, "runtimes": list, "problems": problems }))?);
                return Ok(());
            }
            let installed: Vec<String> = rocm::installed(cfg).into_iter().map(|(_, m)| m.version).collect();
            println!("{:<22} {:<8} {}", "VERSION", "CHANNEL", "STATE");
            for a in &list {
                println!("{:<22} {:<8} {}", a.version, a.channel, if installed.contains(&a.version) { "installed" } else { "" });
            }
            for p in problems {
                eprintln!("note: {p}");
            }
            println!("\nnightlies are for family {family}; `fidim rocm install <version>` puts one under {}", rocm::runtimes_root(cfg).display());
        }
        RocmCmd::Install { version, family } => {
            let (list, _) = rocm::available(&fam(family))?;
            let a = list
                .into_iter()
                .find(|a| a.version == version)
                .ok_or_else(|| anyhow::anyhow!("ROCm {version} is not on either channel; see `fidim rocm list`"))?;
            let mut progress = |line: String| println!("{line}");
            let dir = rocm::install(cfg, &a, &mut progress)?;
            println!("installed {} -> select it as runtime `rocm-{}`", dir.display(), a.version);
        }
        RocmCmd::Remove { version } => {
            rocm::remove(cfg, &version)?;
            println!("removed ROCm {version}");
        }
    }
    Ok(())
}

fn cmd_runtimes(cfg: &Config, json: bool) -> anyhow::Result<()> {
    let all = fidim_core::runtime::discover(cfg);
    if json {
        println!("{}", serde_json::to_string_pretty(&all)?);
        return Ok(());
    }
    println!("{:<34} {:<9} {:<9} {:<5} {}", "NAME", "SOURCE", "VERSION", "OK", "DIRS");
    for r in &all {
        println!(
            "{:<34} {:<9} {:<9} {:<5} {}{}",
            r.name,
            r.source,
            r.version.as_deref().unwrap_or("-"),
            if r.available { "yes" } else { "NO" },
            r.dirs.iter().map(|d| d.display().to_string()).collect::<Vec<_>>().join(" ; "),
            if r.is_default { "   <- default" } else { "" }
        );
    }
    println!("\nselect per profile with \"rocm_runtime\": \"<name>\"; change the default with config.default_runtime.");
    Ok(())
}

// ------------------------------------------------------------------ path ----

#[derive(Subcommand, Debug)]
enum PathCmd {
    /// Add this folder to the end of the user PATH.
    Add,
    /// Take this folder off the user PATH.
    Remove,
    /// Whether this folder is on PATH, and which other fidim.exe a terminal could find.
    Status,
}

/// `fidim path`: the folder is the one holding the running fidim.exe, so an
/// installed copy puts its own folder on PATH. `--dir` names another one;
/// install.ps1 uses it to take a retired install folder off PATH.
fn cmd_path(dir: Option<&std::path::Path>, cmd: &PathCmd, json: bool) -> anyhow::Result<()> {
    use fidim_core::user_path::{self, Change};
    let dir = match dir {
        Some(d) if d.is_absolute() => d.to_path_buf(),
        Some(d) => bail!("--dir needs an absolute path, not {}", d.display()),
        None => user_path::this_dir()?,
    };
    let change = match cmd {
        PathCmd::Status => None,
        PathCmd::Add => Some(user_path::add(&dir)?),
        PathCmd::Remove => Some(user_path::remove(&dir)?),
    };
    let notified = change.is_some_and(Change::changed) && user_path::notify_changed();
    let status = user_path::status(&dir)?;
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({ "change": change, "notified": notified, "status": status }))?
        );
        return Ok(());
    }
    match change {
        Some(Change::Added) => println!("added {} to the user PATH", dir.display()),
        Some(Change::AlreadyThere) => println!("{} is already on the user PATH", dir.display()),
        Some(Change::Removed(n)) => {
            println!("removed {} from the user PATH{}", dir.display(), if n > 1 { format!(" ({n} entries)") } else { String::new() })
        }
        Some(Change::NotThere) => println!("{} is not on the user PATH; nothing to remove", dir.display()),
        None => {}
    }
    if change.is_some_and(Change::changed) {
        if notified {
            println!("  new terminals see the change; terminals already open keep their old PATH");
        } else {
            println!("  running programs were not told (the broadcast failed); sign out and back in to pick it up");
        }
    }
    if change.is_none() {
        let yes_no = |b: bool| if b { "yes" } else { "no" };
        println!("folder      {}", status.dir.display());
        println!("user PATH   {:<4} ({}, {} of {} characters)", yes_no(status.user), user_path::USER_PATH_KEY, status.user_chars, user_path::MAX_CHARS);
        println!("system PATH {}", yes_no(status.system));
        println!(
            "this shell  {}{}",
            yes_no(status.this_shell),
            if status.this_shell != (status.user || status.system) { "   (a new terminal differs)" } else { "" }
        );
    }
    if status.system && matches!(change, Some(Change::Removed(_) | Change::NotThere)) {
        println!("  note: the system PATH also lists it; only an administrator can change that one");
    }
    for o in &status.others {
        println!(
            "  {} {} ({} PATH) also holds fidim.exe{}",
            if o.first { "!!" } else { "  " },
            o.dir.display(),
            o.from,
            if o.first { " and is found first: `fidim` in a new terminal runs that copy" } else { "" }
        );
    }
    Ok(())
}

// ---------------------------------------------------------------- update ----

#[allow(clippy::too_many_arguments)]
fn cmd_update(
    cfg: &Config,
    json: bool,
    install: bool,
    source: bool,
    promote: bool,
    all: bool,
    rollback: bool,
    tag: Option<String>,
    channel: &str,
    gfx: Option<String>,
    overlay: Option<fidim_core::overlay::OverlaySource>,
    base_zip: Option<PathBuf>,
) -> anyhow::Result<()> {
    use fidim_core::update::{self, PromoteScope};

    match channel {
        "upstream" | "unsloth" => {}
        other => bail!("unknown --channel `{other}`: use upstream or unsloth"),
    }
    if gfx.is_some() && channel != "unsloth" {
        bail!("--gfx picks the GPU target of an Unsloth build; add --channel unsloth");
    }
    if overlay.is_some() && channel != "unsloth" {
        bail!("--overlay and --overlay-from lay the runner patch over an Unsloth build; add --channel unsloth");
    }
    if base_zip.is_some() && overlay.is_none() {
        bail!("--base-zip goes with --overlay or --overlay-from");
    }
    // Rollback undoes the last promotion batch whichever channel made it.
    if rollback {
        let r = update::rollback(cfg)?;
        if json {
            println!("{}", serde_json::to_string_pretty(&r)?);
        } else {
            println!("rolled back promotion from {}", r.batch_at_unix);
            for e in &r.restored {
                println!("  {:<20} -> {} ({})", e.profile_id, e.from.path.display(), e.from.version.as_deref().unwrap_or("?"));
            }
            for (id, why) in &r.skipped {
                println!("  {id:<20} skipped: {why}");
            }
        }
        return Ok(());
    }
    if channel == "unsloth" {
        let o = UnslothOverlay { source: overlay, base_zip };
        return cmd_update_unsloth(cfg, json, install, source, promote, all, tag.as_deref(), gfx.as_deref(), o);
    }

    let builds = discovery::scan_builds(&cfg.build_roots_effective(), cfg.rocm_bin.as_deref());
    let check = match &tag {
        Some(t) => update::check_against(cfg, &builds, update::release_by_tag(t)?)?,
        None => update::check(cfg)?,
    };
    let release = check.latest.clone();
    let previous = check.newest_installed.clone();
    if !json {
        println!("upstream latest : {} ({})", check.latest.tag, check.latest.published_at);
        match &previous {
            Some(n) => println!(
                "newest installed: {} at {}{}",
                n.version,
                n.path.display(),
                check.behind.map(|b| format!("  [{b} releases behind]")).unwrap_or_default()
            ),
            None => println!("newest installed: none"),
        }
        println!("install dir     : {}{}", check.install_dir.display(), if check.already_installed { "  [present]" } else { "" });
        if !check.changes.is_empty() {
            println!("what changed{}:", if check.changes_complete { "" } else { " (newest 100 only)" });
            for c in &check.changes {
                println!("  {:<8} {}  {}", c.tag, c.published_at.get(..10).unwrap_or(""), c.title);
            }
        }
        if let Some(e) = &check.asset_error {
            println!("prebuilt        : unavailable — {e}");
        }
    }
    if !install && !promote {
        if json {
            println!("{}", serde_json::to_string_pretty(&check)?);
        } else if !check.update_available {
            println!("up to date.");
        } else {
            println!("run with --install to fetch it (add --source to compile instead).");
        }
        return Ok(());
    }

    let mut progress = |line: String| {
        if !json {
            println!("  {line}");
        }
    };
    let report = if install {
        let r = if source {
            update::build_from_source(cfg, &release.tag, &mut progress)?
        } else {
            update::install_prebuilt(cfg, &release, &mut progress)?
        };
        if !json {
            let v = &r.verify;
            println!(
                "installed {} ({}) at {} — binary reports {}; HIP {}",
                r.tag,
                r.source,
                r.dir.display(),
                v.version.as_deref().unwrap_or("?"),
                if v.hip_ok { "OK" } else { "NOT LOADED" }
            );
            for d in &v.devices {
                println!("    {}{}  {}  {} MiB", d.backend, d.index, d.name, d.total_mib);
            }
            if !v.detail.is_empty() {
                println!("    {}", v.detail.trim().replace('\n', "\n    "));
            }
        }
        Some(r)
    } else {
        None
    };

    if promote {
        let (to_dir, to_version) = match &report {
            Some(r) => (r.dir.clone(), r.verify.version.clone()),
            None => {
                // --promote without --install: promote onto the newest
                // installed build (already verified by the scan).
                let n = update::newest_installed(&builds).context("no installed build to promote onto")?;
                (n.path.clone(), Some(n.version.clone()))
            }
        };
        if let Some(r) = &report {
            if !r.verify.hip_ok {
                bail!("refusing to promote onto {}: the HIP backend did not load (see detail above)", r.dir.display());
            }
        }
        let scope = if all {
            PromoteScope::All
        } else {
            match &previous {
                Some(p) if !fidim_core::update::version_number(&p.version).is_none() => {
                    PromoteScope::FromBuild(p.path.clone())
                }
                _ => PromoteScope::All,
            }
        };
        let r = update::promote(cfg, &to_dir, to_version, scope)?;
        print_promote(json, &r, &to_dir)?;
    } else if json {
        if let Some(r) = &report {
            println!("{}", serde_json::to_string_pretty(r)?);
        }
    }
    Ok(())
}

fn print_promote(json: bool, r: &fidim_core::update::PromoteReport, to_dir: &std::path::Path) -> anyhow::Result<()> {
    if json {
        println!("{}", serde_json::to_string_pretty(r)?);
        return Ok(());
    }
    println!("promoted {} profile(s) onto {}:", r.batch.entries.len(), to_dir.display());
    for e in &r.batch.entries {
        println!("  {:<20} {} -> {}", e.profile_id, e.from.version.as_deref().unwrap_or("?"), e.to.version.as_deref().unwrap_or("?"));
    }
    for (id, why) in &r.skipped {
        println!("  {id:<20} skipped: {why}");
    }
    println!("nothing was launched — bench a profile when the GPUs are free; `fidim update --rollback` undoes this.");
    Ok(())
}

/// The line `fidim update --channel unsloth` ends a check with (no
/// --install, no --promote): what would work next. `--install` is suggested
/// for the published overlay only when one is published.
fn unsloth_next_step(c: &fidim_core::update::UnslothCheck, overlay: Option<&fidim_core::overlay::OverlaySource>) -> String {
    use fidim_core::overlay::OverlaySource;
    let installed = if overlay.is_some() { c.overlay_installed } else { c.already_installed };
    if installed {
        return "installed. --promote moves diffusion profiles onto it.".into();
    }
    match overlay {
        Some(OverlaySource::Published) if !c.overlay_available => {
            let patch = &c.overlay_patch;
            match &c.overlay_error {
                Some(e) => format!(
                    "the {patch} overlay for {} is unavailable ({e}); --overlay-from <folder> installs one built locally.",
                    c.latest.tag
                ),
                None => format!(
                    "no {patch} overlay is published for {} in {}: build one with packaging/dg-overlay and pass \
                     --overlay-from <folder>, or pick a --tag that has one.",
                    c.latest.tag, c.overlay_repo
                ),
            }
        }
        Some(_) => "run with --install to fetch it and lay the runner patch over it.".into(),
        None => format!(
            "run with --install to fetch it (--gfx picks another GPU target{}).",
            if c.overlay_available { ", --overlay adds the runner patch" } else { "" }
        ),
    }
}

/// What `--overlay`, `--overlay-from` and `--base-zip` asked for.
struct UnslothOverlay {
    source: Option<fidim_core::overlay::OverlaySource>,
    base_zip: Option<PathBuf>,
}

/// `fidim update --channel unsloth`: unslothai/llama.cpp's prebuilt Windows
/// ROCm zip, the build that carries the DiffusionGemma runner, optionally
/// with Llama FIDIM's runner patch laid over it (`--overlay`). Installed
/// side by side like upstream builds; its promotion considers every profile
/// and moves only diffusion ones (`update::promote_skip_reason`).
#[allow(clippy::too_many_arguments)]
fn cmd_update_unsloth(
    cfg: &Config,
    json: bool,
    install: bool,
    source: bool,
    promote: bool,
    all: bool,
    tag: Option<&str>,
    gfx: Option<&str>,
    overlay: UnslothOverlay,
) -> anyhow::Result<()> {
    use fidim_core::overlay::{self as ov, OverlaySource};
    use fidim_core::update::{self, PromoteScope};

    if source {
        bail!("--source compiles upstream from a checkout; the Unsloth channel installs its prebuilt zip only");
    }
    if all {
        bail!("--all does not apply to --channel unsloth: its promotion already looks at every profile and moves only diffusion ones");
    }
    let names: Vec<String> = HostPlatform.video_adapters().unwrap_or_default().into_iter().map(|a| a.name).collect();
    let c = update::check_unsloth(cfg, &names, gfx, tag)?;
    let patched = overlay.source.is_some();
    if !json {
        println!("unsloth latest  : {} ({})", c.latest.tag, c.latest.published_at);
        println!("upstream base   : {}", c.upstream_tag.as_deref().unwrap_or("?"));
        let others = if c.gfx_available.is_empty() { String::new() } else { format!("  (release has {})", c.gfx_available.join(", ")) };
        println!("gpu target      : {}{others}", c.gfx);
        match (&c.asset, &c.asset_error) {
            (Some(a), _) => {
                // `sha256:` plus 12 hex digits is enough to compare by eye.
                let digest = a.digest.as_deref().map(|d| format!("{}…", d.get(..19).unwrap_or(d)));
                println!(
                    "asset           : {} ({} MB, {})",
                    a.name,
                    a.size >> 20,
                    digest.as_deref().unwrap_or("no digest published")
                );
            }
            (None, Some(e)) => println!("asset           : unavailable — {e}"),
            (None, None) => {}
        }
        println!("install dir     : {}{}", c.install_dir.display(), if c.already_installed { "  [present]" } else { "" });
        match (&c.overlay_asset, &c.overlay_error) {
            (Some(a), _) => println!("runner patch    : {} published in {} ({}, {} MB)", c.overlay_patch, c.overlay_repo, a.name, a.size >> 20),
            (None, Some(e)) => println!("runner patch    : {} unavailable — {e}", c.overlay_patch),
            (None, None) => println!("runner patch    : {} not published for this release in {}", c.overlay_patch, c.overlay_repo),
        }
        if let Some(OverlaySource::Local(p)) = &overlay.source {
            println!("overlay from    : {}", p.display());
        }
        println!(
            "patched dir     : {}{}",
            c.overlay_install_dir.display(),
            if c.overlay_installed { "  [present]" } else { "" }
        );
        if c.installed.is_empty() {
            println!("installed       : none");
        }
        for i in &c.installed {
            let patch = i.patch.as_deref().map(|n| format!("  [patch: {n}]")).unwrap_or_default();
            println!("installed       : {} ({}) at {}{patch}", i.tag, i.version, i.path.display());
        }
    }
    // The build this command acts on: the plain one, or the patched one.
    let (target_dir, target_installed) =
        if patched { (&c.overlay_install_dir, c.overlay_installed) } else { (&c.install_dir, c.already_installed) };
    if !install && !promote {
        if json {
            println!("{}", serde_json::to_string_pretty(&c)?);
        } else {
            println!("{}", unsloth_next_step(&c, overlay.source.as_ref()));
        }
        return Ok(());
    }

    let mut progress = |line: String| {
        if !json {
            println!("  {line}");
        }
    };
    let report = if install {
        let r = match &overlay.source {
            Some(src) => ov::install_unsloth_overlay(cfg, &c.latest, &c.gfx, src, overlay.base_zip.as_deref(), &mut progress)?,
            None => update::install_unsloth(cfg, &c.latest, &c.gfx, &mut progress)?,
        };
        if !json {
            let v = &r.verify;
            println!(
                "installed {}{} at {} — bundled llama-server reports {}; HIP {}; runner {}",
                r.tag,
                if patched { format!(" with {}", c.overlay_patch) } else { String::new() },
                r.dir.display(),
                v.version.as_deref().unwrap_or("?"),
                if v.hip_ok { "OK" } else { "NOT LOADED" },
                if v.runner_present { "present" } else { "MISSING" }
            );
            for d in &v.devices {
                println!("    {}{}  {}  {} MiB", d.backend, d.index, d.name, d.total_mib);
            }
            if !v.detail.is_empty() {
                println!("    {}", v.detail.trim().replace('\n', "\n    "));
            }
        }
        Some(r)
    } else {
        None
    };

    if promote {
        let (dir, verify) = match &report {
            Some(r) => (r.dir.clone(), r.verify.clone()),
            None if target_installed => {
                if !json {
                    println!("verifying {} (--version and --list-devices, no model load)", target_dir.display());
                }
                let v = if patched { ov::verify_overlay(target_dir) } else { update::verify_unsloth(target_dir) };
                (target_dir.clone(), v)
            }
            None => bail!("{}{} is not installed; add --install", c.latest.tag, if patched { " with the runner patch" } else { "" }),
        };
        if !verify.hip_ok {
            bail!("refusing to promote onto {}: the bundled HIP backend did not load\n{}", dir.display(), verify.detail.trim());
        }
        if !verify.runner_present {
            bail!("refusing to promote onto {}: it has no DiffusionGemma runner", dir.display());
        }
        let r = update::promote(cfg, &dir, verify.version.clone(), PromoteScope::All)?;
        print_promote(json, &r, &dir)?;
    } else if json {
        if let Some(r) = &report {
            println!("{}", serde_json::to_string_pretty(r)?);
        }
    }
    Ok(())
}

// ------------------------------------------------------------------ scan ----

fn cmd_scan(cfg: &Config, json: bool) -> anyhow::Result<()> {
    let builds = discovery::scan_builds(&cfg.build_roots_effective(), cfg.rocm_bin.as_deref());
    let models = discovery::scan_models(&cfg.model_roots);
    if json {
        println!(
            "{}",
            serde_json::to_string_pretty(&serde_json::json!({"builds": builds, "models": models}))?
        );
        return Ok(());
    }
    println!("BUILDS ({})", builds.len());
    for b in &builds {
        let ver = b.version.as_deref().unwrap_or("?");
        let commit = b.commit.as_deref().unwrap_or("-");
        let err = b
            .version_error
            .as_deref()
            .map(|e| format!("  [BROKEN: {e}]"))
            .unwrap_or_default();
        let channel = match (b.channel, &b.git) {
            (discovery::Channel::Upstream, _) => String::new(),
            (discovery::Channel::Git, Some(g)) => format!("  [git: {}]", g.display()),
            (c, _) => format!("  [{}]", c.as_str()),
        };
        let dg = if b.runner_exe.is_some() { " +dg" } else { "" };
        let patch = b
            .patch
            .as_ref()
            .map(|p| format!("  [patch: {}]", p.label()))
            .unwrap_or_default();
        println!("  {:<22} {:<7} {:<11} {}{channel}{dg}{patch}{err}", b.tag, ver, commit, b.path.display());
    }
    println!("\nMODELS ({})", models.len());
    for m in &models {
        let gb = m.file_size as f64 / (1024.0 * 1024.0 * 1024.0);
        let (arch, quant, layers) = match &m.header {
            Some(h) => (
                h.architecture.clone().unwrap_or_else(|| "?".into()),
                h.file_type.map(gguf::file_type_name).unwrap_or_else(|| "?".into()),
                h.block_count.map(|b| b.to_string()).unwrap_or_else(|| "?".into()),
            ),
            None => match &m.hf {
                Some(hf) => (
                    hf.architecture.clone().or_else(|| hf.model_type.clone()).unwrap_or_else(|| "safetensors".into()),
                    hf.quantization.clone().or_else(|| hf.torch_dtype.clone()).unwrap_or_else(|| "?".into()),
                    hf.num_layers.map(|b| b.to_string()).unwrap_or_else(|| "?".into()),
                ),
                None => ("PARSE-ERROR".into(), "-".into(), "-".into()),
            },
        };
        let extras = format!(
            "{}{}{}",
            if m.engine.is_diffusion() { " dg" } else { "" },
            if m.mmproj_candidates.is_empty() { "" } else { " +mmproj" },
            if m.draft_candidates.is_empty() { "" } else { " +draft" },
        );
        println!("  {:>7.2} GB  {:<10} {:<8} {:>3}L{}  {}", gb, arch, quant, layers, extras,
            m.path.display());
        if let Some(e) = &m.header_error {
            println!("           [header error: {e}]");
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- devices ----

fn cmd_devices(cfg: &Config, build_tag: Option<&str>, json: bool) -> anyhow::Result<()> {
    let platform = HostPlatform;
    let builds = discovery::scan_builds(&cfg.build_roots_effective(), cfg.rocm_bin.as_deref());
    let devices = if builds.is_empty() && build_tag.is_none() {
        // No llama.cpp build (Linux serving SGLang): the OS adapters are the device list.
        fidim_core::devices::from_adapters(&platform.video_adapters()?, &cfg.integrated_name_patterns)
    } else {
        let build = pick_build(&builds, build_tag)?;
        launch::enumerate_devices(cfg, &build.server_exe, &platform)?
    };
    if json {
        println!("{}", serde_json::to_string_pretty(&devices)?);
        return Ok(());
    }
    // Occupancy from run states.
    let runs = supervise::reattach(&cfg.runs_dir);
    println!(
        "{:<4} {:<26} {:<44} {:>9} {:>9}  {:<9} {:<16} {:<16} {}",
        "IDX", "NAME", "STABLE KEY", "TOTAL", "FREE", "CLASS", "DISPLAY", "DRIVER", "OCCUPIED BY"
    );
    for d in &devices {
        let class = if d.integrated { "iGPU" } else { "discrete" };
        let display = d
            .display
            .as_ref()
            .map(|m| format!("{}x{}@{}", m.width, m.height, m.refresh_hz))
            .unwrap_or_else(|| "-".into());
        let occupied: Vec<&str> = runs
            .iter()
            .filter(|r| r.alive && r.state.device_keys.contains(&d.stable_key))
            .map(|r| r.state.profile_id.as_str())
            .collect();
        let assumed = if d.correlation_assumed { "~" } else { " " };
        println!(
            "{}{:<3} {:<26} {:<44} {:>7}MB {:>7}MB  {:<9} {:<16} {:<16} {}",
            assumed,
            format!("{}{}", d.backend, d.hip_index),
            d.name,
            d.stable_key,
            d.total_mib,
            d.free_mib,
            class,
            display,
            d.driver_version.as_deref().unwrap_or("-"),
            if occupied.is_empty() { "-".into() } else { occupied.join(",") },
        );
    }
    println!("\n~ = identical-name correlation by bus order (verified at launch by residency check)");
    Ok(())
}

fn pick_build<'b>(builds: &'b [Build], tag: Option<&str>) -> anyhow::Result<&'b Build> {
    if builds.is_empty() {
        bail!("no builds found under configured build_roots");
    }
    match tag {
        Some(t) => builds
            .iter()
            .find(|b| b.tag == t)
            .with_context(|| format!("no build tagged {t}")),
        // Newest by release number: a string compare ranks b9817 above b10771.
        // Upstream first: a fork build reports a higher upstream number and
        // enumerates under its own bundled runtime.
        None => {
            let newest = move |upstream_only: bool| {
                builds
                    .iter()
                    .filter(|b| !upstream_only || b.channel == discovery::Channel::Upstream)
                    .filter(|b| b.version.is_some())
                    .max_by_key(|b| b.version.as_deref().and_then(fidim_core::update::version_number).unwrap_or(0))
            };
            Ok(newest(true).or_else(|| newest(false)).unwrap_or(&builds[0]))
        }
    }
}

// --------------------------------------------------------------- profiles ----

fn cmd_profiles(cfg: &Config, json: bool) -> anyhow::Result<()> {
    let profiles = Profile::load_all(&cfg.profile_dir)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&profiles)?);
        return Ok(());
    }
    if profiles.is_empty() {
        println!(
            "no profiles in {} — `fidim seed` writes starters from the existing batch files",
            cfg.profile_dir.display()
        );
        return Ok(());
    }
    for p in &profiles {
        let findings = profile::validate(p);
        let devs = p.devices.len();
        let split = match (devs, p.split_mode) {
            (n, Some(m)) if n > 1 => format!(" split={m:?}"),
            _ => String::new(),
        };
        println!(
            "{:<16} port {:<6} alias {:<18} {} device(s){split}  [{}]",
            p.id,
            p.server.port,
            p.server.alias,
            devs,
            p.build.version.as_deref().unwrap_or("?")
        );
        for f in findings {
            println!("    {:?}: {} ({})", f.severity, f.message, f.code);
        }
    }
    Ok(())
}

fn load_profile(cfg: &Config, id: &str) -> anyhow::Result<Profile> {
    let path = cfg.profile_dir.join(format!("{id}.json"));
    Profile::load(&path).with_context(|| format!("loading profile {id} from {}", path.display()))
}

// ------------------------------------------------------------------ check ----

fn print_results(results: &[preflight::CheckResult]) {
    for r in results {
        let (tag, msg) = match &r.outcome {
            Outcome::Pass => ("PASS ", String::new()),
            Outcome::Note(m) => ("NOTE ", m.clone()),
            Outcome::Warn(m) => ("WARN ", m.clone()),
            Outcome::Block(m) => ("BLOCK", m.clone()),
        };
        println!("  [{tag}] {:>2}. {}", r.spec_number, r.title);
        if !msg.is_empty() {
            for line in textwrap(&msg, 96) {
                println!("           {line}");
            }
        }
    }
}

fn textwrap(text: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut current = String::new();
    for word in text.split_whitespace() {
        if !current.is_empty() && current.len() + word.len() + 1 > width {
            lines.push(std::mem::take(&mut current));
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(word);
    }
    if !current.is_empty() {
        lines.push(current);
    }
    lines
}

fn prepare(
    cfg: &Config,
    platform: &dyn Platform,
    profile_id: &str,
) -> anyhow::Result<(Profile, launch::PreparedLaunch)> {
    let profile = load_profile(cfg, profile_id)?;
    let findings = profile::validate(&profile);
    for f in &findings {
        println!("  [{:?}] {} ({})", f.severity, f.message, f.code);
    }
    if findings.iter().any(|f| f.severity == profile::Severity::Error) {
        bail!("profile {profile_id} has validation errors — fix the profile JSON first");
    }
    let running_aliases: Vec<String> = supervise::reattach(&cfg.runs_dir)
        .into_iter()
        .filter(|r| r.alive)
        .map(|r| r.state.alias)
        .collect();
    let prepared = launch::prepare(cfg, &profile, platform, running_aliases)?;
    Ok((profile, prepared))
}

fn cmd_check(
    cfg: &Config,
    platform: &dyn Platform,
    profile_id: &str,
    json: bool,
) -> anyhow::Result<()> {
    let sg_profile = load_profile(cfg, profile_id)?;
    if sg_profile.engine.is_sglang() {
        let devices = fidim_core::sglang::devices_now(cfg, platform)?;
        let devs = fidim_core::sglang::resolve_devices(&sg_profile, &devices);
        let results = fidim_core::sglang::preflight(cfg, &sg_profile, devs.as_deref(), platform, &fidim_core::sglang::running_aliases(cfg));
        if json {
            println!("{}", serde_json::to_string_pretty(&results)?);
        } else {
            print_results(&results);
            if let Some(d) = &devs {
                println!("\n  {}", fidim_core::sglang::compose(cfg, &sg_profile, d, &cfg.runs_dir)?.command_line());
            }
        }
        return Ok(());
    }
    let (_, prepared) = prepare(cfg, platform, profile_id)?;
    let results = preflight::run_all(&prepared.context);
    if json {
        println!("{}", serde_json::to_string_pretty(&results)?);
        return Ok(());
    }
    println!("pre-flight for {profile_id}:");
    print_results(&results);
    if let Some(est) = &prepared.context.estimate {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        println!("\n  VRAM estimate: {:.2} GiB total", est.total_bytes as f64 / GIB);
        for d in &est.per_device {
            let free = prepared
                .context
                .resolved
                .iter()
                .find(|r| r.device.stable_key == d.key)
                .map(|r| r.device.free_mib as f64 / 1024.0);
            println!(
                "    {}: {:.2} GiB = weights {:.2} + kv {:.2} + compute {:.2} + overhead {:.2}{}",
                d.key.rsplit(':').next().unwrap_or(&d.key),
                d.total_bytes as f64 / GIB,
                d.weights_bytes as f64 / GIB,
                d.kv_bytes as f64 / GIB,
                d.compute_bytes as f64 / GIB,
                d.overhead_bytes as f64 / GIB,
                free.map(|f| format!("  (free {f:.2} GiB, {:.0}%)", 100.0 * d.total_bytes as f64 / GIB / f)).unwrap_or_default()
            );
        }
        println!("\n  estimate assumptions:");
        for a in &est.assumptions {
            println!("    - {a}");
        }
    }
    println!("\n  command: {}", prepared.plan.command_line());
    println!(
        "  env: {}",
        prepared
            .plan
            .env
            .iter()
            .map(|(k, v)| format!("{k}={v}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    if preflight::any_block(&results) {
        println!("\nBLOCKED — fix the findings above, or launch with --override-blocks to accept the named risks");
    }
    Ok(())
}

// ----------------------------------------------------------------- launch ----

fn cmd_launch(
    cfg: &Config,
    platform: &dyn Platform,
    profile_id: &str,
    override_blocks: bool,
    ready_timeout: u64,
) -> anyhow::Result<()> {
    if load_profile(cfg, profile_id)?.engine.is_sglang() {
        let profile = load_profile(cfg, profile_id)?;
        let findings = profile::validate(&profile);
        for f in &findings {
            println!("  [{:?}] {} ({})", f.severity, f.message, f.code);
        }
        if findings.iter().any(|f| f.severity == profile::Severity::Error) {
            bail!("profile {profile_id} has validation errors — fix the profile JSON first");
        }
        let r = fidim_core::sglang::launch(cfg, &profile, platform, override_blocks, Duration::from_secs(ready_timeout))?;
        print_results(&r.results);
        if let Some(x) = &r.replaced {
            println!("replaced {x} on port {}", profile.server.port);
        }
        println!("launched {} (pid {}, port {}) — ready\n  {}", profile.id, r.state.pid, r.state.port, r.plan.command_line());
        return Ok(());
    }
    let (mut profile, prepared) = prepare(cfg, platform, profile_id)?;
    let results = preflight::run_all(&prepared.context);
    print_results(&results);
    if preflight::any_block(&results) {
        if !override_blocks {
            bail!("pre-flight blocked launch; rerun with --override-blocks to accept the named risks");
        }
        println!("\n!! overriding {} Block finding(s) — the risks above are accepted by --override-blocks",
            results.iter().filter(|r| r.blocks()).count());
    }

    // Persist rebound keys + resolved indices (informational field).
    let mut changed = false;
    for (dref, res) in profile.devices.iter_mut().zip(&prepared.context.resolved) {
        if res.rebound {
            dref.key = res.device.stable_key.clone();
            changed = true;
        }
        if dref.resolved_index_last_launch != Some(res.device.hip_index) {
            dref.resolved_index_last_launch = Some(res.device.hip_index);
            changed = true;
        }
    }
    if changed {
        profile.save(&cfg.profile_dir.join(format!("{}.json", profile.id)))?;
        println!("profile updated with re-resolved device bindings");
    }

    let device_keys: Vec<String> =
        prepared.context.resolved.iter().map(|r| r.device.stable_key.clone()).collect();
    let free_before: Vec<u64> =
        prepared.context.resolved.iter().map(|r| r.device.free_mib).collect();
    // Port takeover (check 8 warned): a Llama FIDIM server on this port is
    // stopped first so the new model answers on the same well-known port.
    if let Some(h) = &prepared.context.port_holder {
        if h.profile_id.is_some() {
            if let Some(run) = supervise::reattach(&cfg.runs_dir)
                .into_iter()
                .find(|r| r.alive && r.state.port == profile.server.port)
            {
                supervise::stop(&run.state, &cfg.runs_dir)?;
                println!("stopped {} (pid {}) to take over port {}", run.state.profile_id, run.state.pid, profile.server.port);
                launch::wait_port_free(&profile.server.host, profile.server.port, Duration::from_secs(20))?;
            }
        }
    }
    let cold_start = supervise::is_cold_start(&Config::config_dir(), &profile.model.path);
    if cold_start {
        println!(
            "note: first load of this model file since it changed — the first benchmark will be \
             marked cold-cache (R-08)"
        );
    }
    // Final gate: pre-flight may be minutes stale by now.
    launch::final_commit_gate(
        cfg,
        platform,
        prepared.context.estimate.as_ref(),
        override_blocks,
    )?;
    let state = supervise::spawn(
        &prepared.plan,
        &profile,
        &cfg.runs_dir,
        device_keys,
        free_before,
        cold_start,
        prepared.context.estimate.as_ref().map(|e| e.total_bytes).unwrap_or(0),
    )?;
    println!(
        "launched pid {} on port {} — waiting for /v1/models (log: {})",
        state.pid,
        state.port,
        state.log_path.display()
    );
    supervise::wait_ready_in(&state, Duration::from_secs(ready_timeout), Some(&cfg.runs_dir))?;
    println!("ready.");
    supervise::record_model_loaded(&Config::config_dir(), &profile.model.path)?;
    let mut state = state;
    let ka = profile.keep_alive_seconds.unwrap_or(cfg.keep_alive_seconds);
    match supervise::spawn_keepalive(&mut state, &cfg.runs_dir, ka) {
        Ok(Some(kp)) => println!("  keep-alive every {ka} s (pid {kp}) - VRAM stays resident when the displays power off"),
        Ok(None) if ka > 0 && profile.engine.is_diffusion() => {
            println!("  keep-alive: not used for the diffusion engine")
        }
        Ok(None) => {}
        Err(e) => println!("  keep-alive NOT started: {e}"),
    }
    verify_residency(platform, &state, &prepared);
    Ok(())
}

/// Residency ground truth (acceptance §09): PDH per-process dedicated GPU
/// memory, attributed to physical cards via adapter LUIDs. WDDM virtualizes
/// VRAM, so free-memory deltas from `--list-devices` cannot see another
/// process's allocations — per-process counters can. Summed over the run's
/// process tree: a diffusion helper's runner child holds the model.
fn verify_residency(
    platform: &dyn Platform,
    state: &supervise::RunState,
    prepared: &launch::PreparedLaunch,
) {
    let mem = match fidim_core::platform::sum_gpu_memory(platform, &fidim_core::platform::run_pids(state.pid)) {
        Ok(m) => m,
        Err(e) => {
            println!("  residency: GPU counters unavailable ({e}) — cannot verify placement");
            return;
        }
    };
    let mut misplaced = false;
    for (i, r) in prepared.context.resolved.iter().enumerate() {
        let expected_mib = prepared
            .context
            .estimate
            .as_ref()
            .and_then(|est| est.per_device.get(i))
            .map(|d| d.total_bytes / (1024 * 1024))
            .unwrap_or(0);
        let entry = r
            .device
            .luid_low
            .and_then(|luid| mem.iter().find(|m| m.luid_low == luid));
        match entry {
            Some(m) => {
                let dedicated = m.dedicated_bytes / (1024 * 1024);
                let committed = m.committed_bytes / (1024 * 1024);
                // Committed proves placement immediately; dedicated fills on
                // the first forward pass (WDDM residency is on-demand).
                let placed = expected_mib == 0
                    || (committed.max(dedicated) as f64) >= expected_mib as f64 * 0.5;
                let verdict = if !placed {
                    misplaced = true;
                    "!! FAR BELOW estimate — placement suspect"
                } else if (dedicated as f64) < expected_mib as f64 * 0.5 {
                    "placed (becomes VRAM-resident on first inference)"
                } else {
                    "resident on the intended card"
                };
                println!(
                    "  residency {}: {dedicated} MiB resident / {committed} MiB committed (estimated {expected_mib} MiB) — {verdict}",
                    r.device.stable_key
                );
            }
            None => {
                misplaced = true;
                println!(
                    "  residency {}: NO memory attributed to this card (estimated {expected_mib} MiB)",
                    r.device.stable_key
                );
            }
        }
    }
    // Memory on cards the profile never chose is the silent-misplacement case.
    for m in &mem {
        let known = prepared
            .context
            .resolved
            .iter()
            .any(|r| r.device.luid_low == Some(m.luid_low));
        if !known && m.dedicated_bytes.max(m.committed_bytes) > 512 * 1024 * 1024 {
            misplaced = true;
            println!(
                "  residency: !! {} MiB on UNINTENDED adapter luid 0x{:X}",
                m.dedicated_bytes.max(m.committed_bytes) / (1024 * 1024),
                m.luid_low
            );
        }
    }
    if !misplaced {
        println!("  placement verified: every allocation sits on a profile-selected card");
    }
}

// ------------------------------------------------------------- stop/status ----

fn find_run(cfg: &Config, target: &str) -> anyhow::Result<supervise::AttachedRun> {
    let runs = supervise::reattach(&cfg.runs_dir);
    runs.into_iter()
        .find(|r| r.state.profile_id == target || r.state.port.to_string() == target)
        .with_context(|| format!("no run state matches {target:?} (try `fidim status`)"))
}

fn cmd_stop(cfg: &Config, target: &str) -> anyhow::Result<()> {
    let run = find_run(cfg, target)?;
    supervise::stop(&run.state, &cfg.runs_dir)?;
    println!("stopped {} (pid {}, port {})", run.state.profile_id, run.state.pid, run.state.port);
    Ok(())
}

fn cmd_status(cfg: &Config, deep: bool, json: bool) -> anyhow::Result<()> {
    let mut runs = supervise::reattach(&cfg.runs_dir);
    if deep {
        for r in &mut runs {
            if r.alive && !r.loading {
                r.health = supervise::probe_health(&r.state, true);
            }
        }
    }
    if json {
        println!("{}", serde_json::to_string_pretty(&runs)?);
        return Ok(());
    }
    if runs.is_empty() {
        println!("no runs (state dir: {})", cfg.runs_dir.display());
        return Ok(());
    }
    for r in &runs {
        let health = match (&r.crashed, &r.health) {
            (true, _) => "CRASHED (state file kept; see log)".into(),
            (false, _) if r.loading => "loading (process alive, port not open yet)".into(),
            (false, Health::Healthy) => match r.state.keepalive_pid {
                Some(kp) if supervise::process_alive(kp) => "healthy + keep-alive".to_string(),
                Some(_) => "healthy, keep-alive DIED".to_string(),
                None => "healthy".to_string(),
            },
            (false, Health::RespondingNotGenerating) => "responding but NOT generating".into(),
            (false, Health::Dead) => "dead (process alive, HTTP down)".into(),
        };
        let uptime = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|n| n.as_secs().saturating_sub(r.state.started_unix))
            .unwrap_or(0);
        println!(
            "{:<16} pid {:<7} port {:<6} alias {:<18} up {:>6}s  {}",
            r.state.profile_id, r.state.pid, r.state.port, r.state.alias, uptime, health
        );
        println!("    devices {} | vis {} | log {}",
            r.state.device_keys.join(", "),
            r.state.visibility_env,
            r.state.log_path.display());
    }
    Ok(())
}

// ----------------------------------------------------------- export/logs ----

fn cmd_export(
    cfg: &Config,
    platform: &dyn Platform,
    profile_id: &str,
    format: Option<&str>,
    out: Option<PathBuf>,
) -> anyhow::Result<()> {
    let profile = load_profile(cfg, profile_id)?;
    let aliases: Vec<String> = supervise::reattach(&cfg.runs_dir).into_iter().filter(|r| r.alive).map(|r| r.state.alias).collect();
    let (text, ext) = export::render(cfg, &profile, platform, aliases, format)?;
    let out = out.unwrap_or_else(|| PathBuf::from(format!("{profile_id}.{ext}")));
    std::fs::write(&out, text).with_context(|| format!("writing {}", out.display()))?;
    #[cfg(unix)]
    if ext == "sh" {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&out, std::fs::Permissions::from_mode(0o755));
    }
    println!("exported {} -> {}", profile_id, out.display());
    Ok(())
}

fn cmd_logs(cfg: &Config, target: &str, tail: usize) -> anyhow::Result<()> {
    let run = find_run(cfg, target)?;
    println!("log: {}", run.state.log_path.display());
    let text = std::fs::read_to_string(&run.state.log_path).unwrap_or_default();
    let lines: Vec<&str> = text.lines().collect();
    for line in lines.iter().rev().take(tail).rev() {
        println!("{line}");
    }
    Ok(())
}

// ------------------------------------------------------------------ bench ----

fn cmd_bench(
    cfg: &Config,
    platform: &dyn Platform,
    profile_id: &str,
    concurrency: Option<u32>,
    tokens: u32,
    warmups: u32,
    no_save: bool,
) -> anyhow::Result<()> {
    let profile = load_profile(cfg, profile_id)?;
    fidim_core::bench::ensure_benchable(&profile)?;
    let run = find_run(cfg, profile_id)?;
    if run.crashed {
        bail!("run for {profile_id} has crashed — relaunch before benchmarking");
    }
    if run.loading {
        bail!("{profile_id} is still loading — benchmark once it answers");
    }
    let n = concurrency.unwrap_or(profile.concurrent_requests()).max(1);
    let opts = fidim_core::bench::BenchOptions {
        warmups,
        max_tokens: tokens,
        concurrency: n,
        ..Default::default()
    };
    println!(
        "sweeping {} on port {}: {} warmups, serial + {}x{} tokens{}",
        profile_id,
        run.state.port,
        warmups,
        n,
        tokens,
        if run.state.cold_start { "  [COLD-CACHE RUN]" } else { "" }
    );
    let sweep =
        fidim_core::bench::run_sweep(&run.state.host, run.state.port, &run.state.alias, &opts)?;

    // Measured VRAM from the PDH counters, per profile device, over the
    // run's whole process tree.
    let mem = fidim_core::platform::sum_gpu_memory(platform, &fidim_core::platform::run_pids(run.state.pid))
        .unwrap_or_default();
    let adapters = platform.video_adapters().unwrap_or_default();
    let key_to_luid: Vec<(String, Option<u64>)> = run
        .state
        .device_keys
        .iter()
        .map(|key| {
            let luid = adapters
                .iter()
                .find(|a| {
                    fidim_core::devices::stable_key(&a.pnp_device_id, a.bus_number) == *key
                })
                .and_then(|a| a.luid_low);
            (key.clone(), luid)
        })
        .collect();
    let per_device_vram_gb: Vec<f64> = key_to_luid
        .iter()
        .map(|(_, luid)| {
            luid.and_then(|l| mem.iter().find(|m| m.luid_low == l))
                .map(|m| m.dedicated_bytes.max(m.committed_bytes) as f64 / (1024.0 * 1024.0 * 1024.0))
                .unwrap_or(0.0)
        })
        .collect();
    let vram_gb: f64 = per_device_vram_gb.iter().sum();

    let serial_tok_s = sweep.serial.decode_tok_s.unwrap_or(sweep.serial.wall_tok_s);
    println!("  serial: {serial_tok_s:.1} tok/s ({} tokens in {:.1}s wall)",
        sweep.serial.tokens, sweep.serial.wall_seconds);
    if let Some(c) = &sweep.concurrent {
        println!(
            "  concurrent n={}: wall aggregate {:.1} tok/s, decode aggregate {:.1} tok/s, per-stream {:.1} tok/s",
            c.n, c.aggregate_tok_s, c.decode_aggregate_tok_s, c.per_stream_tok_s
        );
    }
    println!("  resident VRAM: {vram_gb:.2} GiB ({})",
        per_device_vram_gb.iter().map(|g| format!("{g:.2}")).collect::<Vec<_>>().join(" + "));

    // Assemble the baseline record (§06 schema shape).
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let driver = adapters
        .iter()
        .find(|a| {
            key_to_luid.iter().any(|(k, l)| {
                l.is_some()
                    && *l == a.luid_low
                    && run.state.device_keys.contains(k)
            })
        })
        .map(|a| a.driver_version.clone());
    let sdk = launch::sdk_version(cfg.rocm_bin.as_deref());
    let split = profile.split_mode.map(|m| {
        serde_json::json!({
            "mode": m,
            "fractions": profile.devices.iter().map(|d| d.split_fraction).collect::<Vec<_>>(),
        })
    });
    let baseline = serde_json::json!({
        "measured_at": fidim_core::bench::iso8601_utc(now),
        "measured_at_unix": now,
        "build_version": profile.build.version,
        "driver": driver,
        "sdk": sdk,
        "split": split,
        "vram_gb": (vram_gb * 100.0).round() / 100.0,
        "per_device_vram_gb": per_device_vram_gb.iter().map(|g| (g * 100.0).round() / 100.0).collect::<Vec<_>>(),
        "serial_tok_s": (serial_tok_s * 10.0).round() / 10.0,
        "concurrent": sweep.concurrent.as_ref().map(|c| serde_json::json!({
            "n": c.n,
            "aggregate_tok_s": (c.aggregate_tok_s * 10.0).round() / 10.0,
            "decode_aggregate_tok_s": (c.decode_aggregate_tok_s * 10.0).round() / 10.0,
            "per_stream_tok_s": (c.per_stream_tok_s * 10.0).round() / 10.0,
        })),
        "cold_cache": run.state.cold_start,
        "profile_fingerprint": fidim_core::bench::profile_fingerprint(&profile),
        "bench": { "warmups": warmups, "tokens": tokens },
    });

    // History always gets the record; the profile baseline only warm runs.
    let hist_dir = Config::config_dir().join("benchmarks");
    std::fs::create_dir_all(&hist_dir)?;
    let hist_path = hist_dir.join(format!("{profile_id}.jsonl"));
    use std::io::Write as _;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&hist_path)?;
    writeln!(f, "{}", serde_json::to_string(&baseline)?)?;
    println!("  appended to history: {}", hist_path.display());

    if no_save {
        println!("  baseline NOT saved (--no-save)");
    } else if run.state.cold_start {
        println!(
            "  baseline NOT saved: cold-cache run (R-08) — a fresh model file measured 2.4x slow \
             once and nearly became a recorded number. Stop, relaunch, and bench again for a warm \
             baseline."
        );
    } else {
        let mut profile = profile;
        profile.baseline = Some(baseline);
        profile.save(&cfg.profile_dir.join(format!("{profile_id}.json")))?;
        println!("  baseline saved to profile {profile_id}");
    }
    Ok(())
}

// ------------------------------------------------------------------- seed ----

/// Starter profiles translated from tools/start-gemma-*.bat — the parity
/// baseline for the export acceptance test.
// ---------------------------------------------------------------- router ----

/// The build the router runs on: its configured one, else the newest
/// installed upstream build. Show and Launch must agree on this, because
/// the `device = ROCmN` a preset carries is that build's enumeration.
fn router_build_dir(rc: &fidim_core::router::RouterConfig, builds: &[Build]) -> anyhow::Result<PathBuf> {
    Ok(match &rc.build {
        Some(b) => b.clone(),
        None => fidim_core::update::newest_installed(builds).context("no installed build")?.path,
    })
}

#[derive(clap::Subcommand, Debug)]
enum SglangCmd {
    /// List python environments that can run SGLang (the configured venv, ~/.venvs, ~/*env*, PATH).
    List {
        /// Extra directories to look in (each may be a venv or a folder of venvs).
        #[arg(long)]
        root: Vec<PathBuf>,
    },
    /// Create a venv and pip-install SGLang into it.
    Install {
        /// Where to create the venv.
        dir: PathBuf,
        /// `rocm` (AMD wheels index), `cuda` (default torch index) or `cpu`.
        #[arg(long, default_value = "cuda")]
        flavor: String,
        /// Extra pip arguments (e.g. --extra-index-url ...).
        #[arg(long)]
        pip_arg: Vec<String>,
    },
    /// Make a listed install the one profiles launch with (config.json → sglang.venv).
    Use { venv: PathBuf },
}

fn cmd_sglang(cfg: &mut Config, json: bool, cmd: SglangCmd) -> anyhow::Result<()> {
    use fidim_core::sglang as sg;
    match cmd {
        SglangCmd::List { root } => {
            let installs = sg::discover_installs(cfg, &root);
            if json {
                println!("{}", serde_json::to_string_pretty(&installs)?);
            } else if installs.is_empty() {
                println!("no SGLang installs found (fidim sglang install <dir> creates one)");
            } else {
                for i in &installs {
                    println!(
                        "  {:<48} sglang {:<10} torch {:<14} {}{}",
                        i.venv.display(),
                        i.sglang_version.as_deref().unwrap_or("-"),
                        i.torch_version.as_deref().unwrap_or("-"),
                        i.device.as_deref().unwrap_or("cpu"),
                        if i.configured { "  (configured)" } else { "" }
                    );
                }
            }
        }
        SglangCmd::Install { dir, flavor, pip_arg } => {
            let venv = sg::install(&dir, &flavor, &pip_arg, &mut |line| println!("{line}"))?;
            println!("installed into {}; select it with: fidim sglang use {}", venv.display(), venv.display());
        }
        SglangCmd::Use { venv } => {
            let probe = sg::probe_install(&venv).ok_or_else(|| anyhow::anyhow!("{} has no python that imports sglang", venv.display()))?;
            let mut host = cfg.sglang.clone().unwrap_or(sg::SgLangHost { venv: venv.clone(), tools_dir: None, pythonpath: vec![], env: Default::default(), cwd: None });
            host.venv = probe.venv.clone();
            cfg.sglang = Some(host);
            cfg.save(&Config::config_dir().join("config.json"))?;
            println!("config.json: sglang.venv = {}", probe.venv.display());
        }
    }
    Ok(())
}

fn cmd_router(cfg: &Config, json: bool, cmd: RouterCmd) -> anyhow::Result<()> {
    use fidim_core::router::{self, RouterMember};
    // `serve` is the router process itself: it needs no router config.
    let cmd = match cmd {
        RouterCmd::Serve { host, port, route, alias, default, remotes_file } => {
            let path = remotes_file.unwrap_or_else(|| fidim_core::config::Config::config_dir().join("router-remotes.json"));
            return router_serve::run(router_serve::Opts::parse_args(&host, port, &route, &alias, &default)?.with_remotes_file(&path));
        }
        other => other,
    };
    let mut rc = router::load_config()?;
    match cmd {
        RouterCmd::Show => {
            let profiles = Profile::load_all(&cfg.profile_dir)?;
            let builds = discovery::scan_builds(&cfg.build_roots_effective(), cfg.rocm_bin.as_deref());
            let platform = HostPlatform;
            // Same build as Launch: device indices are per build (a local
            // gfx1201-only build has no iGPU entry), so a preview rendered
            // with any other build shows the wrong `device = ROCmN`.
            let build_dir = router_build_dir(&rc, &builds)?;
            let devices = launch::enumerate_devices(cfg, &build_dir.join("bin").join("llama-server.exe"), &platform)?;
            let ini = router::render_ini(&rc, &profiles, &devices);
            if json {
                println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "config": rc, "ini": ini.as_ref().map(|r| r.text.clone()).ok() }))?);
            } else {
                println!("router: http://{}:{}  models-max {}  autoload {}  build {}", rc.host, rc.port, rc.models_max, rc.autoload,
                    rc.build.as_ref().map(|b| b.display().to_string()).unwrap_or_else(|| "newest".into()));
                for m in &rc.members {
                    println!("  member {:<20} load-on-startup {}", m.profile_id, m.load_on_startup);
                }
                match ini {
                    Ok(r) => { println!("\n--- {} ---\n{}", router::ini_path().display(), r.text); if !r.env_conflicts.is_empty() { println!("env conflicts (first wins): {:?}", r.env_conflicts); } }
                    Err(e) => println!("\n(preset not renderable: {e})"),
                }
            }
        }
        RouterCmd::Add { profile_id, load_on_startup } => {
            let p = Profile::load(&cfg.profile_dir.join(format!("{profile_id}.json"))).context("no such profile")?;
            router::check_member(&p)?;
            rc.members.retain(|m| m.profile_id != profile_id);
            rc.members.push(RouterMember { profile_id: profile_id.clone(), load_on_startup });
            router::save_config(&rc)?;
            println!("added {profile_id} ({} members)", rc.members.len());
        }
        RouterCmd::Remove { profile_id } => {
            rc.members.retain(|m| m.profile_id != profile_id);
            router::save_config(&rc)?;
            println!("removed {profile_id} ({} members)", rc.members.len());
        }
        RouterCmd::Set { port, models_max, autoload, build } => {
            if let Some(p) = port { rc.port = p; }
            if let Some(m) = models_max { rc.models_max = m; }
            if let Some(a) = autoload { rc.autoload = a; }
            if let Some(b) = build { rc.build = if b == "newest" { None } else { Some(PathBuf::from(b)) }; }
            router::save_config(&rc)?;
            println!("saved: port {} models-max {} autoload {}", rc.port, rc.models_max, rc.autoload);
        }
        cmd @ (RouterCmd::Launch { .. } | RouterCmd::Restart { .. }) => {
            // llama-server's router is one process: launching it again is a restart.
            let (ready_timeout, restart) = match cmd {
                RouterCmd::Restart { ready_timeout } => (ready_timeout, true),
                RouterCmd::Launch { ready_timeout } => (ready_timeout, false),
                _ => unreachable!(),
            };
            let profiles = Profile::load_all(&cfg.profile_dir)?;
            if fidim_core::sglang::is_sglang_router(&rc, &profiles) {
                let up = if restart { fidim_core::sglang::restart_router } else { fidim_core::sglang::launch_router };
                let (state, started, replaced) = up(cfg, &rc, &profiles, &HostPlatform, Duration::from_secs(ready_timeout))?;
                println!("router up on :{} (pid {}); members started: {:?}; replaced: {:?}", state.port, state.pid, started, replaced);
                return Ok(());
            }
            let builds = discovery::scan_builds(&cfg.build_roots_effective(), cfg.rocm_bin.as_deref());
            let build_dir = router_build_dir(&rc, &builds)?;
            let platform = HostPlatform;
            let devices = launch::enumerate_devices(cfg, &build_dir.join("bin").join("llama-server.exe"), &platform)?;
            let r = router::launch(cfg, &rc, &profiles, &devices, &build_dir, Duration::from_secs(ready_timeout))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&r)?);
            } else {
                if !r.replaced.is_empty() { println!("stopped {} to take over port {}", r.replaced.join(", "), rc.port); }
                println!("router ready: http://{}:{}/v1  pid {}  models: {}", rc.host, rc.port, r.state.pid, r.sections.join(", "));
                println!("preset: {}", r.ini_path.display());
                if !r.env_conflicts.is_empty() { println!("env conflicts (first wins): {:?}", r.env_conflicts); }
            }
        }
        RouterCmd::Stop => {
            let runs = supervise::reattach(&cfg.runs_dir);
            match runs.into_iter().find(|r| r.state.profile_id == router::ROUTER_ID) {
                Some(r) => { supervise::stop(&r.state, &cfg.runs_dir)?; println!("stopped router (pid {})", r.state.pid); }
                None => println!("router is not running"),
            }
        }
        RouterCmd::Status => {
            let mut ms = router::models(&rc.host, rc.port)?;
            router::mark_loading(&mut ms, &supervise::reattach(&cfg.runs_dir));
            if json { println!("{}", serde_json::to_string_pretty(&ms)?); } else {
                for m in &ms {
                    println!("  {:<40} {}{}", m.id, m.status, if m.failed { format!(" FAILED exit {:?}", m.exit_code) } else { String::new() });
                }
            }
        }
        RouterCmd::Load { model_id } => { router::load_model(&rc.host, rc.port, &model_id)?; println!("loading {model_id}"); }
        RouterCmd::Unload { model_id } => { router::unload_model(&rc.host, rc.port, &model_id)?; println!("unloaded {model_id}"); }
        RouterCmd::Serve { .. } => unreachable!("handled before the router config loads"),
    }
    Ok(())
}

// ------------------------------------------------------------------ live ----

fn cmd_live(cfg: &Config, json: bool) -> anyhow::Result<()> {
    use fidim_core::live;
    let platform = HostPlatform;
    let util = platform.gpu_utilization().unwrap_or_default();
    let mut rows = Vec::new();
    let all_runs = supervise::reattach(&cfg.runs_dir);
    let router_run = all_runs.iter().find(|x| x.alive && x.state.profile_id == fidim_core::router::ROUTER_ID).map(|x| x.state.clone());
    for r in all_runs.into_iter().filter(|r| r.alive) {
        let samples: Vec<live::LiveSample> = if r.loading {
            vec![]
        } else if r.state.profile_id == fidim_core::router::ROUTER_ID {
            fidim_core::router::models(&r.state.host, r.state.port)
                .unwrap_or_default()
                .iter()
                .filter(|m| m.status == "loaded")
                .map(|m| live::sample(&r.state.host, r.state.port, Some(&m.id)))
                .collect()
        } else if r.state.engine.is_sglang() {
            // an SGLang member has no /slots; the router answers by served name
            match &router_run {
                Some(rt) => vec![live::sample(&rt.host, rt.port, Some(&r.state.alias))],
                None => vec![],
            }
        } else {
            vec![live::sample(&r.state.host, r.state.port, None)]
        };
        // Over the process tree: a diffusion runner and the router's model
        // instances do their GPU work in child processes.
        let pids = fidim_core::platform::run_pids(r.state.pid);
        let busy: f64 = util.iter().filter(|u| pids.contains(&u.pid)).map(|u| u.percent).sum();
        rows.push((r, samples, if busy <= 0.0 { 0.0 } else { busy.min(100.0) }));
    }
    if json {
        let v: Vec<serde_json::Value> = rows.iter().map(|(r, s, b)| serde_json::json!({ "run": r, "samples": s, "gpu_busy_percent": b })).collect();
        println!("{}", serde_json::to_string_pretty(&v)?);
        return Ok(());
    }
    for (r, samples, busy) in &rows {
        println!("{:<16} :{:<5} pid {:<6} gpu busy {:>5.1}%{}", r.state.profile_id, r.state.port, r.state.pid, busy, if r.loading { "  loading" } else { "" });
        for s in samples {
            let m = &s.metrics;
            let g = |k: &str| m.get(k).copied().unwrap_or(0.0);
            let busy_slots = s.slots.iter().filter(|x| x.is_processing).count();
            println!(
                "  {:<24} {:<8} slots {}/{}  in-flight {}  queued {}  last decode {:.1} tok/s  last prompt {:.0} tok/s{}",
                s.model.as_deref().unwrap_or("(standalone)"),
                s.phase,
                busy_slots,
                s.slots.len(),
                g("requests_processing"),
                g("requests_deferred"),
                g("predicted_tokens_seconds"),
                g("prompt_tokens_seconds"),
                if g("spec_decode_num_draft_tokens_total") > 0.0 {
                    format!("  draft acceptance {:.0}%", 100.0 * g("spec_decode_num_accepted_tokens_total") / g("spec_decode_num_draft_tokens_total"))
                } else { String::new() }
            );
            for x in s.slots.iter().filter(|x| x.is_processing) {
                match x.phase.as_str() {
                    "prefill" => println!("    slot {} prefill {}/{} tokens ({:.0}%)", x.id, x.n_prompt_tokens_processed, x.n_prompt_tokens, 100.0 * x.prefill_fraction),
                    _ => println!("    slot {} decode {} generated, {} remain, ctx {:.0}%", x.id, x.n_decoded, x.n_remain, 100.0 * x.ctx_fraction),
                }
            }
            if let Some(e) = &s.error { println!("    ({e})"); }
        }
    }
    if rows.is_empty() { println!("nothing running"); }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use fidim_core::overlay::{self as ov, OverlayLookup, OverlaySource};
    use fidim_core::update;

    const TAG: &str = "b11030-mix-5ff778e";

    fn parse(args: &[&str]) -> Result<Cli, clap::Error> {
        Cli::try_parse_from(std::iter::once("fidim").chain(args.iter().copied()))
    }

    #[test]
    fn models_commands_parse() {
        use models::ModelsCmd;
        let cli = parse(&["models", "search", "K2-Horizon", "--limit", "5", "--json"]).unwrap();
        assert!(cli.json);
        match cli.command {
            Cmd::Models { cmd: ModelsCmd::Search { query, limit, all, sort } } => {
                assert_eq!((query.as_str(), limit, all, sort.as_str()), ("K2-Horizon", 5, false, "downloads"));
            }
            _ => panic!("not models search"),
        }
        match parse(&["models", "show", "https://huggingface.co/IFM/K2-Horizon-7B-GGUF", "--rev", "main"]).unwrap().command {
            Cmd::Models { cmd: ModelsCmd::Show { repo, rev, gfx } } => {
                assert_eq!(repo, "https://huggingface.co/IFM/K2-Horizon-7B-GGUF");
                assert_eq!(rev.as_deref(), Some("main"));
                assert_eq!(gfx, None);
            }
            _ => panic!("not models show"),
        }
        assert!(matches!(
            parse(&["models", "needs", r"E:\models\x.gguf"]).unwrap().command,
            Cmd::Models { cmd: ModelsCmd::Needs { .. } }
        ));
        let get = parse(&[
            "models", "get", "ngquocvinh/K2-Horizon-7B-GGUF", "--quant", "Q4_K_M", "--mmproj", "--draft", "mtp.gguf",
            "--dest", r"D:\m", "--build", "none", "--allow-fork", "--yes", "--ctx", "65536", "--gfx", "gfx1201",
        ])
        .unwrap();
        let dbg = format!("{:?}", match get.command { Cmd::Models { cmd } => cmd, _ => panic!("not models get") });
        for want in [
            "quant: Some(\"Q4_K_M\")", "mmproj: Some(\"auto\")", "draft: Some(\"mtp.gguf\")", "build: \"none\"",
            "allow_fork: true", "yes: true", "ctx: Some(65536)", "no_profile: false", "file: None", "gfx: Some(\"gfx1201\")",
        ] {
            assert!(dbg.contains(want), "{want} in {dbg}");
        }
        // Defaults: the recommendation, no extras, auto build, and it asks.
        let dbg = format!("{:?}", match parse(&["models", "get", "a/b"]).unwrap().command { Cmd::Models { cmd } => cmd, _ => unreachable!() });
        for want in ["quant: None", "mmproj: None", "draft: None", "build: \"auto\"", "allow_fork: false", "yes: false", "gfx: None"] {
            assert!(dbg.contains(want), "{want} in {dbg}");
        }
        // One file choice at a time; a repo is required.
        assert!(parse(&["models", "get", "a/b", "--quant", "Q4_K_M", "--file", "x.gguf"]).is_err());
        assert!(parse(&["models", "get"]).is_err());
        assert!(parse(&["models", "show"]).is_err());
    }

    fn release(json_assets: &str, tag: &str) -> update::Release {
        update::parse_release(&format!(
            r#"{{"tag_name":"{tag}","published_at":"2026-09-18T15:36:14Z","html_url":"","assets":[{json_assets}]}}"#
        ))
        .unwrap()
    }

    #[test]
    fn unsloth_hint_offers_install_only_for_an_overlay_that_exists() {
        let mut cfg = Config::default_for_machine();
        let root = std::env::temp_dir().join(format!("fidim-cli-hint-{}", std::process::id()));
        cfg.install_root = Some(root.clone());
        let z = "0".repeat(64);
        let latest = release(
            &format!(r#"{{"name":"app-{TAG}-windows-x64-rocm-gfx120X.zip","browser_download_url":"https://x/b","size":1,"digest":"sha256:{z}"}}"#),
            TAG,
        );
        let mut c = update::check_unsloth_against(&cfg, &[], latest, "gfx120X").unwrap();
        let published = OverlaySource::Published;
        let local = OverlaySource::Local(PathBuf::from(r"C:\dgo\out"));

        // Nothing published: say so and point at --overlay-from, not --install.
        ov::apply_lookup(&mut c, OverlayLookup::Missing);
        let h = unsloth_next_step(&c, Some(&published));
        assert!(h.contains("no dgpatch5 overlay is published for b11030-mix-5ff778e in Dixon-Cider/fidim-dg-overlay"), "{h}");
        assert!(h.contains("--overlay-from") && !h.contains("--install"), "{h}");
        assert!(!unsloth_next_step(&c, None).contains("--overlay"), "the plain build does not offer it either");
        // The lookup failed: the reason, not advice that cannot work.
        ov::apply_lookup(&mut c, OverlayLookup::Failed("GitHub API: rate limited".into()));
        let h = unsloth_next_step(&c, Some(&published));
        assert!(h.contains("unavailable (GitHub API: rate limited)") && !h.contains("--install"), "{h}");
        // A local overlay installs whatever is published.
        assert_eq!(unsloth_next_step(&c, Some(&local)), "run with --install to fetch it and lay the runner patch over it.");

        // Published: --install for the patched build, --overlay offered for the plain one.
        let overlay_release = release(
            &format!(
                r#"{{"name":"fidim-dg-overlay-{TAG}-windows-x64.zip","browser_download_url":"https://x/o","size":1,"digest":"sha256:{z}"}},
                   {{"name":"fidim-overlay.json","browser_download_url":"https://x/d","size":1,"digest":"sha256:{z}"}}"#
            ),
            &format!("dgpatch5-{TAG}"),
        );
        ov::apply_lookup(&mut c, OverlayLookup::Found(overlay_release));
        assert_eq!(unsloth_next_step(&c, Some(&published)), "run with --install to fetch it and lay the runner patch over it.");
        assert!(unsloth_next_step(&c, None).contains("--overlay adds the runner patch"));
        c.overlay_installed = true;
        assert!(unsloth_next_step(&c, Some(&published)).starts_with("installed."));
        assert!(unsloth_next_step(&c, None).starts_with("run with --install"), "the plain build is not installed");
        std::fs::remove_dir_all(root).ok();
    }
}
