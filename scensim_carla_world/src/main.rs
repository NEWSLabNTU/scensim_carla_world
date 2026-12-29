//! The CARLA world server (roadmap 046): CARLA behind the world protocol, for the scenario
//! bridge.
//!
//!     scensim_carla_world [--generate-signal-table <map dir>] --ros-args -p port:=5591 \
//!         -p carla_host:=localhost -p carla_port:=2000 -p ssv2_port:=5555 \
//!         [-p config_file:=<scensim_carla_world.yaml>] [-p state_dir:=<project>/state]
//!
//! One process per CARLA server, and the only one that ticks it: it holds an exclusive lock
//! on `/tmp/scensim-locks/carla-<host>-<port>.lock` for its whole life, and a second one is
//! refused (exit 1, after 30 s so a supervisor's respawn does not spin). It binds its world
//! port before anything else, so a second server on the port is refused too. It answers the protocol at once; until CARLA is up its
//! `Hello` says not ready, and it keeps trying. A CARLA call that never returns, or a CARLA
//! that went away (the idle check), ends it with exit 75 for its supervisor to restart, with
//! no further word to CARLA (roadmap 034; CLAUDE.md "A CARLA client must not outlive its
//! server"). It ends with its parent, too (`PR_SET_PDEATHSIG`). A stop undoes what it did to
//! CARLA only when CARLA answers a version probe, and the process ends within
//! `stop_guard::STOP_DEADLINE` (10 s) of the first signal, or at once on a second signal,
//! whatever call it is in (issue #330).
//!
//! The map's traffic light table (what acb_bridge publishes signals from) is written at an
//! Initialize that finds it missing or stale: into `<state_dir>/<map>/` with `state_dir`
//! (roadmap 076 A9), else beside the map, as the map datasets ship it
//! (`<map dir>/carla/traffic_lights.yaml`, a relative `lanelet2_map`; issue 060).
//! `--generate-signal-table <map dir>` writes it at once, to the same place, then leaves
//! CARLA as found.

mod actor_census;
mod backend;
mod blueprint_boxes;
mod commanded;
mod map_props;
mod run_seed;
mod sensor_release;
mod spawn_ladder;
mod spectator;
mod stop_guard;
mod tick_gate;
mod tick_watchdog;
mod world;

pub(crate) use scensim_core::{
    agent_link, autopilot, body_clearance, budgets, config, contact_report, coordinate_conversion,
    entity_manager, environment, gap_trace, lanelet_map, map_resolver, npc_tracking, proto,
    ros_args, sim_time, weather,
};

use std::io::Write;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use color_eyre::eyre::{self, Result};
use scensim_core::world_server::{self, End, Shell, World};

/// Exit status when a CARLA call hung or CARLA went away (`EX_TEMPFAIL`): restarted.
const RESTART_EXIT: i32 = 75;
/// Exit status when this server must not run (its port or CARLA's lock is held).
const REFUSED_EXIT: i32 = 1;
/// Exit status of a stop that did not undo all it did to CARLA (`EX_UNAVAILABLE`, issue #330):
/// CARLA did not answer, or the stop guard ended the undo. Not 0, so the skipped undo shows in
/// the supervisor's record; not [`RESTART_EXIT`], since a stop is not to be restarted.
const STOPPED_WITHOUT_UNDO_EXIT: i32 = 69;
/// How long a refused server waits before it exits: play_launch respawns a node on any exit,
/// so a refusal must not turn into a loop that floods the log every respawn_delay.
const REFUSED_PAUSE: std::time::Duration = std::time::Duration::from_secs(30);

/// This server's host settings renamed by roadmap 080 (scensim): `(old, new)`, refused at
/// start, naming the new (scensim_core's own are in its `config::RENAMED_ENV`).
const RENAMED_ENV: &[(&str, &str)] = &[
    ("SWB_ISAAC_SURFACE_CLASSES", "SCENSIM_ISAAC_SURFACE_CLASSES"),
    ("SWB_TEST_SPAWN_TIMEOUT_MS", "SCENSIM_TEST_SPAWN_TIMEOUT_MS"),
    ("SWB_TEST_HANG_TICK_AT", "SCENSIM_TEST_HANG_TICK_AT"),
    ("SWB_TEST_HANG_TICK_TOKEN", "SCENSIM_TEST_HANG_TICK_TOKEN"),
];

/// Refuse to run: say why, wait out [`REFUSED_PAUSE`], exit 1.
fn refuse(why: &eyre::Report) -> ! {
    tracing::error!("{why:#}; exiting in {} s", REFUSED_PAUSE.as_secs());
    std::thread::sleep(REFUSED_PAUSE);
    std::process::exit(REFUSED_EXIT);
}

fn main() -> Result<()> {
    color_eyre::install()?;
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()),
        )
        .init();
    world_server::die_with_parent();

    let params = ros_args::RosParams::from_args(std::env::args().skip(1))?;
    let config_file =
        ros_args::config_file_for(&params, "scensim_carla_world", "scensim_carla_world.yaml");
    let config_dir = config_file
        .parent()
        .map(Path::to_path_buf)
        .unwrap_or_default();
    let mut config = config::BridgeConfig::load_for(&config_file, config::ConfigOwner::CarlaWorld)?;
    // the renamed host settings (roadmap 080): the old names are refused, naming the new
    if let Err(e) = config
        .apply_env_overrides()
        .and_then(|()| scensim_core::config::refuse_renamed_env(RENAMED_ENV))
    {
        refuse(&e);
    }
    config.apply_ros_params(&params)?;
    // The spectator's keys are this server's alone (roadmap 068 step 2).
    let spectator = spectator::Config::load(&config_file)?;
    // So is `map_props` (roadmap 077 G58): it changes results, so it is not a host setting.
    let map_props = map_props::Config::load(&config_file)?;
    // The weather preset is CARLA's to name (roadmap 051): an unknown one stops the start.
    if !config.weather.trim().is_empty() {
        backend::carla::weather::preset_or_err(config.weather.trim())
            .map_err(|e| eyre::eyre!("weather: {e}"))?;
    }
    // The bridge writes the contact reports and the gap trace from what this server sends.
    config.contact_report_dir = Some(contact_report::OFF.to_string());
    config.gap_trace_dir = String::new();
    let port: u16 = match params.get("port").filter(|v| !v.is_empty()) {
        Some(p) => p
            .parse()
            .map_err(|e| eyre::eyre!("parameter port:={p}: {e}"))?,
        None => 5591,
    };

    let shutdown = Arc::new(AtomicBool::new(false));
    {
        let shutdown = shutdown.clone();
        ctrlc::set_handler(move || {
            tracing::info!("signal received, stopping");
            stop_guard::STOP.signal();
            shutdown.store(true, Ordering::SeqCst);
        })?;
    }
    // The stop guard (issue #330), armed now: the serve loop sees a signal only between
    // calls, and a CARLA call can wait out its 30 s time-out or for good. The stop's deadline
    // runs from its first signal, whatever call is in progress, and a second signal ends the
    // process at once.
    stop_guard::arm_at_start(
        stop_guard::STOP_DEADLINE,
        &stop_guard::STOP,
        &stop_guard::PROGRESS,
        |fired| {
            tracing::error!(
                "{}; exiting with status {STOPPED_WITHOUT_UNDO_EXIT}",
                fired.message()
            );
            exit_now(STOPPED_WITHOUT_UNDO_EXIT)
        },
    );

    // One ticking client per CARLA server, held by the kernel for this process's life.
    let _lock = match carla_lock(&config.carla.host, config.carla.port) {
        Ok(lock) => lock,
        Err(e) => refuse(&e),
    };

    // The stack's state directory: where the signal table goes (roadmap 076 A9); empty:
    // beside the map.
    let state_dir = params.path("state_dir");
    if let Some(dir) = &state_dir {
        tracing::info!(
            "State directory {}: signal tables go to <map>/ there",
            dir.display()
        );
    }

    if let Some(map_dir) = generate_signal_table_arg() {
        let Some(mut carla) = backend::carla::connect(config, config_dir, &shutdown)? else {
            return Ok(());
        };
        carla.set_state_dir(state_dir);
        let result = carla.generate_signal_table(&map_dir);
        carla.shutdown();
        return result;
    }

    // The world REP's host (world.bind): 127.0.0.1 unless told otherwise. The protocol has no
    // authentication, so another address is for a trusted, isolated LAN only (a client on
    // another host drives this CARLA; README, "Another machine").
    let bind = bind_host(
        params.get("world_bind"),
        std::env::var("WORLD_BIND").ok().as_deref(),
    );
    if !is_loopback(&bind) {
        tracing::warn!(
            "world.bind {bind}: the world protocol is served beyond this host, without \
             authentication; use it only on a trusted, isolated network"
        );
        // The sensor-release channel goes with it: a sensor bridge on the client's host
        // must reach it too. Endpoints the config file names are kept as written.
        config.sensor_release.notify_endpoint =
            follow_bind(&config.sensor_release.notify_endpoint, &bind);
        config.sensor_release.ack_endpoint =
            follow_bind(&config.sensor_release.ack_endpoint, &bind);
    }

    let ctx = zmq::Context::new();
    let endpoint = format!("tcp://{bind}:{port}");
    let socket = match world_server::bind(&ctx, &endpoint) {
        Ok(s) => s,
        Err(e) => refuse(&e),
    };
    tracing::info!(
        "CARLA world server on {endpoint} (pid {}), CARLA {}:{}, config {}",
        std::process::id(),
        config.carla.host,
        config.carla.port,
        config_file.display()
    );

    // sim_vehicle_spec's carla_physics.yaml (roadmap 051 K3; per CARLA version, roadmap 083);
    // empty: the blueprints' own.
    let vehicle_physics = match params
        .path("vehicle_physics")
        .filter(|p| p.as_os_str() != "none")
    {
        Some(path) => {
            // the file for this build's CARLA (on 1.0 carla_physics_1.0.yaml; roadmap 083),
            // named in the log with its body, as acb_bridge names it
            let p = backend::carla::vehicle_physics::load(&path)?;
            let file = backend::carla::vehicle_physics::physics_path(&path);
            tracing::info!(
                "carla_physics {} (applied, the {} body{}): {} for {}",
                file.display(),
                backend::carla::vehicle_physics::BODY,
                if file == path {
                    String::new()
                } else {
                    format!("; the launch named {}", path.display())
                },
                &p.spec_hash[..p.spec_hash.len().min(12)],
                p.blueprint
            );
            Some(p)
        }
        None => None,
    };
    let mut world = world::CarlaWorld::new(config, config_dir)
        .with_vehicle_physics(vehicle_physics)
        .with_state_dir(state_dir);
    world.set_spectator(spectator);
    world.set_map_props(map_props.map_props);
    world.try_connect();
    let mut shell = Shell::new(world);
    let end = world_server::serve(&socket, &mut shell, &shutdown, budgets::IDLE_PROBE_AFTER)?;
    match end {
        End::Stopped => {
            tracing::info!("Stopping: undoing what this server did to CARLA");
            // The undo talks to CARLA, which may be gone or stuck. A stop asked over the
            // protocol has had no signal: its deadline starts here (issue #330).
            stop_guard::STOP.begin();
            shell.world.shutdown();
            stop_guard::PROGRESS.enter("process exit");
            drop(socket);
            // CARLA did not answer (or a call never returned): nothing more to it, not even
            // from LibCarla's destructors on the way out.
            if let Some(reason) = shell.world.backend_mut().and_then(|b| b.server_lost()) {
                tracing::warn!(
                    "Stopped without the undo ({reason}); exiting at once with status \
                     {STOPPED_WITHOUT_UNDO_EXIT}"
                );
                drop(ctx);
                exit_now(STOPPED_WITHOUT_UNDO_EXIT);
            }
            Ok(())
        }
        End::Fatal(reason) | End::Lost(reason) => {
            // The replies are out (the shell answered before ending). Nothing more to CARLA:
            // a call may still be inside LibCarla, or the server is gone.
            if let Some(backend) = shell.world.backend_mut() {
                backend.abandon_after_hang();
            }
            drop(socket);
            drop(ctx);
            tracing::error!("Exiting with status {RESTART_EXIT}: {reason}");
            exit_now(RESTART_EXIT)
        }
    }
}

/// End the process at once with `code`, after flushing stdout and stderr.
fn exit_now(code: i32) -> ! {
    let _ = std::io::stdout().flush();
    let _ = std::io::stderr().flush();
    // SAFETY: ends the process at once; nothing after it runs. `_exit` skips the C++
    // destructors, which could wait on the Traffic Manager mutex a hung thread holds or make
    // RPCs on a dead connection (034, #330).
    unsafe { libc::_exit(code) }
}

/// The world REP's bind host: the `world_bind` parameter, else `WORLD_BIND`, else 127.0.0.1
/// (an empty value counts as unset).
fn bind_host(param: Option<&str>, env: Option<&str>) -> String {
    [param, env]
        .into_iter()
        .flatten()
        .map(str::trim)
        .find(|v| !v.is_empty())
        .unwrap_or("127.0.0.1")
        .to_string()
}

/// Is `host` this machine only (no other host can connect)?
fn is_loopback(host: &str) -> bool {
    host == "localhost"
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

/// A loopback `tcp://` endpoint moved to the bind host; any other endpoint is left as written.
fn follow_bind(endpoint: &str, bind: &str) -> String {
    for lo in ["tcp://127.0.0.1:", "tcp://localhost:"] {
        if let Some(port) = endpoint.strip_prefix(lo) {
            return format!("tcp://{bind}:{port}");
        }
    }
    endpoint.to_string()
}

/// The lock that makes this the only world server ticking `host:port`: an exclusive `flock`
/// on `/tmp/scensim-locks/carla-<host>-<port>.lock`, released by the kernel when the process
/// ends however it ends. The holder's pid is written in it, for the refusal's message.
fn carla_lock(host: &str, port: u16) -> Result<std::fs::File> {
    let dir = PathBuf::from("/tmp/scensim-locks");
    if !dir.exists() {
        std::fs::create_dir_all(&dir)?;
        // Every user's world servers share it, as they share the CARLA ports.
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o1777));
    }
    let path = dir.join(format!("carla-{host}-{port}.lock"));
    let mut file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&path)
        .map_err(|e| eyre::eyre!("open {}: {e}", path.display()))?;
    // SAFETY: flock on a file descriptor this function owns.
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
    if rc != 0 {
        let holder = std::fs::read_to_string(&path).unwrap_or_default();
        eyre::bail!(
            "another world server already drives CARLA at {host}:{port} (pid {}, lock {}): one \
             client ticks a CARLA server; stop it, or give this one another CARLA",
            holder.trim(),
            path.display()
        );
    }
    file.set_len(0)?;
    write!(file, "{}", std::process::id())?;
    Ok(file)
}

/// `--generate-signal-table <map dir>` (before any `--ros-args`).
fn generate_signal_table_arg() -> Option<PathBuf> {
    let mut args = std::env::args().skip(1).take_while(|a| a != "--ros-args");
    while let Some(a) = args.next() {
        if a == "--generate-signal-table" {
            return args.next().map(PathBuf::from);
        }
    }
    None
}

#[cfg(test)]
mod renamed_env_tests {
    #[test]
    fn world_bind_defaults_to_loopback_and_param_beats_env() {
        assert_eq!(super::bind_host(None, None), "127.0.0.1");
        assert_eq!(super::bind_host(Some(""), Some("  ")), "127.0.0.1");
        assert_eq!(super::bind_host(None, Some("0.0.0.0")), "0.0.0.0");
        assert_eq!(
            super::bind_host(Some("192.168.71.1"), Some("0.0.0.0")),
            "192.168.71.1"
        );
    }

    #[test]
    fn loopback_is_this_host_only() {
        assert!(super::is_loopback("127.0.0.1"));
        assert!(super::is_loopback("localhost"));
        assert!(super::is_loopback("::1"));
        assert!(!super::is_loopback("0.0.0.0"));
        assert!(!super::is_loopback("192.168.71.1"));
    }

    #[test]
    fn release_endpoints_follow_the_bind_host_unless_named() {
        assert_eq!(
            super::follow_bind("tcp://127.0.0.1:5556", "0.0.0.0"),
            "tcp://0.0.0.0:5556"
        );
        assert_eq!(
            super::follow_bind("tcp://localhost:5557", "192.168.71.1"),
            "tcp://192.168.71.1:5557"
        );
        assert_eq!(
            super::follow_bind("tcp://10.0.0.5:7001", "0.0.0.0"),
            "tcp://10.0.0.5:7001"
        );
    }

    use super::*;

    #[test]
    fn every_renamed_host_setting_names_what_the_server_reads() {
        // roadmap 080: each old SWB_* is refused naming the SCENSIM_* the code reads
        let new: Vec<&str> = RENAMED_ENV.iter().map(|(_, n)| *n).collect();
        for read in [
            tick_watchdog::HangHook::FRAME_ENV,
            tick_watchdog::HangHook::TOKEN_ENV,
            "SCENSIM_TEST_SPAWN_TIMEOUT_MS",
            "SCENSIM_ISAAC_SURFACE_CLASSES",
        ] {
            assert!(new.contains(&read), "{read} has no retired name");
        }
        for (old, n) in RENAMED_ENV {
            assert_eq!(old.strip_prefix("SWB_"), n.strip_prefix("SCENSIM_"));
        }
    }
}
