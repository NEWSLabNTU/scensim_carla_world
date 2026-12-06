//! The tick gate: scensim waits, before each `world.tick()`, until every follower that asked for
//! it has finished the frame scensim ticked last.
//!
//! scensim is the only process that ticks CARLA (docs/design/time-and-ticking.md). A process
//! that follows scensim's frames instead of ticking (2026-vehicle-consensus' junction harness)
//! acts a frame late, or skips frames, whenever one of its rounds takes longer than scensim's
//! frame. With the gate the follower still never ticks, but scensim holds the next tick until the
//! follower says it is done with the current frame, so the follower sees every frame.
//!
//! Several followers can join at once (the harness, and ns-3 emulating the network in
//! lockstep with the world): each is known by the address its datagrams come from, and a
//! tick waits for all of them.
//!
//! Protocol, UDP datagrams to the gate's address (`SCENSIM_TICK_GATE`, or `tick_gate` in
//! `bridge_config.yaml`):
//!
//! - `HELLO` -- a follower joins: from now on every tick waits for it (a `DONE` joins too);
//! - `DONE <frame>` -- the follower finished CARLA frame `<frame>`;
//! - `BYE` -- the follower leaves: ticks no longer wait.
//!
//! A follower that commands entities (092 K12: a behaviour model on the truth stream) appends
//! its commands to `DONE`, so they are here before the tick that follows the frame they answer:
//! `DONE <frame> [<entity> <speed> <heading> <accel_limit>]...` (`<frame>` as `DONE`'s: the
//! truth frame's `sim_frame`; m/s, rad in SSv2's map frame, m/s2).
//! Free-running, it sends the same list as `CMD <frame> ...`, which joins nothing and is never
//! waited for. A datagram is at most [`MAX_DATAGRAM`] bytes (it never fragments on an Ethernet
//! link), a name at most [`MAX_NAME`]; a datagram over either, or one that does not parse, is
//! counted ([`TickGate::malformed`]) and dropped whole, its commands never applied.
//!
//! The gate waits once per SSv2 step, before the step's first tick, for the CARLA frame the
//! previous step ended on: the frame the truth stream reported, the only one a follower sees.
//! The ticks inside a step (its substeps) and the settling tick after each spawn are not
//! waited for ([`StepGate`]): no truth frame names them, so no follower could finish them, and
//! each cost a whole timeout (092 K4's exit runs: four after the spawns of 20 NPCs).
//!
//! The wait is bounded (`tick_gate_timeout_ms`): a follower that does not answer in time does
//! not stop the simulation, the tick goes ahead and the miss is counted, per follower. A follower silent
//! for [`SILENT_LEAVES`] is taken as gone, so a crashed follower costs at most a few
//! bounded waits. The wait runs in scensim's request path before the tick, never inside a tick
//! or a sensor callback.
//!
//! Each entity has one owner (scensim #178): of the followers that sent it commands, the one
//! whose HELLO came last (one that never said HELLO ranks below any that did). Only the owner's
//! command moves the body, whatever order the datagrams arrive in; the others are refused,
//! counted as `foreign` (each entity, frame and source once) and logged at WARN with both
//! sources. A leftover attachment of an earlier run said its HELLO before the run's own, so it
//! never commands the run's bodies. An owned entity that passes to another follower (a leftover
//! that said HELLO again) is counted as an owner change and logged at WARN. Both counts reach
//! `StepReply.command_counts`, and from there the run's truth.
//!
//! For diagnosis (scensim #176), `SCENSIM_TICK_GATE_LOG=1` in the world server's environment logs
//! every datagram the gate reads: its source address and port, its word and frame, and each
//! command's entity, speed, heading and acceleration limit with what the gate did with it
//! (`taken`, `stale` or `older`; whose command moves the body is the owner rule's, per step).
//! Off by default; it changes nothing the gate does.

use std::collections::{BTreeMap, BTreeSet};
use std::net::{SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

/// The environment variable that turns the datagram log on (`1`, `true`, `yes` or `on`).
pub const LOG_ENV: &str = "SCENSIM_TICK_GATE_LOG";

/// The WARN for a gate bound beyond this host (scensim #179), or None on loopback. The gate has
/// no authentication: any host that reaches the address can join it, hold every tick and send
/// commands.
pub fn exposure_warning(addr: &str) -> Option<String> {
    let host = match addr.rsplit_once(':') {
        Some((h, _)) => h.trim_start_matches('[').trim_end_matches(']'),
        None => addr,
    };
    let loopback = host == "localhost"
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback());
    (!loopback).then(|| {
        format!(
            "tick gate {addr}: served beyond this host, without authentication; use it only on \
             a trusted, isolated network"
        )
    })
}

/// Whether `LOG_ENV`'s value turns the datagram log on.
pub fn log_switch(value: Option<&str>) -> bool {
    value.is_some_and(|v| {
        matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        )
    })
}

/// A follower silent this long has left (its process died without a `BYE`).
pub const SILENT_LEAVES: Duration = Duration::from_secs(5);

/// The largest datagram the gate takes: an Ethernet MTU less IPv4 and UDP headers.
pub const MAX_DATAGRAM: usize = 1472;

/// The longest entity name a command may carry, in bytes.
pub const MAX_NAME: usize = 64;

/// One entity's kinematic command (092 K12), in SSv2's frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Command {
    pub entity: String,
    /// m/s, at least 0.
    pub speed: f64,
    /// rad, SSv2's (ROS) yaw.
    pub heading: f64,
    /// m/s2, greater than 0.
    pub accel_limit: f64,
}

/// What the gate's commands could not do, as `StepReply.command_counts` reports it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CommandTally {
    pub unknown_entity: u64,
    pub gate_misses: u64,
    pub malformed: u64,
    pub stale: u64,
    pub foreign: u64,
    pub owner_changes: u64,
}

/// A command and the frame it answered.
#[derive(Debug, Clone, PartialEq)]
pub struct Commanded {
    pub frame: u64,
    pub command: Command,
}

/// One datagram, whole: a gate message (none for `CMD`), and the commands it carries with the
/// frame they answer.
#[derive(Debug, Clone, PartialEq)]
pub struct Datagram {
    pub msg: Option<GateMsg>,
    pub frame: u64,
    pub commands: Vec<Command>,
}

impl Datagram {
    /// The datagram, or why it is refused.
    pub fn parse(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_DATAGRAM {
            return Err(format!("{} bytes, over {MAX_DATAGRAM}", bytes.len()));
        }
        let text = std::str::from_utf8(bytes).map_err(|_| "not UTF-8".to_string())?;
        let mut f = text.split_whitespace();
        let head = f.next().ok_or("empty")?;
        let (msg, frame) = match head {
            "HELLO" | "BYE" => {
                if f.next().is_some() {
                    return Err(format!("{head} takes nothing after it"));
                }
                let msg = GateMsg::parse(head).expect("a gate word");
                return Ok(Self {
                    msg: Some(msg),
                    frame: 0,
                    commands: vec![],
                });
            }
            "DONE" | "CMD" => {
                let frame: u64 = f
                    .next()
                    .ok_or(format!("{head} without a frame"))?
                    .parse()
                    .map_err(|_| format!("{head}: the frame is not a number"))?;
                ((head == "DONE").then_some(GateMsg::Done(frame)), frame)
            }
            other => return Err(format!("unknown word {other:?}")),
        };
        let rest: Vec<&str> = f.collect();
        if !rest.len().is_multiple_of(4) {
            return Err(format!(
                "{} field(s) after the frame: commands are 4 each",
                rest.len()
            ));
        }
        let mut commands = Vec::with_capacity(rest.len() / 4);
        for c in rest.chunks(4) {
            let entity = c[0];
            if entity.len() > MAX_NAME {
                return Err(format!("entity name over {MAX_NAME} bytes"));
            }
            if commands.iter().any(|k: &Command| k.entity == entity) {
                return Err(format!("{entity:?} commanded twice"));
            }
            let num = |s: &str, what: &str| -> Result<f64, String> {
                s.parse::<f64>()
                    .ok()
                    .filter(|v| v.is_finite())
                    .ok_or(format!("{entity:?}: {what} {s:?} is not a finite number"))
            };
            let speed = num(c[1], "speed")?;
            let heading = num(c[2], "heading")?;
            let accel_limit = num(c[3], "acceleration limit")?;
            if speed < 0.0 {
                return Err(format!("{entity:?}: speed {speed} is negative"));
            }
            if accel_limit <= 0.0 {
                return Err(format!(
                    "{entity:?}: acceleration limit {accel_limit} is not positive"
                ));
            }
            commands.push(Command {
                entity: entity.to_string(),
                speed,
                heading,
                accel_limit,
            });
        }
        Ok(Self {
            msg,
            frame,
            commands,
        })
    }
}

/// One datagram of the protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateMsg {
    Hello,
    Done(u64),
    Bye,
}

impl GateMsg {
    pub fn parse(text: &str) -> Option<Self> {
        let mut f = text.split_whitespace();
        match f.next()? {
            "HELLO" => Some(Self::Hello),
            "BYE" => Some(Self::Bye),
            "DONE" => f.next()?.parse().ok().map(Self::Done),
            _ => None,
        }
    }
}

/// Whether a follower is attached and the last frame it finished.
#[derive(Debug, Clone, Default)]
pub struct GateState {
    pub active: bool,
    pub done: Option<u64>,
    pub last_heard: Option<Instant>,
    /// The step frame current when it joined: a frame at or before it was reported before
    /// the follower was there to see it, so the follower is never waited for on it.
    pub joined_after: Option<u64>,
    /// The order of its last HELLO among every follower's (1, 2, ...), None if it never said
    /// one (it joined by DONE alone): the newest owns the entities it commands (scensim #178).
    pub hello_seq: Option<u64>,
}

impl GateState {
    pub fn apply(&mut self, msg: GateMsg, now: Instant) {
        self.last_heard = Some(now);
        match msg {
            GateMsg::Hello => {
                self.active = true;
                self.done = None;
            }
            GateMsg::Done(f) => {
                self.active = true;
                self.done = Some(self.done.map_or(f, |d| d.max(f)));
            }
            GateMsg::Bye => {
                self.active = false;
                self.done = None;
            }
        }
    }

    /// Whether the tick after `frame` must still wait.
    pub fn holds(&self, frame: u64, now: Instant) -> bool {
        if !self.active || self.joined_after.is_some_and(|j| frame <= j) {
            return false;
        }
        if self
            .last_heard
            .is_some_and(|t| now.duration_since(t) > SILENT_LEAVES)
        {
            return false;
        }
        self.done.is_none_or(|d| d < frame)
    }
}

/// One follower: its state and what the gate spent on it.
#[derive(Debug, Clone, Default)]
pub struct Follower {
    pub state: GateState,
    /// Ticks that went ahead because this follower did not finish in time.
    pub missed: u64,
}

/// The gate's socket and its followers, by the address their datagrams come from.
pub struct TickGate {
    sock: UdpSocket,
    followers: BTreeMap<SocketAddr, Follower>,
    timeout: Duration,
    /// Ticks that went ahead because a follower did not finish in time.
    pub missed: u64,
    /// Ticks that waited, and how long in all.
    pub waits: u64,
    pub waited: Duration,
    /// Datagrams dropped whole: over a bound, or not parsing (092 K12).
    pub malformed: u64,
    /// Commands dropped as stale (answering a frame at or before a floor), each (entity,
    /// frame) once: a datagram of an earlier body or run. Seen, never applied (092 K12).
    pub stale: u64,
    stale_seen: BTreeMap<String, u64>,
    /// Each entity's latest command per source (the highest frame it answered; a late
    /// datagram never replaces a newer command from the same source).
    commands: BTreeMap<String, BTreeMap<SocketAddr, Commanded>>,
    /// Each entity's owner at the last `commands` (scensim #178).
    owners: BTreeMap<String, SocketAddr>,
    /// The foreign commands counted so far: (entity, frame, source).
    foreign_seen: BTreeSet<(String, u64, SocketAddr)>,
    /// The (entity, source) pairs whose refusal has been logged.
    foreign_warned: BTreeSet<(String, SocketAddr)>,
    /// HELLOs read so far: the next one's `hello_seq`.
    hellos: u64,
    /// Per entity, the frame at or before which a command is stale: set when the entity's
    /// body is spawned or destroyed ([`TickGate::forget`]), so a command meant for an earlier
    /// body of the name (a previous run's, a late datagram) never moves the new one.
    floors: BTreeMap<String, u64>,
    /// For every entity, the frame at or before which a command is stale: the frame the last
    /// step ended on when the gate was cleared (a new world or run), so a previous run's last
    /// datagram, read after the clear, never counts against the new one.
    world_floor: Option<u64>,
    /// The frame the last step ended on ([`StepGate::after_step`]): a joining follower's
    /// `joined_after`, and a forgotten entity's floor.
    current: Option<u64>,
    /// Commands refused because another follower owns their entity, each (entity, frame,
    /// source) once (scensim #178).
    pub foreign: u64,
    /// Times an owned entity passed to another follower (scensim #178).
    pub owner_changes: u64,
    /// Whether each datagram is logged (`LOG_ENV`, scensim #176).
    log_datagrams: bool,
    /// Datagrams logged so far.
    pub logged: u64,
}

impl TickGate {
    /// Bind the gate's address (`host:port`).
    pub fn bind(addr: &str, timeout: Duration) -> std::io::Result<Self> {
        Self::bind_with(
            addr,
            timeout,
            log_switch(std::env::var(LOG_ENV).ok().as_deref()),
        )
    }

    /// Bind, with the datagram log on or off (`bind` reads it from `LOG_ENV`).
    pub fn bind_with(addr: &str, timeout: Duration, log_datagrams: bool) -> std::io::Result<Self> {
        let sock = UdpSocket::bind(addr)?;
        sock.set_nonblocking(true)?;
        Ok(Self {
            sock,
            followers: BTreeMap::new(),
            timeout,
            missed: 0,
            waits: 0,
            waited: Duration::ZERO,
            malformed: 0,
            stale: 0,
            stale_seen: BTreeMap::new(),
            commands: BTreeMap::new(),
            owners: BTreeMap::new(),
            foreign_seen: BTreeSet::new(),
            foreign_warned: BTreeSet::new(),
            hellos: 0,
            floors: BTreeMap::new(),
            world_floor: None,
            current: None,
            foreign: 0,
            owner_changes: 0,
            log_datagrams,
            logged: 0,
        })
    }

    /// The followers known so far, by address.
    pub fn followers(&self) -> &BTreeMap<SocketAddr, Follower> {
        &self.followers
    }

    fn apply(&mut self, from: SocketAddr, msg: GateMsg, now: Instant) {
        let current = self.current;
        let f = self.followers.entry(from).or_default();
        if msg != GateMsg::Bye && !f.state.active {
            tracing::info!("tick gate: follower {from} joined; every tick waits for it");
            f.state.joined_after = current;
        }
        if msg == GateMsg::Bye && f.state.active {
            tracing::info!(
                "tick gate: follower {from} left ({} tick(s) went ahead of it)",
                f.missed
            );
        }
        f.state.apply(msg, now);
        if msg == GateMsg::Hello {
            self.hellos += 1;
            f.state.hello_seq = Some(self.hellos);
        }
    }

    /// Each entity's command for the next step: its owner's, the follower with the newest
    /// HELLO among those that sent it a command (scensim #178; one that never said HELLO
    /// ranks below any that did, and between two such the newer frame, then the lower
    /// address). The others' commands are refused: counted as `foreign` once per (entity,
    /// frame, source) and logged at WARN once per (entity, source). An entity that passes to
    /// another owner is counted in `owner_changes` and logged at WARN with both sources.
    /// Asking again counts nothing twice.
    pub fn commands(&mut self) -> BTreeMap<String, Commanded> {
        let seq_of = |followers: &BTreeMap<SocketAddr, Follower>, a: &SocketAddr| {
            followers.get(a).and_then(|f| f.state.hello_seq)
        };
        // Who owns each entity, and who else sent it a command (read first, counted after).
        let mut decided = Vec::with_capacity(self.commands.len());
        for (entity, by_source) in &self.commands {
            let Some((&owner, chosen)) = by_source
                .iter()
                .max_by_key(|(a, c)| (seq_of(&self.followers, a), c.frame, std::cmp::Reverse(**a)))
            else {
                continue;
            };
            let others: Vec<(SocketAddr, u64)> = by_source
                .iter()
                .filter(|(a, _)| **a != owner)
                .map(|(a, c)| (*a, c.frame))
                .collect();
            decided.push((entity.clone(), owner, chosen.clone(), others));
        }
        let name = |followers: &BTreeMap<SocketAddr, Follower>, a: &SocketAddr| {
            seq_of(followers, a).map_or_else(|| "none".to_string(), |s| s.to_string())
        };
        let mut out = BTreeMap::new();
        for (entity, owner, chosen, others) in decided {
            match self.owners.get(&entity).copied() {
                None => tracing::info!(
                    "tick gate: '{entity}' is commanded by {owner} (HELLO #{}) (scensim #178)",
                    name(&self.followers, &owner)
                ),
                Some(before) if before != owner => {
                    self.owner_changes += 1;
                    tracing::warn!(
                        "tick gate: '{entity}' changes owner from {before} (HELLO #{}) to \
                         {owner} (HELLO #{}): the newest HELLO commands it ({} change(s) so \
                         far; scensim #178)",
                        name(&self.followers, &before),
                        name(&self.followers, &owner),
                        self.owner_changes
                    );
                }
                Some(_) => {}
            }
            self.owners.insert(entity.clone(), owner);
            for (source, frame) in others {
                if self.foreign_seen.insert((entity.clone(), frame, source)) {
                    self.foreign += 1;
                }
                if self.foreign_warned.insert((entity.clone(), source)) {
                    tracing::warn!(
                        "tick gate: refused '{entity}' commands from {source} (HELLO #{}): \
                         owned by {owner} (HELLO #{}), whose HELLO is newer ({} foreign so \
                         far; scensim #178)",
                        name(&self.followers, &source),
                        name(&self.followers, &owner),
                        self.foreign
                    );
                }
            }
            out.insert(entity, chosen);
        }
        out
    }

    /// The body named `entity` was spawned or destroyed: its command goes, and any command
    /// answering a frame at or before now is stale for it.
    pub fn forget(&mut self, entity: &str) {
        self.commands.remove(entity);
        self.owners.remove(entity);
        self.foreign_seen.retain(|(e, _, _)| e != entity);
        self.foreign_warned.retain(|(e, _)| e != entity);
        self.floors
            .insert(entity.to_string(), self.current.unwrap_or(0));
    }

    /// A new world or run: every command and per-entity floor goes, and a command answering
    /// a frame at or before the last step's is stale for every entity from now on (a datagram
    /// of the run before, read after this).
    pub fn clear(&mut self) {
        self.commands.clear();
        self.owners.clear();
        self.foreign_seen.clear();
        self.foreign_warned.clear();
        self.floors.clear();
        self.stale_seen.clear();
        if let Some(c) = self.current {
            self.world_floor = Some(self.world_floor.map_or(c, |w| w.max(c)));
        }
    }

    /// The frame the last step ended on. A frame below a floor means the world's frames started
    /// again (a CARLA restart, a world load that resets them): the floors above it go, logged.
    pub fn set_current(&mut self, frame: Option<u64>) {
        if let Some(f) = frame {
            let above =
                self.world_floor.is_some_and(|w| f < w) || self.floors.values().any(|&x| f < x);
            if above {
                tracing::warn!(
                    "tick gate: step frame {f} is below a command floor (world {:?}, entities \
                     {:?}): the world's frames started again; those floors reset",
                    self.world_floor,
                    self.floors
                );
                if self.world_floor.is_some_and(|w| f < w) {
                    self.world_floor = None;
                }
                self.floors.retain(|_, x| *x <= f);
            }
        }
        self.current = frame;
    }

    fn is_stale(&self, entity: &str, frame: u64) -> bool {
        self.world_floor.is_some_and(|w| frame <= w)
            || self.floors.get(entity).is_some_and(|f| frame <= *f)
    }

    /// The datagram log's line for one datagram from `from`: `verdicts` is what the gate did
    /// with each of its commands, in order; `Err` is why it was refused whole.
    pub fn datagram_line(
        from: SocketAddr,
        current: Option<u64>,
        datagram: &Result<Datagram, String>,
        verdicts: &[&str],
    ) -> String {
        let step = current.map_or_else(|| "none".to_string(), |c| c.to_string());
        let mut line = format!("tick gate datagram from {from} (step frame {step}): ");
        match datagram {
            Err(why) => line.push_str(&format!("refused whole: {why}")),
            Ok(d) => {
                line.push_str(&match d.msg {
                    Some(GateMsg::Hello) => "HELLO".to_string(),
                    Some(GateMsg::Bye) => "BYE".to_string(),
                    Some(GateMsg::Done(f)) => format!("DONE {f}"),
                    None => format!("CMD {}", d.frame),
                });
                for (i, c) in d.commands.iter().enumerate() {
                    line.push_str(&format!(
                        "; {} speed {} heading {} accel_limit {} {}",
                        c.entity,
                        c.speed,
                        c.heading,
                        c.accel_limit,
                        verdicts.get(i).copied().unwrap_or("?")
                    ));
                }
            }
        }
        line
    }

    /// One datagram: its gate message, then its commands.
    fn take(&mut self, bytes: &[u8], from: SocketAddr) {
        let parsed = Datagram::parse(bytes);
        let mut verdicts: Vec<&'static str> = Vec::new();
        match &parsed {
            Ok(d) => {
                if let Some(m) = d.msg {
                    self.apply(from, m, Instant::now());
                }
                for command in &d.commands {
                    let stale = self.is_stale(&command.entity, d.frame);
                    if stale && self.stale_seen.get(&command.entity) != Some(&d.frame) {
                        self.stale_seen.insert(command.entity.clone(), d.frame);
                        self.stale += 1;
                        if self.stale.is_power_of_two() {
                            tracing::info!(
                                "tick gate: dropped a stale command for '{}' answering frame \
                                 {} (an earlier body's or run's; {} so far)",
                                command.entity,
                                d.frame,
                                self.stale
                            );
                        }
                    }
                    let newer = !stale
                        && self
                            .commands
                            .get(&command.entity)
                            .and_then(|m| m.get(&from))
                            .is_none_or(|c| c.frame <= d.frame);
                    verdicts.push(if stale {
                        "stale"
                    } else if newer {
                        "taken"
                    } else {
                        "older"
                    });
                    if newer {
                        self.commands
                            .entry(command.entity.clone())
                            .or_default()
                            .insert(
                                from,
                                Commanded {
                                    frame: d.frame,
                                    command: command.clone(),
                                },
                            );
                    }
                }
            }
            Err(why) => {
                self.malformed += 1;
                if self.malformed.is_power_of_two() {
                    tracing::warn!(
                        "tick gate: dropped a datagram from {from}: {why} ({} so far)",
                        self.malformed
                    );
                }
            }
        }
        if self.log_datagrams {
            self.logged += 1;
            tracing::info!(
                "{}",
                Self::datagram_line(from, self.current, &parsed, &verdicts)
            );
        }
    }

    /// Read every datagram waiting, without blocking (a tick takes the commands that arrived
    /// by then, free-running too).
    pub fn drain(&mut self) {
        // One byte over the limit, so an oversized datagram is seen as such, not truncated.
        let mut buf = [0u8; MAX_DATAGRAM + 1];
        while let Ok((n, from)) = self.sock.recv_from(&mut buf) {
            self.take(&buf[..n], from);
        }
    }

    /// Whether any follower holds the tick after `frame`.
    fn holds(&self, frame: u64, now: Instant) -> bool {
        self.followers.values().any(|f| f.state.holds(frame, now))
    }

    /// Before the tick that follows `frame` (the frame scensim ticked last): wait until every
    /// follower finished it, at most the gate's timeout.
    pub fn wait_for(&mut self, frame: u64) {
        self.drain();
        let start = Instant::now();
        if !self.holds(frame, start) {
            return;
        }
        self.waits += 1;
        // Blocking reads with a short timeout, so a datagram ends the wait at once.
        let _ = self.sock.set_nonblocking(false);
        let _ = self.sock.set_read_timeout(Some(Duration::from_millis(2)));
        while self.holds(frame, Instant::now()) {
            if start.elapsed() >= self.timeout {
                self.missed += 1;
                let now = Instant::now();
                for (addr, f) in self.followers.iter_mut() {
                    if f.state.holds(frame, now) {
                        f.missed += 1;
                        if f.missed.is_power_of_two() {
                            tracing::warn!(
                                "tick gate: follower {addr} did not finish frame {frame} within \
                                 {} ms; ticking on ({} miss(es) so far)",
                                self.timeout.as_millis(),
                                f.missed
                            );
                        }
                    }
                }
                break;
            }
            let mut buf = [0u8; MAX_DATAGRAM + 1];
            if let Ok((n, from)) = self.sock.recv_from(&mut buf) {
                self.take(&buf[..n], from);
            }
        }
        let _ = self.sock.set_nonblocking(true);
        self.waited += start.elapsed();
    }
}

/// The gate as a step uses it: [`StepGate::before_step`] waits for the frame the last step
/// ended on, [`StepGate::after_step`] records it. Ticks between steps (a spawn's settling tick)
/// change neither.
pub struct StepGate {
    pub gate: TickGate,
    last_step_frame: Option<u64>,
}

impl StepGate {
    pub fn new(gate: TickGate) -> Self {
        Self {
            gate,
            last_step_frame: None,
        }
    }

    /// Before a step's first tick: every follower finished the frame the previous step ended on.
    pub fn before_step(&mut self) {
        if let Some(frame) = self.last_step_frame {
            self.gate.wait_for(frame);
        }
    }

    /// After a step's last tick: `frame` is the frame it ended on (None: unknown).
    pub fn after_step(&mut self, frame: Option<u64>) {
        self.last_step_frame = frame;
        self.gate.set_current(frame);
    }

    /// A new world: no step has ended in it.
    pub fn reset(&mut self) {
        // clear first: the floor is the last step's frame, before it is forgotten
        self.gate.clear();
        self.last_step_frame = None;
        self.gate.set_current(None);
    }

    #[cfg(test)]
    pub fn last_step_frame(&self) -> Option<u64> {
        self.last_step_frame
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exposure_warning_only_off_loopback() {
        // scensim #179: the gate has no authentication; a non-loopback bind is said, as world.bind is
        for addr in [
            "127.0.0.1:7410",
            "localhost:7410",
            "[::1]:7410",
            "127.0.0.1:0",
        ] {
            assert_eq!(exposure_warning(addr), None, "{addr}");
        }
        for addr in ["0.0.0.0:7410", "10.4.0.5:7410", "[::]:7410", "myhost:7410"] {
            let w = exposure_warning(addr).unwrap_or_else(|| panic!("{addr}: no warning"));
            assert!(w.starts_with(&format!("tick gate {addr}: ")), "{w}");
            assert!(w.contains("without authentication"), "{w}");
        }
    }

    #[test]
    fn messages_parse() {
        assert_eq!(GateMsg::parse("HELLO"), Some(GateMsg::Hello));
        assert_eq!(GateMsg::parse("DONE 42"), Some(GateMsg::Done(42)));
        assert_eq!(GateMsg::parse("BYE\n"), Some(GateMsg::Bye));
        assert_eq!(GateMsg::parse("DONE x"), None);
        assert_eq!(GateMsg::parse("NOPE"), None);
    }

    #[test]
    fn commands_ride_done_and_cmd() {
        let d = Datagram::parse(b"DONE 42 walker 1.25 -0.5 2").unwrap();
        assert_eq!(d.msg, Some(GateMsg::Done(42)));
        assert_eq!(d.frame, 42);
        assert_eq!(
            d.commands,
            vec![Command {
                entity: "walker".into(),
                speed: 1.25,
                heading: -0.5,
                accel_limit: 2.0
            }]
        );
        let d = Datagram::parse(b"CMD 7 a 0 0 1 b 1e-3 3.141592653589793 0.5\n").unwrap();
        assert_eq!(d.msg, None, "CMD joins nothing");
        assert_eq!(d.commands.len(), 2);
        assert_eq!(d.commands[1].heading, std::f64::consts::PI);
        assert_eq!(Datagram::parse(b"DONE 3").unwrap().commands, vec![]);
        assert_eq!(Datagram::parse(b"HELLO").unwrap().msg, Some(GateMsg::Hello));
    }

    #[test]
    fn a_datagram_out_of_bounds_or_malformed_is_refused_whole() {
        for bad in [
            &b"DONE 1 walker 1 0"[..], // three fields
            b"DONE 1 walker -1 0 1",   // negative speed
            b"DONE 1 walker 1 0 0",    // no acceleration
            b"DONE 1 walker NaN 0 1",  // not finite
            b"DONE 1 walker 1 inf 1",
            b"DONE 1 w 1 0 1 w 2 0 1", // twice in one frame
            b"CMD walker 1 0 1",       // no frame
            b"HELLO walker",
            b"STEP 1",
            b"",
            b"\xff\xfe",
        ] {
            assert!(
                Datagram::parse(bad).is_err(),
                "{:?}",
                String::from_utf8_lossy(bad)
            );
        }
        let long = format!("DONE 1 {} 1 0 1", "n".repeat(MAX_NAME + 1));
        assert!(Datagram::parse(long.as_bytes()).is_err());
        let name = "n".repeat(MAX_NAME);
        assert!(Datagram::parse(format!("DONE 1 {name} 1 0 1").as_bytes()).is_ok());
    }

    #[test]
    fn ten_commands_at_the_bounds_fit_one_datagram_and_eleven_do_not() {
        // The spec's bound (092 K12, D4): names of 64 bytes, numbers of 24 characters (the
        // longest shortest round-trip form of an f64), the frame at u64's longest.
        // (24 with a sign: the heading; a speed and a limit are positive, 23 at most)
        let heading = "-1.2345678901234567e-300";
        let positive = "1.2345678901234567e+300";
        assert_eq!((heading.len(), positive.len()), (24, 23));
        let datagram = |n: usize| {
            let mut s = format!("DONE {}", u64::MAX);
            for i in 0..n {
                s += &format!(" {i:0>64} {positive} {heading} {positive}");
            }
            s
        };
        let ten = datagram(10);
        assert!(ten.len() <= MAX_DATAGRAM, "{}", ten.len());
        assert_eq!(Datagram::parse(ten.as_bytes()).unwrap().commands.len(), 10);
        assert!(datagram(11).len() > MAX_DATAGRAM);
    }

    #[test]
    fn a_follower_joining_after_step_n_is_never_waited_for_on_n_or_before() {
        // 092 K12's first exit runs: a run's follower joined after the previous run's last
        // step and was waited for, a whole timeout, on that frame, which it never saw
        let mut s =
            StepGate::new(TickGate::bind("127.0.0.1:0", Duration::from_millis(300)).unwrap());
        let addr = s.gate.sock.local_addr().unwrap();
        let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
        s.after_step(Some(10));
        peer.send_to(b"HELLO", addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        s.gate.drain();
        let now = Instant::now();
        assert!(!s.gate.holds(10, now) && !s.gate.holds(9, now));
        // frame 10: not this follower's, so not waited for at all (issue 237: the path, not a
        // stopwatch)
        s.before_step();
        assert_eq!((s.gate.waits, s.gate.missed), (0, 0));
        // the next step's frame is its own: it is waited for, and missed when silent
        s.after_step(Some(11));
        assert!(s.gate.holds(11, Instant::now()));
        s.before_step();
        assert_eq!(s.gate.missed, 1);
        // DONE answers it from then on
        s.after_step(Some(12));
        peer.send_to(b"DONE 12", addr).unwrap();
        s.before_step();
        // ended by the DONE, not the timeout (issue 237)
        assert_eq!(s.gate.missed, 1);
    }

    #[test]
    fn a_new_body_never_takes_a_command_meant_for_an_earlier_one() {
        // 092 K12's first exit runs: the second run's walker was moved, at its first step, by
        // the first run's last command for "walker"
        let mut s =
            StepGate::new(TickGate::bind("127.0.0.1:0", Duration::from_millis(300)).unwrap());
        let addr = s.gate.sock.local_addr().unwrap();
        let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
        // run 1: frames up to 3402
        s.after_step(Some(3401));
        peer.send_to(b"CMD 3401 walker 1.4 0 1.5", addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        s.gate.drain();
        assert_eq!(s.gate.commands()["walker"].frame, 3401);
        s.after_step(Some(3402));
        // its walker is destroyed; run 2's walker is spawned under the same name
        s.gate.forget("walker");
        assert!(s.gate.commands().is_empty());
        s.gate.forget("walker");
        // a late datagram of run 1 arrives: stale for the new body, dropped
        peer.send_to(b"CMD 3402 walker 1.4 0 1.5", addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        s.gate.drain();
        assert!(s.gate.commands().is_empty(), "{:?}", s.gate.commands());
        assert_eq!(s.gate.malformed, 0); // stale is not malformed
        assert_eq!(s.gate.stale, 1); // but counted
                                     // run 2's own first command, answering its first frame, is taken
        s.after_step(Some(3408));
        peer.send_to(b"CMD 3408 walker 0 1.5 1.5", addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        s.gate.drain();
        assert_eq!(s.gate.commands()["walker"].frame, 3408);
        // a new world clears every command; a command from before it is stale
        s.reset();
        assert!(s.gate.commands().is_empty());
        peer.send_to(b"CMD 3408 walker 1 0 1", addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        s.gate.drain();
        assert!(s.gate.commands().is_empty(), "{:?}", s.gate.commands());
        assert_eq!(s.gate.stale, 2);
        // its frames started again (a CARLA restart): the floor resets, a new command is taken
        s.after_step(Some(5));
        peer.send_to(b"CMD 7 walker 1 0 1", addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        s.gate.drain();
        assert_eq!(s.gate.commands()["walker"].frame, 7);
        assert_eq!(s.gate.stale, 2);
    }

    #[test]
    fn a_previous_runs_last_command_read_after_the_next_runs_clear_is_stale_not_unknown() {
        // 092 K12's second exit runs: run 1's runner answered its last frame after the world's
        // last step; the datagram was read at run 2's first step, after Initialize cleared the
        // gate, and counted as a command for an entity not commanded (run 2's walker was not
        // spawned yet). Same world, no reload: frames go on.
        let mut s =
            StepGate::new(TickGate::bind("127.0.0.1:0", Duration::from_millis(300)).unwrap());
        let addr = s.gate.sock.local_addr().unwrap();
        let run1 = UdpSocket::bind("127.0.0.1:0").unwrap();
        run1.send_to(b"HELLO", addr).unwrap();
        s.after_step(Some(499));
        run1.send_to(b"DONE 499 walker 1.4 0 1.5", addr).unwrap();
        s.before_step();
        assert_eq!(s.gate.commands()["walker"].frame, 499);
        s.after_step(Some(500)); // run 1's last step
                                 // run 1 ends; its runner answers frame 500 and leaves; nothing reads the socket yet
        run1.send_to(b"DONE 500 walker 1.4 0 1.5", addr).unwrap();
        run1.send_to(b"DONE 500 walker 1.4 0 1.5", addr).unwrap(); // a resend: counted once
        run1.send_to(b"BYE", addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        // run 2's Initialize (the backend's reset_command_counts)
        s.gate.clear();
        // run 2's first step drains: no command stands for "walker", so none is unknown
        s.before_step();
        s.gate.drain();
        assert!(s.gate.commands().is_empty(), "{:?}", s.gate.commands());
        assert_eq!(s.gate.stale, 1);
        assert_eq!((s.gate.missed, s.gate.malformed), (0, 0));
        // run 2's runner answers run 2's frames, after the floor: taken
        s.after_step(Some(506));
        let run2 = UdpSocket::bind("127.0.0.1:0").unwrap();
        run2.send_to(b"HELLO", addr).unwrap();
        run2.send_to(b"DONE 506 walker 0 1.5 1.5", addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        s.gate.drain();
        assert_eq!(s.gate.commands()["walker"].frame, 506);
        assert_eq!(s.gate.stale, 1);
    }

    #[test]
    fn the_gate_keeps_each_entitys_newest_command_and_counts_what_it_drops() {
        let mut g = TickGate::bind("127.0.0.1:0", Duration::from_millis(300)).unwrap();
        let addr = g.sock.local_addr().unwrap();
        let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
        peer.send_to(b"CMD 5 walker 1 0 1", addr).unwrap();
        peer.send_to(b"CMD 4 walker 9 0 1", addr).unwrap(); // late: never replaces frame 5
        peer.send_to(b"CMD 6 walker -1 0 1", addr).unwrap(); // refused whole
        peer.send_to(&vec![b'x'; MAX_DATAGRAM + 10], addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        g.drain();
        let c = g.commands()["walker"].clone();
        assert_eq!((c.frame, c.command.speed), (5, 1.0));
        assert_eq!(g.malformed, 2);
        // CMD joined nothing: no tick waits for this peer.
        assert!(!g.holds(5, Instant::now()));
        // DONE carries commands and finishes the frame.
        peer.send_to(b"HELLO", addr).unwrap();
        peer.send_to(b"DONE 6 walker 1.5 0.25 2", addr).unwrap();
        g.wait_for(6);
        // ended by the DONE, not the timeout (issue 237)
        assert_eq!(g.missed, 0);
        assert_eq!(g.commands()["walker"].frame, 6);
        assert_eq!(g.commands()["walker"].command.heading, 0.25);
    }

    fn follower() -> (UdpSocket, SocketAddr) {
        let sock = UdpSocket::bind("127.0.0.1:0").unwrap();
        let addr = sock.local_addr().unwrap();
        (sock, addr)
    }

    fn settle(g: &mut TickGate) {
        std::thread::sleep(Duration::from_millis(20));
        g.drain();
    }

    /// scensim #178: an entity's commands are taken only from the follower with the newest
    /// HELLO among those commanding it, whatever order the datagrams arrive in. A leftover
    /// that joined by DONE alone, or said HELLO before, is refused and counted as foreign,
    /// each (entity, frame, source) once.
    #[test]
    fn the_newest_hello_owns_an_entity_and_the_others_are_foreign() {
        let mut g = TickGate::bind_with("127.0.0.1:0", Duration::from_millis(300), false).unwrap();
        let gate = g.sock.local_addr().unwrap();
        let (old, _) = follower();
        let (orphan, _) = follower();
        let (live, _) = follower();
        old.send_to(b"HELLO", gate).unwrap();
        settle(&mut g);
        live.send_to(b"HELLO", gate).unwrap();
        settle(&mut g);
        // frame 5: the run's own model last, then both leftovers after it
        live.send_to(b"DONE 5 walker 0 -1.5 1.5", gate).unwrap();
        orphan
            .send_to(b"DONE 5 walker 1.74 -1.5 1.5", gate)
            .unwrap();
        old.send_to(b"DONE 5 walker 2.0 -1.5 1.5", gate).unwrap();
        settle(&mut g);
        assert_eq!(g.commands()["walker"].command.speed, 0.0);
        assert_eq!(g.foreign, 2, "two foreign sources, frame 5");
        assert_eq!(g.commands()["walker"].command.speed, 0.0);
        assert_eq!(g.foreign, 2, "asking again counts nothing twice");
        // frame 6: the leftovers first this time
        orphan
            .send_to(b"DONE 6 walker 1.74 -1.5 1.5", gate)
            .unwrap();
        old.send_to(b"DONE 6 walker 2.0 -1.5 1.5", gate).unwrap();
        live.send_to(b"DONE 6 walker 0.5 -1.5 1.5", gate).unwrap();
        settle(&mut g);
        let c = g.commands()["walker"].clone();
        assert_eq!((c.frame, c.command.speed), (6, 0.5));
        assert_eq!((g.foreign, g.owner_changes), (4, 0));
    }

    /// scensim #178: one follower alone is never foreign and never changes owner.
    #[test]
    fn one_follower_alone_is_never_foreign() {
        let mut g = TickGate::bind_with("127.0.0.1:0", Duration::from_millis(300), false).unwrap();
        let gate = g.sock.local_addr().unwrap();
        let (live, _) = follower();
        live.send_to(b"HELLO", gate).unwrap();
        for f in 1..=5 {
            live.send_to(format!("DONE {f} walker 1 0 1 npc 2 0 1").as_bytes(), gate)
                .unwrap();
            settle(&mut g);
            assert_eq!(g.commands()["npc"].frame, f);
        }
        assert_eq!((g.foreign, g.owner_changes), (0, 0));
    }

    /// scensim #178 (133's caveat): a stale follower that says HELLO again takes its entity
    /// back. That is logged at WARN with both sources and counted, never silent.
    #[test]
    fn a_follower_that_says_hello_again_takes_the_entity_back_counted() {
        let mut g = TickGate::bind_with("127.0.0.1:0", Duration::from_millis(300), false).unwrap();
        let gate = g.sock.local_addr().unwrap();
        let (stale, _) = follower();
        let (live, _) = follower();
        stale.send_to(b"HELLO", gate).unwrap();
        settle(&mut g);
        live.send_to(b"HELLO", gate).unwrap();
        stale.send_to(b"DONE 5 walker 1.74 0 1", gate).unwrap();
        live.send_to(b"DONE 5 walker 0 0 1", gate).unwrap();
        settle(&mut g);
        assert_eq!(g.commands()["walker"].command.speed, 0.0);
        assert_eq!((g.foreign, g.owner_changes), (1, 0));
        stale.send_to(b"HELLO", gate).unwrap();
        settle(&mut g);
        stale.send_to(b"DONE 6 walker 1.74 0 1", gate).unwrap();
        live.send_to(b"DONE 6 walker 0 0 1", gate).unwrap();
        settle(&mut g);
        assert_eq!(
            g.commands()["walker"].command.speed,
            1.74,
            "the newest HELLO owns it"
        );
        assert_eq!((g.foreign, g.owner_changes), (2, 1));
        // a new body: its first owner is not a change
        g.forget("walker");
        g.set_current(Some(6));
        live.send_to(b"HELLO", gate).unwrap();
        settle(&mut g);
        live.send_to(b"DONE 7 walker 0 0 1", gate).unwrap();
        settle(&mut g);
        assert_eq!(g.commands()["walker"].command.speed, 0.0);
        assert_eq!(g.owner_changes, 1);
    }

    /// scensim #176: the datagram log is off unless `SCENSIM_TICK_GATE_LOG` turns it on, and
    /// off it logs nothing.
    #[test]
    fn the_datagram_log_is_off_by_default() {
        for v in [None, Some(""), Some("0"), Some("false"), Some("no")] {
            assert!(!log_switch(v), "{v:?}");
        }
        let mut g = TickGate::bind_with("127.0.0.1:0", Duration::from_millis(300), false).unwrap();
        let addr = g.sock.local_addr().unwrap();
        let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
        peer.send_to(b"HELLO", addr).unwrap();
        peer.send_to(b"DONE 5 walker 0 -1.5 1.5", addr).unwrap();
        peer.send_to(b"nonsense", addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        g.drain();
        assert_eq!(g.logged, 0);
        assert_eq!(g.commands()["walker"].frame, 5, "the gate works as before");
    }

    /// scensim #176: on, every datagram is logged with its source, frame and each command's
    /// speed and verdict, and the gate does the same as with the log off.
    #[test]
    fn the_datagram_log_names_the_source_frame_speed_and_verdict() {
        for v in ["1", "true", "TRUE", "yes", "on"] {
            assert!(log_switch(Some(v)), "{v}");
        }
        let mut g = TickGate::bind_with("127.0.0.1:0", Duration::from_millis(300), true).unwrap();
        let addr = g.sock.local_addr().unwrap();
        let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
        peer.send_to(b"HELLO", addr).unwrap();
        peer.send_to(b"DONE 5 walker 0 -1.5 1.5", addr).unwrap();
        peer.send_to(b"DONE 4 walker 1.74 -1.5 1.5", addr).unwrap(); // older than 5: kept out
        peer.send_to(b"nonsense", addr).unwrap();
        std::thread::sleep(Duration::from_millis(20));
        g.drain();
        assert_eq!(g.logged, 4);
        assert_eq!(g.commands()["walker"].command.speed, 0.0);
        let from = peer.local_addr().unwrap();
        let d = Datagram::parse(b"DONE 4 walker 1.74 -1.5 1.5");
        let line = TickGate::datagram_line(from, Some(3), &d, &["older"]);
        assert!(line.contains(&from.to_string()), "{line}");
        assert!(line.contains("DONE 4"), "{line}");
        assert!(line.contains("walker speed 1.74"), "{line}");
        assert!(line.contains("older"), "{line}");
        assert!(line.contains("step frame 3"), "{line}");
        let bad = Datagram::parse(b"nonsense");
        let line = TickGate::datagram_line(from, None, &bad, &[]);
        assert!(
            line.contains("refused") && line.contains("nonsense"),
            "{line}"
        );
    }

    #[test]
    fn a_tick_waits_only_for_an_attached_follower_behind_the_frame() {
        let t0 = Instant::now();
        let mut s = GateState::default();
        assert!(!s.holds(10, t0), "no follower: no wait");
        s.apply(GateMsg::Hello, t0);
        assert!(s.holds(10, t0), "joined, nothing finished yet");
        s.apply(GateMsg::Done(9), t0);
        assert!(s.holds(10, t0));
        s.apply(GateMsg::Done(10), t0);
        assert!(!s.holds(10, t0));
        s.apply(GateMsg::Done(8), t0);
        assert_eq!(
            s.done,
            Some(10),
            "a late datagram never moves the frame back"
        );
        s.apply(GateMsg::Bye, t0);
        assert!(!s.holds(11, t0));
    }

    #[test]
    fn a_silent_follower_is_taken_as_gone() {
        let t0 = Instant::now();
        let mut s = GateState::default();
        s.apply(GateMsg::Done(3), t0);
        assert!(s.holds(4, t0));
        assert!(!s.holds(4, t0 + SILENT_LEAVES + Duration::from_millis(1)));
    }

    #[test]
    fn the_gate_waits_until_the_frame_is_done_and_not_longer() {
        let mut g = TickGate::bind("127.0.0.1:0", Duration::from_millis(500)).unwrap();
        let addr = g.sock.local_addr().unwrap();
        let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
        peer.send_to(b"HELLO", addr).unwrap();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            peer.send_to(b"DONE 7", addr).unwrap();
        });
        let start = Instant::now();
        g.wait_for(7);
        let took = start.elapsed();
        t.join().unwrap();
        // waited for the DONE; ended by it, not by the 500 ms timeout: the miss count says so,
        // not a stopwatch (issue 237)
        assert!(took >= Duration::from_millis(40), "{took:?}");
        assert_eq!(g.missed, 0);
        // Nothing for frame 8: the wait ends at the timeout and is counted.
        g.wait_for(8);
        assert_eq!(g.missed, 1);
    }

    #[test]
    fn a_step_waits_for_the_frame_the_last_step_ended_on_not_for_ticks_between() {
        // 092 K4: the follower finishes the frames the truth stream reports, one per step. A
        // spawn's settling ticks (frames 11 to 14 here) and a step's substeps carry no truth
        // frame, so waiting for them cost a timeout each.
        let gate = TickGate::bind("127.0.0.1:0", Duration::from_millis(300)).unwrap();
        let addr = gate.sock.local_addr().unwrap();
        let mut g = StepGate::new(gate);
        let peer = UdpSocket::bind("127.0.0.1:0").unwrap();
        peer.send_to(b"HELLO", addr).unwrap();
        g.before_step(); // the first step: nothing ended yet, no wait
        g.after_step(Some(10)); // its last tick was frame 10, which the truth stream reports
        peer.send_to(b"DONE 10", addr).unwrap();
        // settling ticks after spawns: frames 11 to 14, neither recorded nor waited for
        g.before_step();
        // ended by the DONE, not the timeout (issue 237)
        assert_eq!(g.gate.missed, 0);
        // a step with 3 substeps ends on 17; the follower has not finished it: one miss, once
        g.after_step(Some(17));
        g.before_step();
        assert_eq!(g.gate.missed, 1);
        g.reset();
        g.before_step(); // a new world: nothing to wait for
        assert_eq!(g.gate.missed, 1);
        assert_eq!(g.last_step_frame(), None);
    }

    #[test]
    fn a_tick_waits_for_every_follower() {
        let mut g = TickGate::bind("127.0.0.1:0", Duration::from_millis(500)).unwrap();
        let addr = g.sock.local_addr().unwrap();
        let fast = UdpSocket::bind("127.0.0.1:0").unwrap();
        let slow = UdpSocket::bind("127.0.0.1:0").unwrap();
        fast.send_to(b"HELLO", addr).unwrap();
        slow.send_to(b"HELLO", addr).unwrap();
        fast.send_to(b"DONE 5", addr).unwrap();
        let t = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(80));
            slow.send_to(b"DONE 5", addr).unwrap();
            slow
        });
        let start = Instant::now();
        g.wait_for(5);
        let took = start.elapsed();
        let slow = t.join().unwrap();
        assert!(
            took >= Duration::from_millis(70),
            "the tick waited for the slower follower: {took:?}"
        );
        // ended by its DONE, not the timeout (issue 237)
        assert_eq!(g.missed, 0);
        assert_eq!(g.followers().len(), 2);
        // Only the slow follower is behind on frame 6: the miss is counted against it.
        fast.send_to(b"DONE 6", addr).unwrap();
        g.wait_for(6);
        assert_eq!(g.missed, 1);
        let behind = g.followers()[&slow.local_addr().unwrap()].missed;
        let ahead = g.followers()[&fast.local_addr().unwrap()].missed;
        assert_eq!((behind, ahead), (1, 0));
        // One leaves: the other alone decides.
        slow.send_to(b"BYE", addr).unwrap();
        fast.send_to(b"DONE 7", addr).unwrap();
        g.wait_for(7);
        // ended by the DONE, not the timeout (issue 237)
        assert_eq!(g.missed, 1);
    }
}
