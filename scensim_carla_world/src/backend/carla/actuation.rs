//! One synchronous batch of NPC actuation per request (scensim issue 127).
//!
//! LibCarla 0.9.16 sends `set_transform`, `set_target_velocity`,
//! `set_target_angular_velocity` and a vehicle's or walker's `apply_control` as asynchronous
//! calls (`AsyncCall` in `carla/client/detail/Client.cpp`): one can reach the server after the
//! tick it was meant for, and the body then moves a frame late (a kinematic body stalls a frame
//! and catches up with a double step). Only `set_simulate_physics` waits. So the world server
//! collects every NPC's commands of an `UpdateEntityStatus` into an [`Actuation`], in the order
//! it used to call them, and sends them with one `apply_batch_sync` before it answers: the
//! server has run them all before the step's tick, which comes after that answer. A command's
//! error fails only the entity it was for.

use carla::geom::{Transform, Vector3D};
use carla::rpc::{Command, VehicleControl, WalkerControl};
use std::time::Duration;

/// Batches per logged summary of their wall time (issue 127's step-time cost).
pub const STATS_WINDOW: usize = 200;

/// The batches' wall time and size, logged every [`STATS_WINDOW`] batches.
#[derive(Default)]
pub struct Stats {
    took: Vec<Duration>,
    commands: usize,
}

impl Stats {
    pub fn record(&mut self, commands: usize, took: Duration) {
        self.took.push(took);
        self.commands += commands;
        if self.took.len() >= STATS_WINDOW {
            if let Some((p50, p95, max)) = summary(&mut self.took) {
                tracing::info!(
                    "actuation: {} batches, {:.1} commands each, apply_batch_sync p50 {:.3} \
                     ms, p95 {:.3} ms, max {:.3} ms",
                    self.took.len(),
                    self.commands as f64 / self.took.len() as f64,
                    p50,
                    p95,
                    max
                );
            }
            self.took.clear();
            self.commands = 0;
        }
    }
}

/// p50, p95 and max of `took` in ms (nearest rank), or None when empty.
pub fn summary(took: &mut [Duration]) -> Option<(f64, f64, f64)> {
    if took.is_empty() {
        return None;
    }
    took.sort();
    let ms = |d: Duration| d.as_secs_f64() * 1e3;
    let rank = |q: f64| took[((q * took.len() as f64).ceil() as usize).clamp(1, took.len()) - 1];
    Some((ms(rank(0.5)), ms(rank(0.95)), ms(took[took.len() - 1])))
}

/// Each name once, in first-seen order.
pub fn dedup(names: &[String]) -> Vec<&str> {
    let mut seen = std::collections::HashSet::new();
    names
        .iter()
        .map(String::as_str)
        .filter(|n| seen.insert(*n))
        .collect()
}

/// The commands of one request, each with the entity it is for, in the order pushed.
#[derive(Default)]
pub struct Actuation {
    commands: Vec<Command>,
    owners: Vec<String>,
}

impl Actuation {
    pub fn push(&mut self, owner: &str, command: Command) {
        self.commands.push(command);
        self.owners.push(owner.to_string());
    }

    pub fn extend(&mut self, owner: &str, commands: Vec<Command>) {
        for c in commands {
            self.push(owner, c);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.commands.is_empty()
    }

    pub fn owners(&self) -> &[String] {
        &self.owners
    }

    /// The commands, in push order, and their owners, leaving the batch empty.
    pub fn take(&mut self) -> (Vec<Command>, Vec<String>) {
        (
            std::mem::take(&mut self.commands),
            std::mem::take(&mut self.owners),
        )
    }
}

/// `(entity, error)` for each entity a batch failed, in the batch's order: from a failed call,
/// every owner once; else each command whose response carries an error, its owner's first
/// error only. A command that failed fails its own entity, none other.
pub fn failures(
    owners: &[String],
    result: Result<Vec<Option<String>>, String>,
) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    match result {
        Err(e) => {
            for o in owners {
                if seen.insert(o.as_str()) {
                    out.push((o.clone(), format!("apply_batch_sync: {e}")));
                }
            }
        }
        Ok(errors) => {
            // CARLA answers one response per command; a short answer leaves the rest unfailed
            for (o, e) in owners.iter().zip(errors) {
                if let Some(e) = e {
                    if seen.insert(o.as_str()) {
                        out.push((o.clone(), e));
                    }
                }
            }
        }
    }
    out
}

/// A kinematic body's pose (`npc_motion: kinematic`, the kinematic fallback's later frames, an
/// ego overwritten).
pub fn pose(actor_id: u32, transform: Transform) -> Vec<Command> {
    vec![Command::ApplyTransform {
        actor_id,
        transform,
    }]
}

/// A blocked tracked NPC handed to kinematic: physics off, then its pose.
pub fn fallback(actor_id: u32, transform: Transform) -> Vec<Command> {
    vec![
        Command::SetSimulatePhysics {
            actor_id,
            enabled: false,
        },
        Command::ApplyTransform {
            actor_id,
            transform,
        },
    ]
}

/// A tracked vehicle's command: its pose first when it is snapped back, then its target
/// velocity and yaw rate (deg/s, as `set_target_angular_velocity`), then its steer if any.
pub fn tracked_vehicle(
    actor_id: u32,
    snap_to: Option<Transform>,
    velocity: Vector3D,
    yaw_rate_deg: f32,
    steer: Option<VehicleControl>,
) -> Vec<Command> {
    let mut out = Vec::with_capacity(4);
    if let Some(transform) = snap_to {
        out.push(Command::ApplyTransform {
            actor_id,
            transform,
        });
    }
    out.push(Command::ApplyTargetVelocity { actor_id, velocity });
    out.push(Command::ApplyTargetAngularVelocity {
        actor_id,
        angular_velocity: Vector3D {
            x: 0.0,
            y: 0.0,
            z: yaw_rate_deg,
        },
    });
    if let Some(control) = steer {
        out.push(Command::ApplyVehicleControl { actor_id, control });
    }
    out
}

/// A tracked walker's command: its pose first when it is snapped back, then its control.
pub fn tracked_walker(
    actor_id: u32,
    snap_to: Option<Transform>,
    control: WalkerControl,
) -> Vec<Command> {
    let mut out = Vec::with_capacity(2);
    if let Some(transform) = snap_to {
        out.push(Command::ApplyTransform {
            actor_id,
            transform,
        });
    }
    out.push(Command::ApplyWalkerControl { actor_id, control });
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use carla::geom::{Location, Rotation};

    fn tf(x: f32) -> Transform {
        Transform {
            location: Location { x, y: 0.0, z: 0.0 },
            rotation: Rotation {
                pitch: 0.0,
                yaw: 0.0,
                roll: 0.0,
            },
        }
    }

    fn kind(c: &Command) -> &'static str {
        match c {
            Command::SetSimulatePhysics { enabled: false, .. } => "physics off",
            Command::ApplyTransform { .. } => "transform",
            Command::ApplyTargetVelocity { .. } => "velocity",
            Command::ApplyTargetAngularVelocity { .. } => "angular velocity",
            Command::ApplyVehicleControl { .. } => "vehicle control",
            Command::ApplyWalkerControl { .. } => "walker control",
            _ => "other",
        }
    }

    fn kinds(cs: &[Command]) -> Vec<&'static str> {
        cs.iter().map(kind).collect()
    }

    fn walker_control() -> WalkerControl {
        // a plain C++ struct (direction, speed, jump) with no Default; the backend reads the
        // walker's own and changes it
        // SAFETY: all-zero is a valid WalkerControl (a zero direction, speed 0, no jump)
        unsafe { std::mem::zeroed() }
    }

    fn steer() -> VehicleControl {
        VehicleControl {
            throttle: 0.0,
            steer: 0.1,
            brake: 0.0,
            hand_brake: false,
            reverse: false,
            manual_gear_shift: false,
            gear: 0,
        }
    }

    #[test]
    fn each_path_keeps_physics_off_then_the_pose_then_the_velocities() {
        assert_eq!(kinds(&pose(1, tf(1.0))), ["transform"]);
        assert_eq!(kinds(&fallback(1, tf(1.0))), ["physics off", "transform"]);
        let v = Vector3D {
            x: 1.0,
            y: 0.0,
            z: 0.0,
        };
        assert_eq!(
            kinds(&tracked_vehicle(1, Some(tf(1.0)), v, 5.0, Some(steer()))),
            [
                "transform",
                "velocity",
                "angular velocity",
                "vehicle control"
            ]
        );
        assert_eq!(
            kinds(&tracked_vehicle(1, None, v, 5.0, None)),
            ["velocity", "angular velocity"]
        );
        assert_eq!(
            kinds(&tracked_walker(1, Some(tf(1.0)), walker_control())),
            ["transform", "walker control"]
        );
        assert_eq!(
            kinds(&tracked_walker(1, None, walker_control())),
            ["walker control"]
        );
    }

    #[test]
    fn the_batch_keeps_each_npcs_commands_in_order_among_the_others() {
        let mut a = Actuation::default();
        a.extend("van", fallback(1, tf(1.0)));
        a.extend("car", pose(2, tf(2.0)));
        let v = Vector3D {
            x: 1.0,
            y: 0.0,
            z: 0.0,
        };
        a.extend("bus", tracked_vehicle(3, Some(tf(3.0)), v, 0.0, None));
        let (cs, owners) = a.take();
        assert!(a.is_empty());
        assert_eq!(
            kinds(&cs),
            [
                "physics off",
                "transform",
                "transform",
                "transform",
                "velocity",
                "angular velocity"
            ]
        );
        assert_eq!(owners, ["van", "van", "car", "bus", "bus", "bus"]);
        let ids: Vec<u32> = cs
            .iter()
            .map(|c| match c {
                Command::SetSimulatePhysics { actor_id, .. }
                | Command::ApplyTransform { actor_id, .. }
                | Command::ApplyTargetVelocity { actor_id, .. }
                | Command::ApplyTargetAngularVelocity { actor_id, .. } => *actor_id,
                _ => 0,
            })
            .collect();
        assert_eq!(ids, [1, 1, 2, 3, 3, 3]);
    }

    fn owners(names: &[&str]) -> Vec<String> {
        names.iter().map(|s| s.to_string()).collect()
    }

    #[test]
    fn a_failed_command_in_the_middle_fails_only_its_npc() {
        let o = owners(&["van", "van", "car", "bus", "bus"]);
        let r = Ok(vec![
            None,
            None,
            Some("actor 2 not found".to_string()),
            None,
            None,
        ]);
        assert_eq!(
            failures(&o, r),
            [("car".to_string(), "actor 2 not found".to_string())]
        );
    }

    #[test]
    fn an_npc_with_two_failed_commands_is_failed_once_with_the_first() {
        let o = owners(&["bus", "bus", "car"]);
        let r = Ok(vec![
            Some("first".to_string()),
            Some("second".to_string()),
            None,
        ]);
        assert_eq!(failures(&o, r), [("bus".to_string(), "first".to_string())]);
    }

    #[test]
    fn a_failed_call_fails_every_npc_in_it_once() {
        let o = owners(&["van", "van", "car"]);
        let f = failures(&o, Err("time-out".to_string()));
        assert_eq!(
            f.iter().map(|(n, _)| n.as_str()).collect::<Vec<_>>(),
            ["van", "car"]
        );
        assert!(f[0].1.contains("time-out"));
    }

    #[test]
    fn the_summary_is_nearest_rank_and_the_names_dedup_in_order() {
        let mut t: Vec<Duration> = (1..=20).map(Duration::from_millis).collect();
        let (p50, p95, max) = summary(&mut t).unwrap();
        assert_eq!((p50, p95, max), (10.0, 19.0, 20.0));
        assert!(summary(&mut []).is_none());
        assert_eq!(
            dedup(&owners(&["van", "van", "car", "van"])),
            ["van", "car"]
        );
    }

    #[test]
    fn a_clean_batch_fails_nobody() {
        assert!(failures(&owners(&["van", "car"]), Ok(vec![None, None])).is_empty());
    }
}
