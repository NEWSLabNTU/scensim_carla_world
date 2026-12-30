# scensim_carla_world

[CARLA](https://carla.org/) 0.9.16 behind the world protocol of
[scensim](https://github.com/NEWSLabNTU/scensim): the CARLA
**world server**. It loads the town, spawns and moves the scenario's vehicles and people
(SSv2's NPCs teleported or tracked with physics, Traffic Manager autopilots, Autoware-driven
`agent` vehicles), sets traffic lights, weather and road friction, ticks CARLA synchronously
and reports contacts. It is the only code of the project that uses carla-rust.

One server per CARLA: it holds `/tmp/scensim-locks/carla-<host>-<port>.lock` for its whole
life, and exits 75 for its supervisor when CARLA goes away.

```bash
git submodule update --init --recursive   # deps/scensim_world_protocol
just build
play_launch launch scensim_carla_world scensim_carla_world.launch.xml port:=5591 carla_port:=2000
scensim_world_check conformance tcp://127.0.0.1:5591 --map <map dir>   # from scensim_world_protocol
```

| Path | What |
|---|---|
| `scensim_carla_world/` | The ROS package (ament_cargo): the server, `launch/scensim_carla_world.launch.xml`, `config/scensim_carla_world.yaml`, the measured blueprint table `config/blueprint_boxes_0.9.16.yaml` |
| `scripts/measure_blueprint_boxes.py` | Re-measures that table (boxes and axles) from a running CARLA |
| `deps/scensim_world_protocol` | The protocol and its Rust shell (`scensim_core`), a submodule |
| `deps/sim_vehicle_spec` | The vehicle specs; the ego's `carla_physics.yaml` comes from here, a submodule |

The CARLA version is the `carla-0916` feature of the `carla` dependency (`Cargo.toml`); a
`CARLA_DIR` in the environment breaks the build (carla-sys reads it as a source tree).

## The ego's physics

A scenario's ego can run the car its vehicle spec describes (roadmap 051, K3). The server's
ROS parameter `vehicle_physics` names a `carla_physics.yaml` (for the Tesla, the installed
`sim_vehicle_spec/generated/tesla_model3/carla_physics.yaml`); the default, `none`, leaves
the blueprint's own physics, so runs made before the specs drive the same cars. Given a
file, the server applies it before the spawn's settling tick, reads it back after that tick
and refuses an actor that differs. The spawn reply names the spec's `spec_hash`, which the
bridge compares with the vehicle side's.

The server then keeps it on. CARLA 0.9.16 puts a blueprint's own tire friction (3.5 for the
Model 3) back on live cars of that blueprint whenever another one spawns, by any client (the
rest of the physics stays; a sensor, a walker or another blueprint resets nothing). So after
each spawn of its own, before the settling tick, and after each tick whose world snapshot
shows a new actor id (someone else's spawn), the server reads every spec'd car back and
re-applies the file -- times the road's friction factor -- to any that lost it, and logs
`'<name>' lost its vehicle spec's physics when ... spawned`. Its own spawns cost the cars
nothing; another client's costs one tick. `scripts/check_spec_tires.py` checks it on a live
CARLA (the ego, two agent Model 3s, a scenario NPC, another client's Model 3 and Audi).

## Time and episodes

Simulation time is `nanos(elapsed_seconds) + BASE_NS` (`scensim_core::sim_time`); the episode is
CARLA's world id, in `LoadWorldReply.episode_id` and `StepReply.episode_id`. A world load
starts a new episode, and every vehicle stack of the old one ends (acb_bridge exits).

## Weather

`SetWeather` takes a CARLA preset by name (`ClearNoon`, `CloudySunset`, `HardRainNight`, ...;
any case, `_`/`-`/spaces ignored) or CARLA's `WeatherParameters` fields by name; fields not
named keep their current values. `GetWeather` returns all fourteen and the preset they
match. Through the bridge:

```bash
ros2 service call /scenario_world_bridge/set_weather scensim_interfaces/srv/SetWeather "{preset: ClearNoon}"
ros2 service call /scenario_world_bridge/set_weather scensim_interfaces/srv/SetWeather \
    "{names: [cloudiness, sun_altitude_angle], values: [30.0, 60.0]}"
```

| field | range |
|---|---|
| `cloudiness`, `precipitation` (rain), `precipitation_deposits` (puddles), `wind_intensity`, `fog_density`, `wetness` | 0-100 |
| `fog_distance` | metres where fog starts |
| `sun_azimuth_angle` | degrees, 0-360 |
| `sun_altitude_angle` | degrees, -90 (midnight) to 90 (midday) |
| `fog_falloff`, `scattering_intensity`, `mie_scattering_scale`, `rayleigh_scattering_scale`, `dust_storm` | as CARLA's [`WeatherParameters`](https://carla.readthedocs.io/en/0.9.16/python_api/#carla.WeatherParameters) |

The server keeps the weather asked for -- `weather:` in `scensim_carla_world.yaml` (checked at
start), then the last `SetWeather` -- and applies it again after every world load and
reconnect.

A scenario's own weather (`SetEnvironment`, OpenSCENARIO's units) is checked against each
field's range before CARLA sees it: an angle is in radians, so a sun elevation of 60, meant as
degrees, is refused, saying `60 deg would be 1.0472 rad`. `SetWeather`'s fields above are
CARLA's own and stay in degrees. The weather is read back as CARLA shows it, both right after the
send and again after the next step's tick (`READBACK_AFTER_STEP`; CARLA 0.9.16 sends a weather
change without waiting, so the first read can predate it). A sun altitude past a pole reads back
as the sun on the other side: 3437.7 deg stored reads back as elevation -17.7 deg (-0.3097 rad).

## Start speeds

`INITIAL_SPEED` (scensim issue 204): an entity whose Init SpeedAction gives it a speed starts at
it, not at rest. A `COMMANDED` body's integrator starts there. A car CARLA's physics moves (the
ego, an agent's or the autopilot's) is parked at its spawn (full brake and hand brake), so:

- when the bridge gives the speed, before the start, the car leaves its park, once it has
  settled from its 0.3 m spawn drop (0.5 s), and stands still on its own: released cars held
  within 4 mm over 5 s up to 6.6 deg of pitch on Town03's hill. One steeper than 7 deg is
  refused by name;
- at the start, it gets the speed along its forward vector, raised by the share its wheels take
  as they spin up from rest (k = n m_w / 2 / (M + n m_w / 2), from its own wheel count and mass,
  with PhysX's 20 kg wheels; 0.0212 for the Model 3), so it reads the speed once they turn;
  the log names the speed set and k. The velocity and a zero spin go in one synchronous batch
  (`apply_batch_sync`), applied before the start step's tick: LibCarla's `set_target_velocity`
  is fire-and-forget, and CARLA applied it after the tick now and then, so the start frame read
  0 m/s (scensim #77);
- PhysX lets the brakes go over about 0.1 s, so a start less than that after the release is
  refused by name, as is one before the car has settled. An ego that waits for its engagement
  has seconds.

Measured with the conformance check: on Town01 the start frame reads 4.999 and 9.998 m/s,
4.979 and 9.948 m/s 1 s later with no command.

## Doors

`DOORS` (scensim #387): `SetDoor` opens or closes one door of a car (FL, FR, RL, RR) or all of
them, from the next tick. CARLA has no blueprint attribute for doors, and its `open_door` on a
model without them does nothing and reports nothing, so the server keeps a measured list per
CARLA version (`backend/carla/doors.rs`) and answers `DOOR_UNSUPPORTED_VEHICLE`, naming the
blueprint, for any other car. CARLA 0.9.16 opens the doors of 12 of its 33 four-wheeled
blueprints (not `vehicle.tesla.model3`); CARLA 1.0 opens 14 of 18, `vehicle.tesla.model3`
among them.

An open door is a collision body and lidar sees it, but the car's bounding box does not grow,
so anything that works from bounding boxes (SSv2's collision condition among them) does not
see it.

On CARLA 1.0 the car's own collision sensor does not see a strike on its open door either
(scensim #403). `OpenDoorPhys` detaches the door into a body of its own, and that body's hits
are not reported to the car. The struck NPC's sensor does see it: the strike shows in the
contact report's `npc_contacts`, with `name` the car, and not in `contacts`. Only tracked NPC
vehicles carry a sensor (`npc_contact_sensors`, on by default), so a pedestrian, an untracked
NPC or a prop struck by an open door is reported by neither. CARLA 0.9.16 has not been
measured.

## Another machine

The world REP binds `127.0.0.1` by default. `world_bind:=<host>` (or `WORLD_BIND`; scensim's
host setting `world.bind`) binds it to another address, this host's LAN address or `0.0.0.0`,
so a bridge on another machine can drive this CARLA (`world_endpoint:=tcp://<host>:<port>`
there). The sensor-release channel follows the bind host unless the config file names its
endpoints. A non-loopback bind logs a `WARN`: the protocol has no authentication, so use it only
on a trusted, isolated LAN, never a routed or shared network. A remote client that dies without
releasing the world holds it until its lease ends (15 s): its process can only be checked on its
own host.

The tick gate (UDP, `SCENSIM_TICK_GATE=<host:port>`, off by default) has no authentication
either: a gate bound beyond loopback logs the same kind of `WARN` (scensim #179). scensim's stack
binds it on 127.0.0.1 unless its host setting `tick_gate.bind` names another address.

## Diagnostics

`SCENSIM_TICK_GATE_LOG=1` (or `true`, `yes`, `on`) in the world server's environment is a
diagnostic switch, off by default. With it on, every datagram the tick gate reads gives one
`INFO` line with:

- the source address and port;
- the step frame current when the datagram was read;
- the datagram's word and frame;
- for each command: the entity, speed, heading and acceleration limit, and what the gate did
  with it (`taken`, `stale` or `older`).

A datagram the gate refuses whole says why. The gate takes the same commands with the log on or
off. It names which follower sends what; it was added when a leftover attachment's commands
moved a run's walker (scensim #176).

Without the switch, the gate still says when two followers command one entity (scensim #178).
The follower whose `HELLO` came last owns the entity. Any other follower's commands for it are
refused and logged at `WARN` with both sources, and so is an entity passing to another owner.
Both are counted in the step reply's `command_counts` (`foreign`, `owner_changes`), which
scensim reads into the run's result.

## Spectator

`spectator: follow | once | off` and `spectator_height` (m, default 50) in
`scensim_carla_world.yaml` move CARLA's spectator straight down over the ego -- with no ego, the
first vehicle spawned, then the first entity -- after every step (`follow`) or once per
target (`once`); `off`, the default, leaves it alone. A camera someone moved (more than 0.1 m
or 1 deg from where the server put it) stays theirs until the next `LoadWorld`.

## Map props

Some towns place movable props in the level itself: Town01 has plastic chairs (0.5 kg),
tables (5 kg) and cones (24 kg) by the road, CARLA type `static.prop.mesh`. No scenario
declares them, so SSv2 cannot see them, and an NPC that brushes one can knock it into the
ego's lane. `map_props: frozen | live` in `scensim_carla_world.yaml` decides what happens to
them. `frozen`, the default, turns physics off on every `static.prop.mesh` the server did not
spawn, after each world load (every `LoadWorld`, so a world CARLA reloaded or restarted with
is covered too), and logs the count:

    Map props: froze 115 of 115 static.prop.mesh actor(s) in Town01 (map_props: frozen)

They keep their colliders and stay where the level put them. `live` leaves them to CARLA, as
before 2026-11-16. It is a world-server setting, not a host one, because it changes results;
`scensim run` records it in each run's provenance (`world_server.map_props`). Props a scenario
spawns are never touched, and a contact with a prop still counts.
