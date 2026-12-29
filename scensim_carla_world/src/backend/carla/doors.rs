//! Vehicle doors (scensim #387): which blueprints have doors CARLA can open, per CARLA version,
//! and the protocol's door as CARLA's.
//!
//! CARLA has no blueprint attribute for doors, and `open_door` on a model without them does
//! nothing and reports nothing. So the lists below are measured: a blueprint is listed when
//! opening its front-left door added lidar returns beside the car (2026-12-29, CARLA 0.9.16 and
//! 1.0; the measurement is on scensim #387). On all but the firetrucks and 1.0's kia.niro a car
//! driving past also hit the open door. An open door is a collision body and lidar sees it, but
//! the car's bounding box does not grow.

use crate::proto::scensim_world as wire;

/// The 0.9.16 blueprints with doors: 12 of its 33 four-wheeled vehicles.
#[cfg(feature = "carla-0916")]
pub const DOOR_BLUEPRINTS: &[&str] = &[
    "vehicle.carlamotors.firetruck",
    "vehicle.dodge.charger_2020",
    "vehicle.dodge.charger_police_2020",
    "vehicle.ford.ambulance",
    "vehicle.ford.crown",
    "vehicle.lincoln.mkz_2020",
    "vehicle.mercedes.coupe_2020",
    "vehicle.mercedes.sprinter",
    "vehicle.mini.cooper_s_2021",
    "vehicle.nissan.patrol_2021",
    "vehicle.tesla.cybertruck",
    "vehicle.volkswagen.t2_2021",
];

/// The 1.0 blueprints with doors: 14 of its 18 four-wheeled vehicles.
#[cfg(feature = "carla-10")]
pub const DOOR_BLUEPRINTS: &[&str] = &[
    "vehicle.ambulance.ford",
    "vehicle.carlacola.actors",
    "vehicle.dodge.charger",
    "vehicle.dodgecop.charger",
    "vehicle.firetruck.actors",
    "vehicle.kia.niro",
    "vehicle.lincoln.mkz",
    "vehicle.mini.cooper",
    "vehicle.nissan.patrol",
    "vehicle.sprinter.mercedes",
    "vehicle.taxi.ford",
    "vehicle.tesla.model3",
    "vehicle.ue4.ford.crown",
    "vehicle.ue4.mercedes.ccc",
];

/// Whether CARLA opens this blueprint's doors.
pub fn has_doors(type_id: &str) -> bool {
    DOOR_BLUEPRINTS.contains(&type_id)
}

/// The protocol's door as CARLA's; `None` for `DOOR_UNSPECIFIED`.
pub fn carla_door(door: wire::Door) -> Option<carla::rpc::VehicleDoor> {
    use carla::rpc::VehicleDoor as V;
    match door {
        wire::Door::Fl => Some(V::FL),
        wire::Door::Fr => Some(V::FR),
        wire::Door::Rl => Some(V::RL),
        wire::Door::Rr => Some(V::RR),
        wire::Door::All => Some(V::All),
        wire::Door::Unspecified => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "carla-0916")]
    #[test]
    fn the_0916_list_is_the_measured_one() {
        assert_eq!(DOOR_BLUEPRINTS.len(), 12);
        assert!(!has_doors("vehicle.tesla.model3"));
        assert!(has_doors("vehicle.lincoln.mkz_2020"));
        assert!(!has_doors("vehicle.lincoln.mkz"));
    }

    #[cfg(feature = "carla-10")]
    #[test]
    fn the_10_list_is_the_measured_one() {
        assert_eq!(DOOR_BLUEPRINTS.len(), 14);
        assert!(has_doors("vehicle.tesla.model3"));
        assert!(!has_doors("vehicle.ue4.audi.tt"));
        assert!(!has_doors("vehicle.fuso.mitsubishi"));
    }

    #[test]
    fn walkers_and_props_have_no_doors() {
        assert!(!has_doors("walker.pedestrian.0001"));
        assert!(!has_doors("static.prop.trafficcone01"));
        assert!(!has_doors(""));
    }

    #[test]
    fn every_named_door_maps_and_unspecified_does_not() {
        use carla::rpc::VehicleDoor as V;
        assert!(matches!(carla_door(wire::Door::Fl), Some(V::FL)));
        assert!(matches!(carla_door(wire::Door::Fr), Some(V::FR)));
        assert!(matches!(carla_door(wire::Door::Rl), Some(V::RL)));
        assert!(matches!(carla_door(wire::Door::Rr), Some(V::RR)));
        assert!(matches!(carla_door(wire::Door::All), Some(V::All)));
        assert!(carla_door(wire::Door::Unspecified).is_none());
    }
}
