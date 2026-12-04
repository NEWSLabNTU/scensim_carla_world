//! The run's world seed (scensim #29). `LoadWorld` carries the sample record's world seed
//! (`seed`, when `has_seed`); CARLA's only randomness here is the Traffic Manager's, which takes
//! the run's seed when there is one and the config's (`traffic_manager.seed`) otherwise: the
//! run's wins. The reply says which (`seed_source` "run" or "config").

/// The seed `LoadWorld` carries: `seed` when `has_seed`, else none.
pub fn requested(has_seed: bool, seed: u64) -> Option<u64> {
    has_seed.then_some(seed)
}

/// The Traffic Manager's seed and where it came from: the run's, else the config's.
pub fn applied(run: Option<u64>, config: u64) -> (u64, &'static str) {
    match run {
        Some(seed) => (seed, "run"),
        None => (config, "config"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_runs_seed_wins_over_the_config() {
        assert_eq!(applied(Some(7), 2017), (7, "run"));
        assert_eq!(applied(Some(0), 2017), (0, "run")); // 0 is a seed
    }

    #[test]
    fn without_one_the_config_seeds_the_traffic_manager() {
        assert_eq!(applied(None, 2017), (2017, "config"));
    }

    #[test]
    fn the_request_says_whether_it_carries_one() {
        assert_eq!(requested(true, 9), Some(9));
        assert_eq!(requested(false, 9), None);
    }
}
