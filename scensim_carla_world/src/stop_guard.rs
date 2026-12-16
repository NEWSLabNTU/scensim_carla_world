//! The stop's deadline (issue #330): once a stop has begun, this process ends within
//! [`UNDO_DEADLINE`], or at once on a second signal, whether or not its CARLA still answers.
//!
//! The undo (`CarlaBackend::shutdown`) is a chain of CARLA calls on the main thread. With
//! CARLA gone, each can wait out the 30 s client time-out, and a LibCarla lock can make one
//! wait for good; the signal handler only sets the shutdown flag, which nothing reads once
//! the undo has begun. So a world server could outlive `scensim stack --stop` holding its
//! CARLA's lock until SIGKILL. The guard is a thread armed when the undo begins: it logs the
//! step the undo is in and the steps it skips, then ends the process with `_exit` (status 69,
//! `STOPPED_WITHOUT_UNDO_EXIT`), as the hung-tick path does (no C++ destructors, no RPC on a
//! dead connection).

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// How long the undo may take before the guard ends the process. On a live CARLA the whole
/// undo took at most 3.6 ms in the 19 stops in one host's logs that finished it (6 of them
/// handing synchronous mode back; CARLA 0.9.16, 2026-11-20 to 2026-12-06): the deadline is
/// over 2000 times that, and above a 2 s version probe plus a 5 s gap trace close.
pub const UNDO_DEADLINE: Duration = Duration::from_secs(10);

/// How often the guard looks at the clock and the signal count.
const POLL: Duration = Duration::from_millis(50);

/// The undo's steps, in order (`CarlaBackend::shutdown`).
pub const STEPS: &[&str] = &[
    "probe CARLA",
    "destroy actors",
    "weather",
    "gap trace",
    "agent link",
    "traffic lights",
    "async mode",
    "Traffic Manager",
    "process exit",
];

/// Where the undo is: an index into [`STEPS`].
pub struct Progress(AtomicUsize);

impl Progress {
    pub const fn new() -> Self {
        Self(AtomicUsize::new(0))
    }

    /// The undo enters `step` (one of [`STEPS`]; an unknown name leaves it where it was).
    pub fn enter(&self, step: &str) {
        if let Some(i) = STEPS.iter().position(|s| *s == step) {
            self.0.store(i, Ordering::SeqCst);
        }
    }

    /// The step the undo is in, and the ones after it.
    pub fn at(&self) -> (&'static str, Vec<&'static str>) {
        let i = self.0.load(Ordering::SeqCst).min(STEPS.len() - 1);
        (STEPS[i], STEPS[i + 1..].to_vec())
    }
}

impl Default for Progress {
    fn default() -> Self {
        Self::new()
    }
}

/// This process's undo.
pub static PROGRESS: Progress = Progress::new();

/// Why the guard fired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Reason {
    Deadline(Duration),
    SecondSignal,
}

/// What the guard saw when it fired.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fired {
    pub reason: Reason,
    pub during: &'static str,
    pub skipped: Vec<&'static str>,
}

impl Fired {
    pub fn message(&self) -> String {
        let why = match self.reason {
            Reason::Deadline(d) => format!("the undo passed its {} s deadline", d.as_secs_f64()),
            Reason::SecondSignal => "a second signal arrived during the undo".to_string(),
        };
        let skipped = if self.skipped.is_empty() {
            "none".to_string()
        } else {
            self.skipped.join(", ")
        };
        format!(
            "Stop guard: {why}; exiting now, in step '{}' (skipped: {skipped}). CARLA may keep \
             what that step and the skipped ones would have undone",
            self.during
        )
    }
}

/// Arm the guard: a thread that calls `fire` once `deadline` has passed, or once `signals`
/// rises above its value now, whichever comes first. It never returns otherwise: the process
/// ends either way.
pub fn arm<F>(
    deadline: Duration,
    signals: Arc<AtomicUsize>,
    progress: &'static Progress,
    fire: F,
) -> std::thread::JoinHandle<()>
where
    F: FnOnce(Fired) + Send + 'static,
{
    let armed_at = Instant::now();
    let seen = signals.load(Ordering::SeqCst);
    std::thread::Builder::new()
        .name("stop-guard".into())
        .spawn(move || {
            let reason = loop {
                if signals.load(Ordering::SeqCst) > seen {
                    break Reason::SecondSignal;
                }
                if armed_at.elapsed() >= deadline {
                    break Reason::Deadline(deadline);
                }
                std::thread::sleep(POLL);
            };
            let (during, skipped) = progress.at();
            fire(Fired {
                reason,
                during,
                skipped,
            });
        })
        .expect("spawn the stop guard thread")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::mpsc;

    fn leak() -> &'static Progress {
        Box::leak(Box::new(Progress::new()))
    }

    #[test]
    fn fires_on_the_deadline_naming_the_step_and_what_it_skips() {
        let progress = leak();
        progress.enter("traffic lights");
        let (tx, rx) = mpsc::channel();
        let started = Instant::now();
        arm(
            Duration::from_millis(200),
            Arc::new(AtomicUsize::new(1)),
            progress,
            move |f| tx.send(f).unwrap(),
        );
        let fired = rx
            .recv_timeout(Duration::from_secs(3))
            .expect("the guard did not fire on its deadline");
        assert!(started.elapsed() >= Duration::from_millis(200));
        assert_eq!(fired.reason, Reason::Deadline(Duration::from_millis(200)));
        assert_eq!(fired.during, "traffic lights");
        assert_eq!(
            fired.skipped,
            ["async mode", "Traffic Manager", "process exit"]
        );
        assert!(fired
            .message()
            .contains("skipped: async mode, Traffic Manager"));
    }

    #[test]
    fn fires_at_once_on_a_second_signal() {
        let progress = leak();
        progress.enter("async mode");
        let signals = Arc::new(AtomicUsize::new(1));
        let (tx, rx) = mpsc::channel();
        arm(
            Duration::from_secs(60),
            signals.clone(),
            progress,
            move |f| tx.send(f).unwrap(),
        );
        std::thread::sleep(Duration::from_millis(120));
        assert!(rx.try_recv().is_err(), "fired before the second signal");
        signals.fetch_add(1, Ordering::SeqCst);
        let fired = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("the guard did not fire on the second signal");
        assert_eq!(fired.reason, Reason::SecondSignal);
        assert_eq!(fired.during, "async mode");
    }

    #[test]
    fn does_not_fire_before_the_deadline_without_a_second_signal() {
        let (tx, rx) = mpsc::channel();
        arm(
            Duration::from_secs(60),
            Arc::new(AtomicUsize::new(1)),
            leak(),
            move |f| tx.send(f).unwrap(),
        );
        assert!(rx.recv_timeout(Duration::from_millis(400)).is_err());
    }

    #[test]
    fn progress_names_known_steps_only() {
        let p = Progress::new();
        assert_eq!(p.at().0, "probe CARLA");
        p.enter("no such step");
        assert_eq!(p.at().0, "probe CARLA");
        p.enter("process exit");
        assert_eq!(p.at(), ("process exit", vec![]));
    }

    #[test]
    fn the_deadline_is_far_above_a_live_undo() {
        // 3.6 ms: the longest finished undo on a live CARLA in this host's logs (above).
        assert!(UNDO_DEADLINE >= Duration::from_millis(36) * 100);
        assert!(UNDO_DEADLINE >= Duration::from_secs(2) + Duration::from_secs(5));
    }
}
