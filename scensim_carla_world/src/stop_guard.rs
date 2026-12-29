//! The stop's deadline (issue #330): once a stop has begun, this process ends within
//! [`STOP_DEADLINE`], or at once on a second signal, whether or not its CARLA still answers,
//! and whatever call is in progress when the stop begins.
//!
//! A stop begins at the first signal, or, for a stop asked over the protocol (`Shutdown`),
//! when the undo begins. The serve loop sees the signal only between calls, and the undo
//! (`CarlaBackend::shutdown`) is a chain of CARLA calls on the main thread: with CARLA gone,
//! each can wait out the 30 s client time-out, and a LibCarla lock can make one wait for
//! good. So the guard is a thread armed when the process starts ([`arm_at_start`]): it counts
//! the deadline from the stop's beginning, not from the undo's. Armed only when the undo
//! began (349a071b), it never fired on CARLA 1.0 on 2026-12-28: four signals came while a
//! `world.tick()` waited out its 30 s time-out, and the server exited 31 s after the first.
//! When it fires, it logs the step the stop is in and the steps it skips, then ends the
//! process with `_exit` (status 69, `STOPPED_WITHOUT_UNDO_EXIT`), as the hung-tick path does
//! (no C++ destructors, no RPC on a dead connection).

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

/// How long a stop may take, from its first signal (or the undo's beginning), before the
/// guard ends the process. On a live CARLA the whole undo took at most 3.6 ms in the 19 stops
/// in one host's logs that finished it (6 of them handing synchronous mode back; CARLA
/// 0.9.16, 2026-11-20 to 2026-12-06), and a tick is one frame: the deadline is over 2000
/// times that, and above a 2 s version probe plus a 5 s gap trace close.
pub const STOP_DEADLINE: Duration = Duration::from_secs(10);

/// How often the guard looks at the clock and the signal count.
const POLL: Duration = Duration::from_millis(50);

/// The stop's steps, in order: the call the serve loop is in when the stop begins, then the
/// undo's (`CarlaBackend::shutdown`).
pub const STEPS: &[&str] = &[
    "the call in progress",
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

/// Where the stop is: an index into [`STEPS`].
pub struct Progress(AtomicUsize);

impl Progress {
    pub const fn new() -> Self {
        Self(AtomicUsize::new(0))
    }

    /// The stop enters `step` (one of [`STEPS`]; an unknown name leaves it where it was).
    pub fn enter(&self, step: &str) {
        if let Some(i) = STEPS.iter().position(|s| *s == step) {
            self.0.store(i, Ordering::SeqCst);
        }
    }

    /// The step the stop is in, and the ones after it.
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

/// This process's stop.
pub static PROGRESS: Progress = Progress::new();

/// What starts a stop: the signals received (the handler counts each), or the undo of a stop
/// asked over the protocol.
pub struct Stop {
    signals: AtomicUsize,
    begun: AtomicBool,
}

impl Stop {
    pub const fn new() -> Self {
        Self {
            signals: AtomicUsize::new(0),
            begun: AtomicBool::new(false),
        }
    }

    /// A signal arrived (async-signal context: an atomic add only).
    pub fn signal(&self) {
        self.signals.fetch_add(1, Ordering::SeqCst);
    }

    /// The undo begins (a stop with no signal starts here).
    pub fn begin(&self) {
        self.begun.store(true, Ordering::SeqCst);
    }

    fn signals(&self) -> usize {
        self.signals.load(Ordering::SeqCst)
    }
}

impl Default for Stop {
    fn default() -> Self {
        Self::new()
    }
}

/// This process's stop.
pub static STOP: Stop = Stop::new();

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
            Reason::Deadline(d) => format!("the stop passed its {} s deadline", d.as_secs_f64()),
            Reason::SecondSignal => "a second signal arrived during the stop".to_string(),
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

/// Arm the guard when the process starts: a thread that waits for the stop to begin (a first
/// signal, or [`Stop::begin`]), then calls `fire` once `deadline` has passed since, or once
/// another signal arrives, whichever comes first. A stop begun with no signal ends at its
/// first signal. It never returns once a stop has begun: the process ends either way.
pub fn arm_at_start<F>(
    deadline: Duration,
    stop: &'static Stop,
    progress: &'static Progress,
    fire: F,
) -> std::thread::JoinHandle<()>
where
    F: FnOnce(Fired) + Send + 'static,
{
    std::thread::Builder::new()
        .name("stop-guard".into())
        .spawn(move || {
            let (began, ends_at) = loop {
                let n = stop.signals();
                if n > 0 {
                    break (Instant::now(), 2);
                }
                if stop.begun.load(Ordering::SeqCst) {
                    break (Instant::now(), 1);
                }
                std::thread::sleep(POLL);
            };
            let reason = loop {
                if stop.signals() >= ends_at {
                    break Reason::SecondSignal;
                }
                if began.elapsed() >= deadline {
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
        let s = stop();
        s.signal();
        let started = Instant::now();
        arm_at_start(Duration::from_millis(200), s, progress, move |f| {
            tx.send(f).unwrap()
        });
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
        let s = stop();
        s.signal();
        let (tx, rx) = mpsc::channel();
        arm_at_start(Duration::from_secs(60), s, progress, move |f| {
            tx.send(f).unwrap()
        });
        std::thread::sleep(Duration::from_millis(120));
        assert!(rx.try_recv().is_err(), "fired before the second signal");
        s.signal();
        let fired = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("the guard did not fire on the second signal");
        assert_eq!(fired.reason, Reason::SecondSignal);
        assert_eq!(fired.during, "async mode");
    }

    #[test]
    fn does_not_fire_before_the_deadline_without_a_second_signal() {
        let s = stop();
        s.signal();
        let (tx, rx) = mpsc::channel();
        arm_at_start(Duration::from_secs(60), s, leak(), move |f| {
            tx.send(f).unwrap()
        });
        assert!(rx.recv_timeout(Duration::from_millis(400)).is_err());
    }

    fn stop() -> &'static Stop {
        Box::leak(Box::new(Stop::new()))
    }

    /// #330, 2026-12-28 on CARLA 1.0: four signals arrived while a `world.tick()` waited out
    /// its 30 s time-out, and the guard, armed only once the serve loop returned, never
    /// fired. Armed at start, it counts the deadline from the first signal, whatever call is
    /// in progress.
    #[test]
    fn armed_at_start_counts_the_deadline_from_the_first_signal() {
        let (s, progress) = (stop(), leak());
        let (tx, rx) = mpsc::channel();
        arm_at_start(Duration::from_millis(200), s, progress, move |f| {
            tx.send(f).unwrap()
        });
        assert!(
            rx.recv_timeout(Duration::from_millis(400)).is_err(),
            "fired with no stop begun"
        );
        let first = Instant::now();
        s.signal();
        let fired = rx
            .recv_timeout(Duration::from_secs(3))
            .expect("the guard did not fire after the first signal's deadline");
        assert!(first.elapsed() >= Duration::from_millis(200));
        assert_eq!(fired.reason, Reason::Deadline(Duration::from_millis(200)));
        assert_eq!(fired.during, "the call in progress");
        assert_eq!(fired.skipped, &STEPS[1..]);
    }

    #[test]
    fn armed_at_start_fires_at_once_on_a_second_signal_during_a_call() {
        let s = stop();
        let (tx, rx) = mpsc::channel();
        arm_at_start(Duration::from_secs(60), s, leak(), move |f| {
            tx.send(f).unwrap()
        });
        s.signal();
        std::thread::sleep(Duration::from_millis(150));
        assert!(rx.try_recv().is_err(), "fired on the first signal");
        s.signal();
        let fired = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("the guard did not fire on the second signal");
        assert_eq!(fired.reason, Reason::SecondSignal);
        assert_eq!(fired.during, "the call in progress");
    }

    /// Two signals before the guard looks (it polls every 50 ms) still count as two.
    #[test]
    fn two_quick_signals_fire_at_once() {
        let s = stop();
        s.signal();
        s.signal();
        let (tx, rx) = mpsc::channel();
        arm_at_start(Duration::from_secs(60), s, leak(), move |f| {
            tx.send(f).unwrap()
        });
        let fired = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("the guard did not fire on two signals");
        assert_eq!(fired.reason, Reason::SecondSignal);
    }

    /// A stop asked over the protocol (`Shutdown`) has no signal: the guard starts at the
    /// undo, and the first signal after that is the one that ends it at once.
    #[test]
    fn a_stop_without_a_signal_starts_the_deadline_at_begin() {
        let (s, progress) = (stop(), leak());
        let (tx, rx) = mpsc::channel();
        arm_at_start(Duration::from_secs(60), s, progress, move |f| {
            tx.send(f).unwrap()
        });
        progress.enter("weather");
        s.begin();
        std::thread::sleep(Duration::from_millis(150));
        assert!(rx.try_recv().is_err(), "fired at begin");
        s.signal();
        let fired = rx
            .recv_timeout(Duration::from_secs(2))
            .expect("the guard did not fire on a signal after begin");
        assert_eq!(fired.reason, Reason::SecondSignal);
        assert_eq!(fired.during, "weather");
    }

    #[test]
    fn progress_names_known_steps_only() {
        let p = Progress::new();
        assert_eq!(p.at().0, "the call in progress");
        p.enter("no such step");
        assert_eq!(p.at().0, "the call in progress");
        p.enter("process exit");
        assert_eq!(p.at(), ("process exit", vec![]));
    }

    #[test]
    fn the_deadline_is_far_above_a_live_undo() {
        // 3.6 ms: the longest finished undo on a live CARLA in this host's logs (above).
        assert!(STOP_DEADLINE >= Duration::from_millis(36) * 100);
        assert!(STOP_DEADLINE >= Duration::from_secs(2) + Duration::from_secs(5));
    }
}
