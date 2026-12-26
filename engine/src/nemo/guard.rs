//! A guard over a submission in which the GPU waits for the CPU.
//!
//! A written token is one submission: at each stage the GPU waits for the experts that the CPU computes, or reads from the
//! drive. Windows resets a card whose work does not end within two seconds, and with it every program that uses it. A PC that
//! is swamped, or a drive that stops for a moment, can hold the CPU's part up that long. So a thread looks ten times a second
//! whether a submission has been waiting for a second; then it lets the GPU go on, over rows that are nobody's. Whoever
//! gave the submission is told, and gives the same work once more in pieces that wait for nothing: the state it began from
//! is whole, so the text is the same.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::SeqCst};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// How often the thread looks.
const LOOKS: Duration = Duration::from_millis(100);

struct Shared {
    since: Instant,
    /// When the submission was given, in ns behind `since`; 0: none is under way.
    given: AtomicU64,
    /// Held while the CPU lets the GPU go on at one place, and while the thread does at all of them; whether it has.
    let_go: Mutex<bool>,
    end: AtomicBool,
}

pub struct Guard(Arc<Shared>);

impl Guard {
    /// `release` lets the GPU go on wherever it waits; it is called from a thread of its own, at most once for a submission,
    /// when that has been under way for `most`.
    pub fn new(most: Duration, release: impl Fn() + Send + 'static) -> Guard {
        let shared = Arc::new(Shared { since: Instant::now(), given: AtomicU64::new(0), let_go: Mutex::new(false), end: AtomicBool::new(false) });
        let seen = shared.clone();
        std::thread::spawn(move || {
            first_in_line();
            while !seen.end.load(SeqCst) {
                std::thread::sleep(LOOKS.min(most / 4));
                let late = |given: u64| given != 0 && seen.since.elapsed().as_nanos() as u64 > given + most.as_nanos() as u64;
                if late(seen.given.load(SeqCst)) {
                    let mut gone = seen.let_go.lock().unwrap();
                    // Asked again under the lock: the submission may have ended, or another begun, meanwhile.
                    if !*gone && late(seen.given.load(SeqCst)) {
                        *gone = true;
                        release();
                    }
                }
            }
        });
        Guard(shared)
    }

    /// A submission is given in which the GPU will wait for the CPU.
    pub fn begins(&self) {
        *self.0.let_go.lock().unwrap() = false;
        self.0.given.store((self.0.since.elapsed().as_nanos() as u64).max(1), SeqCst);
    }

    /// Lets the GPU go on at one place, by `set`, unless the thread has let it go on everywhere: false then, and the work is
    /// nobody's from there on.
    pub fn goes_on(&self, set: impl FnOnce()) -> bool {
        let gone = self.0.let_go.lock().unwrap();
        if !*gone {
            set();
        }
        !*gone
    }

    /// The submission has nothing more to wait for: whether the CPU was in time everywhere.
    pub fn ends(&self) -> bool {
        self.0.given.store(0, SeqCst);
        !*self.0.let_go.lock().unwrap()
    }
}

impl Drop for Guard {
    fn drop(&mut self) {
        self.0.end.store(true, SeqCst);
    }
}

/// This thread goes before others where processors are short: that is when it is needed.
fn first_in_line() {
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadPriority(thread: isize, priority: i32) -> i32;
        }
        // Safety: this thread's own handle; 15 is THREAD_PRIORITY_TIME_CRITICAL.
        unsafe { SetThreadPriority(GetCurrentThread(), 15) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn it_lets_go_only_of_what_waits_too_long() {
        let count = Arc::new(AtomicUsize::new(0));
        let seen = count.clone();
        let guard = Guard::new(Duration::from_millis(200), move || _ = seen.fetch_add(1, SeqCst));
        // In time: a hundred short submissions one behind another, longer together than one may be.
        for _ in 0..100 {
            guard.begins();
            std::thread::sleep(Duration::from_millis(3));
            assert!(guard.goes_on(|| ()));
            assert!(guard.ends());
        }
        assert_eq!(count.load(SeqCst), 0);
        // Too late: the thread lets the GPU go on once, and what the CPU would set afterwards is not set.
        guard.begins();
        std::thread::sleep(Duration::from_millis(500));
        let mut set = false;
        assert!(!guard.goes_on(|| set = true) && !set && !guard.ends());
        assert_eq!(count.load(SeqCst), 1);
        // Nothing is under way: nothing is let go, however long it takes; and the next one is guarded anew.
        std::thread::sleep(Duration::from_millis(400));
        guard.begins();
        assert!(guard.goes_on(|| ()) && guard.ends());
        assert_eq!(count.load(SeqCst), 1);
    }
}
