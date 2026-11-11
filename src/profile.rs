//! Profiling printouts, on standard error when `ZKTFM_PROFILE` is set: the time of
//! each commitment and opening, of each stack of WHIR within them, and the group they
//! belong to; and the stages of a process, each with the time since the process
//! started and since the stage before (`stage`), with the parts of a stage summed by
//! name (`Parts`). They change no proof and print nothing when the variable is unset.

use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Whether `ZKTFM_PROFILE` is set (read once).
pub fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("ZKTFM_PROFILE").is_some())
}

/// One line `profile <what> key=value...` on standard error, when enabled.
#[macro_export]
macro_rules! profile {
    ($($arg:tt)*) => {
        if $crate::profile::enabled() {
            eprintln!("profile {}", format!($($arg)*));
        }
    };
}

/// The first call and the last stage.
fn clock() -> &'static Mutex<(Instant, Instant)> {
    static CLOCK: OnceLock<Mutex<(Instant, Instant)>> = OnceLock::new();
    CLOCK.get_or_init(|| {
        let now = Instant::now();
        Mutex::new((now, now))
    })
}

/// The end of a stage of the process: one line `profile stage <name> t=<seconds since
/// the first stage> dt=<seconds since the stage before>`. The first call, `start`,
/// sets the clock.
pub fn stage(name: &str) {
    if !enabled() {
        return;
    }
    let mut clock = clock().lock().unwrap();
    let now = Instant::now();
    eprintln!(
        "profile stage {name} t={:.3} dt={:.3}",
        (now - clock.0).as_secs_f64(),
        (now - clock.1).as_secs_f64()
    );
    clock.1 = now;
}

/// Times summed by name, the parts of a stage: `add` a part, `print` them in one line
/// `profile parts <what> <name>=<seconds>...`.
#[derive(Default)]
pub struct Parts {
    times: BTreeMap<&'static str, Duration>,
}

impl Parts {
    pub fn add(&mut self, name: &'static str, since: Instant) {
        *self.times.entry(name).or_default() += since.elapsed();
    }

    pub fn print(&self, what: &str) {
        if !enabled() {
            return;
        }
        let parts: Vec<String> = self
            .times
            .iter()
            .map(|(n, d)| format!("{n}={:.3}", d.as_secs_f64()))
            .collect();
        eprintln!("profile parts {what} {}", parts.join(" "));
    }
}
