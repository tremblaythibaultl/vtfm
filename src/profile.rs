//! Profiling printouts, on standard error when `ZKTFM_PROFILE` is set: the time of
//! each commitment and opening, of each stack of WHIR within them, and the group they
//! belong to; and the stages of a process, each with the time since the process
//! started and since the stage before (`stage`), with the parts of a stage summed by
//! name (`Parts`). On Linux every stage also gives the resident memory of the process
//! and its peak so far, on macOS its physical footprint and its peak, and
//! `ZKTFM_PROFILE_RSS=<ms>` samples the resident memory every `<ms>` milliseconds on a
//! thread of its own (`profile rss t=<s> gb=<GB>`). They change no proof and print
//! nothing when the variable is unset.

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
    let memory = match memory() {
        Some((rss, peak)) => format!(
            " rss_gb={:.2} peak_gb={:.2}",
            rss as f64 / 1e9,
            peak as f64 / 1e9
        ),
        None => String::new(),
    };
    eprintln!(
        "profile stage {name} t={:.3} dt={:.3}{memory}",
        (now - clock.0).as_secs_f64(),
        (now - clock.1).as_secs_f64()
    );
    clock.1 = now;
    drop(clock);
    sampler();
}

/// The resident memory of the process and its peak, in bytes, from
/// `/proc/self/status` on Linux.
#[cfg(not(target_os = "macos"))]
pub fn memory() -> Option<(u64, u64)> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    let field = |key: &str| -> Option<u64> {
        let line = status.lines().find(|l| l.starts_with(key))?;
        let kb: u64 = line.split_whitespace().nth(1)?.parse().ok()?;
        Some(kb * 1024)
    };
    Some((field("VmRSS:")?, field("VmHWM:")?))
}

/// The physical footprint of the process and its peak, in bytes, on macOS, whose
/// compressor keeps part of the memory out of the resident set: the footprint counts
/// it, as `/usr/bin/time -l` does in its peak memory footprint.
#[cfg(target_os = "macos")]
pub fn memory() -> Option<(u64, u64)> {
    let mut info = std::mem::MaybeUninit::<libc::rusage_info_v4>::zeroed();
    // SAFETY: the call writes one `rusage_info_v4` of the flavour into `info`.
    let status = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            info.as_mut_ptr().cast(),
        )
    };
    if status != 0 {
        return None;
    }
    // SAFETY: the call succeeded and filled the structure.
    let info = unsafe { info.assume_init() };
    Some((info.ri_phys_footprint, info.ri_lifetime_max_phys_footprint))
}

/// The sampler of `ZKTFM_PROFILE_RSS`, started once at the first stage.
fn sampler() {
    static STARTED: OnceLock<()> = OnceLock::new();
    STARTED.get_or_init(|| {
        let Some(ms) = std::env::var("ZKTFM_PROFILE_RSS")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
        else {
            return;
        };
        let start = clock().lock().unwrap().0;
        std::thread::spawn(move || {
            loop {
                if let Some((rss, _)) = memory() {
                    eprintln!(
                        "profile rss t={:.3} gb={:.2}",
                        start.elapsed().as_secs_f64(),
                        rss as f64 / 1e9
                    );
                }
                std::thread::sleep(Duration::from_millis(ms));
            }
        });
    });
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
