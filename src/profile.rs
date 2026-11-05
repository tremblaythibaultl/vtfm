//! Profiling printouts, on standard error when `ZKTFM_PROFILE` is set: the time of
//! each commitment and opening, of each stack of WHIR within them, and the group they
//! belong to. They change no proof and print nothing when the variable is unset.

use std::sync::OnceLock;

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
