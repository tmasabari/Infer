//! Linux process information and resource handling.

use std::{
    ffi::CStr,
    fs, io,
    mem::{MaybeUninit, size_of},
    path::Path,
    sync::atomic::{AtomicI32, Ordering},
    time::Duration,
};

use serde_json::{Value, json};

pub fn ms(elapsed: Duration) -> f64 {
    elapsed.as_secs_f64() * 1000.0
}

fn field(path: &str, name: &str, delimiter: char) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    text.lines()
        .filter_map(|line| line.split_once(delimiter))
        .find(|(key, _)| key.trim() == name)
        .map(|(_, value)| value.trim().trim_matches('"').to_owned())
        .filter(|value| !value.is_empty())
}

pub fn available_memory() -> u64 {
    let mut available = field("/proc/meminfo", "MemAvailable", ':')
        .and_then(|v| v.split_whitespace().next()?.parse::<u64>().ok())
        .map_or(u64::MAX, |kib| kib.saturating_mul(1024));
    let root = Path::new("/sys/fs/cgroup");
    let membership = fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
    let suffix = membership
        .lines()
        .find_map(|line| line.strip_prefix("0::/"))
        .filter(|p| {
            !Path::new(p)
                .components()
                .any(|c| c == std::path::Component::ParentDir)
        })
        .unwrap_or_default();
    let path = root.join(suffix);
    for level in path.ancestors().take_while(|path| path.starts_with(root)) {
        let limit = fs::read_to_string(level.join("memory.max"))
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok());
        let used = fs::read_to_string(level.join("memory.current"))
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok());
        if let (Some(limit), Some(used)) = (limit, used) {
            available = available.min(limit.saturating_sub(used));
        }
    }
    available
}

pub fn affinity() -> io::Result<Vec<usize>> {
    let mut set = MaybeUninit::<libc::cpu_set_t>::zeroed();
    // SAFETY: The kernel fills a buffer of the advertised size.
    if unsafe { libc::sched_getaffinity(0, size_of::<libc::cpu_set_t>(), set.as_mut_ptr()) } != 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: The set was zero-initialized and sched_getaffinity succeeded.
    let set = unsafe { set.assume_init() };
    Ok((0..libc::CPU_SETSIZE as usize)
        // SAFETY: Each CPU is within the initialized set.
        .filter(|&cpu| unsafe { libc::CPU_ISSET(cpu, &set) })
        .collect())
}

pub fn set_affinity(cpus: &[usize]) -> io::Result<()> {
    if cpus.is_empty() || cpus.iter().any(|&cpu| cpu >= libc::CPU_SETSIZE as usize) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "invalid CPU affinity",
        ));
    }
    // SAFETY: cpu_set_t is an integer bitset, and the zero representation is valid.
    let mut set = unsafe { std::mem::zeroed::<libc::cpu_set_t>() };
    for &cpu in cpus {
        // SAFETY: The CPU was checked to be in range.
        unsafe { libc::CPU_SET(cpu, &mut set) };
    }
    // SAFETY: The kernel reads an initialized set of the advertised size.
    if unsafe { libc::sched_setaffinity(0, size_of::<libc::cpu_set_t>(), &set) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

pub fn hardware() -> Value {
    let cpus = affinity().unwrap_or_default();
    let text = |path| fs::read_to_string(path).ok().map(|s| s.trim().to_owned());
    let governor = cpus
        .first()
        .and_then(|cpu| {
            fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor"
            ))
            .ok()
        })
        .map(|s| s.trim().to_owned());
    let mut info = MaybeUninit::<libc::utsname>::uninit();
    // SAFETY: On success uname writes the fixed, null-terminated structure.
    let kernel = if unsafe { libc::uname(info.as_mut_ptr()) } == 0 {
        let info = unsafe { info.assume_init() };
        Some(
            unsafe { CStr::from_ptr(info.release.as_ptr()) }
                .to_string_lossy()
                .into_owned(),
        )
    } else {
        None
    };
    json!({
        "cpu": field("/proc/cpuinfo", "model name", ':'),
        "stepping": field("/proc/cpuinfo", "stepping", ':'),
        "microcode": field("/proc/cpuinfo", "microcode", ':'),
        "bios": text("/sys/class/dmi/id/bios_version"),
        "os": field("/etc/os-release", "PRETTY_NAME", '='),
        "kernel": kernel,
        "process_affinity": cpus,
        "governor_first_cpu": governor,
        "total_memory_kib": field("/proc/meminfo", "MemTotal", ':'),
    })
}

pub fn page_cache_state(bytes: &[u8]) -> &'static str {
    // SAFETY: sysconf reads the host page size, with no caller-supplied pointer.
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page_size <= 0 {
        return "unknown";
    }
    let mut residency = vec![0u8; bytes.len().div_ceil(page_size as usize)];
    // SAFETY: The caller provides a live mapping and the result vector has one entry per page.
    if unsafe {
        libc::mincore(
            bytes.as_ptr().cast_mut().cast(),
            bytes.len(),
            residency.as_mut_ptr(),
        )
    } != 0
    {
        return "unknown";
    }
    let present = residency.iter().filter(|&&page| page & 1 != 0).count();
    if present == 0 {
        "cold"
    } else if present == residency.len() {
        "warm"
    } else {
        "partial"
    }
}

#[derive(Clone, Copy, Default)]
pub struct Usage {
    pub peak_rss: i64,
    pub minor_faults: i64,
    pub major_faults: i64,
    pub voluntary_switches: i64,
    pub involuntary_switches: i64,
}

pub fn usage() -> Usage {
    let mut info = MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: getrusage writes the structure on success.
    if unsafe { libc::getrusage(libc::RUSAGE_SELF, info.as_mut_ptr()) } != 0 {
        return Usage::default();
    }
    let info = unsafe { info.assume_init() };
    Usage {
        peak_rss: info.ru_maxrss,
        minor_faults: info.ru_minflt,
        major_faults: info.ru_majflt,
        voluntary_switches: info.ru_nvcsw,
        involuntary_switches: info.ru_nivcsw,
    }
}

static STOP: AtomicI32 = AtomicI32::new(0);

extern "C" fn on_signal(signal: libc::c_int) {
    STOP.store(signal, Ordering::Relaxed);
}

pub fn install_signals() -> io::Result<()> {
    // SAFETY: A zeroed action with an empty mask and the C-compatible handler is valid.
    // The handler only stores the signal number into a lock-free atomic.
    let mut action = unsafe { std::mem::zeroed::<libc::sigaction>() };
    action.sa_sigaction = on_signal as *const () as libc::sighandler_t;
    for signal in [libc::SIGINT, libc::SIGTERM] {
        if unsafe { libc::sigaction(signal, &action, std::ptr::null_mut()) } != 0 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(())
}

pub fn stopping() -> Option<i32> {
    match STOP.load(Ordering::Relaxed) {
        0 => None,
        signal => Some(signal),
    }
}
