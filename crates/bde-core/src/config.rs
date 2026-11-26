//! TOML configuration and frontend-independent override resolution.
use serde::{Deserialize, Serialize};
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    thread,
};

pub const DEFAULT_FILE: &str = "bde.toml";
const TEMPLATE: &str = r#"# Omit cpu_threads to use the available logical thread count.
data_dir = ".bde"

[worker]
python = "python3"
timeout_ms = 5000
"#;

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct FileConfig {
    cpu_threads: Option<usize>,
    data_dir: Option<PathBuf>,
    worker: WorkerConfig,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct WorkerConfig {
    pub python: PathBuf,
    pub timeout_ms: u64,
}

impl Default for WorkerConfig {
    fn default() -> Self {
        Self {
            python: "python3".into(),
            timeout_ms: 5000,
        }
    }
}

#[derive(Debug, Default)]
pub struct Overrides {
    pub cpu_threads: Option<usize>,
    pub data_dir: Option<PathBuf>,
    pub python: Option<PathBuf>,
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct Config {
    pub cpu_threads: usize,
    pub data_dir: PathBuf,
    pub worker: WorkerConfig,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("configuration file {path}: {source}")]
    Io { path: PathBuf, source: io::Error },
    #[error("invalid TOML configuration at line {line}")]
    Parse { line: usize },
    #[error("{0}")]
    Invalid(&'static str),
}

/// Load an explicit file or the optional default file in the current directory.
pub fn load(path: Option<&Path>, overrides: Overrides) -> Result<Config, Error> {
    let file = path.unwrap_or_else(|| Path::new(DEFAULT_FILE));
    let raw = match fs::read_to_string(file) {
        Ok(raw) => raw,
        Err(error) if path.is_none() && error.kind() == io::ErrorKind::NotFound => String::new(),
        Err(source) => {
            return Err(Error::Io {
                path: file.into(),
                source,
            });
        }
    };
    let settings: FileConfig = toml::from_str(&raw).map_err(|error| Error::Parse {
        line: error.span().map_or(1, |span| {
            1 + raw.as_bytes()[..span.start]
                .iter()
                .filter(|&&byte| byte == b'\n')
                .count()
        }),
    })?;

    let cpu_threads = overrides
        .cpu_threads
        .or(settings.cpu_threads)
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, usize::from));
    let timeout_ms = overrides.timeout_ms.unwrap_or(settings.worker.timeout_ms);
    let python = overrides.python.unwrap_or(settings.worker.python);
    let data_dir = overrides.data_dir.unwrap_or_else(|| {
        file.parent()
            .unwrap_or_else(|| Path::new(""))
            .join(settings.data_dir.unwrap_or_else(|| ".bde".into()))
    });

    if cpu_threads == 0 {
        return Err(Error::Invalid("cpu_threads must be positive"));
    }
    if !(1..=300_000).contains(&timeout_ms) {
        return Err(Error::Invalid(
            "worker timeout_ms must be between 1 and 300000",
        ));
    }
    if python.as_os_str().is_empty() || data_dir.as_os_str().is_empty() {
        return Err(Error::Invalid(
            "worker python and data directory must be nonempty",
        ));
    }
    Ok(Config {
        cpu_threads,
        data_dir,
        worker: WorkerConfig { python, timeout_ms },
    })
}

/// Write a starter configuration without replacing an existing file.
pub fn init(path: &Path) -> io::Result<()> {
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)?;
    file.write_all(TEMPLATE.as_bytes())?;
    file.sync_all()
}
