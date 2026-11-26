//! Synchronous worker supervisor with one outstanding request per instance.
use crate::config::WorkerConfig;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    io::{self, BufRead, BufReader, Read, Write},
    process::{Child, Command, ExitStatus, Stdio},
    sync::mpsc::{self, SyncSender},
    thread,
    time::{Duration, Instant},
};

const VERSION: u32 = 1;
const MAX_FRAME: usize = 1024 * 1024;
const SCRIPT: &str = include_str!("worker.py");

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("worker I/O failed: {0}")]
    Io(#[from] io::Error),
    #[error("worker disconnected")]
    Disconnected,
    #[error("worker deadline exceeded")]
    Timeout,
    #[error("invalid worker protocol: {0}")]
    Protocol(&'static str),
    #[error("worker rejected request ({code})")]
    Rejected { code: String },
    #[error("worker exited unsuccessfully: {0}")]
    Exit(ExitStatus),
}

type Reply = Result<Vec<u8>, Error>;
type Request = (Vec<u8>, SyncSender<Reply>);

struct Session {
    child: Child,
    requests: SyncSender<Request>,
}

impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Session {
    fn start(mut command: Command) -> Result<Self, Error> {
        let mut child = command
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()?;
        let mut stdin = child.stdin.take().expect("piped stdin");
        let mut stdout = BufReader::new(child.stdout.take().expect("piped stdout"));
        let (requests, receiver) = mpsc::sync_channel::<Request>(1);
        let session = Self { child, requests };
        thread::Builder::new()
            .name("bde-worker-io".into())
            .spawn(move || {
                while let Ok((frame, reply)) = receiver.recv() {
                    let response = stdin
                        .write_all(&frame)
                        .map_err(Error::from)
                        .and_then(|()| read_frame(&mut stdout));
                    let failed = response.is_err();
                    if reply.send(response).is_err() || failed {
                        break;
                    }
                }
            })?;
        Ok(session)
    }

    fn exchange(&self, frame: Vec<u8>, timeout: Duration) -> Reply {
        let (sender, receiver) = mpsc::sync_channel(1);
        self.requests
            .try_send((frame, sender))
            .map_err(|_| Error::Disconnected)?;
        receiver
            .recv_timeout(timeout)
            .map_err(|error| match error {
                mpsc::RecvTimeoutError::Timeout => Error::Timeout,
                mpsc::RecvTimeoutError::Disconnected => Error::Disconnected,
            })?
    }
}

fn read_frame(reader: &mut impl BufRead) -> Reply {
    let mut frame = Vec::new();
    reader
        .take(MAX_FRAME as u64 + 1)
        .read_until(b'\n', &mut frame)?;
    if frame.is_empty() {
        return Err(Error::Disconnected);
    }
    if frame.len() > MAX_FRAME || !frame.ends_with(b"\n") {
        return Err(Error::Protocol("invalid frame boundary"));
    }
    Ok(frame)
}

/// Starts lazily and negotiates protocol v1 on each new subprocess.
/// A failed transport is torn down. The next call starts a new session
/// without replaying the interrupted request or restoring worker state.
pub struct Worker {
    config: WorkerConfig,
    session: Option<Session>,
    next_id: u64,
}

impl Worker {
    pub fn new(config: WorkerConfig) -> Self {
        Self {
            config,
            session: None,
            next_id: 1,
        }
    }

    pub fn health(&mut self) -> Result<(), Error> {
        if self.request("health", json!({}))?["status"] == "ok" {
            return Ok(());
        }
        self.session.take();
        Err(Error::Protocol("invalid health response"))
    }

    pub fn capabilities(&mut self) -> Result<Value, Error> {
        self.request("capabilities", json!({}))
    }

    /// Send an application request. Lifecycle methods are reserved.
    pub fn request(&mut self, method: &str, params: Value) -> Result<Value, Error> {
        if matches!(method, "hello" | "shutdown") || !params.is_object() {
            return Err(Error::Protocol("reserved method or non-object parameters"));
        }
        self.ensure_started()?;
        self.exchange(method, params)
    }

    fn ensure_started(&mut self) -> Result<(), Error> {
        if self.session.is_some() {
            return Ok(());
        }
        let mut command = Command::new(&self.config.python);
        command
            .args(["-I", "-u", "-c", SCRIPT])
            .env("HF_HUB_OFFLINE", "1")
            .env("TRANSFORMERS_OFFLINE", "1")
            .env("HF_HUB_DISABLE_TELEMETRY", "1")
            .env("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1");
        self.session = Some(Session::start(command)?);
        let result = self.exchange("hello", json!({"versions": [VERSION]}));
        match result {
            Ok(value) if value["version"] == VERSION => Ok(()),
            other => {
                self.session.take();
                other.and(Err(Error::Protocol("version negotiation failed")))
            }
        }
    }

    fn timeout(&self) -> Duration {
        Duration::from_millis(self.config.timeout_ms)
    }

    fn exchange(&mut self, method: &str, params: Value) -> Result<Value, Error> {
        let id = self.next_id;
        self.next_id = self
            .next_id
            .checked_add(1)
            .ok_or(Error::Protocol("request IDs exhausted"))?;
        let mut frame = serde_json::to_vec(&json!({
            "id": id, "version": VERSION, "method": method, "params": params,
        }))
        .expect("JSON value can be serialized");
        frame.push(b'\n');
        if frame.len() > MAX_FRAME {
            return Err(Error::Protocol("request exceeds frame limit"));
        }
        let result = self
            .session
            .as_ref()
            .ok_or(Error::Disconnected)?
            .exchange(frame, self.timeout())
            .and_then(|frame| decode(&frame, id));
        if result
            .as_ref()
            .is_err_and(|error| !matches!(error, Error::Rejected { .. }))
        {
            self.session.take();
        }
        result
    }

    /// Ask the worker to exit, then force cleanup if it misses the deadline.
    pub fn shutdown(&mut self) -> Result<(), Error> {
        if self.session.is_none() {
            return Ok(());
        }
        let deadline = Instant::now() + self.timeout();
        let response = self.exchange("shutdown", json!({}));
        let session = self.session.take();
        response?;
        let mut session = session.ok_or(Error::Disconnected)?;
        loop {
            if let Some(status) = session.child.try_wait()? {
                return if status.success() {
                    Ok(())
                } else {
                    Err(Error::Exit(status))
                };
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(Error::Timeout);
            }
            thread::sleep(remaining.min(Duration::from_millis(5)));
        }
    }
}

fn decode(frame: &[u8], id: u64) -> Result<Value, Error> {
    #[derive(Deserialize)]
    struct Response {
        id: u64,
        version: u32,
        #[serde(default, deserialize_with = "present")]
        result: Option<Value>,
        #[serde(default, deserialize_with = "present")]
        error: Option<Rejection>,
    }
    #[derive(Deserialize)]
    struct Rejection {
        code: String,
    }

    fn present<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
    where
        D: serde::Deserializer<'de>,
        T: Deserialize<'de>,
    {
        T::deserialize(deserializer).map(Some)
    }

    let response: Response =
        serde_json::from_slice(frame).map_err(|_| Error::Protocol("malformed response"))?;
    if response.id != id || response.version != VERSION {
        return Err(Error::Protocol("response ID or version mismatch"));
    }
    match (response.result, response.error) {
        (Some(value), None) => Ok(value),
        (None, Some(Rejection { code }))
            if code.len() <= 64
                && !code.is_empty()
                && code
                    .bytes()
                    .all(|byte| byte.is_ascii_lowercase() || byte == b'_') =>
        {
            Err(Error::Rejected { code })
        }
        (None, Some(_)) => Err(Error::Protocol("invalid error code")),
        _ => Err(Error::Protocol("expected exactly one response outcome")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_validation() {
        assert!(
            decode(br#"{"id":1,"version":1,"result":null}"#, 1)
                .unwrap()
                .is_null()
        );
        assert!(
            decode(
                br#"{"id":1,"version":1,"result":{},"error":{"code":"bad"}}"#,
                1
            )
            .is_err()
        );
        assert!(decode(br#"{"id":2,"version":1,"result":{}}"#, 1).is_err());
        assert!(read_frame(&mut &b"unfinished"[..]).is_err());
        assert!(read_frame(&mut vec![b'a'; MAX_FRAME + 1].as_slice()).is_err());
    }

    #[test]
    fn restarts_after_child_dies() {
        let mut worker = Worker::new(WorkerConfig::default());
        worker.health().unwrap();
        let child = &mut worker.session.as_mut().unwrap().child;
        child.kill().unwrap();
        child.wait().unwrap();
        assert!(worker.health().is_err());
        worker.health().unwrap();
        worker.shutdown().unwrap();
    }

    #[test]
    fn timeout_abandons_unresponsive_child() {
        let mut worker = Worker::new(WorkerConfig::default());
        worker.session = Some(
            Session::start({
                let mut command = Command::new("python3");
                command.args(["-I", "-c", "import time; time.sleep(60)"]);
                command
            })
            .unwrap(),
        );
        worker.config.timeout_ms = 50;
        assert!(matches!(worker.health(), Err(Error::Timeout)));
        assert!(worker.session.is_none());
        worker.config.timeout_ms = 5000;
        worker.health().unwrap();
    }
}
