//! Typed text-generation contract and the persistent Transformers implementation.
use crate::{config::WorkerConfig, worker};
use serde::{Deserialize, Serialize, de::DeserializeOwned};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Worker(#[from] worker::Error),
    #[error("invalid inference payload")]
    Payload(#[from] serde_json::Error),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ModelOptions {
    pub model: String,
    pub revision: Option<String>,
    pub device: String,
    pub precision: Precision,
    pub attention: Option<String>,
    #[serde(skip_serializing_if = "PromptFormat::is_raw")]
    pub prompt_format: PromptFormat,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub enable_thinking: Option<bool>,
    pub cpu_threads: u32,
    pub max_batch: u32,
    pub max_input_tokens: u32,
    pub max_padded_tokens: u32,
    pub host_budget_bytes: u64,
    pub gpu_budget_bytes: u64,
}

impl Default for ModelOptions {
    fn default() -> Self {
        Self::new(String::new())
    }
}

impl ModelOptions {
    pub fn new(model: String) -> Self {
        Self {
            model,
            revision: None,
            device: "auto".into(),
            precision: Precision::Auto,
            attention: None,
            prompt_format: PromptFormat::Raw,
            enable_thinking: None,
            cpu_threads: 1,
            max_batch: 8,
            max_input_tokens: 2048,
            max_padded_tokens: 8192,
            host_budget_bytes: 0,
            gpu_budget_bytes: 0,
        }
    }
}

#[derive(Debug, Default, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum PromptFormat {
    #[default]
    Raw,
    NativeChat,
}

impl PromptFormat {
    fn is_raw(&self) -> bool {
        *self == Self::Raw
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Precision {
    Auto,
    Float32,
    Float16,
    Bfloat16,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Device {
    pub id: String,
    pub name: String,
    pub precisions: Vec<Precision>,
    pub total_bytes: Option<u64>,
    pub free_bytes: Option<u64>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Inventory {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rocm_scope: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blas_backend: Option<String>,
    pub torch_version: String,
    pub hip_version: Option<String>,
    pub devices: Vec<Device>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Memory {
    pub worker_rss_bytes: Option<u64>,
    pub worker_peak_rss_bytes: Option<u64>,
    pub parent_rss_bytes: Option<u64>,
    pub device_allocated_bytes: Option<u64>,
    pub device_reserved_bytes: Option<u64>,
    pub device_peak_allocated_bytes: Option<u64>,
    pub device_peak_reserved_bytes: Option<u64>,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct LoadedModel {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rocm_scope: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub blas_backend: Option<String>,
    pub device: String,
    pub precision: Precision,
    pub transformers_version: String,
    pub torch_version: String,
    pub hip_version: Option<String>,
    pub model_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chat_template_sha256: Option<String>,
    pub revision: Option<String>,
    pub load_seconds: f64,
    pub memory: Memory,
}

#[derive(Debug, Clone, Serialize)]
pub struct Generation<'a> {
    pub prompts: &'a [String],
    pub max_new_tokens: u32,
    /// Zero selects greedy decoding.
    pub temperature: f64,
    pub top_p: f64,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Output {
    pub text: String,
    pub input_tokens: u32,
    pub generated_tokens: u32,
}

#[derive(Debug, Deserialize, Serialize)]
pub struct Batch {
    pub outputs: Vec<Output>,
    pub seconds: f64,
    pub attempts: u32,
    pub effective_batch: u32,
    pub memory: Memory,
}

/// Implementations retain one loaded model per instance and preserve prompt order.
pub trait Backend {
    fn devices(&mut self) -> Result<Inventory, Error>;
    fn load(&mut self, options: &ModelOptions) -> Result<LoadedModel, Error>;
    fn generate(&mut self, generation: &Generation<'_>) -> Result<Batch, Error>;
    fn unload(&mut self) -> Result<Memory, Error>;
}

pub struct Transformers {
    worker: worker::Worker,
}

impl Transformers {
    pub fn new(config: WorkerConfig) -> Self {
        Self {
            worker: worker::Worker::new(config),
        }
    }

    pub fn shutdown(&mut self) -> Result<(), Error> {
        Ok(self.worker.shutdown()?)
    }

    pub fn memory(&mut self) -> Result<Memory, Error> {
        self.call("infer_memory", &serde_json::json!({}))
    }

    fn call<T: DeserializeOwned>(
        &mut self,
        method: &str,
        request: &impl Serialize,
    ) -> Result<T, Error> {
        let response = self
            .worker
            .request(method, serde_json::to_value(request)?)?;
        Ok(serde_json::from_value(response)?)
    }
}

impl Backend for Transformers {
    fn devices(&mut self) -> Result<Inventory, Error> {
        self.call("infer_devices", &serde_json::json!({}))
    }

    fn load(&mut self, options: &ModelOptions) -> Result<LoadedModel, Error> {
        self.call("infer_load", options)
    }

    fn generate(&mut self, generation: &Generation<'_>) -> Result<Batch, Error> {
        self.call("infer_generate", generation)
    }

    fn unload(&mut self) -> Result<Memory, Error> {
        self.call("infer_unload", &serde_json::json!({}))
    }
}

/// Forward-only scoring of single-token continuations at the prompt boundary.
#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LabelOutput {
    Logits(Vec<f64>),
    Error(String),
}

#[derive(Debug, Deserialize, Serialize)]
pub struct LabelBatch {
    pub outputs: Vec<LabelOutput>,
    pub forwards: u32,
    pub seconds: f64,
    pub memory: Memory,
}

impl Transformers {
    pub fn label_logits(
        &mut self,
        prompts: &[String],
        labels: &[String],
    ) -> Result<LabelBatch, Error> {
        #[derive(Serialize)]
        struct Request<'a> {
            prompts: &'a [String],
            labels: &'a [String],
        }
        self.call("infer_label_logits", &Request { prompts, labels })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn raw_options_preserve_legacy_serialization_and_chat_settings_are_explicit() {
        let mut options = ModelOptions::new("fixture".into());
        let raw = serde_json::to_value(&options).unwrap();
        assert!(raw.get("prompt_format").is_none());
        assert!(raw.get("enable_thinking").is_none());
        options.prompt_format = PromptFormat::NativeChat;
        let native = serde_json::to_value(&options).unwrap();
        assert_eq!(native["prompt_format"], "native_chat");
        options.enable_thinking = Some(false);
        let disabled = serde_json::to_value(&options).unwrap();
        assert_eq!(disabled["enable_thinking"], false);
        assert_ne!(native, disabled);
    }
}
