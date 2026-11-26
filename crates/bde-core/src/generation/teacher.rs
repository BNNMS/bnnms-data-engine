use super::{
    Error, Generator, GeneratorIdentity, MAX_PROMPT_BYTES, Parameters, Reply, ReplyOutcome,
    Request, TokenUsage,
};
use crate::{
    config::WorkerConfig,
    inference::{self, Backend, Generation, ModelOptions, Transformers},
    worker,
};
use std::path::Path;

/// Adapt any local model supported by the persistent Transformers backend.
pub struct TeacherGenerator {
    backend: Transformers,
    identity: GeneratorIdentity,
}

impl TeacherGenerator {
    pub fn load_options(path: &Path) -> Result<ModelOptions, Error> {
        super::read_toml(path)
    }

    pub fn load(worker: WorkerConfig, options: ModelOptions) -> Result<Self, Error> {
        let revision = options
            .revision
            .as_ref()
            .filter(|revision| !revision.trim().is_empty())
            .ok_or(Error::Invalid("teacher model revision is required"))?;
        let mut backend = Transformers::new(worker);
        let model = backend.load(&options)?;
        if model
            .revision
            .as_ref()
            .is_some_and(|value| value != revision)
        {
            return Err(Error::Invalid(
                "loaded model revision does not match requested revision",
            ));
        }
        let mut identity = GeneratorIdentity {
            implementation: "transformers_json_completion_v1".into(),
            model: options.model.clone(),
            revision: revision.clone(),
            configuration: serde_json::json!({
                "options": options, "device": model.device, "precision": model.precision,
                "model_type": model.model_type, "transformers": model.transformers_version,
                "torch": model.torch_version, "hip": model.hip_version,
            }),
        };
        if let Some(scope) = model.rocm_scope {
            identity.configuration["rocm_scope"] = serde_json::json!(scope);
            identity.configuration["blas_backend"] = serde_json::json!(model.blas_backend);
        }
        Ok(Self { backend, identity })
    }

    pub fn finish(&mut self) -> Result<(), Error> {
        self.backend.shutdown()?;
        Ok(())
    }

    fn send(
        &mut self,
        parameters: &Parameters,
        requests: &[&Request],
        prompts: &[String],
        output: &mut Vec<Reply>,
    ) -> Result<(), Error> {
        if prompts.is_empty() {
            return Ok(());
        }
        let result = self.backend.generate(&Generation {
            prompts,
            max_new_tokens: parameters.max_new_tokens,
            temperature: parameters.temperature,
            top_p: parameters.top_p,
        });
        match result {
            Ok(result) => {
                if result.outputs.len() != requests.len() {
                    return Err(Error::Misaligned);
                }
                output.extend(
                    requests
                        .iter()
                        .zip(result.outputs)
                        .map(|(request, record)| Reply {
                            request_id: request.id.clone(),
                            outcome: ReplyOutcome::Output {
                                json: record.text,
                                usage: Some(TokenUsage {
                                    input_tokens: record.input_tokens,
                                    generated_tokens: record.generated_tokens,
                                }),
                            },
                        }),
                );
            }
            Err(inference::Error::Worker(worker::Error::Rejected { code }))
                if matches!(
                    code.as_str(),
                    "input_token_limit" | "batch_token_limit" | "response_too_large"
                ) =>
            {
                if let [request] = requests {
                    output.push(Reply {
                        request_id: request.id.clone(),
                        outcome: ReplyOutcome::Error(code),
                    });
                } else {
                    let mid = prompts.len() / 2;
                    self.send(parameters, &requests[..mid], &prompts[..mid], output)?;
                    self.send(parameters, &requests[mid..], &prompts[mid..], output)?;
                }
            }
            Err(error) => return Err(error.into()),
        }
        Ok(())
    }
}

impl Generator for TeacherGenerator {
    fn identity(&self) -> &GeneratorIdentity {
        &self.identity
    }

    fn generate(
        &mut self,
        parameters: &Parameters,
        requests: &[Request],
    ) -> Result<Vec<Reply>, Error> {
        let mut output = Vec::with_capacity(requests.len());
        let mut group = Vec::new();
        let mut prompts = Vec::new();
        let mut size = 0;
        for request in requests {
            let length = serde_json::to_vec(&request.prompt)?.len() + 1;
            if size + length > MAX_PROMPT_BYTES {
                self.send(parameters, &group, &prompts, &mut output)?;
                size = 0;
                group.clear();
                prompts.clear();
            }
            if length > MAX_PROMPT_BYTES {
                output.push(Reply {
                    request_id: request.id.clone(),
                    outcome: ReplyOutcome::Error("input_frame_limit".into()),
                });
            } else {
                group.push(request);
                prompts.push(request.prompt.clone());
                size += length;
            }
        }
        self.send(parameters, &group, &prompts, &mut output)?;
        Ok(output)
    }
}
