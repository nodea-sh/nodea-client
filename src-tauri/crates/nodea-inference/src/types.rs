//! The engine-neutral vocabulary: what a generation is asked for, and what it
//! streams back. Nothing in here names an inference engine.

/// Matches the OpenAI API default when the caller does not send `temperature`.
pub const DEFAULT_TEMPERATURE: f64 = 1.0;
/// The system prompt used only when the caller supplied none of its own.
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a helpful AI assistant.";

/// OpenAI-style sampling options for one generation. `None` means "use the
/// default", which is what an unset field in the gRPC request maps to.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GenerationOptions {
    pub temperature: Option<f64>,
    pub top_p: Option<f64>,
    /// Keep only the k most likely tokens; None or 0 means no limit.
    pub top_k: Option<u32>,
    /// Drop tokens less likely than `min_p` times the most likely one.
    pub min_p: Option<f64>,
    pub max_tokens: Option<usize>,
    /// From the proto's int64 seed. Engines that cannot seed per request
    /// ignore it.
    pub seed: Option<i64>,
    pub stop: Vec<String>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    /// OpenAI's response_format object as JSON, exactly as the caller sent it.
    /// The backend has already validated the envelope.
    pub response_format: Option<String>,
    /// OpenAI's tools array as JSON, in OpenAI's own wire shape.
    pub tools: Option<String>,
    /// OpenAI's tool_choice as JSON (a string or an object).
    pub tool_choice: Option<String>,
    /// Whether the caller asked for log probabilities.
    pub logprobs: bool,
    /// How many alternatives per token, from OpenAI's top_logprobs.
    pub top_logprobs: Option<usize>,
    /// How many completions to generate, from OpenAI's n. None means one.
    pub n: Option<usize>,
    /// Per-token logit adjustments, keyed by *this* model's token ids.
    pub logit_bias: std::collections::HashMap<u32, f32>,
    /// OpenAI's web_search_options object as JSON.
    pub web_search_options: Option<String>,
    /// OpenAI's reasoning_effort, already narrowed by the backend to what the
    /// engine can express (low, medium, high).
    pub reasoning_effort: Option<String>,
    /// Send the model's reasoning as `TokenUpdate::reasoning` instead of
    /// dropping it.
    pub include_reasoning: bool,
    /// The most tokens a reasoning model may think for; None means
    /// `DEFAULT_REASONING_BUDGET`.
    pub reasoning_budget: Option<u32>,
    /// Stream tool calls as `TokenUpdate::tool_call_deltas`.
    pub tool_call_deltas: bool,
}

impl GenerationOptions {
    /// Greedy decoding, used by the local `generate_text` command.
    pub fn greedy(max_tokens: usize) -> Self {
        Self {
            temperature: Some(0.0),
            max_tokens: Some(max_tokens),
            ..Self::default()
        }
    }
}

/// One turn of a conversation, as the backend sends it.
///
/// Roles arrive already normalised by the backend ("developer" is OpenAI's
/// rename of "system").
#[derive(Clone, Debug, PartialEq)]
pub struct ChatTurn {
    pub role: String,
    pub content: String,
    /// An assistant turn's tool calls, as OpenAI's tool_calls array in JSON.
    pub tool_calls: Option<String>,
    /// A tool turn's tool_call_id.
    pub tool_call_id: Option<String>,
}

impl ChatTurn {
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: "user".to_string(),
            content: content.into(),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    /// Whether this turn is a system prompt ("developer" is OpenAI's rename).
    pub fn is_system(&self) -> bool {
        matches!(self.role.as_str(), "system" | "developer")
    }
}

/// A log line for a single-prompt generation. Metadata only: the prompt is
/// someone's inference traffic and must never reach stdout.
pub fn describe_prompt(prompt: &str, max_tokens: usize) -> String {
    format!(
        "Generating response: prompt {} chars, max_tokens {}",
        prompt.chars().count(),
        max_tokens
    )
}

/// The prompt does not fit the model's context window.
pub const ERROR_CONTEXT_LENGTH_EXCEEDED: &str = "context_length_exceeded";
/// Something in the request the node cannot serve, e.g. a `logit_bias` id
/// outside this model's vocabulary.
pub const ERROR_INVALID_REQUEST: &str = "invalid_request";
/// Every lane of the model is busy and the request could not wait for one:
/// try again after `retry_after_ms`, or on another node.
pub const ERROR_OVERLOADED: &str = "overloaded";

/// Why a generation failed.
///
/// `code` is set when the request itself was the cause, so the backend can
/// answer with a 400 its client can act on instead of a 502 it would retry.
/// It travels as `GeneratedText.error_code`.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationError {
    pub code: Option<&'static str>,
    pub message: String,
    /// The prompt's size in tokens, set with `context_length_exceeded` so the
    /// backend can retry on a node whose context holds it.
    pub prompt_tokens: Option<u32>,
    /// With `overloaded`: when a lane is likely to be free.
    pub retry_after_ms: Option<u32>,
}

impl GenerationError {
    pub fn overloaded(message: impl Into<String>, retry_after: std::time::Duration) -> Self {
        Self {
            code: Some(ERROR_OVERLOADED),
            message: message.into(),
            prompt_tokens: None,
            retry_after_ms: Some(u32::try_from(retry_after.as_millis()).unwrap_or(u32::MAX)),
        }
    }

    pub fn context_length_exceeded(prompt_tokens: usize, message: impl Into<String>) -> Self {
        Self {
            code: Some(ERROR_CONTEXT_LENGTH_EXCEEDED),
            message: message.into(),
            prompt_tokens: Some(u32::try_from(prompt_tokens).unwrap_or(u32::MAX)),
            retry_after_ms: None,
        }
    }

    pub fn invalid_request(message: impl Into<String>) -> Self {
        Self {
            code: Some(ERROR_INVALID_REQUEST),
            message: message.into(),
            prompt_tokens: None,
            retry_after_ms: None,
        }
    }
}

/// An error with no code: the node's own failure, not the request's.
impl From<String> for GenerationError {
    fn from(message: String) -> Self {
        Self {
            code: None,
            message,
            prompt_tokens: None,
            retry_after_ms: None,
        }
    }
}

impl From<&str> for GenerationError {
    fn from(message: &str) -> Self {
        message.to_string().into()
    }
}

impl std::fmt::Display for GenerationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for GenerationError {}

/// How a generation ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GenerationOutcome {
    /// The model finished, or hit a stop condition.
    Completed,
    /// The backend asked us to stop, because its client went away.
    Cancelled,
}

/// Real token counts, as the engine reports them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct GenerationUsage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    /// Of `prompt_tokens`, how many came from the prefix cache instead of
    /// being read again. None when the engine does not say.
    pub cached_tokens: Option<u32>,
    /// Milliseconds from when the request started running to its first
    /// token, and from there to its end. None when the engine does not say.
    pub prompt_ms: Option<u32>,
    pub decode_ms: Option<u32>,
}

/// One callback invocation: a piece of text, and on the terminal one, the
/// metadata that only exists at the end.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TokenUpdate {
    /// Which of the n requested completions this belongs to.
    pub choice_index: usize,
    pub text: String,
    /// This choice has finished; its finish_reason is set.
    pub is_last: bool,
    /// Every choice has finished, so there are no more tokens for this request
    /// at all. Equal to `is_last` whenever n == 1, which is the default.
    pub is_final: bool,
    /// Set only on the terminal update. Already mapped to OpenAI's vocabulary.
    pub finish_reason: Option<String>,
    /// Set only on the terminal update, and only when the engine reported it.
    pub usage: Option<GenerationUsage>,
    /// Tool calls the model emitted, as OpenAI's tool_calls array in JSON.
    ///
    /// The engine parses these out of the generated text and emits each one
    /// complete in a single chunk, alongside finish_reason "tool_calls" - it
    /// does not stream partial argument deltas.
    pub tool_calls: Option<String>,
    /// This chunk's log probabilities, as one OpenAI ChatCompletionTokenLogprob
    /// object in JSON.
    pub logprobs: Option<String>,
    /// Reasoning this chunk adds, kept out of `text`. Empty unless the request
    /// asked for reasoning.
    pub reasoning: String,
    /// What this chunk adds to the tool calls, as OpenAI's delta.tool_calls
    /// array in JSON. None unless the request asked for tool call deltas.
    pub tool_call_deltas: Option<String>,
}

/// How long a reasoning model may think when the request sets no budget.
pub const DEFAULT_REASONING_BUDGET: u32 = 8192;

/// The smallest context a node serves a model with: what
/// every node had before contexts were fitted, and the floor the backend's
/// memory estimate reserves room for.
pub const MIN_CONTEXT: u32 = 8192;

/// The context a pool part runs with. Pools are not fitted (they keep the
/// old fixed size); the backend plans pools with the same number.
pub const POOL_CONTEXT: u32 = 8192;

/// How large a context window to load a model with. Either way it is never
/// larger than the context the model was trained for.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ContextSize {
    /// Exactly this many tokens.
    Fixed(u32),
    /// As large as fits, up to the model's trained context: within the
    /// device's free memory (llama.cpp's estimate, 1 GiB margin) and within
    /// `budget_mb` for weights + KV cache + compute buffers, when given. Never
    /// less than `min`, which also stands when the estimate fails.
    Fit { min: u32, budget_mb: Option<u32> },
}

impl ContextSize {
    /// The context when there is nothing to fit against: `Fixed` as is, `Fit`
    /// at its floor. A pool part loads this way.
    pub fn floor(self) -> u32 {
        match self {
            Self::Fixed(n) => n,
            Self::Fit { min, .. } => min,
        }
    }
}

/// How to load a model.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoadOptions {
    /// Context window, never more than the model's trained context.
    pub n_ctx: ContextSize,
    /// Layers to offload to the GPU. `u32::MAX` is all of them; 0 forces CPU.
    pub n_gpu_layers: u32,
    /// How the KV cache stores keys and values.
    pub kv_cache: KvCacheType,
    /// Requests a whole model runs at once. None: one per 8,192 tokens of
    /// the context it fits, up to 4.
    pub lanes: Option<u32>,
}

/// The KV cache's element type. `Q8_0` takes about half the memory of `F16`
/// for a small slowdown. A quantized V cache needs flash attention, which the
/// context leaves on automatic: where that turns out off, a `Q8_0` context
/// fails to build, and the caller should fall back to `F16`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum KvCacheType {
    #[default]
    F16,
    Q8_0,
    /// `F16`, the faster of the two, unless it cannot hold the model's
    /// trained context and `Q8_0` holds more. Chosen at load; a loaded model
    /// always reports the type it chose.
    Auto,
}

impl KvCacheType {
    /// As the node reports it (`LoadedModel.kv_cache`).
    pub fn as_str(self) -> &'static str {
        match self {
            Self::F16 => "f16",
            Self::Q8_0 => "q8_0",
            Self::Auto => "auto",
        }
    }
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self {
            n_ctx: ContextSize::Fit {
                min: MIN_CONTEXT,
                budget_mb: None,
            },
            n_gpu_layers: u32::MAX,
            kv_cache: KvCacheType::F16,
            lanes: None,
        }
    }
}

/// What a model is for: chat completions, or embeddings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelKind {
    #[default]
    Chat,
    Embedding,
}

impl ModelKind {
    /// The name on the wire (`LoadedModel.kind`, the registry's `kind`).
    pub fn as_str(self) -> &'static str {
        match self {
            ModelKind::Chat => "chat",
            ModelKind::Embedding => "embedding",
        }
    }

    /// The kind a wire name means. Anything but "embedding", including an
    /// empty string from an old backend, is chat.
    pub fn from_wire(name: &str) -> Self {
        if name == "embedding" {
            ModelKind::Embedding
        } else {
            ModelKind::Chat
        }
    }
}

/// What a loaded model can tell us about itself. Fields an engine cannot
/// report are `None`.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct ModelInfo {
    pub engine: &'static str,
    /// GGUF `general.architecture`, e.g. "llama" or "qwen3".
    pub architecture: Option<String>,
    /// The context window this load uses.
    pub n_ctx: Option<u32>,
    pub n_vocab: Option<u32>,
    /// The chat format llama.cpp detected for the template, e.g. "Hermes 2 Pro".
    pub chat_format: Option<String>,
    pub supports_tools: bool,
    pub supports_thinking: bool,
    pub kind: ModelKind,
    /// The context the model was trained with (GGUF `<arch>.context_length`).
    pub n_ctx_train: Option<u32>,
    /// An embedding model's vector length.
    pub n_embd_out: Option<u32>,
    /// An embedding model's pooling: "mean", "cls", "last" or "none".
    pub pooling: Option<String>,
    /// How a chat model's KV cache stores keys and values; None for an
    /// embedding model, which keeps no cache between inputs.
    pub kv_cache: Option<&'static str>,
    /// Requests a whole chat model runs at once; None for an embedding model.
    pub lanes: Option<u32>,
}

/// Why an embeddings request failed. `code` is the wire's
/// `EmbeddingResult.error_code`; `index` is the input it refers to, if any.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbedError {
    pub code: &'static str,
    pub message: String,
    pub index: Option<u32>,
}

impl EmbedError {
    pub fn invalid_input(message: impl Into<String>, index: Option<u32>) -> Self {
        Self {
            code: "invalid_input",
            message: message.into(),
            index,
        }
    }

    pub fn failed(message: impl Into<String>) -> Self {
        Self {
            code: "embedding_failed",
            message: message.into(),
            index: None,
        }
    }
}

impl std::fmt::Display for EmbedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

/// The vectors for an embeddings request, in input order, and the tokens
/// its inputs took.
#[derive(Clone, Debug, PartialEq)]
pub struct Embeddings {
    pub vectors: Vec<Vec<f32>>,
    pub prompt_tokens: u32,
}

/// The prompt a request renders to, for debugging templates and tool calls.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct RenderedPrompt {
    pub prompt: String,
    /// GBNF grammar constraining output; empty when unconstrained.
    pub grammar: String,
    /// The grammar only engages once a trigger appears in the output.
    pub grammar_lazy: bool,
    pub chat_format: String,
}
