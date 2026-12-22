//! Everything model-related on the node: loading a GGUF, generating, and
//! mapping between the proto and the engine. No Tauri, no auth, no `env!()`,
//! so it builds, tests and runs from the command line on its own (see
//! `src/bin/nodea-infer.rs`).

pub mod capabilities;
pub mod download;
pub mod engine;
pub mod memory;
pub mod openai_embeddings;
pub mod openai_request;
pub mod openai_response;
pub mod partial;
pub mod request;
pub mod test_models;
pub mod types;
pub mod wire;

pub use capabilities::node_capabilities;
pub use engine::slice;
pub use engine::{
    estimate_embedding_memory_mb, estimate_memory_mb, model_kind, EmbeddingModel, Model,
};
pub use nodea_proto as proto;
pub use types::*;
