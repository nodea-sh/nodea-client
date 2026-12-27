//! The `embed/1` purpose: an embeddings request served device to device on a
//! route lease's grant, with no content through the backend.
//!
//! Requester → provider: `EmbeddingRequest`. Provider → requester: one
//! `EmbeddingResult`, then a `UsageReceipt` signed by the provider with the
//! prompt tokens the inputs took, then FIN. The grant, lease, `overloaded`
//! and fallover rules are those of `infer/1`, which is unchanged: a grant is
//! accepted only for a resident embedding model, as `infer/1` accepts one
//! only for a chat model.

use crate::generations::Generations;
use crate::infer::{
    countersigned, link_error, path_to, unix_now, InFlight, InferError, ModelGenerator, ReceiptBox,
    Slot, MAX_REQUEST_ID,
};
use crate::proto::{EmbeddingRequest, EmbeddingResult, InferContext, UsageReceipt};
use nodea_inference::{wire, EmbedError, Embeddings, ModelKind};
use nodea_p2p::grant::Grant;
use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::links::{BoxFuture, PeerStream};
use nodea_p2p::{codes, frame, receipt, AllowEntry, PeerLinks, StreamHandler};
use nodea_proto::StreamHeader;
use prost::Message;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Instant;

pub const PURPOSE: &str = "embed/1";
/// Largest frame either side accepts: 2048 inputs of a few thousand tokens
/// one way, as many vectors the other.
pub const MAX_FRAME: usize = 64 * 1024 * 1024;

/// A running embeddings request.
pub type EmbedFuture<'a> = std::pin::Pin<
    Box<dyn std::future::Future<Output = Result<Embeddings, EmbedError>> + Send + 'a>,
>;

/// What a provider embeds with. The model manager in production; a fake in
/// tests.
pub trait Embedder: Send + Sync + 'static {
    /// Whether a request is running on the model `model_ref`.
    fn busy(&self, model_ref: &str) -> bool;
    /// The registry keys of the embedding models resident now.
    fn embedding_model_refs(&self) -> Vec<String>;
    fn embed<'a>(
        &'a self,
        model_ref: &'a str,
        inputs: Vec<String>,
        dimensions: Option<u32>,
    ) -> EmbedFuture<'a>;
}

impl Embedder for ModelGenerator {
    fn busy(&self, model_ref: &str) -> bool {
        crate::infer::Generator::busy(self, model_ref)
    }

    fn embedding_model_refs(&self) -> Vec<String> {
        let Ok(mm) = self.model_manager.try_lock() else {
            return Vec::new();
        };
        mm.residents()
            .iter()
            .filter(|r| r.kind() == ModelKind::Embedding)
            .filter_map(|r| self.registry_key(r))
            .collect()
    }

    fn embed<'a>(
        &'a self,
        model_ref: &'a str,
        inputs: Vec<String>,
        dimensions: Option<u32>,
    ) -> EmbedFuture<'a> {
        Box::pin(async move {
            let resident = {
                let mm = self.model_manager.lock().await;
                self.find(&mm, model_ref).ok_or(EmbedError {
                    code: crate::node::MODEL_NOT_LOADED,
                    message: format!("Model {model_ref} is not loaded on this node"),
                    index: None,
                })?
            };
            resident.embed(inputs, dimensions).await
        })
    }
}

/// The provider side: registered on `PeerLinks` for `embed/1`.
pub struct EmbedHandler {
    pub embedder: Arc<dyn Embedder>,
    pub generations: Arc<Generations>,
    pub key: Arc<DeviceKey>,
    pub device_id: String,
    pub receipts: ReceiptBox,
    /// `embed/1` streams open, per model: one at a time per model (D3).
    in_flight: Arc<InFlight>,
    /// (lease, request id) already accepted, until the grant's exp: no replay.
    seen: Mutex<HashMap<(String, String), i64>>,
}

impl EmbedHandler {
    pub fn new(
        embedder: Arc<dyn Embedder>,
        generations: Arc<Generations>,
        key: Arc<DeviceKey>,
        device_id: &str,
        receipts: ReceiptBox,
    ) -> Self {
        Self {
            embedder,
            generations,
            key,
            device_id: device_id.to_string(),
            receipts,
            in_flight: Arc::default(),
            seen: Mutex::new(HashMap::new()),
        }
    }

    async fn serve_stream(&self, stream: &mut PeerStream) {
        let Ok(ctx) = InferContext::decode(stream.context.as_slice()) else {
            return;
        };
        let _slot = Slot::take(&self.in_flight, &ctx.model_ref);
        let started = Instant::now();
        let request = match frame::read_link_frame(&mut stream.recv, MAX_FRAME).await {
            Ok(Some(bytes)) => EmbeddingRequest::decode(bytes.as_slice()).ok(),
            _ => return,
        };
        let outcome = match request {
            None => Err(EmbedError::invalid_input(
                "The request is not an EmbeddingRequest",
                None,
            )),
            Some(request) => self.embed(&ctx, request).await,
        };
        let prompt_tokens = outcome.as_ref().map_or(0, |e| e.prompt_tokens);
        if let Err(error) = &outcome {
            eprintln!("[embed] request {}: {}", ctx.request_id, error.message);
        }
        let result = wire::embedding_result(&ctx.request_id, outcome);
        let _ = stream.write_frame(&result.encode_to_vec()).await;
        let mut r = UsageReceipt {
            request_id: ctx.request_id.clone(),
            lease_id: ctx.lease_id.clone(),
            prompt_tokens,
            completion_tokens: 0,
            duration_ms: started.elapsed().as_millis().min(u32::MAX as u128) as u32,
            path: path_to(stream.remote) as i32,
            provider_device_id: self.device_id.clone(),
            model_ref: ctx.model_ref.clone(),
            ..Default::default()
        };
        if receipt::sign_as_provider(&mut r, &self.key).is_err() {
            return;
        }
        let _ = stream.write_frame(&r.encode_to_vec()).await;
        let _ = stream.send.finish();
        self.receipts.push(r);
    }

    /// Run the request, tracked like a generation so a reload of the model
    /// waits for it. The model named is the grant's, not the request's.
    async fn embed(
        &self,
        ctx: &InferContext,
        request: EmbeddingRequest,
    ) -> Result<Embeddings, EmbedError> {
        let id = format!("embed:{}:{}", ctx.lease_id, ctx.request_id);
        let switching = || EmbedError {
            code: crate::node::MODEL_NOT_LOADED,
            message: "The node is switching models; retry on another node".into(),
            index: None,
        };
        if self.generations.begin(&id).await.is_none() {
            return Err(switching());
        }
        if !self.generations.attach(&id, &ctx.model_ref).await {
            self.generations.finish(&id).await;
            return Err(switching());
        }
        let outcome = self
            .embedder
            .embed(&ctx.model_ref, request.inputs, request.dimensions)
            .await;
        self.generations.finish(&id).await;
        outcome
    }
}

impl StreamHandler for EmbedHandler {
    /// `embed/1` takes grants only, never an allow entry.
    fn check(&self, _entry: Option<&AllowEntry>, _header: &StreamHeader) -> Result<(), u32> {
        Err(codes::NOT_ALLOWED)
    }

    fn check_grant(&self, grant: &Grant, header: &StreamHeader) -> Result<(), u32> {
        let ctx =
            InferContext::decode(header.context.as_slice()).map_err(|_| codes::SCOPE_REFUSED)?;
        if ctx.request_id.is_empty() || ctx.request_id.len() > MAX_REQUEST_ID {
            return Err(codes::SCOPE_REFUSED);
        }
        if grant.scope_text("model") != Some(ctx.model_ref.as_str())
            || grant.scope_text("lease") != Some(ctx.lease_id.as_str())
        {
            return Err(codes::SCOPE_REFUSED);
        }
        if self.in_flight.any_for(&ctx.model_ref) || self.embedder.busy(&ctx.model_ref) {
            return Err(codes::OVERLOADED);
        }
        if !self
            .embedder
            .embedding_model_refs()
            .contains(&ctx.model_ref)
        {
            return Err(codes::SCOPE_REFUSED);
        }
        let mut seen = self.seen.lock().unwrap();
        let now = unix_now();
        seen.retain(|_, exp| *exp >= now);
        let key = (ctx.lease_id, ctx.request_id);
        if seen.contains_key(&key) {
            return Err(codes::SCOPE_REFUSED);
        }
        seen.insert(key, grant.exp);
        Ok(())
    }

    fn serve<'a>(&'a self, stream: &'a mut PeerStream) -> BoxFuture<'a> {
        Box::pin(self.serve_stream(stream))
    }
}

/// The requester side: send one embeddings request to `provider` on its
/// lease grant. Returns the provider's result and its receipt, countersigned,
/// when it arrives intact.
pub async fn request(
    links: &PeerLinks,
    key: &DeviceKey,
    provider: &str,
    grant: Vec<u8>,
    ctx: InferContext,
    request: &EmbeddingRequest,
) -> Result<(EmbeddingResult, Option<UsageReceipt>), InferError> {
    let mut s = links
        .open_stream_with_grant(provider, PURPOSE, ctx.encode_to_vec(), grant)
        .await
        .map_err(link_error)?;
    s.write_frame(&request.encode_to_vec())
        .await
        .map_err(|e| InferError::Broken(e.to_string()))?;
    let _ = s.send.finish();
    let result = match s.read_frame().await {
        Ok(Some(bytes)) => EmbeddingResult::decode(bytes.as_slice())
            .map_err(|_| InferError::Broken("not an EmbeddingResult".into()))?,
        Ok(None) => return Err(InferError::Broken("the provider closed early".into())),
        Err(e) => return Err(InferError::Broken(e.to_string())),
    };
    let receipt = match s.read_frame().await {
        Ok(Some(bytes)) => UsageReceipt::decode(bytes.as_slice()).ok(),
        _ => None,
    };
    Ok((result, countersigned(receipt, key, provider, &ctx)))
}
