//! The capability strings this build advertises in `DeviceIdentity`.
//!
//! They live beside the engine because nearly all of them are claims about it,
//! and because tests/contract_capabilities.rs checks that each one has a
//! contract test with a real model behind it.

/// What this build can do, sent in the DeviceIdentity handshake and matched
/// exactly by the backend.
///
/// This, not `app_version`, is the feature-gating mechanism: every build
/// reports version 0.1.0 and nothing bumps it, so a version compare would be a
/// no-op by construction. A capability is added here in the same commit that
/// makes it true, and the backend rejects a request needing one this list does
/// not contain rather than silently answering as if the field had not been
/// sent.
pub fn node_capabilities() -> Vec<String> {
    vec![
        "structured_messages".to_string(),
        "terminal_metadata".to_string(),
        "response_format".to_string(),
        "tools".to_string(),
        "logprobs".to_string(),
        "n_choices".to_string(),
        "logit_bias".to_string(),
        "reasoning_effort".to_string(),
        "cancel".to_string(),
        // Switches models on a LoadModel without leaving service for the
        // download, reports each step as a ModelLoadStatus, and reports what it
        // has loaded and cached in DeviceIdentity - so the backend may
        // reassign it after connect. Nodes without it keep connect-time-only
        // assignment.
        "scheduler_v1".to_string(),
        // The node runs llama.cpp, so it loads every GGUF architecture
        // llama.cpp does - not only the eight the previous engine could. During the
        // rollout the backend offers the wider catalog only to nodes that
        // report this.
        "llama_cpp_engine".to_string(),
        // Serves part of a pooled model: loads a layer range on a LoadShard,
        // runs a head/middle/tail stage session per pooled request, handles
        // StageForward/EndStage, and reports holdings (spec §11.3). The
        // backend never sends a LoadShard to a node without it.
        "layer_split_v1".to_string(),
        // Splits every architecture in fixtures/splittable_archs.json, and
        // models with extra prediction layers, which no part holds. The
        // backend gives a node without it only parts of the eight
        // architectures that layer_split_v1 started with.
        "layer_split_v2".to_string(),
        // Splits models that pass several streams from layer to layer, or that
        // read a table with the text tokens in an early layer: deepseek4,
        // glm5-next, qwen4exp and xing4_0. The backend gives a node without it
        // no part of these four.
        "layer_split_v3".to_string(),
        // Loads a pool part with the context its PoolPlacement.n_ctx asks for
        // (at most the model's trained context), allocates that context's KV
        // cache once at load and clears it between requests, and reports the
        // context in ModelLoadStatus.n_ctx. The backend pools only nodes that
        // report this: one without it loads every part at 8,192 tokens.
        "pool_context_v1".to_string(),
        // Has the P2P link of the shared base (the shared base):
        // reports a device key after DeviceIdentity, and once the backend
        // sends a DiscoveryKey, advertises a QUIC endpoint, announces itself
        // over sealed mDNS, probes candidates and reports links. The backend
        // sends nothing P2P to a node without it.
        "p2p_link_v1".to_string(),
        // Base B3 (appendix A, revision 3.2):
        // asks for a CA certificate for its device key, applies DeviceCert
        // and PeerRevocations, accepts peers on verifier path 2 and streams
        // on signed grants, keeps certified links when the backend is gone,
        // and reports the peer certificates it saw. The backend sends no B3
        // message to a node without it.
        "p2p_cert_v1".to_string(),
        // P2P project 1: applies
        // PoolLinks, reports PoolLinkStatus, and runs a stage_transport=DIRECT
        // pooled request member to member on pool_stage/1. The backend sends
        // DIRECT only to a pool whose members all have it.
        "pool_direct_v1".to_string(),
        // P2P project 2 (§4):
        // serves infer/1 on a lease grant and signs receipts, and as a
        // requester applies RouteLease and LeaseWithdraw, sends LeaseRequest
        // and LeaseInterest, and reports UsageReceipts. The backend issues no
        // lease to or for a node without it.
        "infer_direct_v1".to_string(),
        // P2P project 2 §7 (P2.7): learns its reflexive address from the
        // reflector in DiscoveryKey and advertises it, obeys PunchRequest and
        // joins RelaySession. `nodea-node --traversal off` drops it.
        "p2p_traversal_v1".to_string(),
        // Holds several whole models at once, each with its own lock: a
        // LoadModel adds one, UnloadModel{model_key} drops one, a
        // ChatCompletionRequest picks one by model_key, infer/1 grants are
        // checked against every resident, and DeviceIdentity lists them all
        // in loaded_models. The backend uses none of it with a node that
        // does not report this.
        "multi_model_v1".to_string(),
        // Loads embedding models (told apart by their GGUF header) next to
        // chat models, answers EmbeddingRequest with EmbeddingResult, serves
        // embed/1 and the local endpoint's /v1/embeddings. The backend sends
        // no embedding model to a node that does not report this.
        "embeddings_v1".to_string(),
        // Keeps a whole model's KV cache between requests and reads only the
        // part of a prompt past the start it shares with the last one, and
        // reports the reused part as Usage.cached_tokens. The backend shows
        // cached tokens only for a node that reports this.
        "prefix_cache_v1".to_string(),
        // Obeys CacheScope: a scope other than the last one drops every
        // cached conversation and checkpoint before the next message is read,
        // so a device that changes organization never reuses the old one's
        // cached prompt. The backend sends CacheScope to no node without it.
        "cache_scope_v1".to_string(),
        // Honours ChatCompletionRequest.top_k and min_p. The backend sends
        // them to no node that does not report this.
        "sampling_topk_minp_v1".to_string(),
        // Sends a reasoning model's thinking as GeneratedText.reasoning when
        // the request sets include_reasoning. The backend sets it only for a
        // node that reports this.
        "reasoning_v1".to_string(),
        // Streams tool calls as GeneratedText.tool_call_deltas when the
        // request sets tool_call_deltas. The backend sets it only for a node
        // that reports this.
        "tool_call_deltas_v1".to_string(),
        // Runs several requests on one whole model at once (one lane per
        // 8,192 tokens of context, up to 4, reported as LoadedModel.lanes).
        // A request that finds every lane busy waits up to 10 s, then is
        // answered with error_code "overloaded" and retry_after_ms.
        "lanes_v1".to_string(),
        // Reports Usage.prompt_ms and decode_ms on the last message: how long
        // the request took to read its prompt and to generate its reply. The
        // backend learns each node's speed from them.
        "timings_v1".to_string(),
    ]
}

#[cfg(test)]
mod tests {
    use super::node_capabilities;

    #[test]
    fn capabilities_claim_what_this_build_can_actually_do() {
        let capabilities = node_capabilities();

        // Each is implemented in this build; the backend rejects requests
        // needing a capability the node does not list, so a missing entry
        // silently disables a working feature.
        for expected in [
            "structured_messages",
            "terminal_metadata",
            "response_format",
            "tools",
            "logprobs",
            "n_choices",
            "logit_bias",
            "reasoning_effort",
            "cancel",
            "scheduler_v1",
            "llama_cpp_engine",
            "layer_split_v1",
            "layer_split_v2",
            "layer_split_v3",
            "pool_context_v1",
            "p2p_link_v1",
            "p2p_cert_v1",
            "pool_direct_v1",
            "infer_direct_v1",
            "p2p_traversal_v1",
            "multi_model_v1",
            "embeddings_v1",
            "prefix_cache_v1",
            "cache_scope_v1",
            "sampling_topk_minp_v1",
            "reasoning_v1",
            "tool_call_deltas_v1",
            "lanes_v1",
        ] {
            assert!(
                capabilities.contains(&expected.to_string()),
                "{expected} is implemented but not advertised",
            );
        }
    }

    #[test]
    fn web_search_is_never_claimed() {
        // The engine has no web search, and the backend would route search
        // requests to a node that claimed it.
        assert!(!node_capabilities().contains(&"web_search".to_string()));
    }
}
