#[cfg(test)]
mod tests {
    use nodea_node::model_manager::{ChatTurn, GenerationOptions, ModelManager};
    use tempfile::TempDir;

    #[test]
    fn test_model_manager_creation() {
        let temp_dir = TempDir::new().unwrap();
        let manager = ModelManager::new(temp_dir.path().to_path_buf());

        assert!(!manager.is_loaded());
    }

    #[test]
    fn test_cache_path_generation() {
        let temp_dir = TempDir::new().unwrap();
        let manager = ModelManager::new(temp_dir.path().to_path_buf());

        let cached_path = manager.get_cached_model_path("test-model.gguf");
        assert!(cached_path.to_string_lossy().contains("test-model.gguf"));
    }

    #[test]
    fn test_is_model_cached() {
        let temp_dir = TempDir::new().unwrap();
        let manager = ModelManager::new(temp_dir.path().to_path_buf());

        // Model doesn't exist yet
        assert!(!manager.is_model_cached("nonexistent.gguf"));

        // Create a dummy file
        let model_path = manager.get_cached_model_path("exists.gguf");
        std::fs::write(&model_path, b"dummy").unwrap();

        // Now it should exist
        assert!(manager.is_model_cached("exists.gguf"));
    }

    #[tokio::test]
    async fn test_load_model_not_found() {
        let temp_dir = TempDir::new().unwrap();
        let mut manager = ModelManager::new(temp_dir.path().to_path_buf());

        let result = manager.load_model("/nonexistent/path/model.gguf").await;
        assert!(result.is_err());
        assert!(!manager.is_loaded());
    }

    #[tokio::test]
    async fn test_generate_without_model() {
        let temp_dir = TempDir::new().unwrap();
        let manager = ModelManager::new(temp_dir.path().to_path_buf());

        let result = manager.generate("test prompt", 10).await;
        assert!(result.is_err());
        assert!(result.unwrap_err().contains("not loaded"));
    }

    #[tokio::test]
    async fn test_generate_streaming_without_model() {
        let temp_dir = TempDir::new().unwrap();
        let manager = ModelManager::new(temp_dir.path().to_path_buf());

        let result = manager
            .generate_streaming(
                &[ChatTurn::user("test")],
                &GenerationOptions::greedy(10),
                &tokio_util::sync::CancellationToken::new(),
                |_| Ok(()),
            )
            .await;
        assert!(result.is_err());
        assert!(result.unwrap_err().message.contains("not loaded"));
    }

    // Integration test (requires actual GGUF model file)
    #[tokio::test]
    #[ignore] // Run with: cargo test -- --ignored
    async fn test_load_and_generate_with_real_model() {
        // This test requires a real GGUF model file
        // Set GGUF_MODEL_PATH environment variable to test with real model
        if let Ok(model_path) = std::env::var("GGUF_MODEL_PATH") {
            let temp_dir = TempDir::new().unwrap();
            let mut manager = ModelManager::new(temp_dir.path().to_path_buf());

            // Load model
            manager
                .load_model(&model_path)
                .await
                .expect("Failed to load model");
            assert!(manager.is_loaded());

            // Generate text
            let result = manager.generate("Hello", 10).await;
            assert!(result.is_ok());

            let text = result.unwrap();
            assert!(!text.is_empty());
            println!("Generated: {}", text);
        } else {
            println!("Skipping real model test - set GGUF_MODEL_PATH to enable");
        }
    }

    // Integration test: downloads a real GGUF model (Llama-3.2-1B-Instruct,
    // ~0.7GB, cached across runs - the same model this app uses in production,
    // per grpc_client.rs's model download URL pattern) and drives
    // generate_streaming - the actual token-yielding component - across
    // several sequential prompts on the same loaded model. Catches
    // regressions where a generation call silently produces zero tokens/no
    // terminal signal, or cross-request KV-cache state bleeding into an
    // unrelated prompt (the production bug the old engine's prefix cache
    // caused), which shows up as unrelated prompts starting with identical
    // garbled tokens. Every generation now gets a fresh context, so this is
    // the regression guard for that design. The inference crate's contract
    // suite (crates/nodea-inference/tests) covers the rest with pinned models.
    //
    // Run with: cargo test -- --ignored test_generate_streaming_survives_multiple_sequential_prompts
    #[tokio::test]
    #[ignore]
    async fn test_generate_streaming_survives_multiple_sequential_prompts() {
        const MODEL_URL: &str = "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf";
        const MODEL_NAME: &str = "Llama-3.2-1B-Instruct-Q4_K_M.gguf";

        // Persistent (not TempDir) so repeat runs skip the download.
        let cache_dir = std::env::temp_dir().join("nodea-test-model-cache");
        std::fs::create_dir_all(&cache_dir).unwrap();
        let mut manager = ModelManager::new(cache_dir);

        let model_path = manager
            .download_model(MODEL_URL, MODEL_NAME, |_| {})
            .await
            .expect("Failed to download model");

        manager
            .load_model(&model_path)
            .await
            .expect("Failed to load model");
        assert!(manager.is_loaded());

        let prompts = [
            "hi",
            "ok",
            "hello",
            "what is 2+2?",
            "tell me a short fact about the sea",
        ];
        let mut responses: Vec<(&str, String)> = Vec::new();

        for prompt in prompts {
            let mut chunks: Vec<(String, bool)> = Vec::new();

            manager
                .generate_streaming(
                    &[ChatTurn::user(prompt)],
                    &GenerationOptions::greedy(50),
                    &tokio_util::sync::CancellationToken::new(),
                    |update| {
                        chunks.push((update.text.clone(), update.is_last));
                        Ok(())
                    },
                )
                .await
                .unwrap_or_else(|e| {
                    panic!("generate_streaming failed for prompt {:?}: {}", prompt, e)
                });

            assert!(
                !chunks.is_empty(),
                "prompt {:?} produced no callback invocations at all",
                prompt
            );

            let last_count = chunks.iter().filter(|(_, is_last)| *is_last).count();
            assert_eq!(
                last_count, 1,
                "prompt {:?} should signal exactly one terminal chunk, got {}",
                prompt, last_count
            );
            assert!(
                chunks.last().unwrap().1,
                "prompt {:?}: the terminal chunk must be the last callback invocation",
                prompt
            );

            let full_text: String = chunks.iter().map(|(text, _)| text.as_str()).collect();
            assert!(
                !full_text.trim().is_empty(),
                "prompt {:?} produced only empty text",
                prompt
            );

            println!("prompt {:?} -> {:?}", prompt, full_text);
            responses.push((prompt, full_text));
        }

        // Regression guard for a root cause found in production: the old
        // engine's sequence-level prefix cache matched unrelated requests
        // against a *different* completed sequence's cached KV state (all
        // requests here share the same static system prompt, which is enough
        // to trigger a match) and resumed generation from it. The observed
        // signature was unmistakable: two different prompts ("it worked!"
        // and "test something") produced the exact same garbled opening
        // tokens ("okud", "ia", ".") despite having nothing in common. Two
        // distinct prompts producing byte-identical output is never a
        // legitimate greedy-decoding outcome for a real model - it is the
        // fingerprint of cross-request state bleed.
        for i in 0..responses.len() {
            for j in (i + 1)..responses.len() {
                let (prompt_a, text_a) = &responses[i];
                let (prompt_b, text_b) = &responses[j];
                assert_ne!(
                    text_a, text_b,
                    "prompts {:?} and {:?} produced identical output ({:?}) - \
                     this is the signature of cross-request KV-cache contamination",
                    prompt_a, prompt_b, text_a
                );
            }
        }
    }
}

/// Context sizing on the model manager, with the pinned smoke and tools
/// models: a whole model's context depends on the memory budget, a pool part
/// loads with the context its placement asks for (8,192 when it asks for
/// none), at most its trained context. Skips when a model is not fetched,
/// unless NODEA_REQUIRE_TEST_MODELS=1.
mod context {
    use nodea_inference::slice::LayerRange;
    use nodea_inference::{test_models, MIN_CONTEXT, POOL_CONTEXT};
    use nodea_node::model_manager::ModelManager;
    use std::path::{Path, PathBuf};
    use tempfile::TempDir;

    fn smoke(test: &str) -> Option<PathBuf> {
        let path = test_models::get("smoke").unwrap().path();
        if path.exists() {
            return Some(path);
        }
        if std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1") {
            panic!("smoke model missing at {}", path.display());
        }
        eprintln!("SKIP {test}: smoke model not fetched");
        None
    }

    fn n_ctx_train(path: &Path) -> u32 {
        let header = nodea_inference::partial::gguf::read_header(path).unwrap();
        let arch = header.arch().unwrap().to_string();
        header.get_u32(&format!("{arch}.context_length")).unwrap()
    }

    #[tokio::test]
    async fn a_whole_model_without_memory_to_spare_loads_with_the_floor() {
        let Some(path) = smoke("a_whole_model_without_memory_to_spare_loads_with_the_floor") else {
            return;
        };
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());
        manager.set_budget_mb(1);

        manager.load_model(&path).await.unwrap();

        assert_eq!(
            manager.loaded_n_ctx(),
            Some(MIN_CONTEXT.min(n_ctx_train(&path)))
        );
        manager.unload();
        assert_eq!(manager.loaded_n_ctx(), None);
    }

    #[tokio::test]
    async fn a_whole_model_with_memory_loads_up_to_its_trained_context() {
        let Some(path) = smoke("a_whole_model_with_memory_loads_up_to_its_trained_context") else {
            return;
        };
        let trained = n_ctx_train(&path);
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());
        // Far more than a 135M model's weights and full KV cache need.
        manager.set_budget_mb(4096);

        manager.load_model(&path).await.unwrap();

        let n_ctx = manager.loaded_n_ctx().unwrap();
        assert!(
            (MIN_CONTEXT.min(trained)..=trained).contains(&n_ctx),
            "{n_ctx} of {trained}"
        );
    }

    /// The pinned tools model (Qwen3-0.6B, 28 layers, trained 40,960): the one
    /// to ask a pool context above 8,192 of.
    fn tools(test: &str) -> Option<PathBuf> {
        let path = test_models::get("tools").unwrap().path();
        if path.exists() {
            return Some(path);
        }
        if std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1") {
            panic!("tools model missing at {}", path.display());
        }
        eprintln!("SKIP {test}: tools model not fetched");
        None
    }

    /// The context the loaded pool part reports, and the one it runs with.
    fn part_n_ctx(manager: &ModelManager) -> (Option<u32>, u32) {
        let part = manager
            .residents()
            .into_iter()
            .find(|r| r.is_part())
            .expect("a pool part is resident");
        (part.n_ctx(), manager.loaded_part().unwrap().n_ctx())
    }

    #[tokio::test]
    async fn a_pool_part_loads_with_the_context_its_placement_asks_for() {
        let Some(path) = tools("a_pool_part_loads_with_the_context_its_placement_asks_for") else {
            return;
        };
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());

        manager
            .load_part(&path, LayerRange { start: 0, end: 14 }, Some(16_384))
            .await
            .unwrap();

        assert_eq!(part_n_ctx(&manager), (Some(16_384), 16_384));
        // loaded_model_n_ctx stays a whole model's: a part is reported by its
        // placement.
        assert_eq!(manager.loaded_n_ctx(), None);
    }

    #[tokio::test]
    async fn a_pool_part_without_a_requested_context_loads_with_8192() {
        let Some(path) = tools("a_pool_part_without_a_requested_context_loads_with_8192") else {
            return;
        };
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());

        manager
            .load_part(&path, LayerRange { start: 0, end: 14 }, None)
            .await
            .unwrap();

        assert!(n_ctx_train(&path) > POOL_CONTEXT);
        assert_eq!(part_n_ctx(&manager), (Some(POOL_CONTEXT), POOL_CONTEXT));
    }

    #[tokio::test]
    async fn a_requested_pool_context_above_trained_is_clamped() {
        let Some(path) = smoke("a_requested_pool_context_above_trained_is_clamped") else {
            return;
        };
        let trained = n_ctx_train(&path);
        assert_eq!(trained, 8_192);
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());

        manager
            .load_part(&path, LayerRange { start: 0, end: 15 }, Some(16_384))
            .await
            .unwrap();

        assert_eq!(part_n_ctx(&manager), (Some(trained), trained));
    }
}

/// Several residents on one manager (R2, R4.1), with the pinned smoke and
/// tools models. Skips when they are not fetched, unless
/// NODEA_REQUIRE_TEST_MODELS=1.
mod multi_model {
    use nodea_inference::slice::LayerRange;
    use nodea_inference::test_models;
    use nodea_node::model_manager::{
        ChatTurn, GenerationOptions, ModelManager, Resident, INSUFFICIENT_MEMORY,
    };
    use std::path::PathBuf;
    use std::sync::mpsc;
    use std::sync::Arc;
    use std::time::Duration;
    use tempfile::TempDir;
    use tokio_util::sync::CancellationToken;

    fn model(name: &str, test: &str) -> Option<PathBuf> {
        let path = test_models::get(name).unwrap().path();
        if path.exists() {
            return Some(path);
        }
        if std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1") {
            panic!("{name} model missing at {}", path.display());
        }
        eprintln!("SKIP {test}: {name} model not fetched");
        None
    }

    fn both(test: &str) -> Option<(PathBuf, PathBuf)> {
        Some((model("smoke", test)?, model("tools", test)?))
    }

    /// A short greedy reply from `resident`; panics if it fails or is empty.
    async fn reply(resident: &Resident) -> String {
        let mut text = String::new();
        resident
            .generate_streaming(
                &[ChatTurn::user("Say hello.")],
                &GenerationOptions::greedy(8),
                &CancellationToken::new(),
                |update| {
                    text.push_str(&update.text);
                    Ok(())
                },
            )
            .await
            .unwrap_or_else(|e| panic!("{} failed: {e}", resident.key()));
        assert!(!text.is_empty(), "{} produced nothing", resident.key());
        text
    }

    /// Some output from `resident`, which may all be reasoning (Qwen3 thinks
    /// first); panics if it fails or yields nothing.
    async fn generates(resident: &Resident) {
        let mut updates = 0;
        resident
            .generate_streaming(
                &[ChatTurn::user("Say hello.")],
                &GenerationOptions::greedy(8),
                &CancellationToken::new(),
                |_| {
                    updates += 1;
                    Ok(())
                },
            )
            .await
            .unwrap_or_else(|e| panic!("{} failed: {e}", resident.key()));
        assert!(updates > 0, "{} produced nothing", resident.key());
    }

    /// Generate on `resident`; at its first token, tell `mine` and wait for
    /// `theirs`, the other generation's first token. Two generations that ran
    /// one after the other would never both get past this.
    async fn meet(resident: Arc<Resident>, mine: mpsc::Sender<()>, theirs: mpsc::Receiver<()>) {
        let mut met = None;
        // The callback must be Send; a Receiver alone is not Sync.
        let theirs = std::sync::Mutex::new(theirs);
        resident
            .generate_streaming(
                &[ChatTurn::user("Count from one to twenty.")],
                &GenerationOptions::greedy(16),
                &CancellationToken::new(),
                |_| {
                    if met.is_none() {
                        let _ = mine.send(());
                        met = Some(
                            theirs
                                .lock()
                                .unwrap()
                                .recv_timeout(Duration::from_secs(60))
                                .is_ok(),
                        );
                    }
                    Ok(())
                },
            )
            .await
            .unwrap();
        assert_eq!(
            met,
            Some(true),
            "{} finished its first token without the other model generating",
            resident.key()
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn multi_model_two_chat_models_generate_side_by_side() {
        let Some((smoke, tools)) = both("multi_model_two_chat_models_generate_side_by_side") else {
            return;
        };
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());
        manager.load_model_as("smoke", &smoke).await.unwrap();
        manager.load_model_as("tools", &tools).await.unwrap();

        let keys: Vec<_> = manager
            .residents()
            .iter()
            .map(|r| r.key().to_string())
            .collect();
        assert_eq!(keys, ["smoke", "tools"]);
        for resident in manager.residents() {
            assert!(resident.n_ctx().is_some(), "{}", resident.key());
            assert!(
                resident.memory_mb().is_some_and(|mb| mb > 0),
                "{}",
                resident.key()
            );
        }

        let (a, b) = (
            manager.resident(Some("smoke")).unwrap(),
            manager.resident(Some("tools")).unwrap(),
        );
        // With no key and two residents there is no "the" model.
        assert!(manager.resident(None).is_none());
        let (a_tx, a_rx) = mpsc::channel();
        let (b_tx, b_rx) = mpsc::channel();
        let first = tokio::spawn(meet(a, a_tx, b_rx));
        let second = tokio::spawn(meet(b, b_tx, a_rx));
        first.await.unwrap();
        second.await.unwrap();
    }

    #[tokio::test]
    async fn multi_model_unloading_one_leaves_the_other_serving() {
        let Some((smoke, tools)) = both("multi_model_unloading_one_leaves_the_other_serving")
        else {
            return;
        };
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());
        manager.load_model_as("smoke", &smoke).await.unwrap();
        manager.load_model_as("tools", &tools).await.unwrap();

        assert!(manager.unload_model("tools"));

        assert!(manager.resident(Some("tools")).is_none());
        let only = manager.resident(None).expect("one resident left");
        assert_eq!(only.key(), "smoke");
        reply(&only).await;
    }

    #[tokio::test]
    async fn multi_model_a_load_that_does_not_fit_is_refused_and_the_residents_keep_serving() {
        let Some((smoke, tools)) =
            both("multi_model_a_load_that_does_not_fit_is_refused_and_the_residents_keep_serving")
        else {
            return;
        };
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());
        manager.load_model_as("smoke", &smoke).await.unwrap();
        let used = manager
            .resident(Some("smoke"))
            .unwrap()
            .memory_mb()
            .unwrap();
        // Room for what is resident, none for the 0.6B model next to it.
        manager.set_budget_mb(used + 16);

        let refused = manager.load_model_as("tools", &tools).await;

        assert_eq!(refused, Err(INSUFFICIENT_MEMORY.to_string()));
        assert_eq!(manager.residents().len(), 1);
        reply(&manager.resident(Some("smoke")).unwrap()).await;
    }

    /// A second model that does not fit shrinks the first model's context
    /// only as far as it needs; unloading it grows the first back.
    #[tokio::test]
    async fn multi_model_a_second_model_shrinks_the_first_and_it_grows_back() {
        let Some((smoke, tools)) =
            both("multi_model_a_second_model_shrinks_the_first_and_it_grows_back")
        else {
            return;
        };
        // The 0.6B model alone fills it, past its 8,192-token floor. Small
        // enough that the budget, not free memory, decides its context even
        // while other tests load models.
        const BUDGET_MB: u32 = 3072;
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());
        manager.set_budget_mb(BUDGET_MB);
        manager.load_model_as("tools", &tools).await.unwrap();
        let first = manager.resident(Some("tools")).unwrap();
        let n_alone = first.n_ctx().unwrap();
        assert!(n_alone > 12288, "{n_alone}");

        manager.load_model_as("smoke", &smoke).await.unwrap();

        let second = manager.resident(Some("smoke")).unwrap();
        let n_shrunk = first.n_ctx().unwrap();
        assert!(first.shrunk());
        assert!(
            (8192..n_alone).contains(&n_shrunk),
            "{n_shrunk} of {n_alone}"
        );
        // Only as far as the second model needs at its floor.
        assert!(n_alone - n_shrunk < 8192, "{n_alone} -> {n_shrunk}");
        let used = first.memory_mb().unwrap() + second.memory_mb().unwrap();
        assert!(used <= BUDGET_MB, "{used} MB of {BUDGET_MB}");
        generates(&first).await;
        reply(&second).await;

        assert!(manager.unload_model("smoke"));
        let manager = tokio::sync::Mutex::new(manager);
        nodea_node::model_manager::regrow(&manager, Duration::from_secs(5)).await;

        assert_eq!(first.n_ctx(), Some(n_alone));
        assert!(!first.shrunk());
        generates(&first).await;
    }

    #[tokio::test]
    async fn multi_model_a_whole_model_is_refused_next_to_a_pool_part() {
        let Some((smoke, tools)) = both("multi_model_a_whole_model_is_refused_next_to_a_pool_part")
        else {
            return;
        };
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());
        manager
            .load_part_as("part", &smoke, LayerRange { start: 0, end: 15 }, None)
            .await
            .unwrap();

        assert!(manager.load_model_as("tools", &tools).await.is_err());

        assert_eq!(manager.residents().len(), 1);
        assert!(manager.loaded_part().is_some(), "the part stays loaded");
    }

    #[tokio::test]
    async fn multi_model_a_pool_part_unloads_every_whole_model_first() {
        let Some((smoke, tools)) = both("multi_model_a_pool_part_unloads_every_whole_model_first")
        else {
            return;
        };
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());
        manager.load_model_as("tools", &tools).await.unwrap();

        manager
            .load_part_as("part", &smoke, LayerRange { start: 0, end: 15 }, None)
            .await
            .unwrap();

        let keys: Vec<_> = manager
            .residents()
            .iter()
            .map(|r| r.key().to_string())
            .collect();
        assert_eq!(keys, ["part"]);
        assert!(manager.loaded_part().is_some());
    }

    #[tokio::test]
    async fn multi_model_a_failed_load_of_b_leaves_a_serving() {
        let Some(smoke) = model("smoke", "multi_model_a_failed_load_of_b_leaves_a_serving") else {
            return;
        };
        let cache = TempDir::new().unwrap();
        let bad = cache.path().join("bad.gguf");
        std::fs::write(&bad, b"not a gguf file at all").unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());
        manager.load_model_as("a", &smoke).await.unwrap();

        assert!(manager.load_model_as("b", &bad).await.is_err());

        assert!(manager.resident(Some("b")).is_none());
        reply(&manager.resident(Some("a")).unwrap()).await;
    }

    #[tokio::test]
    async fn multi_model_context_is_fitted_to_what_the_other_residents_leave() {
        let Some((smoke, tools)) =
            both("multi_model_context_is_fitted_to_what_the_other_residents_leave")
        else {
            return;
        };
        // Enough for the 0.6B model well past its 8,192-token floor, not for
        // its whole trained context.
        const BUDGET_MB: u32 = 3072;
        let cache = TempDir::new().unwrap();

        let mut alone = ModelManager::new(cache.path().to_path_buf());
        alone.set_budget_mb(BUDGET_MB);
        alone.load_model_as("tools", &tools).await.unwrap();
        let n_alone = alone.resident(Some("tools")).unwrap().n_ctx().unwrap();
        drop(alone);

        let mut shared = ModelManager::new(cache.path().to_path_buf());
        shared.set_budget_mb(BUDGET_MB);
        shared.load_model_as("smoke", &smoke).await.unwrap();
        shared.load_model_as("tools", &tools).await.unwrap();
        let n_shared = shared.resident(Some("tools")).unwrap().n_ctx().unwrap();

        assert!(
            n_shared < n_alone,
            "next to another resident {n_shared} tokens, alone {n_alone}"
        );
    }
}

/// An embedding model next to a chat model (R9.1, R11.4, D3).
mod embed {
    use nodea_inference::test_models;
    use nodea_inference::ModelKind;
    use nodea_node::model_manager::{ChatTurn, GenerationOptions, ModelManager};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use tempfile::TempDir;
    use tokio_util::sync::CancellationToken;

    fn model(name: &str, test: &str) -> Option<PathBuf> {
        let path = test_models::get(name).unwrap().path();
        if path.exists() {
            return Some(path);
        }
        if std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1") {
            panic!("{name} model missing at {}", path.display());
        }
        eprintln!("SKIP {test}: {name} model not fetched");
        None
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn embed_finishes_while_a_long_chat_generation_runs() {
        const TEST: &str = "embed_finishes_while_a_long_chat_generation_runs";
        let (Some(smoke), Some(embed)) = (model("smoke", TEST), model("embed_mean", TEST)) else {
            return;
        };
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());
        manager.load_model_as("smoke", &smoke).await.unwrap();
        manager.load_model_as("embed", &embed).await.unwrap();
        let chat = manager.resident(Some("smoke")).unwrap();
        let embedder = manager.resident(Some("embed")).unwrap();
        assert_eq!(chat.kind(), ModelKind::Chat);
        assert_eq!(embedder.kind(), ModelKind::Embedding);
        // A request that names no model means the one chat model.
        assert_eq!(manager.resident(None).unwrap().key(), "smoke");

        let (started_tx, started_rx) = tokio::sync::oneshot::channel();
        let done = Arc::new(AtomicBool::new(false));
        let generation = tokio::spawn({
            let done = done.clone();
            async move {
                let mut started = Some(started_tx);
                chat.generate_streaming(
                    &[ChatTurn::user("Write a very long story about the sea.")],
                    &GenerationOptions::greedy(400),
                    &CancellationToken::new(),
                    |_| {
                        if let Some(started) = started.take() {
                            let _ = started.send(());
                        }
                        Ok(())
                    },
                )
                .await
                .unwrap();
                done.store(true, Ordering::SeqCst);
            }
        });
        started_rx.await.unwrap();
        let embeddings = embedder
            .embed(vec!["while the chat model writes".to_string()], None)
            .await
            .unwrap();
        assert_eq!(embeddings.vectors.len(), 1);
        assert!(
            !done.load(Ordering::SeqCst),
            "the embedding waited for the chat generation to finish"
        );
        generation.await.unwrap();
    }

    #[tokio::test]
    async fn embed_and_chat_are_refused_on_the_other_kind() {
        const TEST: &str = "embed_and_chat_are_refused_on_the_other_kind";
        let (Some(smoke), Some(embed)) = (model("smoke", TEST), model("embed_mean", TEST)) else {
            return;
        };
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());
        manager.load_model_as("smoke", &smoke).await.unwrap();
        manager.load_model_as("embed", &embed).await.unwrap();

        let error = manager
            .resident(Some("smoke"))
            .unwrap()
            .embed(vec!["x".into()], None)
            .await
            .unwrap_err();
        assert_eq!(error.code, "wrong_model_kind");
        let error = manager
            .resident(Some("embed"))
            .unwrap()
            .generate_streaming(
                &[ChatTurn::user("hi")],
                &GenerationOptions::greedy(4),
                &CancellationToken::new(),
                |_| Ok(()),
            )
            .await
            .unwrap_err();
        assert!(error.message.contains("embedding model"), "{error:?}");
        // An embedding model holds no conversation cache: nothing to shrink.
        assert!(!manager.resident(Some("embed")).unwrap().shrunk());
    }
}
