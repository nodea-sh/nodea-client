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

/// Context sizing on the model manager, with the pinned smoke model: a whole
/// model's context depends on the memory budget, a pool part keeps the fixed
/// pool context and reports none. Skips when the model is not fetched, unless
/// NODEA_REQUIRE_TEST_MODELS=1.
mod context {
    use nodea_inference::slice::LayerRange;
    use nodea_inference::{test_models, MIN_CONTEXT};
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

    #[tokio::test]
    async fn a_pool_part_reports_no_context_of_its_own() {
        let Some(path) = smoke("a_pool_part_reports_no_context_of_its_own") else {
            return;
        };
        let cache = TempDir::new().unwrap();
        let mut manager = ModelManager::new(cache.path().to_path_buf());

        manager
            .load_part(&path, LayerRange { start: 0, end: 15 })
            .await
            .unwrap();

        assert!(manager.loaded_part().is_some());
        // The backend counts a pool at its fixed pool context.
        assert_eq!(manager.loaded_n_ctx(), None);
    }
}
