//! Checkpoints of a hybrid or recurrent model's running state.
//!
//! Such a model keeps one running state per sequence, which cannot be cut
//! back to an earlier token. Reading a prompt therefore saves copies of it
//! in ordinary memory at a few positions, and a later prompt that starts
//! with the same tokens continues from the longest one.

use llama_cpp_4::context::LlamaContext;

/// Copy only the running state, not the attention cells, which stay in place
/// (the engine's `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY`).
const PARTIAL_ONLY: u32 = llama_cpp_sys_4::LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

/// The running state of `seq`, or None when the engine cannot copy it.
fn save(ctx: &mut LlamaContext<'_>, seq: i32, size: usize) -> Option<Vec<u8>> {
    let mut state = vec![0; size];
    (ctx.state_seq_get_data_ext(&mut state, seq, PARTIAL_ONLY) == size).then_some(state)
}

/// Put `state`, saved at `pos`, back into `seq` and drop the attention cells
/// from there on. When false, what the sequence holds is not to be trusted.
fn restore(ctx: &mut LlamaContext<'_>, seq: i32, state: &[u8], pos: usize) -> bool {
    ctx.state_seq_set_data_ext(state, seq, PARTIAL_ONLY) == state.len()
        && ctx
            .clear_kv_cache_seq(Some(seq as u32), Some(pos as u32), None)
            .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::llama::backend;
    use llama_cpp_4::context::params::LlamaContextParams;
    use llama_cpp_4::llama_batch::LlamaBatch;
    use llama_cpp_4::model::params::LlamaModelParams;
    use llama_cpp_4::model::{AddBos, LlamaModel};
    use llama_cpp_4::token::LlamaToken;
    use std::num::NonZeroU32;

    /// Read `tokens` on `seq` from `pos`, and return the last one's logits.
    fn read(ctx: &mut LlamaContext<'_>, seq: i32, pos: usize, tokens: &[LlamaToken]) -> Vec<f32> {
        let mut batch = LlamaBatch::new(512, 1);
        for (i, &token) in tokens.iter().enumerate() {
            let last = i + 1 == tokens.len();
            batch.add(token, (pos + i) as i32, &[seq], last).unwrap();
        }
        ctx.decode(&mut batch).unwrap();
        ctx.get_logits_ith(batch.n_tokens() - 1).to_vec()
    }

    /// A state saved at one point, after other tokens ran over it, gives the
    /// logits it gave the first time. `NODEA_TEST_HYBRID` names another GGUF.
    #[test]
    fn a_restored_state_continues_as_it_did() {
        let path = std::env::var_os("NODEA_TEST_HYBRID").map_or_else(
            || crate::test_models::get("lfm2").unwrap().path(),
            Into::into,
        );
        if !path.exists() {
            let require = std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1");
            assert!(!require, "no test model at {}", path.display());
            eprintln!("SKIP: not fetched");
            return;
        }
        let model =
            LlamaModel::load_from_file(backend(), &path, &LlamaModelParams::default()).unwrap();
        let params = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(2048))
            .with_n_seq_max(2)
            .with_kv_unified(true);
        let mut ctx = model.new_context(backend(), params).unwrap();
        let tokens = |text: &str| model.str_to_token(text, AddBos::Never).unwrap();
        let start = tokens(&"The harbour panels were cleaned on day six. ".repeat(12));
        let (a, b) = (tokens("Which row came first?"), tokens("Name one sea."));
        let seq = 1;

        read(&mut ctx, seq, 0, &start);
        let size = ctx.state_seq_get_size_ext(seq, PARTIAL_ONLY);
        let state = save(&mut ctx, seq, size).unwrap();
        let first = read(&mut ctx, seq, start.len(), &a);
        assert!(restore(&mut ctx, seq, &state, start.len()));
        let other = read(&mut ctx, seq, start.len(), &b);
        assert!(restore(&mut ctx, seq, &state, start.len()));
        let again = read(&mut ctx, seq, start.len(), &a);

        assert_ne!(first, other);
        let apart = |x: &[f32], y: &[f32]| {
            x.iter().zip(y).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
        };
        assert!(apart(&first, &again) < 1e-3, "{}", apart(&first, &again));
        // Without the state the sequence cannot go back.
        let cut = ctx.clear_kv_cache_seq(Some(seq as u32), Some(start.len() as u32), None);
        assert_eq!(cut, Ok(false));
    }
}
