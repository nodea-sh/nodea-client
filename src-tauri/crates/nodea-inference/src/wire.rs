//! What the node puts on the wire for a generation: `TokenUpdate`s and
//! failures, as the proto's `GeneratedText`; and for an embeddings request,
//! its `EmbeddingResult`.

use crate::types::{EmbedError, Embeddings, GenerationError, TokenUpdate};
use nodea_proto::{Embedding, EmbeddingResult, GeneratedText, Usage};

/// The answer to an embeddings request: its vectors in input order with the
/// prompt tokens they took, or why it failed.
pub fn embedding_result(
    request_id: &str,
    outcome: Result<Embeddings, EmbedError>,
) -> EmbeddingResult {
    match outcome {
        Ok(embeddings) => EmbeddingResult {
            request_id: request_id.to_string(),
            data: embeddings
                .vectors
                .into_iter()
                .enumerate()
                .map(|(index, values)| Embedding {
                    index: index as u32,
                    values,
                })
                .collect(),
            usage: Some(Usage {
                prompt_tokens: embeddings.prompt_tokens,
                completion_tokens: 0,
                cached_tokens: None,
                prompt_ms: None,
                decode_ms: None,
            }),
            ..Default::default()
        },
        Err(error) => EmbeddingResult {
            request_id: request_id.to_string(),
            error: Some(error.message),
            error_code: Some(error.code.to_string()),
            error_index: error.index,
            ..Default::default()
        },
    }
}

/// One streamed update. Terminal metadata rides the terminal token, so the
/// backend never has to correlate two messages.
pub fn generated_text(request_id: &str, update: &TokenUpdate) -> GeneratedText {
    GeneratedText {
        request_id: request_id.to_string(),
        text: update.text.clone(),
        // `last` means "no more tokens for this request at all", not "this
        // choice finished" - with n > 1 the backend would otherwise stop
        // reading after the first completion to end.
        last: update.is_final,
        choice_index: Some(update.choice_index as u32),
        usage: update.usage.map(|usage| Usage {
            prompt_tokens: usage.prompt_tokens,
            completion_tokens: usage.completion_tokens,
            cached_tokens: usage.cached_tokens,
            prompt_ms: usage.prompt_ms,
            decode_ms: usage.decode_ms,
        }),
        finish_reason: update.finish_reason.clone(),
        error: None,
        error_code: None,
        tool_calls: update.tool_calls.clone(),
        logprobs: update.logprobs.clone(),
        reasoning: (!update.reasoning.is_empty()).then(|| update.reasoning.clone()),
        tool_call_deltas: update.tool_call_deltas.clone(),
        retry_after_ms: None,
    }
}

/// A terminal generation failure.
///
/// Shaped as a GeneratedText with `last` set and `error` populated - the same
/// shape the backend's own timeout sentinel already produces - so no new
/// message type or correlation logic is needed. `error_code` says when the
/// request itself was the cause (see `GenerationError`); a backend that
/// predates it reads `error` alone. A prompt too long for this node's context
/// also carries its size as `usage.prompt_tokens`.
pub fn generation_error(request_id: &str, error: &GenerationError) -> GeneratedText {
    GeneratedText {
        request_id: request_id.to_string(),
        text: String::new(),
        last: true,
        usage: error.prompt_tokens.map(|prompt_tokens| Usage {
            prompt_tokens,
            completion_tokens: 0,
            cached_tokens: None,
            prompt_ms: None,
            decode_ms: None,
        }),
        finish_reason: None,
        error: Some(error.message.clone()),
        error_code: error.code.map(str::to_string),
        tool_calls: None,
        logprobs: None,
        choice_index: None,
        reasoning: None,
        tool_call_deltas: None,
        retry_after_ms: error.retry_after_ms,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::GenerationUsage;

    #[test]
    fn last_follows_is_final_not_is_last() {
        // With n > 1 a choice finishing is not the request finishing.
        let update = TokenUpdate {
            choice_index: 0,
            is_last: true,
            is_final: false,
            finish_reason: Some("stop".to_string()),
            ..Default::default()
        };

        let message = generated_text("req", &update);

        assert!(!message.last);
        assert_eq!(message.finish_reason.as_deref(), Some("stop"));
        assert_eq!(message.choice_index, Some(0));
    }

    #[test]
    fn terminal_metadata_is_carried() {
        let update = TokenUpdate {
            choice_index: 2,
            text: "hi".to_string(),
            is_last: true,
            is_final: true,
            finish_reason: Some("tool_calls".to_string()),
            usage: Some(GenerationUsage {
                prompt_tokens: 11,
                completion_tokens: 7,
                cached_tokens: Some(5),
                prompt_ms: None,
                decode_ms: None,
            }),
            tool_calls: Some("[]".to_string()),
            logprobs: Some("{}".to_string()),
            reasoning: "hm".to_string(),
            tool_call_deltas: Some("[]".to_string()),
        };

        let message = generated_text("req-1", &update);

        assert_eq!(message.request_id, "req-1");
        assert_eq!(message.text, "hi");
        assert!(message.last);
        assert_eq!(message.choice_index, Some(2));
        assert_eq!(message.usage.as_ref().unwrap().prompt_tokens, 11);
        assert_eq!(message.usage.unwrap().cached_tokens, Some(5));
        assert_eq!(message.tool_calls.as_deref(), Some("[]"));
        assert_eq!(message.logprobs.as_deref(), Some("{}"));
        assert_eq!(message.reasoning.as_deref(), Some("hm"));
        assert_eq!(message.tool_call_deltas.as_deref(), Some("[]"));
        assert_eq!(message.error, None);
    }

    #[test]
    fn an_error_is_one_terminal_message_with_no_text() {
        let message = generation_error("req", &"boom".into());

        assert!(message.last);
        assert!(message.text.is_empty());
        assert_eq!(message.error.as_deref(), Some("boom"));
        assert_eq!(message.error_code, None);
        assert_eq!(message.finish_reason, None);
        assert_eq!(message.usage, None);
    }

    #[test]
    fn a_request_error_carries_its_code() {
        let message = generation_error(
            "req",
            &GenerationError::context_length_exceeded(9000, "The prompt is 9000 tokens"),
        );

        assert_eq!(
            message.error_code.as_deref(),
            Some("context_length_exceeded")
        );
        assert_eq!(message.error.as_deref(), Some("The prompt is 9000 tokens"));
        // The backend retries on a node whose context holds this many tokens.
        assert_eq!(
            message.usage,
            Some(Usage {
                prompt_tokens: 9000,
                completion_tokens: 0,
                cached_tokens: None,
                prompt_ms: None,
                decode_ms: None,
            })
        );

        let message = generation_error("req", &GenerationError::invalid_request("bad id"));
        assert_eq!(message.error_code.as_deref(), Some("invalid_request"));
        assert_eq!(message.usage, None);
    }
}

/// A stage's hidden states on the wire, as little-endian f32 or bf16 (round
/// to nearest, ties to even). The engine always works in f32; only the bytes
/// between pool members change.
pub fn hidden_states(
    hidden: &crate::slice::Hidden,
    dtype: nodea_proto::HiddenDtype,
) -> nodea_proto::HiddenStates {
    use half::slice::HalfFloatSliceExt;
    let data = match dtype {
        nodea_proto::HiddenDtype::Bf16 => {
            let mut values = vec![half::bf16::ZERO; hidden.data.len()];
            values.convert_from_f32_slice(&hidden.data);
            le_bytes(&values)
        }
        _ => le_bytes(&hidden.data),
    };
    let dtype = match dtype {
        nodea_proto::HiddenDtype::Bf16 => nodea_proto::HiddenDtype::Bf16,
        _ => nodea_proto::HiddenDtype::F32,
    };
    nodea_proto::HiddenStates {
        n_tokens: hidden.n_tokens,
        n_embd: hidden.n_embd,
        dtype: dtype as i32,
        data,
    }
}

/// `HiddenStates` from the wire, in f32 or bf16, back to the engine's f32.
pub fn hidden_from_states(
    hidden: &nodea_proto::HiddenStates,
) -> Result<crate::slice::Hidden, String> {
    let width = match nodea_proto::HiddenDtype::try_from(hidden.dtype) {
        Ok(nodea_proto::HiddenDtype::F32) => 4,
        Ok(nodea_proto::HiddenDtype::Bf16) => 2,
        _ => {
            return Err(format!(
                "hidden states in dtype {}; this node takes f32 and bf16",
                hidden.dtype
            ))
        }
    };
    let values = hidden.n_tokens as usize * hidden.n_embd as usize;
    if hidden.data.len() != values * width {
        return Err(format!(
            "hidden states are {} bytes, expected {} × {} values of {width} bytes = {}",
            hidden.data.len(),
            hidden.n_tokens,
            hidden.n_embd,
            values * width
        ));
    }
    let data = if width == 4 {
        from_le_bytes::<f32>(&hidden.data)
    } else {
        use half::slice::HalfFloatSliceExt;
        let halves = from_le_bytes::<half::bf16>(&hidden.data);
        let mut out = vec![0f32; halves.len()];
        halves.convert_to_f32_slice(&mut out);
        out
    };
    Ok(crate::slice::Hidden {
        n_tokens: hidden.n_tokens,
        n_embd: hidden.n_embd,
        dtype: crate::slice::HiddenDtype::F32,
        data,
    })
}

// Hidden states travel as the machine's own f32 or bf16 bytes, which are the
// wire's little-endian layout on every machine the node is built for.
#[cfg(not(target_endian = "little"))]
compile_error!("the hidden-state wire format assumes a little-endian machine");

/// A wire value: f32 or bf16, plain numbers with no padding, for which every
/// bit pattern is valid.
trait WireValue: Copy + Default {}
impl WireValue for f32 {}
impl WireValue for half::bf16 {}

/// `values` as their little-endian bytes, in one copy.
fn le_bytes<T: WireValue>(values: &[T]) -> Vec<u8> {
    // SAFETY: a WireValue has no padding, and its memory is the wire layout on
    // a little-endian machine.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
    .to_vec()
}

/// Little-endian `bytes`, a whole number of values long, as values, in one copy.
fn from_le_bytes<T: WireValue>(bytes: &[u8]) -> Vec<T> {
    let n = bytes.len() / std::mem::size_of::<T>();
    let mut out = vec![T::default(); n];
    // SAFETY: `out` holds n * size_of::<T>() bytes, every bit pattern is a
    // valid WireValue, and the two buffers do not overlap.
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            out.as_mut_ptr().cast::<u8>(),
            n * std::mem::size_of::<T>(),
        )
    };
    out
}

#[cfg(test)]
mod hidden_tests {
    use super::*;
    use crate::slice::{Hidden, HiddenDtype};
    use nodea_proto::HiddenDtype as Wire;

    fn hidden(data: Vec<f32>) -> Hidden {
        Hidden {
            n_tokens: 1,
            n_embd: data.len() as u32,
            dtype: HiddenDtype::F32,
            data,
        }
    }

    #[test]
    fn f32_round_trips_exactly() {
        let h = hidden(vec![1.0, -2.5, 1e-30, f32::MAX, 0.1]);
        let wire = hidden_states(&h, Wire::F32);
        assert_eq!(wire.dtype, Wire::F32 as i32);
        assert_eq!(wire.data.len(), 20);
        assert_eq!(&wire.data[..4], &1.0f32.to_le_bytes());
        assert_eq!(hidden_from_states(&wire).unwrap(), h);
    }

    #[test]
    fn bf16_is_half_the_bytes_and_rounds_to_nearest_even() {
        // 1 + 2^-8 is halfway between two bf16 values: ties go to the even one, 1.0.
        // 1 + 3·2^-8 is halfway too, and rounds up to 1 + 2^-6.
        let h = hidden(vec![
            1.0,
            -2.5,
            1.0 + 1.0 / 256.0,
            1.0 + 3.0 / 256.0,
            3.0e38,
        ]);
        let wire = hidden_states(&h, Wire::Bf16);
        assert_eq!(wire.dtype, Wire::Bf16 as i32);
        assert_eq!(wire.data.len(), 10);
        assert_eq!(
            &wire.data[..2],
            &[0x80, 0x3f],
            "1.0 is 0x3f80, little-endian"
        );
        let back = hidden_from_states(&wire).unwrap();
        assert_eq!(back.data[..4], [1.0, -2.5, 1.0, 1.0 + 4.0 / 256.0]);
        assert!(
            back.data[4].is_finite(),
            "bf16 keeps f32's range: no overflow"
        );
    }

    #[test]
    fn a_wrong_length_or_an_unknown_dtype_is_refused() {
        let mut wire = hidden_states(&hidden(vec![1.0, 2.0]), Wire::Bf16);
        wire.data.pop();
        assert!(hidden_from_states(&wire).unwrap_err().contains("bytes"));
        let f16 = nodea_proto::HiddenStates {
            dtype: Wire::F16 as i32,
            ..hidden_states(&hidden(vec![1.0]), Wire::F32)
        };
        assert!(hidden_from_states(&f16)
            .unwrap_err()
            .contains("f32 and bf16"));
    }
}
