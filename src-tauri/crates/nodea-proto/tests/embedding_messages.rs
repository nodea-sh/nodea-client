//! The embeddings messages are in the bindings, and an EmbeddingResult carries
//! its vectors as packed floats, in input order.

use nodea_proto::{Embedding, EmbeddingRequest, EmbeddingResult, Usage};
use prost::Message;

#[test]
fn an_embedding_request_without_dimensions_decodes_as_none() {
    let request = EmbeddingRequest {
        model_key: "embed".into(),
        inputs: vec!["a".into(), "b".into()],
        dimensions: None,
    };
    let decoded = EmbeddingRequest::decode(request.encode_to_vec().as_slice()).unwrap();
    assert_eq!(decoded.inputs, ["a", "b"]);
    assert_eq!(decoded.dimensions, None);
}

#[test]
fn an_embedding_result_round_trips_its_vectors() {
    let result = EmbeddingResult {
        request_id: "r1".into(),
        data: vec![
            Embedding {
                index: 0,
                values: vec![0.6, 0.8],
            },
            Embedding {
                index: 1,
                values: vec![1.0, 0.0],
            },
        ],
        usage: Some(Usage {
            prompt_tokens: 4,
            completion_tokens: 0,
            cached_tokens: None,
            prompt_ms: None,
            decode_ms: None,
        }),
        ..Default::default()
    };
    let bytes = result.encode_to_vec();
    let decoded = EmbeddingResult::decode(bytes.as_slice()).unwrap();
    assert_eq!(decoded, result);
    assert_eq!(decoded.error_code, None);
}
