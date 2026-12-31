//! Early check for pool lanes: 4 requests through a two-part pool in one
//! process, their rows computed together on each part, against 1 request.
//! Prints the total decode speed of each; run by hand:
//!
//!   cargo test --release -p nodea-inference --test pool_lanes_speed -- --ignored --nocapture

mod support;

use llama_cpp_4::token::LlamaToken;
use nodea_inference::slice::{LaneRow, StageOutput, StageSession};
use nodea_inference::{ChatTurn, GenerationOptions};
use std::time::Instant;
use support::{even_cuts, load_slices, n_layer, FIXTURE_LOAD};

const STEPS: usize = 64;

fn argmax(logits: &[f32]) -> LlamaToken {
    let best = logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0;
    LlamaToken(best as i32)
}

fn through(
    head: &mut StageSession,
    tail: &mut StageSession,
    tokens: &[LlamaToken],
    rows: &[LaneRow],
) {
    let StageOutput::Hidden(hidden) = head.forward_tokens_on(tokens, rows).unwrap() else {
        panic!("a head gives hidden states");
    };
    tail.forward_hidden_on(&hidden, rows).unwrap();
}

/// Read every prompt on its own lane, then decode `STEPS` tokens for all of
/// them together: one batch per step on each part. The tokens of each
/// request, and the decode time in seconds.
fn decode_together(
    head: &mut StageSession,
    tail: &mut StageSession,
    prompts: &[Vec<LlamaToken>],
) -> (Vec<Vec<LlamaToken>>, f64) {
    let mut next = Vec::new();
    for (lane, prompt) in prompts.iter().enumerate() {
        let mut pos = 0;
        let mut last_row = 0;
        for chunk in prompt.chunks(256) {
            let rows: Vec<LaneRow> = (0..chunk.len())
                .map(|i| LaneRow {
                    lane: lane as u32,
                    pos: pos + i as u32,
                    last: pos as usize + i + 1 == prompt.len(),
                })
                .collect();
            through(head, tail, chunk, &rows);
            pos += chunk.len() as u32;
            last_row = chunk.len() - 1;
        }
        next.push(argmax(tail.logits_of_row(last_row)));
    }
    let mut out: Vec<Vec<LlamaToken>> = next.iter().map(|&t| vec![t]).collect();
    let started = Instant::now();
    for _ in 1..STEPS {
        let tokens: Vec<LlamaToken> = out.iter().map(|o| *o.last().unwrap()).collect();
        let rows: Vec<LaneRow> = (0..prompts.len())
            .map(|lane| LaneRow {
                lane: lane as u32,
                pos: (prompts[lane].len() + out[lane].len() - 1) as u32,
                last: true,
            })
            .collect();
        through(head, tail, &tokens, &rows);
        for (lane, o) in out.iter_mut().enumerate() {
            o.push(argmax(tail.logits_of_row(lane)));
        }
    }
    (out, started.elapsed().as_secs_f64())
}

#[test]
#[ignore]
fn four_requests_at_once_against_one() {
    let name = "tools";
    let Some(n_layer) = n_layer(name) else { return };
    let slices = load_slices(name, &even_cuts(n_layer, 2), FIXTURE_LOAD);
    let questions = [
        "Write a short story about a lighthouse keeper.",
        "Explain how a bicycle gear works, step by step.",
        "List ten facts about the moon and explain each.",
        "Describe a busy market in the morning in detail.",
    ];
    let options = GenerationOptions::default();
    let prompts: Vec<Vec<LlamaToken>> = {
        let head = slices[0].open(4096).unwrap();
        questions
            .iter()
            .map(|q| {
                head.prepare(&[ChatTurn::user(*q)], &options)
                    .unwrap()
                    .as_tokens()
            })
            .collect()
    };

    let mut speeds = Vec::new();
    let mut alone = Vec::new();
    for lanes in [1usize, 4] {
        let mut best = f64::MAX;
        let mut tokens = Vec::new();
        for _ in 0..3 {
            let mut head = slices[0].open_lanes(4096, lanes as u32).unwrap();
            let mut tail = slices[1].open_lanes(4096, lanes as u32).unwrap();
            let (out, secs) = decode_together(&mut head, &mut tail, &prompts[..lanes]);
            best = best.min(secs);
            tokens = out;
        }
        let tok_s = (lanes * (STEPS - 1)) as f64 / best;
        println!("RESULT lanes={lanes} decode {tok_s:.1} tok/s in total ({best:.3} s)");
        speeds.push(tok_s);
        if lanes == 1 {
            alone = tokens[0].clone();
        } else {
            let same = tokens[0]
                .iter()
                .zip(&alone)
                .take_while(|(a, b)| a == b)
                .count();
            println!("RESULT request 1 alone and with 3 others: the first {same} of {STEPS} tokens match");
        }
    }
    println!("RESULT gain {:.2}x", speeds[1] / speeds[0]);
}
