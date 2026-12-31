//! Pool parts at the context their placement asks for, through the node's own
//! stage path: each member is a model manager holding one part of the pinned
//! tools model (Qwen3-0.6B, 28 layers, trained 40,960), with a `StageRouter`
//! and the real `SliceEngine`, and an in-test relay moves `StageResult`s to
//! the next member as `StageForward`s, as the backend's relay does.
//!
//! The node takes any context (the pool floor is the backend's policy), so
//! these use 16,384 to stay quick. Skips when the model is not fetched, unless
//! NODEA_REQUIRE_TEST_MODELS=1.

use nodea_node::generations::Generations;
use nodea_node::model_manager::{create_model_manager, SharedModelManager};
use nodea_node::p2p::P2pRuntime;
use nodea_node::proto::{
    stage_forward, stage_result, stream_events_request::Msg, stream_events_response,
    ChatCompletionRequest, ChatMessage, EndStage, GeneratedText, LayerRange, PoolPlacement,
    PoolRole, StageForward, StageResult, StreamEventsRequest, StreamEventsResponse,
};
use nodea_node::protocol::classify;
use nodea_node::stage::{SliceEngine, StageRouter, StageSessions};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::mpsc;

/// Whole-model layer count of the tools model.
const N_LAYER: u32 = 28;
const TWO_PARTS: &[u32] = &[0, 14, 28];
const THREE_PARTS: &[u32] = &[0, 9, 18, 28];

fn tools(test: &str) -> Option<PathBuf> {
    let path = nodea_inference::test_models::get("tools").unwrap().path();
    if path.exists() {
        return Some(path);
    }
    if std::env::var("NODEA_REQUIRE_TEST_MODELS").is_ok_and(|v| v == "1") {
        panic!("tools model missing at {}", path.display());
    }
    eprintln!("SKIP {test}: tools model not fetched");
    None
}

/// One pool member: its own model manager holding one part, and the stage
/// router the node runs for it.
struct Member {
    manager: SharedModelManager,
    router: StageRouter,
    placement: PoolPlacement,
    _cache: tempfile::TempDir,
}

/// A pool of members loaded at `n_ctx`, and the outboxes of them all, tagged
/// with the member's position.
struct Pool {
    members: Vec<Member>,
    sent: mpsc::UnboundedReceiver<(usize, Msg)>,
}

/// What one request produced: the tail's GeneratedText, and any StageResult
/// error a member sent.
#[derive(Debug, Default)]
struct Outcome {
    texts: Vec<GeneratedText>,
    errors: Vec<StageResult>,
}

impl Outcome {
    fn text(&self) -> String {
        self.texts.iter().map(|t| t.text.as_str()).collect()
    }

    fn last(&self) -> &GeneratedText {
        self.texts.last().expect("the tail sent no GeneratedText")
    }
}

async fn pool(path: &std::path::Path, bounds: &[u32], n_ctx: Option<u32>) -> Pool {
    let (tag, sent) = mpsc::unbounded_channel();
    let mut members = Vec::new();
    let size = bounds.len() as u32 - 1;
    for (position, w) in bounds.windows(2).enumerate() {
        let cache = tempfile::tempdir().unwrap();
        let manager = create_model_manager(cache.path().to_path_buf());
        manager
            .lock()
            .await
            .load_part(
                path,
                nodea_inference::slice::LayerRange {
                    start: w[0],
                    end: w[1],
                },
                n_ctx,
            )
            .await
            .unwrap_or_else(|e| panic!("part [{}, {}) did not load: {e}", w[0], w[1]));
        let (outbox, mut rx) = mpsc::channel::<StreamEventsRequest>(256);
        let tag = tag.clone();
        tokio::spawn(async move {
            while let Some(message) = rx.recv().await {
                if let Some(msg) = message.msg {
                    let _ = tag.send((position, msg));
                }
            }
        });
        let role = match position as u32 {
            0 => PoolRole::Head,
            p if p + 1 == size => PoolRole::Tail,
            _ => PoolRole::Middle,
        };
        members.push(Member {
            router: StageRouter {
                sessions: Arc::new(StageSessions::new()),
                generations: Arc::new(Generations::new()),
                engine: Arc::new(SliceEngine {
                    model_manager: manager.clone(),
                }),
                outbox,
                device_id: format!("member-{position}"),
                p2p: P2pRuntime::disabled(),
                recv_idle: nodea_node::stage::RECV_IDLE,
            },
            manager,
            placement: PoolPlacement {
                pool_id: "pool-1".into(),
                role: role as i32,
                layers: Some(LayerRange {
                    start: w[0],
                    end: w[1],
                }),
                position: position as u32,
                pool_size: size,
                n_layer: N_LAYER,
                n_ctx,
                hidden_bf16: None,
            },
            _cache: cache,
        });
    }
    Pool { members, sent }
}

/// About `lines` × 14.5 tokens of ordinary text, then a question.
fn inventory(lines: u32) -> String {
    let log: String = (1..=lines)
        .map(|i| format!("Line {i}: the warehouse holds {} boxes. ", i * 7 % 97))
        .collect();
    format!("Here is an inventory log. {log}How many lines are there? Answer briefly.")
}

fn request(content: &str, max_tokens: u32) -> ChatCompletionRequest {
    ChatCompletionRequest {
        messages: vec![ChatMessage {
            role: "user".into(),
            content: content.into(),
            ..Default::default()
        }],
        temperature: Some(0.0),
        seed: Some(7),
        max_tokens: Some(max_tokens),
        ..Default::default()
    }
}

fn message(request_id: &str, msg: stream_events_response::Msg) -> StreamEventsResponse {
    StreamEventsResponse {
        request_id: request_id.into(),
        msg: Some(msg),
    }
}

impl Pool {
    async fn deliver(&self, position: usize, message: StreamEventsResponse) {
        self.members[position].router.route(classify(message)).await;
    }

    /// Run one request through the pool, relaying as the backend does, until
    /// the tail's last GeneratedText or a member's error. `cancel_after`:
    /// cancel the request on every member after that many GeneratedText.
    async fn run(
        &mut self,
        request_id: &str,
        chat: &ChatCompletionRequest,
        cancel_after: Option<usize>,
    ) -> Outcome {
        let n = self.members.len();
        for position in 0..n {
            let chat = ChatCompletionRequest {
                placement: Some(self.members[position].placement.clone()),
                ..chat.clone()
            };
            self.deliver(
                position,
                message(
                    request_id,
                    stream_events_response::Msg::ChatCompletionRequest(chat),
                ),
            )
            .await;
        }

        // Rows already forwarded into each member: the next `pos`.
        let mut pos = vec![0u32; n];
        let mut outcome = Outcome::default();
        loop {
            let (from, msg) = tokio::time::timeout(Duration::from_secs(600), self.sent.recv())
                .await
                .expect("the pool sent nothing within 600s")
                .expect("the outboxes closed");
            match msg {
                Msg::StageResult(result) if result.request_id == request_id => {
                    if result.error.is_some() {
                        outcome.errors.push(result);
                        break;
                    }
                    match result.payload {
                        Some(stage_result::Payload::Hidden(hidden)) => {
                            let to = from + 1;
                            let at = pos[to];
                            pos[to] += hidden.n_tokens;
                            if from == 0 {
                                pos[0] += hidden.n_tokens;
                            }
                            let forward = StageForward {
                                request_id: request_id.into(),
                                step: result.step,
                                chunk: result.chunk,
                                last_chunk: result.last_chunk,
                                pos: at,
                                payload: Some(stage_forward::Payload::Hidden(hidden)),
                            };
                            self.deliver(
                                to,
                                message(
                                    request_id,
                                    stream_events_response::Msg::StageForward(forward),
                                ),
                            )
                            .await;
                        }
                        Some(stage_result::Payload::TokenId(token)) => {
                            let forward = StageForward {
                                request_id: request_id.into(),
                                step: result.step + 1,
                                chunk: 0,
                                last_chunk: true,
                                pos: pos[0],
                                payload: Some(stage_forward::Payload::TokenId(token)),
                            };
                            self.deliver(
                                0,
                                message(
                                    request_id,
                                    stream_events_response::Msg::StageForward(forward),
                                ),
                            )
                            .await;
                        }
                        // The head's prompt size alone (a DIRECT request).
                        None => {}
                    }
                }
                Msg::GeneratedText(text) if text.request_id == request_id => {
                    let last = text.last;
                    outcome.texts.push(text);
                    if last {
                        break;
                    }
                    if cancel_after == Some(outcome.texts.len()) {
                        for position in 0..n {
                            self.deliver(
                                position,
                                message(
                                    request_id,
                                    stream_events_response::Msg::CancelGeneration(
                                        Default::default(),
                                    ),
                                ),
                            )
                            .await;
                        }
                        break;
                    }
                }
                // Another request's leftovers, or other traffic.
                _ => {}
            }
        }
        for position in 0..n {
            self.deliver(
                position,
                message(
                    request_id,
                    stream_events_response::Msg::EndStage(EndStage {
                        request_id: request_id.into(),
                    }),
                ),
            )
            .await;
        }
        self.idle().await;
        outcome
    }

    /// Wait until every member's stage has ended.
    async fn idle(&self) {
        let started = Instant::now();
        while self.members.iter().any(|m| !m.router.sessions.is_empty()) {
            assert!(
                started.elapsed() < Duration::from_secs(60),
                "a stage did not end"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    async fn unload(self) {
        for member in self.members {
            member.manager.lock().await.unload();
        }
    }
}

fn assert_served(outcome: &Outcome, min_prompt_tokens: u32) {
    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    let last = outcome.last();
    assert!(
        last.error.is_none() && last.error_code.is_none(),
        "{last:?}"
    );
    assert!(last.finish_reason.is_some(), "{last:?}");
    let usage = last.usage.as_ref().expect("the last message carries usage");
    assert!(
        usage.prompt_tokens > min_prompt_tokens,
        "{} prompt tokens",
        usage.prompt_tokens
    );
    assert!(usage.completion_tokens > 0, "{usage:?}");
}

/// A prompt over 8,192 tokens, which only a pool at a larger context serves:
/// two parts at 16,384 serve it, three parts at 16,384 serve it with the same
/// greedy reply, and two parts at the old 8,192 refuse it as too long for the
/// context, with its size.
#[tokio::test(flavor = "multi_thread")]
async fn a_pool_serves_a_prompt_its_context_holds_and_refuses_one_it_does_not() {
    let Some(path) = tools("a_pool_serves_a_prompt_its_context_holds_and_refuses_one_it_does_not")
    else {
        return;
    };
    let chat = request(&inventory(700), 4);

    let mut two = pool(&path, TWO_PARTS, Some(16_384)).await;
    let served = two.run("two-parts", &chat, None).await;
    assert_served(&served, 8_192);
    two.unload().await;

    let mut three = pool(&path, THREE_PARTS, Some(16_384)).await;
    assert_eq!(
        three.members[1].placement.role,
        PoolRole::Middle as i32,
        "a middle part"
    );
    let three_served = three.run("three-parts", &chat, None).await;
    assert_served(&three_served, 8_192);
    assert_eq!(three_served.text(), served.text(), "the splits disagree");
    three.unload().await;

    let mut small = pool(&path, TWO_PARTS, Some(8_192)).await;
    let refused = small.run("too-long", &chat, None).await;
    let refusal = refused
        .errors
        .first()
        .unwrap_or_else(|| panic!("not refused: {refused:?}"));
    assert_eq!(
        refusal.error_code.as_deref(),
        Some("context_length_exceeded"),
        "{refusal:?}"
    );
    assert!(
        refusal.prompt_tokens.is_some_and(|n| n > 8_192),
        "{refusal:?}"
    );
    small.unload().await;
}

/// One pool part pair serves request after request on the context each part
/// allocated at load: B after A, and B after a cancelled request, are exactly
/// B on a freshly loaded pool (greedy, same seed), so no stale KV is read.
#[tokio::test(flavor = "multi_thread")]
async fn a_pool_reuses_its_parts_contexts_with_no_stale_cache() {
    let Some(path) = tools("a_pool_reuses_its_parts_contexts_with_no_stale_cache") else {
        return;
    };
    let a = request(&inventory(200), 16);
    let b = request("Name three colours of the rainbow.", 16);

    let mut fresh = pool(&path, TWO_PARTS, None).await;
    let expected = fresh.run("fresh-b", &b, None).await;
    assert_served(&expected, 0);
    fresh.unload().await;

    let mut reused = pool(&path, TWO_PARTS, None).await;
    assert_served(&reused.run("a", &a, None).await, 2_000);
    let after_a = reused.run("b-after-a", &b, None).await;
    assert_served(&after_a, 0);
    assert_eq!(after_a.text(), expected.text(), "B after A differs");

    let cancelled = reused.run("a-cancelled", &a, Some(1)).await;
    assert!(cancelled.errors.is_empty(), "{:?}", cancelled.errors);
    let after_cancel = reused.run("b-after-cancel", &b, None).await;
    assert_served(&after_cancel, 0);
    assert_eq!(
        after_cancel.text(),
        expected.text(),
        "B after a cancelled request differs"
    );
    reused.unload().await;
}

/// A part's context, with its KV cache, is allocated at load: what the part
/// reports it takes grows with the context it loaded with.
#[tokio::test(flavor = "multi_thread")]
async fn a_pool_parts_memory_includes_its_context() {
    let Some(path) = tools("a_pool_parts_memory_includes_its_context") else {
        return;
    };
    let cache = tempfile::tempdir().unwrap();
    let manager = create_model_manager(cache.path().to_path_buf());
    let range = nodea_inference::slice::LayerRange { start: 0, end: 14 };
    let memory_at = |n_ctx: u32| {
        let manager = manager.clone();
        let path = path.clone();
        async move {
            let mut manager = manager.lock().await;
            manager.load_part(&path, range, Some(n_ctx)).await.unwrap();
            let part = manager
                .residents()
                .into_iter()
                .find(|r| r.is_part())
                .unwrap();
            assert_eq!(part.n_ctx(), Some(n_ctx));
            part.memory_mb().expect("a part reports what it takes")
        }
    };

    let small = memory_at(8_192).await;
    let large = memory_at(16_384).await;

    // 14 of Qwen3-0.6B's layers hold 8 KV heads of 128 at f16 on 8,192 more
    // tokens: 14 · 2 · 8 · 128 · 2 bytes · 8,192 = 448 MiB more.
    assert!(
        large >= small + 400,
        "{small} MB at 8,192, {large} MB at 16,384"
    );
    manager.lock().await.unload();
}

/// At full size: a three-part pool at 32,768 serves a prompt over 30,000
/// tokens. Minutes on a CPU, so CI does not run it:
///
///   NODEA_REQUIRE_TEST_MODELS=1 cargo test -p nodea-node --test pool_context_tests \
///     -- --ignored
#[tokio::test(flavor = "multi_thread")]
#[ignore = "long context: tens of seconds on a GPU, minutes on a CPU"]
async fn a_three_part_pool_at_32k_serves_a_prompt_beyond_30k_tokens() {
    let Some(path) = tools("a_three_part_pool_at_32k_serves_a_prompt_beyond_30k_tokens") else {
        return;
    };
    let chat = request(&inventory(2_100), 4);

    let mut three = pool(&path, THREE_PARTS, Some(32_768)).await;
    let started = Instant::now();
    let served = three.run("full-size", &chat, None).await;
    eprintln!(
        "three parts at 32,768 served {} prompt tokens in {:?}",
        served.last().usage.as_ref().map_or(0, |u| u.prompt_tokens),
        started.elapsed()
    );
    assert_served(&served, 30_000);
    three.unload().await;
}

/// A part whose context cannot be allocated fails at load, not on its first
/// request. Linux only: the test runs itself again in a child process that
/// caps its address space (RLIMIT_AS) a little above what it has mapped, so
/// the part's weights and an 8,192-token cache fit while a 40,960-token cache
/// (about 2.3 GB for 14 layers) does not.
#[cfg(target_os = "linux")]
#[test]
fn a_part_whose_context_cannot_be_allocated_fails_to_load() {
    const CHILD: &str = "NODEA_POOL_CONTEXT_LIMITED_CHILD";
    const TEST: &str = "a_part_whose_context_cannot_be_allocated_fails_to_load";
    let Some(path) = tools(TEST) else {
        return;
    };

    if std::env::var_os(CHILD).is_none() {
        let child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([TEST, "--exact", "--nocapture", "--test-threads", "1"])
            .env(CHILD, "1")
            // One malloc arena, so the cap measures the model, not reserves.
            .env("MALLOC_ARENA_MAX", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&child.stdout);
        assert!(
            stdout.contains("SMALL LOADED") && stdout.contains("LARGE FAILED"),
            "status {}\nstdout:\n{stdout}\nstderr:\n{}",
            child.status,
            String::from_utf8_lossy(&child.stderr)
        );
        return;
    }

    let runtime = tokio::runtime::Builder::new_current_thread()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    let cache = tempfile::tempdir().unwrap();
    let manager = create_model_manager(cache.path().to_path_buf());
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let mapped_kb: u64 = status
        .lines()
        .find_map(|l| l.strip_prefix("VmSize:"))
        .and_then(|v| v.trim().trim_end_matches("kB").trim().parse().ok())
        .unwrap();
    let limit = mapped_kb * 1024 + (1536 << 20);
    let rlimit = libc::rlimit {
        rlim_cur: limit,
        rlim_max: limit,
    };
    // SAFETY: a plain syscall on a valid struct.
    assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_AS, &rlimit) }, 0);

    let range = nodea_inference::slice::LayerRange { start: 0, end: 14 };
    runtime.block_on(async {
        let mut manager = manager.lock().await;
        manager
            .load_part(&path, range, Some(8_192))
            .await
            .expect("an 8,192-token part fits under the cap");
        println!("SMALL LOADED");
        manager.unload();
        match manager.load_part(&path, range, Some(40_960)).await {
            Ok(()) => println!("LARGE LOADED"),
            Err(error) => {
                assert!(manager.loaded_part().is_none());
                println!("LARGE FAILED: {error}");
            }
        }
    });
}
