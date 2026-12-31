//! Direct stage links (P2P project 1 §4.4–§4.7): a DIRECT request's stage
//! traffic goes member to member on `pool_stage/1`, not through the backend.
//!
//! - `ForwardBuilder` builds the `StageForward`s the relay would have built
//!   (`pos`, the token's step), from the sender's side;
//! - `DirectLink` is the stage's `StageLink`: inputs from its session's inbox
//!   (fed by `StageHandler`), outputs as frames on one stream to the next
//!   member, written by a task with the pool's write timeout;
//! - `StageHandler` serves incoming `pool_stage/1` streams into the session
//!   through the same order check as relayed inputs.
//!
//! Only the backend ends or aborts a request. A failure here sets the
//! session's `LinkFailure`, the stage stops, and `stage::start_stage` reports
//! it on `StreamEvents` with its code. Logs carry ids and sizes only.

use crate::pool_links::{context_match, PoolLinkTable, POOL_STAGE};
use crate::proto::{
    stage_forward, stream_events_request, HiddenDtype, StageForward, StageLinkStats, StageResult,
};
use crate::stage::{
    hidden_to_wire, DirectTarget, ForwardError, LinkFailure, Outbox, StageSessions,
};
use nodea_inference::slice::{StageEmit, StageInput, StageLink, DIRECT_MAX_STAGE_MESSAGE_BYTES};
use nodea_p2p::frame::{self, FrameError};
use nodea_p2p::links::{BoxFuture, PeerStream, StreamHandler};
use nodea_p2p::{codes, AllowEntry, LinkError, PeerLinks};
use nodea_proto::StreamHeader;
use prost::Message;
use std::sync::{mpsc, Arc};
use std::time::{Duration, Instant};
use tokio_util::sync::CancellationToken;

/// The direct link failed: the retry runs over the relay (503, Retry-After 1).
pub const POOL_LINK_FAILED: &str = "pool_link_failed";
/// A frame could not be written in time (503, Retry-After 5).
pub const POOL_BACKPRESSURE: &str = "pool_backpressure";

/// `pool_stage/1` frames: under the base's 16 MiB purpose limit.
pub const MAX_FRAME: usize = 16 << 20;

/// How long an incoming stream waits for its request to open here: the
/// backend sends the request to every member, and a peer may be quicker.
const SESSION_WAIT: Duration = Duration::from_secs(5);

/// Frames queued for the writer beyond the one being written.
const FRAME_QUEUE: usize = 2;

/// The stream header's context: the pool and the request (§4.4).
pub fn stream_context(pool_id: &str, request_id: &str) -> Vec<u8> {
    format!("{pool_id}\0{request_id}").into_bytes()
}

pub fn parse_stream_context(context: &[u8]) -> Option<(String, String)> {
    let text = std::str::from_utf8(context).ok()?;
    let (pool_id, request_id) = text.split_once('\0')?;
    if pool_id.is_empty() || request_id.is_empty() {
        return None;
    }
    Some((pool_id.to_string(), request_id.to_string()))
}

/// What the backend's pool relay computes for a member's outputs, computed by the
/// sender instead (§4.4): hidden states go to the next member at the rows it
/// already has; the tail's token after step k is the head's step k+1, at the
/// rows the tail has received (every stage passes the same rows).
#[derive(Debug, Default)]
pub struct ForwardBuilder {
    rows_sent: u32,
    rows_received: u32,
}

impl ForwardBuilder {
    /// Count an input this member received.
    pub fn received(&mut self, input: &StageInput) {
        if let StageInput::Hidden { hidden, .. } = input {
            self.rows_received += hidden.n_tokens;
        }
    }

    pub fn forward(
        &mut self,
        request_id: &str,
        emit: StageEmit,
        dtype: HiddenDtype,
    ) -> StageForward {
        match emit {
            StageEmit::Hidden {
                step,
                chunk,
                last_chunk,
                hidden,
                ..
            } => {
                let pos = self.rows_sent;
                self.rows_sent += hidden.n_tokens;
                StageForward {
                    request_id: request_id.to_string(),
                    step,
                    chunk,
                    last_chunk,
                    pos,
                    payload: Some(stage_forward::Payload::Hidden(hidden_to_wire(
                        &hidden, dtype,
                    ))),
                }
            }
            StageEmit::Token { step, token } => StageForward {
                request_id: request_id.to_string(),
                step: step + 1,
                chunk: 0,
                last_chunk: true,
                pos: self.rows_received,
                payload: Some(stage_forward::Payload::TokenId(token)),
            },
        }
    }
}

/// What a DIRECT stage needs from the P2P side.
#[derive(Clone)]
pub struct DirectDeps {
    pub links: PeerLinks,
    pub table: PoolLinkTable,
}

/// A DIRECT stage's end of its pool's links. Used from the stage's blocking
/// thread, as `stage::ClientLink` is.
pub struct DirectLink {
    request_id: String,
    device_id: String,
    pool_id: String,
    inbox: mpsc::Receiver<StageInput>,
    cancel: CancellationToken,
    failure: LinkFailure,
    frames: tokio::sync::mpsc::Sender<Vec<u8>>,
    outbox: Outbox,
    builder: ForwardBuilder,
    table: PoolLinkTable,
    dtype: HiddenDtype,
    wait: crate::stage::IdleWait,
}

impl DirectLink {
    /// Start the link: open the stream to the next member now, so a link that
    /// is down fails the request at its start (§4.7). Must be called from
    /// within the runtime.
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        deps: &DirectDeps,
        request_id: &str,
        device_id: &str,
        target: &DirectTarget,
        inbox: mpsc::Receiver<StageInput>,
        cancel: CancellationToken,
        failure: LinkFailure,
        outbox: Outbox,
        dtype: HiddenDtype,
        idle: Duration,
    ) -> Self {
        let (frames, queued) = tokio::sync::mpsc::channel(FRAME_QUEUE);
        match deps.table.outgoing(&target.pool_id) {
            Some((peer, to_position)) => {
                tokio::spawn(write_loop(Writer {
                    links: deps.links.clone(),
                    peer,
                    to_position,
                    context: stream_context(&target.pool_id, request_id),
                    timeout: deps.table.write_timeout(&target.pool_id),
                    frames: queued,
                    cancel: cancel.clone(),
                    failure: failure.clone(),
                    outbox: outbox.clone(),
                    device_id: device_id.to_string(),
                    request_id: request_id.to_string(),
                    table: deps.table.clone(),
                    pool_id: target.pool_id.clone(),
                }));
            }
            None => failure.set(
                Some(POOL_LINK_FAILED),
                format!("no outgoing hop in pool {}", target.pool_id),
            ),
        }
        Self {
            request_id: request_id.to_string(),
            device_id: device_id.to_string(),
            pool_id: target.pool_id.clone(),
            inbox,
            cancel,
            failure,
            frames,
            outbox,
            builder: ForwardBuilder::default(),
            table: deps.table.clone(),
            dtype,
            wait: crate::stage::IdleWait::new(idle),
        }
    }

    fn failed(&self) -> Option<String> {
        self.failure.get().map(|(_, message)| message)
    }
}

impl StageLink for DirectLink {
    fn recv(&mut self) -> Result<Option<StageInput>, String> {
        let input =
            crate::stage::recv_input(&self.inbox, &self.cancel, &self.failure, &mut self.wait)?;
        if let Some(input) = &input {
            self.builder.received(input);
        }
        Ok(input)
    }

    fn send(&mut self, out: StageEmit) -> Result<(), String> {
        self.wait.sent();
        if let Some(error) = self.failed() {
            return Err(error);
        }
        // The head's prompt size still goes to the backend, without the
        // hidden states (§4.4).
        if let StageEmit::Hidden {
            step,
            chunk,
            prompt_tokens: Some(prompt_tokens),
            ..
        } = &out
        {
            let result = StageResult {
                request_id: self.request_id.clone(),
                step: *step,
                chunk: *chunk,
                prompt_tokens: Some(*prompt_tokens),
                ..Default::default()
            };
            self.outbox
                .blocking_send(crate::stage::envelope(
                    &self.device_id,
                    stream_events_request::Msg::StageResult(result),
                ))
                .map_err(|_| "the connection to the backend is gone".to_string())?;
        }
        let frame = self
            .builder
            .forward(&self.request_id, out, self.dtype)
            .encode_to_vec();
        self.frames.blocking_send(frame).map_err(|_| {
            self.failed()
                .unwrap_or_else(|| "the stage stream closed".to_string())
        })
    }

    fn max_message_bytes(&self) -> usize {
        DIRECT_MAX_STAGE_MESSAGE_BYTES
    }

    fn hidden_value_bytes(&self) -> usize {
        crate::stage::value_bytes(self.dtype)
    }
}

impl Drop for DirectLink {
    fn drop(&mut self) {
        // The backend marks the hop down on pool_link_failed; let the link's
        // current state be reported again so it can come back up (§4.7).
        if let Some((Some(POOL_LINK_FAILED), _)) = self.failure.get() {
            self.table.forget_reported(&self.pool_id);
        }
    }
}

struct Writer {
    links: PeerLinks,
    peer: String,
    to_position: u32,
    context: Vec<u8>,
    timeout: Duration,
    frames: tokio::sync::mpsc::Receiver<Vec<u8>>,
    cancel: CancellationToken,
    failure: LinkFailure,
    outbox: Outbox,
    device_id: String,
    request_id: String,
    table: PoolLinkTable,
    pool_id: String,
}

/// Open the stream, write each frame within the timeout, then FIN when the
/// stage is done (or reset on cancel), and report the sizes (§8).
async fn write_loop(mut w: Writer) {
    let opened = tokio::select! {
        _ = w.cancel.cancelled() => return,
        opened = tokio::time::timeout(
            w.timeout,
            w.links.open_stream(&w.peer, POOL_STAGE, w.context.clone()),
        ) => opened,
    };
    let mut stream = match opened {
        Ok(Ok(stream)) => stream,
        Ok(Err(e)) => {
            if e == LinkError::TimedOut {
                // No answer on a link that looks up: it may be dead, and
                // until QUIC's idle timeout it would be reported up again
                // and the pool sent back to it (P2P project 1 §4.7). Dial it
                // afresh; the dial's outcome is its state.
                w.links.redial(&w.peer);
            }
            // A refusal means the peer lacks its half of the hop: say so, so
            // the backend re-sends the hop to both of us (§4.7).
            if let LinkError::Refused { code, .. } = &e {
                if matches!(*code, codes::NOT_ALLOWED | codes::SCOPE_REFUSED) {
                    if let Some(status) = w.table.refused(&w.pool_id, codes::name(*code)) {
                        let message = crate::stage::envelope(
                            &w.device_id,
                            stream_events_request::Msg::PoolLinkStatus(status),
                        );
                        let _ = w.outbox.send(message).await;
                    }
                }
            }
            w.failure.set(
                Some(POOL_LINK_FAILED),
                format!("could not open the stage stream to {}: {e}", w.peer),
            );
            return;
        }
        Err(_) => {
            // The same, when the pool's write timeout ran out first.
            w.links.redial(&w.peer);
            w.failure.set(
                Some(POOL_LINK_FAILED),
                format!("timed out opening the stage stream to {}", w.peer),
            );
            return;
        }
    };
    let mut stats = StageLinkStats {
        request_id: w.request_id.clone(),
        to_position: w.to_position,
        ..Default::default()
    };
    loop {
        let frame = tokio::select! {
            _ = w.cancel.cancelled() => {
                let _ = stream.send.reset(quinn::VarInt::from_u32(codes::CANCELLED));
                break;
            }
            frame = w.frames.recv() => frame,
        };
        let Some(frame) = frame else {
            let _ = stream.send.finish();
            break;
        };
        let started = Instant::now();
        match tokio::time::timeout(w.timeout, stream.write_frame(&frame)).await {
            Ok(Ok(())) => {
                stats.bytes_sent += frame.len() as u64;
                stats.frames_sent += 1;
                let waited = started.elapsed().as_millis().min(u32::MAX as u128) as u32;
                stats.max_write_wait_ms = stats.max_write_wait_ms.max(waited);
            }
            Ok(Err(e)) => {
                w.failure.set(
                    Some(POOL_LINK_FAILED),
                    format!("the stage stream to {} failed: {e}", w.peer),
                );
                break;
            }
            Err(_) => {
                w.failure.set(
                    Some(POOL_BACKPRESSURE),
                    format!(
                        "could not write to {} within {} ms",
                        w.peer,
                        w.timeout.as_millis()
                    ),
                );
                let _ = stream.send.reset(quinn::VarInt::from_u32(codes::TIMEOUT));
                break;
            }
        }
    }
    let message = crate::stage::envelope(
        &w.device_id,
        stream_events_request::Msg::StageLinkStats(stats),
    );
    let _ = w.outbox.send(message).await;
}

/// Serves `pool_stage/1` (§4.4): a stream is accepted only from the peer the
/// backend named for this pool and this member's position, for a request
/// this member is running DIRECT in that pool.
pub struct StageHandler {
    pub sessions: Arc<StageSessions>,
}

impl StreamHandler for StageHandler {
    fn check(&self, entry: Option<&AllowEntry>, header: &StreamHeader) -> Result<(), u32> {
        let entry = entry.ok_or(codes::NOT_ALLOWED)?;
        let (pool_id, _) = parse_stream_context(&header.context).ok_or(codes::SCOPE_REFUSED)?;
        // The entry is for this pool; the position is checked once the
        // request is known.
        if !entry
            .context_match
            .starts_with(format!("{pool_id}\0").as_bytes())
        {
            return Err(codes::SCOPE_REFUSED);
        }
        Ok(())
    }

    fn serve<'a>(&'a self, stream: &'a mut PeerStream) -> BoxFuture<'a> {
        Box::pin(self.serve_stage(stream))
    }
}

impl StageHandler {
    async fn serve_stage(&self, stream: &mut PeerStream) {
        let Some((pool_id, request_id)) = parse_stream_context(&stream.context) else {
            stream.reset(codes::SCOPE_REFUSED);
            return;
        };
        let Some(target) = self.wait_for(&request_id).await else {
            eprintln!(
                "[pool-stage] refusing a stream from {} for {request_id}: not running it direct",
                stream.peer_device_id
            );
            stream.reset(codes::SCOPE_REFUSED);
            return;
        };
        let allowed = stream.entry.as_ref().map(|e| e.context_match.as_slice());
        if target.pool_id != pool_id
            || allowed != Some(context_match(&pool_id, target.position).as_slice())
        {
            eprintln!(
                "[pool-stage] refusing a stream from {} for {request_id}: not this member's hop",
                stream.peer_device_id
            );
            stream.reset(codes::SCOPE_REFUSED);
            return;
        }
        loop {
            match stream.read_frame().await {
                Ok(Some(frame)) => {
                    let forward = match StageForward::decode(frame.as_slice()) {
                        Ok(f) if f.request_id == request_id => f,
                        Ok(_) => {
                            self.fail(&request_id, None, "a stage frame for another request");
                            stream.reset(codes::SCOPE_REFUSED);
                            return;
                        }
                        Err(_) => {
                            self.fail(&request_id, None, "an unreadable stage frame");
                            stream.reset(codes::SCOPE_REFUSED);
                            return;
                        }
                    };
                    match self.sessions.forward_direct(&pool_id, &forward) {
                        Ok(()) => {}
                        // Ended or cancelled meanwhile: nothing reads it.
                        Err(ForwardError::NoSession) => return,
                        Err(ForwardError::Failed(error)) => {
                            eprintln!("[pool-stage] failing {request_id}: {error}");
                            stream.reset(codes::SCOPE_REFUSED);
                            return;
                        }
                    }
                }
                // The sender's part is done.
                Ok(None) => return,
                // The sender was cancelled; the backend cancels us too.
                Err(FrameError::Io(e)) if frame::stream_code(&e) == Some(codes::CANCELLED) => {
                    return
                }
                Err(e) => {
                    self.fail(
                        &request_id,
                        Some(POOL_LINK_FAILED),
                        &format!(
                            "the stage stream from {} failed: {e}",
                            stream.peer_device_id
                        ),
                    );
                    return;
                }
            }
        }
    }

    async fn wait_for(&self, request_id: &str) -> Option<DirectTarget> {
        let deadline = tokio::time::Instant::now() + SESSION_WAIT;
        loop {
            if let Some(target) = self.sessions.direct_target(request_id) {
                return Some(target);
            }
            if tokio::time::Instant::now() >= deadline {
                return None;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }

    fn fail(&self, request_id: &str, code: Option<&'static str>, message: &str) {
        match code {
            Some(code) => self.sessions.fail_link(request_id, code, message),
            None => self.sessions.fail_stage(request_id, message),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodea_inference::slice::{self, Hidden};

    #[test]
    fn the_stream_context_round_trips_and_rejects_garbage() {
        let context = stream_context("pool-1", "req-9");
        assert_eq!(
            parse_stream_context(&context),
            Some(("pool-1".into(), "req-9".into()))
        );
        assert_eq!(parse_stream_context(b"pool-1"), None);
        assert_eq!(parse_stream_context(b"\0req"), None);
        assert_eq!(parse_stream_context(b"pool\0"), None);
        assert_eq!(parse_stream_context(&[0xff, 0, b'r']), None);
    }

    fn rows(n: u32) -> Hidden {
        Hidden {
            n_tokens: n,
            n_embd: 4,
            dtype: slice::HiddenDtype::F32,
            data: vec![1.0; (n * 4) as usize],
        }
    }

    fn hidden(step: u32, chunk: u32, last_chunk: bool, n: u32) -> StageEmit {
        StageEmit::Hidden {
            step,
            chunk,
            last_chunk,
            hidden: rows(n),
            prompt_tokens: None,
        }
    }

    /// Golden test against the relay (§9): the sequence the backend's
    /// relay tests assert for a two-member
    /// pool, prompt of 5 rows in chunks of 2: to the tail (step, chunk, pos)
    /// = (1,0,0), (1,1,2), (1,2,4), then (k, 0, rows + k - 2); to the head
    /// (step, pos, token) = (k + 1, rows + k - 1, token) after the tail's step k.
    #[test]
    fn direct_forwards_match_what_the_relay_builds() {
        let prompt_rows = 5u32;
        let steps = 4u32;
        let mut head = ForwardBuilder::default();
        let mut tail = ForwardBuilder::default();

        let mut to_tail = Vec::new();
        let mut to_head = Vec::new();
        for (chunk, n, last) in [(0, 2, false), (1, 2, false), (2, 1, true)] {
            let f = head.forward("r1", hidden(1, chunk, last, n), HiddenDtype::F32);
            tail.received(&stage_input(&f));
            to_tail.push((f.step, f.chunk, f.pos));
        }
        for k in 1..steps {
            head_token(&mut tail, k, &mut to_head);
            // The head runs step k + 1 on that token and sends one row.
            let f = head.forward("r1", hidden(k + 1, 0, true, 1), HiddenDtype::F32);
            tail.received(&stage_input(&f));
            to_tail.push((f.step, f.chunk, f.pos));
        }

        assert_eq!(to_tail[..3], [(1, 0, 0), (1, 1, 2), (1, 2, 4)]);
        let decode: Vec<_> = (2..=steps).map(|k| (k, 0, prompt_rows + k - 2)).collect();
        assert_eq!(to_tail[3..], decode[..]);
        let tokens: Vec<_> = (1..steps)
            .map(|k| (k + 1, prompt_rows + k - 1, 1000 + k))
            .collect();
        assert_eq!(to_head, tokens);
    }

    fn head_token(tail: &mut ForwardBuilder, step: u32, out: &mut Vec<(u32, u32, u32)>) {
        let f = tail.forward(
            "r1",
            StageEmit::Token {
                step,
                token: 1000 + step,
            },
            HiddenDtype::F32,
        );
        assert_eq!((f.chunk, f.last_chunk), (0, true));
        let token = match f.payload {
            Some(stage_forward::Payload::TokenId(t)) => t,
            other => panic!("expected a token, got {other:?}"),
        };
        out.push((f.step, f.pos, token));
    }

    fn stage_input(f: &StageForward) -> StageInput {
        crate::stage::stage_input(f).unwrap()
    }

    fn header(context: &[u8]) -> StreamHeader {
        StreamHeader {
            purpose: POOL_STAGE.into(),
            context: context.to_vec(),
            from_device_id: "dev-a".into(),
            ..Default::default()
        }
    }

    fn entry(context_match: Vec<u8>) -> AllowEntry {
        AllowEntry {
            peer_spki_sha256: [7; 32],
            peer_device_id: "dev-a".into(),
            purpose: POOL_STAGE.into(),
            context_match,
            holder: "pool:pool-1".into(),
        }
    }

    #[test]
    fn a_stage_stream_needs_an_entry_for_its_pool() {
        let handler = StageHandler {
            sessions: Arc::new(StageSessions::new()),
        };
        let ours = entry(context_match("pool-1", 1));
        let context = stream_context("pool-1", "r1");

        assert_eq!(handler.check(Some(&ours), &header(&context)), Ok(()));
        assert_eq!(
            handler.check(None, &header(&context)),
            Err(codes::NOT_ALLOWED)
        );
        // An entry from another pool, even one whose id starts the same.
        let other = entry(context_match("pool-11", 1));
        assert_eq!(
            handler.check(Some(&other), &header(&context)),
            Err(codes::SCOPE_REFUSED)
        );
        assert_eq!(
            handler.check(Some(&ours), &header(b"no request")),
            Err(codes::SCOPE_REFUSED)
        );
    }

    #[test]
    fn a_forward_carries_the_hidden_rows_as_the_relay_does() {
        let mut b = ForwardBuilder::default();
        let f = b.forward("r1", hidden(1, 0, true, 3), HiddenDtype::F32);
        match f.payload {
            Some(stage_forward::Payload::Hidden(h)) => {
                assert_eq!((h.n_tokens, h.n_embd, h.data.len()), (3, 4, 3 * 4 * 4))
            }
            other => panic!("expected hidden states, got {other:?}"),
        }
        assert_eq!(f.request_id, "r1");
    }
}
