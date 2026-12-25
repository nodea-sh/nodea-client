//! The local endpoint (P2P project 2 §4.4, §4.7): OpenAI-compatible HTTP on
//! `127.0.0.1` for apps on this machine. Every request carries the local
//! token, checked first; then `Host` and `Origin`, against DNS rebinding. A
//! request is checked as the public API checks it, sent direct on a route
//! lease when it can be (§4.1), and otherwise through nodea on this node's
//! stream (§4.5). Either way the answer has the public API's shape. The
//! routes are the public API's, under `/openai/v1`; the model list is nodea's
//! answer for this device's organization.
//!
//! Never logged: the token, the body, the text.

use crate::local_token;
use crate::p2p::{P2pRuntime, Relayed, Routed};
use crate::proto::{local_chat_event, GeneratedText, LocalChatRefused};
use axum::body::{Bytes, StreamBody};
use axum::extract::{Path as UrlPath, State};
use axum::http::{header, HeaderMap, HeaderValue, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::routing::{any, get, post};
use axum::Router;
use nodea_inference::openai_request::{self, Parsed};
use nodea_inference::openai_response::{
    failure_response, openai_error, Accumulator, Completion, ErrorResponse, Event, Events, Failure,
    StreamStep, StreamWriter, IGNORED_PARAMS_HEADER,
};
use std::collections::VecDeque;
use std::net::{Ipv4Addr, SocketAddr};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

/// The public API's body limit (aiohttp's default).
pub const MAX_BODY_BYTES: usize = 1024 * 1024;

const INVALID_TOKEN: &str = "Use the token from nodea › Settings › Local API.";
const ORG_KEY: &str = "This is the local API of this computer. Use the token from nodea › \
                       Settings › Local API, or send this key to the public API or a gateway.";

/// What the endpoint serves with. The token can be replaced while it runs
/// (Regenerate).
pub struct LocalApi {
    pub p2p: P2pRuntime,
    token: RwLock<String>,
    port: u16,
    capabilities: Vec<String>,
    served: Mutex<VecDeque<Instant>>,
}

impl LocalApi {
    pub fn new(p2p: P2pRuntime, token: String, port: u16) -> Arc<Self> {
        Arc::new(Self {
            p2p,
            token: RwLock::new(token),
            port,
            capabilities: nodea_inference::node_capabilities(),
            served: Mutex::new(VecDeque::new()),
        })
    }

    pub fn set_token(&self, token: String) {
        *self.token.write().unwrap() = token;
    }

    pub fn port(&self) -> u16 {
        self.port
    }

    /// Requests answered in the last hour, for the node page's status line.
    pub fn served_last_hour(&self) -> usize {
        let mut served = self.served.lock().unwrap();
        let hour_ago = Instant::now().checked_sub(Duration::from_secs(3600));
        while served.front().is_some_and(|t| Some(*t) < hour_ago) {
            served.pop_front();
        }
        served.len()
    }

    fn count(&self) {
        self.served.lock().unwrap().push_back(Instant::now());
        self.served_last_hour();
    }
}

/// Bind `127.0.0.1:<port>` (0 picks one). Loopback only.
pub fn bind(port: u16) -> std::io::Result<std::net::TcpListener> {
    let listener = std::net::TcpListener::bind(SocketAddr::from((Ipv4Addr::LOCALHOST, port)))?;
    listener.set_nonblocking(true)?;
    Ok(listener)
}

/// Serve until `shutdown` resolves.
pub async fn serve(
    listener: std::net::TcpListener,
    api: Arc<LocalApi>,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) -> Result<(), String> {
    let app = Router::new()
        .route("/openai/v1/chat/completions", post(chat_completions))
        .route("/openai/v1/embeddings", post(embeddings))
        .route("/openai/v1/models", get(list_models))
        // A model ref has slashes (org/repo:quant), sent raw or as %2F.
        .route("/openai/v1/models/*model", get(retrieve_model))
        .fallback(any(not_found))
        .with_state(api);
    axum::Server::from_tcp(listener)
        .map_err(|e| e.to_string())?
        .serve(app.into_make_service())
        .with_graceful_shutdown(shutdown)
        .await
        .map_err(|e| e.to_string())
}

fn json(status: StatusCode, body: &serde_json::Value) -> Response {
    let mut r = (status, serde_json::to_vec(body).unwrap_or_default()).into_response();
    r.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    r
}

fn error_response(e: ErrorResponse) -> Response {
    let mut r = json(
        StatusCode::from_u16(e.status).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
        &e.body,
    );
    if let Some(after) = e.retry_after {
        r.headers_mut()
            .insert(header::RETRY_AFTER, HeaderValue::from_static(after));
    }
    r
}

/// The token check, first on every request (§4.7).
fn check_token(headers: &HeaderMap, expected: &str) -> Result<(), ErrorResponse> {
    let bearer = headers
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.strip_prefix("Bearer "))
        .map(str::trim);
    match bearer {
        Some(b) if local_token::matches(expected, b) => Ok(()),
        Some(b) if local_token::looks_like_org_api_key(b) => Err(openai_error(
            401,
            ORG_KEY,
            None,
            Some("org_api_key_not_accepted"),
        )),
        _ => Err(openai_error(
            401,
            INVALID_TOKEN,
            None,
            Some("invalid_local_token"),
        )),
    }
}

/// `Host` is this endpoint; an `Origin`, if any, is a loopback one.
fn check_origin(headers: &HeaderMap, port: u16) -> Result<(), ErrorResponse> {
    let forbidden = || {
        openai_error(
            403,
            "This origin may not call the local API.",
            None,
            Some("forbidden_origin"),
        )
    };
    let host = headers
        .get(header::HOST)
        .and_then(|v| v.to_str().ok())
        .ok_or_else(forbidden)?;
    let allowed = [format!("127.0.0.1:{port}"), format!("localhost:{port}")];
    if !allowed.iter().any(|a| a.eq_ignore_ascii_case(host)) {
        return Err(forbidden());
    }
    if let Some(origin) = headers.get(header::ORIGIN) {
        let origin = origin.to_str().map_err(|_| forbidden())?;
        let loopback_host = origin
            .strip_prefix("http://")
            .or_else(|| origin.strip_prefix("https://"))
            .map(|rest| rest.split(':').next().unwrap_or(""))
            .is_some_and(|h| matches!(h, "127.0.0.1" | "localhost" | "[::1]"));
        if !loopback_host {
            return Err(forbidden());
        }
    }
    Ok(())
}

/// The token, then `Host` and `Origin`: first on every request (§4.7).
fn admit(api: &LocalApi, headers: &HeaderMap) -> Result<(), ErrorResponse> {
    let expected = api.token.read().unwrap().clone();
    check_token(headers, &expected).and_then(|_| check_origin(headers, api.port))
}

async fn not_found(State(api): State<Arc<LocalApi>>, headers: HeaderMap) -> Response {
    if let Err(e) = admit(&api, &headers) {
        return error_response(e);
    }
    error_response(openai_error(
        404,
        "The local API serves POST /openai/v1/chat/completions, POST /openai/v1/embeddings and GET /openai/v1/models only.",
        None,
        Some("not_found"),
    ))
}

/// The public API's error, as nodea sent it.
fn refused_error(r: LocalChatRefused) -> ErrorResponse {
    let mut e = openai_error(
        r.status as u16,
        &r.message,
        r.param.as_deref(),
        r.code.as_deref(),
    );
    if !r.error_type.is_empty() {
        e.body["error"]["type"] = r.error_type.into();
    }
    e.retry_after = match r.retry_after.as_str() {
        "1" => Some("1"),
        "5" => Some("5"),
        _ => None,
    };
    e
}

/// The organization's model refs, as nodea lists them, or the error to answer.
async fn org_models(api: &LocalApi) -> Result<Vec<String>, ErrorResponse> {
    match api.p2p.models_from_nodea().await {
        Some(m) => match m.refused {
            Some(r) => Err(refused_error(r)),
            None => Ok(m.model_refs),
        },
        None => Err(openai_error(
            503,
            "nodea is not reachable, so the list of models is not available.",
            None,
            Some("nodea_unreachable"),
        )),
    }
}

/// A model object, as the public API's GET /openai/v1/models has it.
fn model_object(id: &str, created: i64) -> serde_json::Value {
    serde_json::json!({"id": id, "object": "model", "created": created, "owned_by": "ai4all"})
}

async fn list_models(State(api): State<Arc<LocalApi>>, headers: HeaderMap) -> Response {
    if let Err(e) = admit(&api, &headers) {
        return error_response(e);
    }
    match org_models(&api).await {
        Ok(refs) => {
            let created = unix_now();
            let data: Vec<_> = refs.iter().map(|r| model_object(r, created)).collect();
            json(
                StatusCode::OK,
                &serde_json::json!({"object": "list", "data": data}),
            )
        }
        Err(e) => error_response(e),
    }
}

async fn retrieve_model(
    State(api): State<Arc<LocalApi>>,
    headers: HeaderMap,
    UrlPath(model): UrlPath<String>,
) -> Response {
    if let Err(e) = admit(&api, &headers) {
        return error_response(e);
    }
    match org_models(&api).await {
        Ok(refs) if refs.contains(&model) => {
            json(StatusCode::OK, &model_object(&model, unix_now()))
        }
        Ok(_) => error_response(openai_error(
            404,
            &format!("The model '{model}' does not exist or you do not have access to it."),
            Some("model"),
            Some("model_not_found"),
        )),
        Err(e) => error_response(e),
    }
}

async fn chat_completions(
    State(api): State<Arc<LocalApi>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Err(e) = admit(&api, &headers) {
        return error_response(e);
    }
    if body.len() > MAX_BODY_BYTES {
        return error_response(openai_error(
            413,
            "The request body is too large.",
            None,
            None,
        ));
    }
    let caps: Vec<&str> = api.capabilities.iter().map(String::as_str).collect();
    let parsed = match openai_request::parse_body(&body, &caps) {
        Ok(p) => p,
        Err(r) => {
            return error_response(openai_error(
                400,
                &r.message,
                r.param.as_deref(),
                r.code.as_deref(),
            ))
        }
    };
    api.count();
    let answer = Answer::start(&api.p2p, &parsed, body.to_vec());
    respond(answer, parsed).await.unwrap_or_else(|_| {
        error_response(openai_error(
            503,
            "No device on this network can serve this model and nodea is not reachable.",
            None,
            Some("no_route"),
        ))
    })
}

/// `POST /v1/embeddings`: checked as the public API checks it, then sent
/// direct on the model's lease (`embed/1`), or through nodea when no device
/// takes it. One answer, never a stream.
async fn embeddings(State(api): State<Arc<LocalApi>>, headers: HeaderMap, body: Bytes) -> Response {
    use crate::p2p::RoutedEmbedding;
    use crate::proto::local_embedding_event::Event as Answer;
    use nodea_inference::openai_embeddings;
    let expected = api.token.read().unwrap().clone();
    if let Err(e) = check_token(&headers, &expected).and_then(|_| check_origin(&headers, api.port))
    {
        return error_response(e);
    }
    if body.len() > MAX_BODY_BYTES {
        return error_response(openai_error(
            413,
            "The request body is too large.",
            None,
            None,
        ));
    }
    let parsed = match openai_embeddings::parse_body(&body) {
        Ok(p) => p,
        Err(r) => {
            return error_response(openai_error(
                400,
                &r.message,
                r.param.as_deref(),
                r.code.as_deref(),
            ))
        }
    };
    api.count();
    let request = crate::proto::EmbeddingRequest {
        model_key: parsed.model.clone(),
        inputs: parsed.inputs.clone(),
        dimensions: parsed.dimensions,
    };
    let answered = |result: crate::proto::EmbeddingResult| {
        if result.error.is_some() {
            let (status, message, param, code) = openai_embeddings::failure(&result);
            error_response(openai_error(
                status,
                &message,
                param.as_deref(),
                code.as_deref(),
            ))
        } else {
            json(
                StatusCode::OK,
                &openai_embeddings::response(&result, &parsed.model, parsed.encoding),
            )
        }
    };
    let failed = || {
        error_response(failure_response(&Failure {
            kind: "node_error",
            message: "The device serving this model failed during the request.".into(),
            code: None,
        }))
    };
    let started = Instant::now();
    let reason = match api.p2p.route_embedding(&parsed.model, &request).await {
        RoutedEmbedding::Served { provider, result } => {
            eprintln!(
                "[local api] embeddings served by {provider} in {} ms",
                started.elapsed().as_millis()
            );
            return answered(result);
        }
        RoutedEmbedding::Failed(reason) => {
            eprintln!("[local api] the embeddings provider failed ({reason})");
            return failed();
        }
        RoutedEmbedding::Refused(r) => {
            return error_response(openai_error(400, &r.message, Some(r.param), Some(r.code)))
        }
        RoutedEmbedding::Fallback(reason) => reason,
    };
    // Private mode (§4.5): never a path where nodea reads content.
    if api.p2p.private() {
        eprintln!("[local api] no direct route for embeddings ({reason}): private mode, refused");
        api.p2p.note_private_refusal();
        return error_response(openai_error(
            503,
            PRIVATE_ROUTE_UNAVAILABLE_MESSAGE,
            None,
            Some("private_route_unavailable"),
        ));
    }
    eprintln!("[local api] no direct route for embeddings ({reason}): through nodea");
    let Some(mut relayed) = api.p2p.embed_through_nodea(body.to_vec(), &reason) else {
        return error_response(openai_error(
            503,
            "No device on this network can serve this model and nodea is not reachable.",
            None,
            Some("no_route"),
        ));
    };
    match relayed.answer().await {
        Some(Answer::Result(result)) => answered(result),
        Some(Answer::Refused(r)) => {
            let mut e = openai_error(
                r.status as u16,
                &r.message,
                r.param.as_deref(),
                r.code.as_deref(),
            );
            if !r.error_type.is_empty() {
                e.body["error"]["type"] = r.error_type.into();
            }
            e.retry_after = match r.retry_after.as_str() {
                "1" => Some("1"),
                "5" => Some("5"),
                _ => None,
            };
            error_response(e)
        }
        None => error_response(failure_response(&Failure {
            kind: "node_error",
            message: "The connection to nodea was lost during the request.".into(),
            code: None,
        })),
    }
}

/// The answer when "Direct only" leaves a request no device could take (§4.5).
pub const PRIVATE_ROUTE_UNAVAILABLE_MESSAGE: &str =
    "Your organization allows direct requests only, and no device on this network could take this one.";

/// What a request's answer is made of, one step at a time.
enum Step {
    Event(Event),
    /// Nodea refused it, as the public API would have.
    Refused(ErrorResponse),
    /// Nodea took it: its completion id, time and ignored fields.
    Accepted(crate::proto::LocalChatAccepted),
}

enum Path {
    Direct {
        rx: mpsc::UnboundedReceiver<Direct>,
        body: Vec<u8>,
    },
    Nodea(Relayed),
    /// Nodea is unreachable and nothing direct could serve it.
    NoRoute,
}

enum Direct {
    Token(GeneratedText),
    Over(Routed),
}

/// A request's answer: direct on a lease, or through nodea.
struct Answer {
    p2p: P2pRuntime,
    path: Path,
    events: Events,
    pending: VecDeque<Event>,
    over: bool,
    /// Stops the direct request when the app goes away (dropped with it).
    _cancel: tokio_util::sync::DropGuard,
}

impl Answer {
    fn start(p2p: &P2pRuntime, parsed: &Parsed, body: Vec<u8>) -> Self {
        let (tx, rx) = mpsc::unbounded_channel();
        let cancel = CancellationToken::new();
        let (rt, model, request, token) = (
            p2p.clone(),
            parsed.model.clone(),
            parsed.request.clone(),
            cancel.clone(),
        );
        tokio::spawn(async move {
            let text_tx = tx.clone();
            let started = Instant::now();
            let routed = rt
                .route(
                    &model,
                    &request,
                    move |t| {
                        let _ = text_tx.send(Direct::Token(t));
                    },
                    token,
                )
                .await;
            // Device ids and codes only, never content.
            let ms = started.elapsed().as_millis();
            match &routed {
                Routed::Served { provider, .. } => {
                    eprintln!("[local api] served by {provider} in {ms} ms")
                }
                Routed::Fallback(reason) if rt.private() => {
                    eprintln!("[local api] no direct route after {ms} ms ({reason}): private mode, refused")
                }
                Routed::Fallback(reason) => {
                    eprintln!("[local api] no direct route after {ms} ms ({reason}): through nodea")
                }
                Routed::Failed(reason) => {
                    eprintln!("[local api] the provider failed after {ms} ms ({reason})")
                }
                Routed::Refused(r) => eprintln!("[local api] refused from the lease ({})", r.code),
            }
            let _ = tx.send(Direct::Over(routed));
        });
        Self {
            p2p: p2p.clone(),
            path: Path::Direct { rx, body },
            events: Events::default(),
            pending: VecDeque::new(),
            over: false,
            _cancel: cancel.drop_guard(),
        }
    }

    async fn next(&mut self) -> Option<Step> {
        loop {
            if let Some(e) = self.pending.pop_front() {
                return Some(Step::Event(e));
            }
            if self.over {
                return None;
            }
            match &mut self.path {
                Path::NoRoute => return None,
                Path::Direct { rx, body } => match rx.recv().await {
                    Some(Direct::Token(t)) => self.pending.extend(self.events.feed(&t)),
                    Some(Direct::Over(Routed::Served { .. })) => {
                        self.over = true;
                        self.pending.extend(self.events.end());
                    }
                    Some(Direct::Over(Routed::Refused(r))) => {
                        self.over = true;
                        return Some(Step::Refused(openai_error(
                            400,
                            &r.message,
                            Some(r.param),
                            Some(r.code),
                        )));
                    }
                    // Private mode (§4.5): never a path where nodea reads content.
                    Some(Direct::Over(Routed::Fallback(_))) if self.p2p.private() => {
                        self.over = true;
                        self.p2p.note_private_refusal();
                        return Some(Step::Refused(openai_error(
                            503,
                            PRIVATE_ROUTE_UNAVAILABLE_MESSAGE,
                            None,
                            Some("private_route_unavailable"),
                        )));
                    }
                    Some(Direct::Over(Routed::Fallback(reason))) => {
                        let body = std::mem::take(body);
                        self.path = match self.p2p.through_nodea(body, &reason) {
                            Some(r) => Path::Nodea(r),
                            None => Path::NoRoute,
                        };
                    }
                    // The provider failed mid-request: an error, no resend (§4.5).
                    Some(Direct::Over(Routed::Failed(_))) | None => {
                        self.over = true;
                        self.pending.push_back(Event::Failed(Failure {
                            kind: "node_error",
                            message: "The device serving this model failed during the request."
                                .into(),
                            code: None,
                        }));
                    }
                },
                Path::Nodea(relayed) => match relayed.next().await {
                    Some(local_chat_event::Event::Refused(r)) => {
                        self.over = true;
                        return Some(Step::Refused(refused_error(r)));
                    }
                    Some(local_chat_event::Event::Accepted(a)) => return Some(Step::Accepted(a)),
                    Some(local_chat_event::Event::Token(t)) => {
                        self.pending.extend(self.events.feed(&t))
                    }
                    Some(local_chat_event::Event::End(end)) => {
                        self.over = true;
                        self.pending.push_back(Event::Done(end.usage.map(|u| {
                            nodea_inference::openai_response::Usage {
                                prompt_tokens: u.prompt_tokens,
                                completion_tokens: u.completion_tokens,
                            }
                        })));
                    }
                    None => {
                        self.over = true;
                        self.pending.push_back(Event::Failed(Failure {
                            kind: "node_error",
                            message: "The connection to nodea was lost during the request.".into(),
                            code: None,
                        }));
                    }
                },
            }
        }
    }
}

/// The HTTP response: waits for the first event (or a refusal) so a failure
/// before anything streamed is a real status, as the public API does.
async fn respond(mut answer: Answer, parsed: Parsed) -> Result<Response, ()> {
    let mut completion = Completion {
        id: format!("chatcmpl-{}", &crate::p2p::new_request_id()[..24]),
        model: parsed.model.clone(),
        created: unix_now(),
    };
    let mut ignored = parsed.ignored.clone();
    let first = loop {
        match answer.next().await {
            None => return Err(()),
            Some(Step::Refused(e)) => return Ok(error_response(e)),
            Some(Step::Accepted(a)) => {
                completion.id = a.completion_id;
                completion.created = a.created;
                ignored = a.ignored_params;
            }
            Some(Step::Event(e)) => break e,
        }
    };
    let ignored_header = (!ignored.is_empty())
        .then(|| HeaderValue::from_str(&ignored.join(",")).ok())
        .flatten();

    if !parsed.stream {
        let mut acc = Accumulator::new(completion);
        let mut event = Some(first);
        loop {
            let Some(e) = event.take() else {
                return Err(());
            };
            if let Some(result) = acc.on(e) {
                let mut r = match result {
                    Ok(body) => json(StatusCode::OK, &body),
                    Err(e) => error_response(e),
                };
                if let Some(h) = ignored_header {
                    r.headers_mut().insert(IGNORED_PARAMS_HEADER, h);
                }
                return Ok(r);
            }
            event = match answer.next().await {
                Some(Step::Event(e)) => Some(e),
                _ => None,
            };
        }
    }

    let mut writer = StreamWriter::new(completion, parsed.include_usage);
    let opening = match writer.on(first) {
        StreamStep::Fail(e) => return Ok(error_response(e)),
        StreamStep::Write(v) => (v, false),
        StreamStep::Close(v) => (v, true),
    };
    let (tx, rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    tokio::spawn(async move {
        let (chunks, mut closed) = opening;
        for c in chunks {
            if tx.send(Ok(Bytes::from(c))).await.is_err() {
                return; // the app went away: dropping `answer` cancels
            }
        }
        while !closed {
            let Some(Step::Event(e)) = answer.next().await else {
                break;
            };
            let chunks = match writer.on(e) {
                StreamStep::Write(v) => v,
                StreamStep::Close(v) => {
                    closed = true;
                    v
                }
                StreamStep::Fail(_) => break,
            };
            for c in chunks {
                if tx.send(Ok(Bytes::from(c))).await.is_err() {
                    return;
                }
            }
        }
    });
    let stream = tokio_stream::wrappers::ReceiverStream::new(rx);
    let mut r = Response::new(axum::body::boxed(StreamBody::new(stream)));
    let h = r.headers_mut();
    h.insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/event-stream"),
    );
    h.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    if let Some(v) = ignored_header {
        h.insert(IGNORED_PARAMS_HEADER, v);
    }
    Ok(r)
}

fn unix_now() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}
