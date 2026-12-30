use crate::model_manager;
use crate::proto::ai4_all_service_client::Ai4AllServiceClient;
use crate::proto::{stream_events_request, DeviceIdentity, Heartbeat, StreamEventsRequest};
use crate::reconnect::{
    attempt_after_failure, graceful_close_outcome, is_auth_error, is_device_limit_error,
    retry_delay_secs, ConnectError, KEEPALIVE_INTERVAL_SECS, KEEPALIVE_TIMEOUT_SECS,
};
use crate::status;
use crate::{
    set_connection_status, set_loaded_models, set_model_status, set_pool_part, AppState,
    MessageLogEntry,
};
use ai4all_tauri::catalogue;
use ai4all_tauri::credential::Credential;
use ai4all_tauri::node::{self, NodeCore, NodeEvents, PoolPart};
use futures::stream::{self, StreamExt};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tauri::Emitter;
use tokio::sync::Mutex;
use tokio::time::{interval, sleep};
use tokio_util::sync::CancellationToken;
use tonic::metadata::MetadataValue;
use tonic::transport::{Channel, ClientTlsConfig};
use tonic::{Request, Status};

/// Whether connect_with_retry should stop instead of continuing its backoff loop.
fn should_skip_retry(current_status: &status::ConnectionStatus) -> bool {
    matches!(
        current_status,
        status::ConnectionStatus::DeviceLimitReached { .. }
            | status::ConnectionStatus::Refused { .. }
    )
}

/// Check if debug logging is enabled via GRPC_DEBUG environment variable
fn is_debug_enabled() -> bool {
    std::env::var("GRPC_DEBUG")
        .map(|v| v == "1" || v.to_lowercase() == "true")
        .unwrap_or(false)
}

/// Debug log helper - only logs if GRPC_DEBUG=1
fn debug_log(message: &str) {
    if is_debug_enabled() {
        println!("[GRPC_DEBUG] {}", message);
    }
}

fn get_grpc_server() -> String {
    let compiled = option_env!("GRPC_SERVER")
        .unwrap_or("http://localhost:50051")
        .to_string();
    // Debug builds may point at another server at runtime. A release build
    // never does: the access token goes to whatever host this returns, so an
    // environment variable must not be able to redirect it.
    #[cfg(debug_assertions)]
    if let Ok(server) = std::env::var("GRPC_SERVER") {
        return server;
    }
    compiled
}

/// Log connection error to Dev Logs and console
async fn log_connection_error(
    state: &AppState,
    app_handle: &tauri::AppHandle,
    error_type: &str,
    error_message: &str,
) {
    let full_message = format!("{}: {}", error_type, error_message);
    eprintln!("Connection Error - {}", full_message);

    log_message(
        &state.message_log,
        app_handle,
        "ConnectionError",
        &full_message,
    )
    .await;
}

/// Validate connection requirements before attempting to connect. Only a
/// user's token is known to be a JWT; a device access token is opaque here.
fn validate_connection_requirements(
    access_token: &str,
    device_id: &str,
    expect_jwt: bool,
) -> Result<(), String> {
    // Check access token is present and not empty
    if access_token.is_empty() {
        return Err("Access token is empty".to_string());
    }

    // Basic JWT format validation (should have 3 parts separated by dots)
    let parts: Vec<&str> = access_token.split('.').collect();
    if expect_jwt && parts.len() != 3 {
        return Err("Access token format is invalid (not a valid JWT)".to_string());
    }

    // Check device ID is present and not empty
    if device_id.is_empty() {
        return Err("Device ID is empty".to_string());
    }

    Ok(())
}

/// Connect, and keep reconnecting until told to stop or told it is pointless.
pub async fn connect_with_retry(
    device_id: String,
    state: AppState,
    app_handle: tauri::AppHandle,
    server_url: Option<String>,
    cancel_token: CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    let mut attempt = 0;
    // One refresh per run of consecutive refusals, reset by any other outcome.
    // Without the reset a node reconnecting hours later gets no refresh at all;
    // without the flag a backend that refuses every token loops on refreshing.
    let mut refreshed = false;

    loop {
        if cancel_token.is_cancelled() {
            println!(
                "Connection cancelled before attempt {} started",
                attempt + 1
            );
            return Ok(());
        }

        attempt += 1;

        // Read the token per attempt, not once at the top. It used to be taken
        // by value and cloned into every attempt, so a refresh - by this loop
        // or anywhere else - could never reach it, and a node whose stream
        // dropped after its token expired retried the same dead credential
        // until the 60s backoff cap, forever.
        let access_token = match state.credential.as_ref() {
            Credential::User(user) => match user.access_token.lock().await.clone() {
                Some(token) => token,
                None => {
                    println!("No access token; nothing to connect with");
                    return Err("Not authenticated".into());
                }
            },
            // Enrolls, waits while pending and retries transient failures
            // first; revoked or misconfigured ends the loop.
            Credential::Device(_) => {
                match crate::managed_mode::device_token(&state, &app_handle, &cancel_token).await {
                    None => return Ok(()),
                    Some(Ok(token)) => token,
                    Some(Err(e)) => return Err(e.into()),
                }
            }
        };

        println!("Connection attempt {}", attempt);
        debug_log(&format!("Starting connection attempt {}", attempt));

        // Attempt connection and immediately reduce the error to owned data
        // for Send safety.
        let mut established = false;
        let (error_msg, terminal, unauthenticated, device_limit) = {
            let result = connect_and_stream_with_server(
                access_token,
                device_id.clone(),
                state.clone(),
                app_handle.clone(),
                server_url.clone(),
                cancel_token.clone(),
                &mut established,
            )
            .await;

            match result {
                Ok(_) => {
                    println!("Connection closed cleanly on attempt {}", attempt);
                    return Ok(());
                }
                Err(e) => {
                    let msg = e.message().to_string();
                    println!("Connection failed on attempt {}: {}", attempt, msg);
                    debug_log(&format!("Connection attempt {} failed: {}", attempt, msg));
                    (
                        msg,
                        e.is_terminal(),
                        e.is_unauthenticated(),
                        e.is_device_limit(),
                    )
                }
            }
        };

        if let Some(device) = state.credential.device() {
            // A managed device at the plan's device limit waits for room.
            if device_limit {
                println!(
                    "Device limit reached; trying again in {:?}",
                    crate::managed_session::CAPACITY_RETRY
                );
                if crate::managed_mode::wait_for_capacity(&state, &app_handle, &cancel_token).await
                {
                    return Ok(());
                }
                attempt = 0;
                continue;
            }
            // Refused: the token endpoint says what changed (pending,
            // revoked...) at the next attempt, after the backoff.
            if unauthenticated {
                device.invalidate().await;
            } else if terminal {
                println!("Not retrying - {}", error_msg);
                return Err(error_msg.into());
            }
        } else {
            // Refused credentials: fetch a new token and try again at once. Only a
            // refresh that *fails* is the user's problem.
            if unauthenticated {
                if !refreshed {
                    refreshed = true;
                    if crate::refresh_access_token_into_state(&state, &app_handle)
                        .await
                        .is_some()
                    {
                        log_message(
                            &state.message_log,
                            &app_handle,
                            "Authentication",
                            "Access token refreshed; reconnecting",
                        )
                        .await;
                        continue;
                    }
                }
                println!("Not retrying - {} (token refresh did not help)", error_msg);
                return Err(error_msg.into());
            }
            refreshed = false;

            // A device-limit rejection is terminal - another attempt presents the
            // same plan.
            {
                let current_status = state.connection_status.lock().await;
                let at_device_limit = should_skip_retry(&current_status);
                drop(current_status);

                if terminal || at_device_limit {
                    println!("Not retrying - {}", error_msg);
                    return Err(error_msg.into());
                }
            }
        }

        attempt = attempt_after_failure(attempt, established);
        let delay_secs = retry_delay_secs(attempt);

        log_message(
            &state.message_log,
            &app_handle,
            "ConnectionRetry",
            &format!(
                "Retrying in {} seconds (attempt {})",
                delay_secs,
                attempt + 1
            ),
        )
        .await;

        set_connection_status(&state, &app_handle, status::ConnectionStatus::Connecting).await;

        println!("Waiting {} seconds before retry...", delay_secs);

        // Wait before retrying, bailing out immediately (not just on the
        // next 1s tick) if the user disconnects during the backoff.
        for i in 0..delay_secs {
            tokio::select! {
                _ = cancel_token.cancelled() => {
                    println!("Retry cancelled - connection was manually disconnected");
                    return Ok(());
                }
                _ = sleep(Duration::from_secs(1)) => {}
            }

            // Log countdown for visibility
            if i < delay_secs - 1 {
                let remaining = delay_secs - i - 1;
                if remaining > 0 && (remaining <= 5 || remaining.is_multiple_of(5)) {
                    println!("Retrying in {} seconds...", remaining);
                }
            }
        }
    }
}

pub async fn connect_and_stream(
    device_id: String,
    state: AppState,
    app_handle: tauri::AppHandle,
    cancel_token: CancellationToken,
) -> Result<(), Box<dyn std::error::Error>> {
    connect_with_retry(
        device_id,
        state,
        app_handle,
        None, // Use default server
        cancel_token,
    )
    .await
}

/// Internal function that accepts optional server URL for testing
pub async fn connect_and_stream_with_server(
    access_token: String,
    device_id: String,
    state: AppState,
    app_handle: tauri::AppHandle,
    server_url: Option<String>, // Allow injecting server URL for tests
    cancel_token: CancellationToken,
    // Set once the stream is up, so the retry loop can tell a connection that
    // was established and then closed from one that never got there.
    established: &mut bool,
) -> Result<(), ConnectError> {
    let grpc_server = server_url.unwrap_or_else(get_grpc_server);
    println!("Connecting to gRPC server: {}", grpc_server);

    // Validate connection requirements before attempting to connect
    let managed = state.credential.is_managed();
    if let Err(e) = validate_connection_requirements(&access_token, &device_id, !managed) {
        log_connection_error(&state, &app_handle, "Validation Failed", &e).await;
        set_connection_status(
            &state,
            &app_handle,
            status::ConnectionStatus::Error {
                message: format!("Validation failed: {}", e),
            },
        )
        .await;
        return Err(ConnectError::Terminal(e));
    }

    // Set connecting status
    set_connection_status(&state, &app_handle, status::ConnectionStatus::Connecting).await;

    // Attempt to connect with error handling
    let channel = match Channel::from_shared(grpc_server.clone()) {
        Ok(endpoint) => {
            // https:// endpoints (e.g. a remote deployment) need an explicit TLS
            // config - tonic doesn't infer TLS from the URI scheme on its own.
            let endpoint = if grpc_server.starts_with("https://") {
                match endpoint.tls_config(ClientTlsConfig::new()) {
                    Ok(endpoint) => endpoint,
                    Err(e) => {
                        let error_msg = format!("Invalid TLS config for {}: {}", grpc_server, e);
                        log_connection_error(&state, &app_handle, "Invalid TLS Config", &error_msg)
                            .await;
                        set_connection_status(
                            &state,
                            &app_handle,
                            status::ConnectionStatus::Error {
                                message: error_msg.clone(),
                            },
                        )
                        .await;
                        return Err(ConnectError::Terminal(error_msg));
                    }
                }
            } else {
                endpoint
            };

            // Keepalive pings keep a half-open connection from parking
            // forever in a read: without them a laptop that loses its network
            // (or a backend machine replaced mid-deploy) leaves the stream
            // looking alive to the client while no bytes will ever arrive.
            let endpoint = endpoint
                .http2_keep_alive_interval(Duration::from_secs(KEEPALIVE_INTERVAL_SECS))
                .keep_alive_timeout(Duration::from_secs(KEEPALIVE_TIMEOUT_SECS))
                .keep_alive_while_idle(true);

            match endpoint.connect().await {
                Ok(channel) => channel,
                Err(e) => {
                    let error_msg = format!("Failed to connect to {}: {}", grpc_server, e);
                    log_connection_error(&state, &app_handle, "Connection Failed", &error_msg)
                        .await;
                    set_connection_status(
                        &state,
                        &app_handle,
                        status::ConnectionStatus::Error {
                            message: error_msg.clone(),
                        },
                    )
                    .await;
                    return Err(ConnectError::Retryable(error_msg));
                }
            }
        }
        Err(e) => {
            let error_msg = format!("Invalid gRPC server URL {}: {}", grpc_server, e);
            log_connection_error(&state, &app_handle, "Invalid URL", &error_msg).await;
            set_connection_status(
                &state,
                &app_handle,
                status::ConnectionStatus::Error {
                    message: error_msg.clone(),
                },
            )
            .await;
            return Err(ConnectError::Terminal(error_msg));
        }
    };

    let mut client = Ai4AllServiceClient::new(channel);

    // Get bidirectional stream
    let (tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(100);

    let device_identity = device_identity(&state, &device_id).await;

    // DeviceIdentity, then DeviceKey (p2p shared base §4.2).
    let hello = ai4all_tauri::p2p::hello(&device_id, device_identity, state.device_key.as_deref());

    println!("Sending DeviceIdentity request for device: {}", device_id);

    // Create a stream that starts with the device identity, then chains the receiver
    // Everything after the hello passes the telemetry sanitizer (P2P project 2 §5.3).
    let p2p = state.p2p.clone();
    let receiver_stream =
        tokio_stream::wrappers::ReceiverStream::new(rx).map(move |m| p2p.sanitize(m));
    let outbound = stream::iter(hello).chain(receiver_stream);

    let mut request = Request::new(outbound);
    request.metadata_mut().insert(
        "authorization",
        MetadataValue::try_from(format!("Bearer {}", access_token))
            .map_err(|e| ConnectError::Terminal(format!("Invalid access token: {}", e)))?,
    );
    request.metadata_mut().insert(
        "device-id",
        MetadataValue::try_from(device_id.clone())
            .map_err(|e| ConnectError::Terminal(format!("Invalid device id: {}", e)))?,
    );

    println!("Initiating stream_events connection...");
    let response = match client.stream_events(request).await {
        Ok(response) => response,
        Err(e) if is_device_limit_error(&e) && managed => {
            // A managed device does not show the user's device-limit screen:
            // it waits for room (see connect_with_retry).
            let error_msg = format!(
                "The organization has reached its plan's device limit: {}",
                e.message()
            );
            log_connection_error(&state, &app_handle, "Device Limit Reached", &error_msg).await;
            set_connection_status(
                &state,
                &app_handle,
                status::ConnectionStatus::Error {
                    message: error_msg.clone(),
                },
            )
            .await;
            return Err(ConnectError::DeviceLimit(error_msg));
        }
        Err(e) if is_device_limit_error(&e) => {
            // The org has hit its plan's device limit - retrying won't help,
            // so this is surfaced as a distinct, non-retryable status.
            let error_msg = "You've reached the device limit for your plan. Contact hello@nodea.ai to increase it.".to_string();
            log_connection_error(&state, &app_handle, "Device Limit Reached", &error_msg).await;
            set_connection_status(
                &state,
                &app_handle,
                status::ConnectionStatus::DeviceLimitReached {
                    message: error_msg.clone(),
                },
            )
            .await;
            return Err(ConnectError::DeviceLimit(error_msg));
        }
        Err(e) if is_auth_error(&e) => {
            // Refusing the *token we hold* is not the same as refusing the
            // user: access tokens are short-lived, so this is what a node that
            // was offline longer than one lifetime sees on every reconnect.
            // The retry loop refreshes and tries once more before giving up.
            let error_msg = format!("Authentication rejected by the server: {}", e.message());
            log_connection_error(&state, &app_handle, "Authentication Failed", &error_msg).await;
            // A managed device is not an account the server refused: the
            // token endpoint decides what it is before the next attempt.
            let new_status = if managed {
                status::ConnectionStatus::Connecting
            } else {
                status::ConnectionStatus::Refused {
                    message: e.message().to_string(),
                }
            };
            set_connection_status(&state, &app_handle, new_status).await;
            return Err(ConnectError::Unauthenticated(error_msg));
        }
        Err(e) => {
            let error_msg = format!("Failed to establish stream: {}", e);
            log_connection_error(&state, &app_handle, "Stream Failed", &error_msg).await;
            set_connection_status(
                &state,
                &app_handle,
                status::ConnectionStatus::Error {
                    message: error_msg.clone(),
                },
            )
            .await;
            return Err(ConnectError::Retryable(error_msg));
        }
    };
    let mut inbound = response.into_inner();
    println!("Stream connection established successfully");
    *established = true;

    // Set connected status
    set_connection_status(&state, &app_handle, status::ConnectionStatus::Connected).await;
    // P2P follows this session; without it for 60 s, links drop (base §5.1).
    let _p2p_session = state.p2p.session(tx.clone()).await;

    // Fired when the heartbeat task gives up. The receive loop watches it, so
    // a dead heartbeat unwinds the connection into the retry loop instead of
    // parking the app in Error with nothing left to reconnect it.
    let heartbeat_failed = CancellationToken::new();

    // This connection's lifetime, cancelled on every path out of this function
    // by the drop guard. The heartbeat used to watch only the global
    // `cancel_token` - which only a user disconnect or shutdown cancels - so
    // after a server-side close (a deploy, a revoked session) it outlived its
    // stream. Two failures followed from that one cause: it wrote Error over
    // the *next* connection's Connected about 15s later, and each
    // reconnect left another orphan writing to a closed channel whose "3
    // consecutive failures" tore down the new connection as fast as it was
    // made, so a backend restart could park the node in a permanent reconnect
    // loop in which it never heartbeated and served nothing. A child token
    // keeps user-requested cancellation propagating.
    let connection_scope = cancel_token.child_token();
    let _connection_guard = connection_scope.clone().drop_guard();

    let heartbeat_failed_signal = heartbeat_failed.clone();
    let heartbeat_scope = connection_scope.clone();
    let tx_heartbeat = tx.clone();
    let device_id_heartbeat = device_id.clone();
    let state_heartbeat = state.clone();
    let app_handle_heartbeat = app_handle.clone();
    tokio::spawn(async move {
        let end = run_heartbeat(
            heartbeat_scope.clone(),
            Duration::from_secs(HEARTBEAT_INTERVAL_SECS),
            MAX_HEARTBEAT_FAILURES,
            || {
                let tx = tx_heartbeat.clone();
                let device_id = device_id_heartbeat.clone();
                async move {
                    send_heartbeat(&tx, &device_id)
                        .await
                        .map_err(|e| e.message().to_string())
                }
            },
            |failures, error| {
                let state = state_heartbeat.clone();
                let app_handle = app_handle_heartbeat.clone();
                async move {
                    let error_msg = format!(
                        "Heartbeat failed ({}/{}): {}",
                        failures, MAX_HEARTBEAT_FAILURES, error
                    );
                    log_connection_error(&state, &app_handle, "Heartbeat Failed", &error_msg).await;
                }
            },
        )
        .await;

        match end {
            HeartbeatEnd::Stopped => println!("Heartbeat task stopped with its connection"),
            HeartbeatEnd::GaveUp => {
                println!("Max consecutive heartbeat failures reached, tearing the connection down");
                set_connection_status(
                    &state_heartbeat,
                    &app_handle_heartbeat,
                    status::ConnectionStatus::Error {
                        message: format!(
                            "Connection lost after {} failed heartbeats",
                            MAX_HEARTBEAT_FAILURES
                        ),
                    },
                )
                .await;
                heartbeat_failed_signal.cancel();
            }
        }
    });

    // Log initial connection
    log_message(
        &state.message_log,
        &app_handle,
        "Connection",
        "Connected to gRPC server",
    )
    .await;

    // Track connection health metrics
    let connection_start = Instant::now();

    // Receive messages from server
    println!("Listening for messages from server...");
    debug_log("Starting message receive loop");
    let mut heartbeat_gave_up = false;
    let stream_ended_gracefully = loop {
        let next_message = tokio::select! {
            _ = cancel_token.cancelled() => {
                println!("Receive loop stopped - connection was disconnected");
                break true;
            }
            _ = heartbeat_failed.cancelled() => {
                println!("Receive loop stopped - the heartbeat task gave up");
                heartbeat_gave_up = true;
                break false;
            }
            msg = inbound.message() => msg,
        };
        match next_message {
            Ok(Some(message)) => {
                debug_log(&format!(
                    "Received message type: {:?}",
                    message.msg.as_ref().map(std::mem::discriminant)
                ));

                // Process message - errors in message handling don't crash the loop
                handle_server_message(message, &state, &app_handle, &tx, &device_id).await;
            }
            Ok(None) => {
                // Stream ended gracefully by server
                println!("Server stream ended gracefully");
                log_message(
                    &state.message_log,
                    &app_handle,
                    "Disconnection",
                    "Server closed connection gracefully",
                )
                .await;
                break true;
            }
            Err(e) => {
                // Stream ended with error - likely network issue or server crash
                let error_message = e.message().to_string();
                let error_kind = if error_message.contains("Connection reset")
                    || error_message.contains("Broken pipe")
                    || error_message.contains("Connection refused")
                {
                    "Network Error"
                } else if error_message.contains("deadline") || error_message.contains("timeout") {
                    "Timeout"
                } else {
                    "Stream Error"
                };

                let error_msg = format!("{}: {}", error_kind, error_message);
                log_connection_error(&state, &app_handle, error_kind, &error_message).await;

                set_connection_status(
                    &state,
                    &app_handle,
                    status::ConnectionStatus::Error {
                        message: error_msg.clone(),
                    },
                )
                .await;

                return Err(ConnectError::Retryable(error_msg));
            }
        }
    };

    // Log connection statistics
    let uptime_secs = connection_start.elapsed().as_secs();
    let uptime_msg = format!(
        "Connection closed after {} seconds ({} minutes)",
        uptime_secs,
        uptime_secs / 60
    );
    debug_log(&uptime_msg);
    log_message(
        &state.message_log,
        &app_handle,
        "ConnectionStats",
        &uptime_msg,
    )
    .await;

    if heartbeat_gave_up {
        return Err(ConnectError::Retryable(
            "Heartbeats stopped reaching the server".to_string(),
        ));
    }

    let cancelled = cancel_token.is_cancelled();

    // Only a user-requested disconnect is really "disconnected". A server-side
    // close is the start of a reconnect, and labelling it Disconnected would
    // tell the user the app is idle while it is about to come back.
    if stream_ended_gracefully && cancelled {
        set_connection_status(&state, &app_handle, status::ConnectionStatus::Disconnected).await;
    }

    graceful_close_outcome(cancelled)
}

const HEARTBEAT_INTERVAL_SECS: u64 = 5;
const MAX_HEARTBEAT_FAILURES: u32 = 3;

/// How a connection's heartbeat loop ended.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum HeartbeatEnd {
    /// Its connection ended (or the user disconnected). Nothing to report.
    Stopped,
    /// `max_failures` consecutive sends failed while the connection was still
    /// current: the caller reports the connection lost and tears it down.
    GaveUp,
}

/// Send a heartbeat every `period` until `scope` (the connection's lifetime)
/// is cancelled or `max_failures` sends in a row fail.
///
/// A failure once the scope is cancelled is the connection ending, not the
/// heartbeat failing, so it is neither reported nor counted: only a
/// connection that is still current may give up.
pub(crate) async fn run_heartbeat<S, SF, L, LF>(
    scope: CancellationToken,
    period: Duration,
    max_failures: u32,
    mut send: S,
    mut on_failure: L,
) -> HeartbeatEnd
where
    S: FnMut() -> SF,
    SF: std::future::Future<Output = Result<(), String>>,
    L: FnMut(u32, String) -> LF,
    LF: std::future::Future<Output = ()>,
{
    let mut ticker = interval(period);
    let mut consecutive_failures = 0;

    loop {
        tokio::select! {
            _ = scope.cancelled() => return HeartbeatEnd::Stopped,
            _ = ticker.tick() => {}
        }

        match send().await {
            Ok(()) => consecutive_failures = 0,
            Err(error) => {
                if scope.is_cancelled() {
                    return HeartbeatEnd::Stopped;
                }
                consecutive_failures += 1;
                on_failure(consecutive_failures, error).await;
                if consecutive_failures >= max_failures {
                    return if scope.is_cancelled() {
                        HeartbeatEnd::Stopped
                    } else {
                        HeartbeatEnd::GaveUp
                    };
                }
            }
        }
    }
}

// tonic::Status is large; boxing it would only diverge from every other tonic API.
#[allow(clippy::result_large_err)]
async fn send_heartbeat(
    tx: &tokio::sync::mpsc::Sender<StreamEventsRequest>,
    device_id: &str,
) -> Result<(), Status> {
    debug_log(&format!("Sending heartbeat for device: {}", device_id));

    let request = StreamEventsRequest {
        msg: Some(stream_events_request::Msg::Heartbeat(Heartbeat {})),
        user_id: String::new(),
        device_id: device_id.to_string(),
    };

    // Don't log heartbeats to avoid spam (unless debug mode)
    tx.send(request).await.map_err(|e| {
        debug_log(&format!("Heartbeat send failed: {}", e));
        Status::internal(e.to_string())
    })?;

    debug_log("Heartbeat sent successfully");
    Ok(())
}

/// This device as the backend sees it: sent first on every stream, and again
/// whenever the resident models change (R2.7).
async fn device_identity(state: &AppState, device_id: &str) -> DeviceIdentity {
    let hostname = hostname::get()
        .ok()
        .and_then(|h| h.into_string().ok())
        .unwrap_or_else(|| "Unknown".to_string());

    let os = std::env::consts::OS;
    let arch = std::env::consts::ARCH;

    let memory = ai4all_tauri::memory::probe();
    println!("Reporting memory: {:?}", memory);

    // What is already resident and on disk, as registry keys, so the backend
    // adopts a warm node instead of reloading it.
    let resident = catalogue::resident(&*state.model_manager.lock().await, &state.model_cache_dir);
    let cached_model_refs = catalogue::cached_model_refs(&state.model_cache_dir);
    let holdings = catalogue::scan_holdings(&state.model_cache_dir);
    println!(
        "Reporting loaded models {:?}, cached {:?}, {} holdings",
        resident
            .models
            .iter()
            .map(|m| m.model_key.as_str())
            .collect::<Vec<_>>(),
        cached_model_refs,
        holdings.len()
    );

    DeviceIdentity {
        device_id: device_id.to_string(),
        device_type: format!("{}-{}", os, arch),
        device_name: hostname,
        device_model: format!("{} Desktop", os),
        // Deprecated field, still read by backends that predate
        // total_memory_mb. Total RAM is what macOS always sent here.
        free_memory_mb: memory.total_memory_mb,
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        capabilities: capabilities(state.credential.is_managed()),
        total_memory_mb: memory.total_memory_mb,
        available_memory_mb: memory.available_memory_mb,
        accelerator_memory_mb: memory.accelerator_memory_mb,
        loaded_model_ref: resident.model_ref,
        cached_model_refs,
        holdings,
        loaded_model_n_ctx: resident.n_ctx,
        loaded_models: resident.models,
    }
}

/// What this build can do, plus `managed_v1` on a managed device.
fn capabilities(managed: bool) -> Vec<String> {
    let mut capabilities = ai4all_tauri::node_capabilities();
    if managed {
        capabilities.push(crate::managed_session::MANAGED_CAPABILITY.to_string());
    }
    capabilities
}

/// After a load from the app itself (not the backend): update the Status
/// page's model list and, while connected, tell the backend what is resident.
pub(crate) async fn residents_changed_locally(state: &AppState, app_handle: &tauri::AppHandle) {
    let loaded = status::loaded_models(&*state.model_manager.lock().await);
    set_loaded_models(state, app_handle, loaded).await;
    let Some(tx) = state.p2p.outbox() else {
        return;
    };
    let message = StreamEventsRequest {
        msg: Some(stream_events_request::Msg::DeviceIdentity(
            device_identity(state, &state.device_id).await,
        )),
        user_id: String::new(),
        device_id: state.device_id.to_string(),
    };
    if let Err(e) = tx.send(message).await {
        eprintln!("Could not send the DeviceIdentity again: {}", e);
    }
}

/// What a node does with each message lives in `node.rs`, shared with the
/// headless `nodea-node`; the app shows it on the Node page, tray and log.
async fn handle_server_message(
    message: crate::proto::StreamEventsResponse,
    state: &AppState,
    app_handle: &tauri::AppHandle,
    tx: &tokio::sync::mpsc::Sender<StreamEventsRequest>,
    device_id: &str,
) {
    let core = NodeCore {
        model_manager: state.model_manager.clone(),
        generations: state.generations.clone(),
        stage_sessions: state.stage_sessions.clone(),
        model_cache_dir: state.model_cache_dir.clone(),
        model_switch: state.model_switch.clone(),
        p2p: state.p2p.clone(),
    };
    let events = AppEvents {
        state: state.clone(),
        app_handle: app_handle.clone(),
        device_id: device_id.to_string(),
    };
    node::handle_message(&core, &events, tx, device_id, message).await;
}

#[derive(Clone)]
struct AppEvents {
    state: AppState,
    app_handle: tauri::AppHandle,
    device_id: String,
}

impl NodeEvents for AppEvents {
    async fn model_status(&self, status: status::ModelStatus) {
        set_model_status(&self.state, &self.app_handle, status).await;
    }

    async fn pool_part(&self, part: Option<PoolPart>) {
        set_pool_part(&self.state, &self.app_handle, part).await;
    }

    async fn log(&self, message_type: &str, content: &str) {
        log_message(
            &self.state.message_log,
            &self.app_handle,
            message_type,
            content,
        )
        .await;
    }

    fn download_progress(&self, progress: &model_manager::DownloadProgress) {
        // Legacy event, kept for compatibility.
        self.app_handle
            .emit("model-download-progress", progress.clone())
            .ok();
    }

    async fn residents_changed(&self, core: &NodeCore) -> Option<DeviceIdentity> {
        let loaded = status::loaded_models(&*core.model_manager.lock().await);
        set_loaded_models(&self.state, &self.app_handle, loaded).await;
        Some(device_identity(&self.state, &self.device_id).await)
    }
}
async fn log_message(
    message_log: &Arc<Mutex<Vec<MessageLogEntry>>>,
    app_handle: &tauri::AppHandle,
    message_type: &str,
    content: &str,
) {
    let entry = MessageLogEntry {
        timestamp: chrono::Utc::now().to_rfc3339(),
        log_type: "grpc".to_string(),
        message_type: message_type.to_string(),
        content: content.to_string(),
        status_code: None,
        request_body: None,
        response_body: None,
        duration_ms: None,
    };

    let mut log = message_log.lock().await;
    ai4all_tauri::devlog::push_capped(&mut log, entry.clone());

    // Emit event to frontend
    app_handle.emit("new-message", entry).ok();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_managed_device_reports_managed_v1() {
        assert!(capabilities(true).contains(&"managed_v1".to_string()));
        assert!(!capabilities(false).contains(&"managed_v1".to_string()));
        assert_eq!(capabilities(false), ai4all_tauri::node_capabilities());
    }

    #[test]
    fn only_a_user_token_must_look_like_a_jwt() {
        assert!(validate_connection_requirements("opaque", "dev", true).is_err());
        assert!(validate_connection_requirements("opaque", "dev", false).is_ok());
        assert!(validate_connection_requirements("a.b.c", "dev", true).is_ok());
        assert!(validate_connection_requirements("", "dev", false).is_err());
    }

    #[test]
    fn resource_exhausted_status_is_a_device_limit_error() {
        let status = Status::resource_exhausted("Organization has reached its plan device limit");
        assert!(is_device_limit_error(&status));
    }

    #[test]
    fn other_statuses_are_not_device_limit_errors() {
        assert!(!is_device_limit_error(&Status::unavailable("server down")));
        assert!(!is_device_limit_error(&Status::internal(
            "unexpected error"
        )));
        assert!(!is_device_limit_error(&Status::unauthenticated(
            "bad token"
        )));
    }

    #[test]
    fn device_limit_status_skips_retry() {
        assert!(should_skip_retry(
            &status::ConnectionStatus::DeviceLimitReached {
                message: "at limit".to_string(),
            }
        ));
    }

    #[test]
    fn a_refused_account_skips_retry() {
        // Deleted or deactivated: the same token would be refused again.
        assert!(should_skip_retry(&status::ConnectionStatus::Refused {
            message: "Account deleted".to_string(),
        }));
    }

    #[test]
    fn other_statuses_do_not_skip_retry() {
        assert!(!should_skip_retry(&status::ConnectionStatus::Error {
            message: "transient".to_string(),
        }));
        assert!(!should_skip_retry(&status::ConnectionStatus::Connecting));
        assert!(!should_skip_retry(&status::ConnectionStatus::Disconnected));
        assert!(!should_skip_retry(&status::ConnectionStatus::Connected));
    }

    // ---- run_heartbeat: a heartbeat lives and dies with its connection ----

    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc as StdArc;

    const TICK: Duration = Duration::from_millis(10);

    fn counting_failures() -> (
        StdArc<AtomicU32>,
        impl FnMut(u32, String) -> std::future::Ready<()>,
    ) {
        let count = StdArc::new(AtomicU32::new(0));
        let seen = count.clone();
        (count, move |_, _| {
            seen.fetch_add(1, Ordering::SeqCst);
            std::future::ready(())
        })
    }

    #[tokio::test]
    async fn heartbeat_stops_without_reporting_once_its_connection_ended() {
        // The case that matters: the server closed the stream, so the receiver is gone
        // and every send fails. The connection's scope is cancelled as the
        // connection function returns, as its drop guard does.
        let (tx, rx) = tokio::sync::mpsc::channel::<StreamEventsRequest>(4);
        drop(rx);
        let scope = CancellationToken::new();
        let guard = scope.clone().drop_guard();
        let (failures, on_failure) = counting_failures();

        let heartbeat = tokio::spawn(run_heartbeat(
            scope,
            TICK,
            3,
            move || {
                let tx = tx.clone();
                async move {
                    send_heartbeat(&tx, "device-1")
                        .await
                        .map_err(|e| e.message().to_string())
                }
            },
            on_failure,
        ));
        drop(guard);

        let end = tokio::time::timeout(Duration::from_secs(1), heartbeat)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(end, HeartbeatEnd::Stopped);
        assert_eq!(failures.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn heartbeat_gives_up_after_max_failures_while_its_connection_is_current() {
        let (failures, on_failure) = counting_failures();

        let end = tokio::time::timeout(
            Duration::from_secs(1),
            run_heartbeat(
                CancellationToken::new(),
                TICK,
                3,
                || std::future::ready(Err("channel closed".to_string())),
                on_failure,
            ),
        )
        .await
        .unwrap();

        assert_eq!(end, HeartbeatEnd::GaveUp);
        assert_eq!(failures.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn a_send_that_fails_because_the_connection_just_ended_is_not_a_failure() {
        let scope = CancellationToken::new();
        let ending = scope.clone();
        let (failures, on_failure) = counting_failures();

        let end = tokio::time::timeout(
            Duration::from_secs(1),
            run_heartbeat(
                scope,
                TICK,
                1,
                move || {
                    ending.cancel();
                    std::future::ready(Err("channel closed".to_string()))
                },
                on_failure,
            ),
        )
        .await
        .unwrap();

        assert_eq!(end, HeartbeatEnd::Stopped);
        assert_eq!(failures.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn a_successful_heartbeat_resets_the_failure_count() {
        // Fail, fail, succeed, then fail, fail: never 3 in a row, until the
        // scope ends it.
        let scope = CancellationToken::new();
        let ending = scope.clone();
        let calls = StdArc::new(AtomicU32::new(0));
        let seen = calls.clone();
        let (failures, on_failure) = counting_failures();

        let end = tokio::time::timeout(
            Duration::from_secs(1),
            run_heartbeat(
                scope,
                TICK,
                3,
                move || {
                    let n = seen.fetch_add(1, Ordering::SeqCst);
                    if n == 5 {
                        ending.cancel();
                    }
                    std::future::ready(if n == 2 {
                        Ok(())
                    } else {
                        Err("flaky".to_string())
                    })
                },
                on_failure,
            ),
        )
        .await
        .unwrap();

        assert_eq!(end, HeartbeatEnd::Stopped);
        assert_eq!(failures.load(Ordering::SeqCst), 4);
    }

    #[tokio::test]
    async fn the_user_disconnecting_stops_the_heartbeat_through_the_connection_scope() {
        // The connection scope is a child of the global cancel token, so a
        // user disconnect still stops every heartbeat.
        let global = CancellationToken::new();
        let scope = global.child_token();
        let (failures, on_failure) = counting_failures();

        let heartbeat = tokio::spawn(run_heartbeat(
            scope,
            TICK,
            3,
            || std::future::ready(Ok(())),
            on_failure,
        ));
        global.cancel();

        let end = tokio::time::timeout(Duration::from_secs(1), heartbeat)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(end, HeartbeatEnd::Stopped);
        assert_eq!(failures.load(Ordering::SeqCst), 0);
    }
}
