//! The app on a managed device: the credential chosen at startup, the
//! device access token for each connection attempt, the states the UI is
//! told about, and the commands it reads them with. The decisions are
//! `nodea_node::managed_session`'s, shared with the headless node.

use crate::{set_connection_status, status, AppState};
use ai4all_tauri::credential::{Credential, ManagedDevice, ManagedStatus};
use nodea_node::managed;
use nodea_node::managed_session::{ManagedSession, ManagedState, Stop, CAPACITY_RETRY};
use nodea_p2p::keystore::DeviceKey;
use nodea_p2p::secret::SecretStore;
use std::path::Path;
use std::sync::Arc;
use tauri::{Emitter, Manager};
use tokio_util::sync::CancellationToken;

/// Emitted with a `ManagedStatus` whenever the managed state changes.
pub const STATUS_EVENT: &str = "managed-status-changed";

/// Where the app keeps its device key.
pub fn device_key_store(app_data_dir: &Path) -> SecretStore {
    SecretStore::for_desktop(
        app_data_dir,
        ai4all_tauri::token_store::KEYCHAIN_SERVICE,
        "device_key",
    )
}

/// The credential for this run: the device credential when a managed
/// configuration is present, the user session otherwise. A device key that
/// cannot be loaded leaves a managed device in `config_error`.
pub fn credential(
    app_data_dir: &Path,
    device_id: &str,
    device_key: &std::io::Result<Arc<DeviceKey>>,
) -> Credential {
    let config = match managed::load(None) {
        Ok(Some(config)) => config,
        Ok(None) => return Credential::user(),
        Err(e) => {
            // Never a value: the error names keys and files only.
            eprintln!("Managed configuration unreadable, running unmanaged: {e}");
            return Credential::user();
        }
    };
    println!("Managed configuration found: this device connects as itself");
    let session = match device_key {
        Ok(key) => Some(Arc::new(ManagedSession::new(
            config.clone(),
            crate::auth::api_base_url(),
            device_id,
            key.clone(),
            app_data_dir,
            env!("CARGO_PKG_VERSION"),
            hostname::get().ok().and_then(|h| h.into_string().ok()),
        ))),
        Err(e) => {
            eprintln!("Managed device: configuration error, the device key cannot be loaded: {e}");
            None
        }
    };
    Credential::Device(ManagedDevice::new(config, session))
}

/// At startup on a managed device: enroll and connect when the policy says
/// to share (`sharing_default`); otherwise only enroll, so the state is
/// known.
pub async fn start(app_handle: tauri::AppHandle) {
    let state = app_handle.state::<AppState>().inner().clone();
    let Some(device) = state.credential.device() else {
        return;
    };
    let _ = app_handle.emit(STATUS_EVENT, state.credential.status());
    if device.session.is_none() {
        return;
    }
    // Starting on battery with Only while plugged in (when the policy allows
    // pausing at all) waits for power, as a user's device does.
    let hold = device.config.sharing_default && {
        let reading = tokio::task::spawn_blocking(crate::power::read_on_battery)
            .await
            .ok()
            .flatten();
        state.power.holds_at_start(reading)
    };
    if device.config.sharing_default && !hold {
        crate::start_connection(state, app_handle).await;
        return;
    }
    if hold && state.power.set_paused_for_battery(true).is_ok() {
        crate::emit_power(&app_handle, None);
        let _ = app_handle.emit("sharing-changed", false);
    }
    if let Some(Err(e)) = device_token(&state, &app_handle, &CancellationToken::new()).await {
        eprintln!("Managed device: {e}");
    }
}

/// Record a state and tell the UI when it changed.
pub fn report(state: &AppState, app_handle: &tauri::AppHandle, new_state: ManagedState) {
    if let Some(device) = state.credential.device() {
        if device.set_state(new_state) {
            println!("Managed device: {new_state:?}");
            let _ = app_handle.emit(STATUS_EVENT, state.credential.status());
        }
    }
}

/// The device access token for the next connection attempt: enrolls,
/// waits while pending and retries transient failures as needed. None when
/// `cancel` fired first; an error when retrying cannot help (revoked: the
/// key and the enrollment are deleted).
pub async fn device_token(
    state: &AppState,
    app_handle: &tauri::AppHandle,
    cancel: &CancellationToken,
) -> Option<Result<String, String>> {
    let session = match state.credential.device()?.session.clone() {
        Some(session) => session,
        None => return Some(Err("the device key cannot be loaded".to_string())),
    };
    let on_state = {
        let (state, app_handle) = (state.clone(), app_handle.clone());
        move |s| report(&state, &app_handle, s)
    };
    let result = tokio::select! {
        _ = cancel.cancelled() => return None,
        result = session.ready_token(&on_state) => result,
    };
    Some(match result {
        Ok(token) => Ok(token.secret().to_string()),
        Err(stop) => {
            stopped(state, app_handle, &stop).await;
            Err(stop.to_string())
        }
    })
}

async fn stopped(state: &AppState, app_handle: &tauri::AppHandle, stop: &Stop) {
    if *stop == Stop::Revoked {
        match app_handle.path().app_data_dir() {
            Ok(dir) => {
                if let Err(e) = device_key_store(&dir).delete() {
                    eprintln!("Could not delete the device key: {e}");
                }
            }
            Err(e) => eprintln!("Could not delete the device key: {e}"),
        }
    }
    set_connection_status(
        state,
        app_handle,
        status::ConnectionStatus::Error {
            message: stop.to_string(),
        },
    )
    .await;
}

/// At the organization's device limit: `waiting_for_capacity` for
/// CAPACITY_RETRY. True when `cancel` fired meanwhile.
pub async fn wait_for_capacity(
    state: &AppState,
    app_handle: &tauri::AppHandle,
    cancel: &CancellationToken,
) -> bool {
    report(state, app_handle, ManagedState::WaitingForCapacity);
    tokio::select! {
        _ = cancel.cancelled() => true,
        _ = tokio::time::sleep(CAPACITY_RETRY) => false,
    }
}

/// Managed or not, and where a managed device is.
#[tauri::command]
pub fn managed_status(state: tauri::State<'_, AppState>) -> ManagedStatus {
    state.credential.status()
}

/// The device access token, for the UI to call the device API with. None
/// for a signed-in user.
#[tauri::command]
pub async fn device_access_token(
    state: tauri::State<'_, AppState>,
) -> Result<Option<String>, String> {
    let Some(device) = state.credential.device() else {
        return Ok(None);
    };
    let session = device
        .session
        .as_ref()
        .ok_or("the device key cannot be loaded")?;
    session
        .access_token()
        .await
        .map(|t| Some(t.secret().to_string()))
        .map_err(|e| e.to_string())
}
