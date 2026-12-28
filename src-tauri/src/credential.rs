//! What the app connects with: the signed-in user's session, or, on a
//! managed device, the device credential (enrollment and device access
//! tokens, see `nodea_node::managed_session`). Chosen once at startup: a
//! managed configuration makes the device managed.

use nodea_node::managed::ManagedConfig;
use nodea_node::managed_session::{ManagedSession, ManagedState};
use serde::Serialize;
use std::sync::Arc;
use tokio::sync::Mutex;

pub enum Credential {
    User(UserSession),
    Device(ManagedDevice),
}

/// The signed-in user's tokens, in memory (the token store keeps them on
/// disk).
#[derive(Default)]
pub struct UserSession {
    pub access_token: Mutex<Option<String>>,
    pub refresh_token: Mutex<Option<String>>,
}

/// A managed device.
pub struct ManagedDevice {
    pub config: ManagedConfig,
    /// None when the device key could not be loaded: a configuration error,
    /// and the device never connects.
    pub session: Option<Arc<ManagedSession>>,
    state: std::sync::Mutex<ManagedState>,
}

impl ManagedDevice {
    pub fn new(config: ManagedConfig, session: Option<Arc<ManagedSession>>) -> Self {
        let state = match &session {
            Some(s) => s.initial_state(),
            None => ManagedState::ConfigError,
        };
        Self {
            config,
            session,
            state: std::sync::Mutex::new(state),
        }
    }

    pub fn state(&self) -> ManagedState {
        *self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Record `state`; true when it changed (so the UI is told).
    pub fn set_state(&self, state: ManagedState) -> bool {
        let mut slot = self.state.lock().unwrap_or_else(|e| e.into_inner());
        let changed = *slot != state;
        *slot = state;
        changed
    }

    /// Drop the cached access token, after the backend refused the stream.
    pub async fn invalidate(&self) {
        if let Some(session) = &self.session {
            session.invalidate().await;
        }
    }
}

/// The organization's policy, from the managed configuration.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Policy {
    pub sharing_default: bool,
    pub allow_pause: bool,
    pub disable_self_update: bool,
}

/// What `managed_status` returns, and the `managed-status-changed` event
/// carries.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct ManagedStatus {
    /// "managed" or "user".
    pub mode: &'static str,
    /// None in user mode.
    pub state: Option<ManagedState>,
    pub org_name: Option<String>,
    /// The member's email, as the managed configuration names it.
    pub member: Option<String>,
    pub policy: Option<Policy>,
}

impl Credential {
    pub fn user() -> Self {
        Credential::User(UserSession::default())
    }

    /// The user session; None on a managed device.
    pub fn user_session(&self) -> Option<&UserSession> {
        match self {
            Credential::User(session) => Some(session),
            Credential::Device(_) => None,
        }
    }

    /// The managed device; None for a signed-in user.
    pub fn device(&self) -> Option<&ManagedDevice> {
        match self {
            Credential::User(_) => None,
            Credential::Device(device) => Some(device),
        }
    }

    pub fn is_managed(&self) -> bool {
        matches!(self, Credential::Device(_))
    }

    /// False on a managed device whose policy forbids pausing sharing, by
    /// hand or for the battery.
    pub fn pause_allowed(&self) -> bool {
        self.device().is_none_or(|d| d.config.allow_pause)
    }

    /// False on a managed device whose organization updates the app: no
    /// checks, downloads or update menu item.
    pub fn self_update_allowed(&self) -> bool {
        self.device().is_none_or(|d| !d.config.disable_self_update)
    }

    pub fn status(&self) -> ManagedStatus {
        match self {
            Credential::User(_) => ManagedStatus {
                mode: "user",
                state: None,
                org_name: None,
                member: None,
                policy: None,
            },
            Credential::Device(device) => ManagedStatus {
                mode: "managed",
                state: Some(device.state()),
                org_name: device
                    .session
                    .as_ref()
                    .and_then(|s| s.enrollment())
                    .map(|e| e.org_name),
                member: device.config.user_email.clone(),
                policy: Some(Policy {
                    sharing_default: device.config.sharing_default,
                    allow_pause: device.config.allow_pause,
                    disable_self_update: device.config.disable_self_update,
                }),
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nodea_node::enroll::{Enrollment, EnrollmentStatus};
    use nodea_p2p::keystore::DeviceKey;
    use serde_json::json;

    const DEVICE: &str = "7b0c0000-0000-4000-8000-0000000000cc";

    fn config() -> ManagedConfig {
        ManagedConfig {
            enrollment_token: "nde_secret".into(),
            user_email: Some("ana@example.com".into()),
            sharing_default: true,
            allow_pause: false,
            disable_self_update: true,
        }
    }

    fn session(dir: &std::path::Path) -> Arc<ManagedSession> {
        Arc::new(ManagedSession::new(
            config(),
            "http://127.0.0.1:9",
            DEVICE,
            Arc::new(DeviceKey::ephemeral()),
            dir,
            "1",
            None,
        ))
    }

    #[test]
    fn a_user_credential_has_a_session_and_no_device() {
        let credential = Credential::user();
        assert!(credential.user_session().is_some());
        assert!(credential.device().is_none());
        assert!(!credential.is_managed());
        assert_eq!(
            serde_json::to_value(credential.status()).unwrap(),
            json!({"mode": "user", "state": null, "org_name": null, "member": null, "policy": null})
        );
    }

    #[test]
    fn a_device_credential_has_no_user_session() {
        let dir = tempfile::tempdir().unwrap();
        let credential =
            Credential::Device(ManagedDevice::new(config(), Some(session(dir.path()))));
        assert!(credential.user_session().is_none());
        assert!(credential.is_managed());
        assert_eq!(
            credential.device().unwrap().state(),
            ManagedState::Enrolling
        );
    }

    #[test]
    fn the_managed_status_names_the_org_member_and_policy_but_not_the_token() {
        let dir = tempfile::tempdir().unwrap();
        Enrollment {
            device_id: DEVICE.into(),
            org_id: "org-1".into(),
            org_name: "Acme".into(),
            status: EnrollmentStatus::Pending,
        }
        .save(dir.path())
        .unwrap();
        let credential =
            Credential::Device(ManagedDevice::new(config(), Some(session(dir.path()))));
        let value = serde_json::to_value(credential.status()).unwrap();
        assert_eq!(
            value,
            json!({
                "mode": "managed",
                "state": "pending",
                "org_name": "Acme",
                "member": "ana@example.com",
                "policy": {"sharing_default": true, "allow_pause": false, "disable_self_update": true}
            })
        );
        assert!(!value.to_string().contains("nde_secret"));
    }

    #[test]
    fn without_a_device_key_the_state_is_a_configuration_error() {
        let device = ManagedDevice::new(config(), None);
        assert_eq!(device.state(), ManagedState::ConfigError);
        let credential = Credential::Device(device);
        assert_eq!(credential.status().org_name, None);
    }

    #[test]
    fn a_user_may_pause_and_self_update() {
        let credential = Credential::user();
        assert!(credential.pause_allowed());
        assert!(credential.self_update_allowed());
    }

    #[test]
    fn a_managed_device_follows_its_policy() {
        let locked = Credential::Device(ManagedDevice::new(config(), None));
        assert!(!locked.pause_allowed());
        assert!(!locked.self_update_allowed());

        let open = Credential::Device(ManagedDevice::new(
            ManagedConfig {
                allow_pause: true,
                disable_self_update: false,
                ..config()
            },
            None,
        ));
        assert!(open.pause_allowed());
        assert!(open.self_update_allowed());
    }

    #[test]
    fn set_state_reports_only_changes() {
        let device = ManagedDevice::new(config(), None);
        assert!(device.set_state(ManagedState::Active));
        assert!(!device.set_state(ManagedState::Active));
        assert!(device.set_state(ManagedState::WaitingForCapacity));
        assert_eq!(device.state(), ManagedState::WaitingForCapacity);
    }
}
