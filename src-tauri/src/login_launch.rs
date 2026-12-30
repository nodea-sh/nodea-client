// Launch at login on a managed device. An installer may register the app
// machine-wide (the macOS package's LaunchAgent, the MSI's Run value, the
// Linux packages' XDG autostart file); then the per-user entry that
// Settings › Open at login manages (tauri-plugin-autostart) would start it a
// second time, so it is turned off. Without a machine-wide entry a managed
// device turns the per-user entry on: it shares from login on. A signed-in
// user's choice is left alone.

use std::path::{Path, PathBuf};

/// The macOS package's LaunchAgent.
pub const MACOS_LAUNCH_AGENT: &str = "/Library/LaunchAgents/com.getnodea.app.plist";
/// The Linux packages' XDG autostart entry.
pub const LINUX_XDG_AUTOSTART: &str = "/etc/xdg/autostart/nodea.desktop";
/// The MSI's machine-wide Run key, under HKEY_LOCAL_MACHINE, and its value.
pub const WINDOWS_RUN_KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Run";
pub const WINDOWS_RUN_VALUE: &str = "Nodea";

/// What to do with the per-user login entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Leave it as the user set it.
    Leave,
    Enable,
    Disable,
}

pub fn decide(managed: bool, machine_wide: bool) -> Action {
    match (managed, machine_wide) {
        (false, _) => Action::Leave,
        (true, true) => Action::Disable,
        (true, false) => Action::Enable,
    }
}

/// The machine-wide entry files this platform's installers write.
pub fn machine_wide_files() -> Vec<PathBuf> {
    if cfg!(target_os = "macos") {
        vec![PathBuf::from(MACOS_LAUNCH_AGENT)]
    } else if cfg!(all(unix, not(target_os = "macos"))) {
        vec![PathBuf::from(LINUX_XDG_AUTOSTART)]
    } else {
        Vec::new()
    }
}

/// Whether any of `files` exists.
pub fn any_exists(files: &[impl AsRef<Path>]) -> bool {
    files.iter().any(|f| f.as_ref().exists())
}

/// Whether an installer registered the app to start at login for every user.
pub fn machine_wide_entry() -> bool {
    any_exists(&machine_wide_files()) || windows_run_value()
}

#[cfg(windows)]
fn windows_run_value() -> bool {
    use winreg::enums::{HKEY_LOCAL_MACHINE, KEY_READ};
    winreg::RegKey::predef(HKEY_LOCAL_MACHINE)
        .open_subkey_with_flags(WINDOWS_RUN_KEY, KEY_READ)
        .and_then(|key| key.get_raw_value(WINDOWS_RUN_VALUE))
        .is_ok()
}

#[cfg(not(windows))]
fn windows_run_value() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_user_device_keeps_the_users_choice() {
        assert_eq!(decide(false, false), Action::Leave);
        assert_eq!(decide(false, true), Action::Leave);
    }

    #[test]
    fn a_managed_device_with_a_machine_wide_entry_turns_its_own_off() {
        assert_eq!(decide(true, true), Action::Disable);
    }

    #[test]
    fn a_managed_device_without_one_starts_at_login_by_itself() {
        assert_eq!(decide(true, false), Action::Enable);
    }

    #[test]
    fn a_machine_wide_entry_is_found_by_its_file() {
        let dir = tempfile::tempdir().unwrap();
        let agent = dir.path().join("LaunchAgents/com.getnodea.app.plist");
        let desktop = dir.path().join("xdg/autostart/nodea.desktop");
        let files = [agent.clone(), desktop.clone()];
        assert!(!any_exists(&files));
        assert_eq!(decide(true, any_exists(&files)), Action::Enable);

        std::fs::create_dir_all(desktop.parent().unwrap()).unwrap();
        std::fs::write(&desktop, "[Desktop Entry]\n").unwrap();
        assert!(any_exists(&files));
        assert_eq!(decide(true, any_exists(&files)), Action::Disable);
    }

    #[test]
    fn each_platform_looks_where_its_installer_writes() {
        let files = machine_wide_files();
        if cfg!(target_os = "macos") {
            assert_eq!(files, [PathBuf::from(MACOS_LAUNCH_AGENT)]);
        } else if cfg!(windows) {
            assert!(files.is_empty());
        } else {
            assert_eq!(files, [PathBuf::from(LINUX_XDG_AUTOSTART)]);
        }
    }
}
