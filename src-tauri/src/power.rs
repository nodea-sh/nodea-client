// Settings › Only while plugged in: sharing pauses when a laptop goes on
// battery and resumes when it is plugged back in. Only the pauses this module
// made are undone - a pause the user chose stays. The preference, and whether
// the current pause is ours, outlive a restart in `power.json`.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

const CONFIG_FILE: &str = "power.json";

#[derive(serde::Serialize, serde::Deserialize, Default, Clone, Copy, Debug, PartialEq, Eq)]
struct Config {
    plugged_in_only: bool,
    /// Sharing is paused because of the battery, so plugging in resumes it.
    paused_for_battery: bool,
}

/// What Settings, the Status page and the tray popover show.
#[derive(serde::Serialize, Clone, Copy, Debug, PartialEq, Eq)]
pub struct PowerView {
    /// False on a desktop: the setting has nothing to act on.
    pub has_battery: bool,
    pub on_battery: bool,
    pub plugged_in_only: bool,
    pub paused_for_battery: bool,
}

/// What the power watcher does after a reading.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    None,
    Pause,
    Resume,
}

/// Decides on a power change. `entered_battery` is true only on the reading
/// where the device went from power to battery (or the setting was just
/// turned on while on battery): a user who resumes sharing on battery
/// afterwards is not paused again.
pub fn decide(
    plugged_in_only: bool,
    on_battery: bool,
    entered_battery: bool,
    paused_for_battery: bool,
    sharing: bool,
) -> Action {
    if paused_for_battery && (!on_battery || !plugged_in_only) {
        return Action::Resume;
    }
    if plugged_in_only && on_battery && entered_battery && sharing && !paused_for_battery {
        return Action::Pause;
    }
    Action::None
}

/// Whether the device runs on battery: `None` when it has none (or the OS
/// gave no reading), so a desktop never pauses.
pub fn read_on_battery() -> Option<bool> {
    let manager = starship_battery::Manager::new().ok()?;
    let mut found = false;
    let mut discharging = false;
    for battery in manager.batteries().ok()?.flatten() {
        found = true;
        if battery.state() == starship_battery::State::Discharging {
            discharging = true;
        }
    }
    found.then_some(discharging)
}

pub struct PowerSettings {
    dir: PathBuf,
    config: Mutex<Config>,
}

impl PowerSettings {
    pub fn new(dir: &Path) -> Self {
        let config = std::fs::read(dir.join(CONFIG_FILE))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        Self {
            dir: dir.to_path_buf(),
            config: Mutex::new(config),
        }
    }

    pub fn plugged_in_only(&self) -> bool {
        self.config.lock().unwrap().plugged_in_only
    }

    pub fn paused_for_battery(&self) -> bool {
        self.config.lock().unwrap().paused_for_battery
    }

    pub fn set_plugged_in_only(&self, on: bool) -> Result<(), String> {
        self.update(|c| c.plugged_in_only = on)
    }

    pub fn set_paused_for_battery(&self, paused: bool) -> Result<(), String> {
        self.update(|c| c.paused_for_battery = paused)
    }

    pub fn view(&self, on_battery: Option<bool>) -> PowerView {
        let config = *self.config.lock().unwrap();
        PowerView {
            has_battery: on_battery.is_some(),
            on_battery: on_battery.unwrap_or(false),
            plugged_in_only: config.plugged_in_only,
            paused_for_battery: config.paused_for_battery,
        }
    }

    fn update(&self, change: impl FnOnce(&mut Config)) -> Result<(), String> {
        let mut config = self.config.lock().unwrap();
        let mut next = *config;
        change(&mut next);
        if next == *config {
            return Ok(());
        }
        let json = serde_json::to_vec(&next).map_err(|e| e.to_string())?;
        std::fs::write(self.dir.join(CONFIG_FILE), json).map_err(|e| e.to_string())?;
        *config = next;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn going_on_battery_pauses_sharing_when_the_setting_is_on() {
        assert_eq!(decide(true, true, true, false, true), Action::Pause);
    }

    #[test]
    fn going_on_battery_changes_nothing_when_the_setting_is_off() {
        assert_eq!(decide(false, true, true, false, true), Action::None);
    }

    #[test]
    fn a_device_that_was_not_sharing_is_left_alone() {
        assert_eq!(decide(true, true, true, false, false), Action::None);
    }

    #[test]
    fn staying_on_battery_does_not_pause_again_after_the_user_resumed() {
        assert_eq!(decide(true, true, false, false, true), Action::None);
    }

    #[test]
    fn plugging_in_resumes_only_a_pause_made_for_the_battery() {
        assert_eq!(decide(true, false, false, true, false), Action::Resume);
        assert_eq!(decide(true, false, false, false, false), Action::None);
    }

    #[test]
    fn turning_the_setting_off_on_battery_resumes_its_pause() {
        assert_eq!(decide(false, true, false, true, false), Action::Resume);
    }

    #[test]
    fn settings_survive_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let settings = PowerSettings::new(dir.path());
        assert!(!settings.plugged_in_only());
        settings.set_plugged_in_only(true).unwrap();
        settings.set_paused_for_battery(true).unwrap();

        let reopened = PowerSettings::new(dir.path());
        assert!(reopened.plugged_in_only());
        assert!(reopened.paused_for_battery());
    }

    #[test]
    fn a_desktop_reports_no_battery() {
        let dir = tempfile::tempdir().unwrap();
        let view = PowerSettings::new(dir.path()).view(None);
        assert!(!view.has_battery);
        assert!(!view.on_battery);
    }
}
