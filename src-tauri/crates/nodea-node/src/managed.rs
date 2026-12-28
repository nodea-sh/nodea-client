//! Managed configuration: the settings an MDM or the package installer puts
//! on a machine so the node enrolls into an organization without anyone
//! signing in. Its presence (an enrollment token) switches the node into
//! managed mode; without it nothing here applies.
//!
//! Where it is read:
//!
//! - every OS: the TOML file named by `NODEA_MANAGED_CONFIG`, which replaces
//!   the platform location (for tests and tools);
//! - macOS: the managed preferences of domain `com.getnodea.app`, the
//!   machine-wide plist and the per-user one (a per-user value wins);
//! - Windows: the values under `HKLM\SOFTWARE\Policies\Nodea`;
//! - Linux: `/etc/nodea/managed.toml`.
//!
//! Plists and the registry use the key names (`EnrollmentToken`), TOML uses
//! them in snake_case (`enrollment_token`). Unknown keys are ignored; a known
//! key with a value of the wrong type is an error, never a silent default.

use std::collections::BTreeMap;
use std::fmt;
use std::io;
use std::path::{Path, PathBuf};

/// Names a TOML file that replaces the platform location on every OS.
pub const ENV_OVERRIDE: &str = "NODEA_MANAGED_CONFIG";

/// The macOS managed preferences domain (the app's bundle id).
pub const MACOS_DOMAIN: &str = "com.getnodea.app";

/// The macOS managed preferences directory.
pub const MACOS_MANAGED_PREFERENCES: &str = "/Library/Managed Preferences";

/// The Windows policy key, under HKEY_LOCAL_MACHINE.
pub const WINDOWS_POLICY_KEY: &str = r"SOFTWARE\Policies\Nodea";

/// The Linux configuration file.
pub const LINUX_CONFIG_PATH: &str = "/etc/nodea/managed.toml";

/// The managed configuration of this machine.
#[derive(Clone, PartialEq, Eq)]
pub struct ManagedConfig {
    /// The organization's enrollment token. A secret in spirit: never logged.
    pub enrollment_token: String,
    /// The user's work email, as the MDM filled it in. A label, not a proof.
    pub user_email: Option<String>,
    /// Whether the node starts sharing. Default true.
    pub sharing_default: bool,
    /// Whether the user may pause sharing. Default true.
    pub allow_pause: bool,
    /// Leave updates to the MDM. Default true.
    pub disable_self_update: bool,
}

impl fmt::Debug for ManagedConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ManagedConfig")
            .field("enrollment_token", &"<redacted>")
            .field("user_email", &self.user_email)
            .field("sharing_default", &self.sharing_default)
            .field("allow_pause", &self.allow_pause)
            .field("disable_self_update", &self.disable_self_update)
            .finish()
    }
}

/// Why the managed configuration could not be read. The messages name keys
/// and files, never values.
#[derive(Debug)]
pub enum ManagedConfigError {
    /// A configuration file or key exists but could not be read.
    Io { location: String, source: io::Error },
    /// A configuration file is not valid TOML or plist.
    Malformed { location: String, message: String },
    /// A known key holds a value of the wrong type.
    WrongType {
        key: &'static str,
        expected: &'static str,
        found: &'static str,
    },
    /// The enrollment token is present but empty.
    EmptyEnrollmentToken,
}

impl fmt::Display for ManagedConfigError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io { location, source } => {
                write!(f, "managed configuration {location}: {source}")
            }
            Self::Malformed { location, message } => {
                write!(
                    f,
                    "managed configuration {location} is malformed: {message}"
                )
            }
            Self::WrongType {
                key,
                expected,
                found,
            } => write!(
                f,
                "managed configuration key {key} must be {expected}, found {found}"
            ),
            Self::EmptyEnrollmentToken => {
                write!(f, "managed configuration key EnrollmentToken is empty")
            }
        }
    }
}

impl std::error::Error for ManagedConfigError {}

/// A value as a source holds it, before it is checked against the key's type.
#[derive(Debug, Clone, PartialEq)]
enum Raw {
    Str(String),
    Bool(bool),
    Int(i64),
    /// Anything else (a date, an array, a dictionary, binary data): the name
    /// of its type, for the error.
    Other(&'static str),
}

impl Raw {
    fn type_name(&self) -> &'static str {
        match self {
            Raw::Str(_) => "a string",
            Raw::Bool(_) => "a boolean",
            Raw::Int(_) => "an integer",
            Raw::Other(name) => name,
        }
    }
}

/// The keys, as plists and the registry name them, with the TOML name.
const KEYS: [(&str, &str); 6] = [
    ("EnrollmentToken", "enrollment_token"),
    ("UserEmail", "user_email"),
    ("SharingDefault", "sharing_default"),
    ("AllowPause", "allow_pause"),
    ("DisableSelfUpdate", "disable_self_update"),
    ("MemoryCeilingPercent", "memory_ceiling_percent"),
];

/// Booleans the registry stores as DWORDs.
#[cfg(windows)]
const BOOL_KEYS: [&str; 3] = ["SharingDefault", "AllowPause", "DisableSelfUpdate"];

type Values = BTreeMap<&'static str, Raw>;

/// The configuration that applies: the file `explicit` names (a command-line
/// flag), else the file `NODEA_MANAGED_CONFIG` names, else this platform's
/// location. `Ok(None)` when there is none, or it has no enrollment token.
pub fn load(explicit: Option<&Path>) -> Result<Option<ManagedConfig>, ManagedConfigError> {
    if let Some(path) = explicit {
        return read_override(path);
    }
    if let Some(path) = std::env::var_os(ENV_OVERRIDE).filter(|p| !p.is_empty()) {
        return read_override(Path::new(&path));
    }
    load_platform()
}

/// An override file must exist: naming a file that is not there is a mistake
/// worth reporting, not a reason to fall back to unmanaged mode.
fn read_override(path: &Path) -> Result<Option<ManagedConfig>, ManagedConfigError> {
    match read_toml(path)? {
        Some(config) => Ok(Some(config)),
        None if !path.exists() => Err(ManagedConfigError::Io {
            location: path.display().to_string(),
            source: io::Error::from(io::ErrorKind::NotFound),
        }),
        None => Ok(None),
    }
}

#[cfg(target_os = "macos")]
fn load_platform() -> Result<Option<ManagedConfig>, ManagedConfigError> {
    let user = std::env::var("USER").ok().filter(|u| !u.is_empty());
    let (machine, per_user) = macos_paths(Path::new(MACOS_MANAGED_PREFERENCES), user.as_deref());
    read_macos(&machine, per_user.as_deref())
}

#[cfg(windows)]
fn load_platform() -> Result<Option<ManagedConfig>, ManagedConfigError> {
    windows::read_registry(winreg::enums::HKEY_LOCAL_MACHINE, WINDOWS_POLICY_KEY)
}

#[cfg(not(any(target_os = "macos", windows)))]
fn load_platform() -> Result<Option<ManagedConfig>, ManagedConfigError> {
    read_toml(Path::new(LINUX_CONFIG_PATH))
}

/// The machine-wide and per-user managed preferences plists under `base`
/// (normally `/Library/Managed Preferences`).
pub fn macos_paths(base: &Path, user: Option<&str>) -> (PathBuf, Option<PathBuf>) {
    let file = format!("{MACOS_DOMAIN}.plist");
    (
        base.join(&file),
        user.map(|user| base.join(user).join(&file)),
    )
}

/// The managed preferences in the plists at `machine` and `per_user`, either
/// of which may be missing. A key set in both takes the per-user value.
pub fn read_macos(
    machine: &Path,
    per_user: Option<&Path>,
) -> Result<Option<ManagedConfig>, ManagedConfigError> {
    let mut values = read_plist(machine)?.unwrap_or_default();
    if let Some(per_user) = per_user {
        if let Some(user_values) = read_plist(per_user)? {
            values.extend(user_values);
        }
    }
    from_values(values)
}

/// The TOML file at `path` (snake_case keys), or `Ok(None)` when there is no
/// such file.
pub fn read_toml(path: &Path) -> Result<Option<ManagedConfig>, ManagedConfigError> {
    let location = path.display().to_string();
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(ManagedConfigError::Io { location, source }),
    };
    parse_toml(&text, &location)
}

fn parse_toml(text: &str, location: &str) -> Result<Option<ManagedConfig>, ManagedConfigError> {
    let table: toml::Table = toml::from_str(text).map_err(|e| ManagedConfigError::Malformed {
        location: location.to_string(),
        // The parser's message can quote the offending line, which may hold
        // the token: keep only its position.
        message: e
            .span()
            .map(|s| format!("at byte {}", s.start))
            .unwrap_or_else(|| "invalid TOML".to_string()),
    })?;
    let mut values = Values::new();
    for (key, toml_key) in KEYS {
        let Some(value) = table.get(toml_key) else {
            continue;
        };
        let raw = match value {
            toml::Value::String(s) => Raw::Str(s.clone()),
            toml::Value::Boolean(b) => Raw::Bool(*b),
            toml::Value::Integer(i) => Raw::Int(*i),
            toml::Value::Float(_) => Raw::Other("a float"),
            toml::Value::Datetime(_) => Raw::Other("a date"),
            toml::Value::Array(_) => Raw::Other("an array"),
            toml::Value::Table(_) => Raw::Other("a table"),
        };
        values.insert(key, raw);
    }
    from_values(values)
}

fn read_plist(path: &Path) -> Result<Option<Values>, ManagedConfigError> {
    let location = path.display().to_string();
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
        Err(source) => return Err(ManagedConfigError::Io { location, source }),
    };
    let value = plist::Value::from_reader(io::Cursor::new(bytes)).map_err(|_| {
        ManagedConfigError::Malformed {
            location: location.clone(),
            message: "not a property list".to_string(),
        }
    })?;
    let Some(dict) = value.into_dictionary() else {
        return Err(ManagedConfigError::Malformed {
            location,
            message: "the top level is not a dictionary".to_string(),
        });
    };
    let mut values = Values::new();
    for (key, _) in KEYS {
        let Some(value) = dict.get(key) else {
            continue;
        };
        let raw = match value {
            plist::Value::String(s) => Raw::Str(s.clone()),
            plist::Value::Boolean(b) => Raw::Bool(*b),
            plist::Value::Integer(i) => match i.as_signed() {
                Some(i) => Raw::Int(i),
                None => Raw::Other("an integer out of range"),
            },
            plist::Value::Real(_) => Raw::Other("a real"),
            plist::Value::Date(_) => Raw::Other("a date"),
            plist::Value::Data(_) => Raw::Other("data"),
            plist::Value::Array(_) => Raw::Other("an array"),
            plist::Value::Dictionary(_) => Raw::Other("a dictionary"),
            _ => Raw::Other("an unsupported plist value"),
        };
        values.insert(key, raw);
    }
    Ok(Some(values))
}

#[cfg(windows)]
mod windows {
    use super::{from_values, ManagedConfig, ManagedConfigError, Raw, Values, BOOL_KEYS, KEYS};
    use winreg::enums::RegType;
    use winreg::types::FromRegValue;
    use winreg::{RegKey, HKEY};

    /// The policy values under `root\path`: strings (REG_SZ, REG_EXPAND_SZ)
    /// and DWORDs, a boolean being a DWORD of 0 or 1. `Ok(None)` when the
    /// key does not exist.
    pub fn read_registry(
        root: HKEY,
        path: &str,
    ) -> Result<Option<ManagedConfig>, ManagedConfigError> {
        let location = format!(r"registry key {path}");
        let key = match RegKey::predef(root).open_subkey(path) {
            Ok(key) => key,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(source) => return Err(ManagedConfigError::Io { location, source }),
        };
        let mut values = Values::new();
        for (key_name, _) in KEYS {
            let value = match key.get_raw_value(key_name) {
                Ok(value) => value,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(source) => {
                    return Err(ManagedConfigError::Io {
                        location: location.clone(),
                        source,
                    })
                }
            };
            let raw = match value.vtype {
                RegType::REG_SZ | RegType::REG_EXPAND_SZ => match String::from_reg_value(&value) {
                    Ok(s) => Raw::Str(s),
                    Err(_) => Raw::Other("an unreadable string"),
                },
                RegType::REG_DWORD => match u32::from_reg_value(&value) {
                    Ok(n) if BOOL_KEYS.contains(&key_name) && n <= 1 => Raw::Bool(n == 1),
                    Ok(n) => Raw::Int(i64::from(n)),
                    Err(_) => Raw::Other("an unreadable DWORD"),
                },
                _ => Raw::Other("an unsupported registry type"),
            };
            values.insert(key_name, raw);
        }
        from_values(values)
    }
}

#[cfg(windows)]
pub use windows::read_registry;

/// Checks each key's type. No enrollment token means no managed mode.
fn from_values(values: Values) -> Result<Option<ManagedConfig>, ManagedConfigError> {
    fn string(values: &Values, key: &'static str) -> Result<Option<String>, ManagedConfigError> {
        match values.get(key) {
            None => Ok(None),
            Some(Raw::Str(s)) => Ok(Some(s.trim().to_string())),
            Some(other) => Err(ManagedConfigError::WrongType {
                key,
                expected: "a string",
                found: other.type_name(),
            }),
        }
    }
    fn boolean(values: &Values, key: &'static str) -> Result<bool, ManagedConfigError> {
        match values.get(key) {
            None => Ok(true),
            Some(Raw::Bool(b)) => Ok(*b),
            Some(other) => Err(ManagedConfigError::WrongType {
                key,
                expected: "a boolean",
                found: other.type_name(),
            }),
        }
    }

    let enrollment_token = string(&values, "EnrollmentToken")?;
    let user_email = string(&values, "UserEmail")?.filter(|e| !e.is_empty());
    let sharing_default = boolean(&values, "SharingDefault")?;
    let allow_pause = boolean(&values, "AllowPause")?;
    let disable_self_update = boolean(&values, "DisableSelfUpdate")?;
    // Reserved: checked, not used.
    match values.get("MemoryCeilingPercent") {
        None | Some(Raw::Int(_)) => {}
        Some(other) => {
            return Err(ManagedConfigError::WrongType {
                key: "MemoryCeilingPercent",
                expected: "an integer",
                found: other.type_name(),
            })
        }
    }
    let Some(enrollment_token) = enrollment_token else {
        return Ok(None);
    };
    if enrollment_token.is_empty() {
        return Err(ManagedConfigError::EmptyEnrollmentToken);
    }
    Ok(Some(ManagedConfig {
        enrollment_token,
        user_email,
        sharing_default,
        allow_pause,
        disable_self_update,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOKEN: &str = "nde_test_token_value";

    fn plist_xml(entries: &str) -> String {
        format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
{entries}
</dict>
</plist>
"#
        )
    }

    fn write(dir: &Path, name: &str, contents: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(&path, contents).unwrap();
        path
    }

    #[test]
    fn toml_with_every_key() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(
            dir.path(),
            "managed.toml",
            &format!(
                r#"
enrollment_token = "{TOKEN}"
user_email = "ana@example.com"
sharing_default = false
allow_pause = false
disable_self_update = false
memory_ceiling_percent = 70
"#
            ),
        );
        let config = read_toml(&path).unwrap().unwrap();
        assert_eq!(
            config,
            ManagedConfig {
                enrollment_token: TOKEN.into(),
                user_email: Some("ana@example.com".into()),
                sharing_default: false,
                allow_pause: false,
                disable_self_update: false,
            }
        );
    }

    #[test]
    fn toml_with_only_the_token_takes_the_defaults() {
        let config = parse_toml(&format!("enrollment_token = \"{TOKEN}\""), "t")
            .unwrap()
            .unwrap();
        assert_eq!(config.enrollment_token, TOKEN);
        assert_eq!(config.user_email, None);
        assert!(config.sharing_default);
        assert!(config.allow_pause);
        assert!(config.disable_self_update);
    }

    #[test]
    fn unknown_keys_are_ignored() {
        let text =
            format!("enrollment_token = \"{TOKEN}\"\nfuture_key = [1, 2]\n[section]\nx = 1\n");
        assert!(parse_toml(&text, "t").unwrap().is_some());
        // Plist and registry names are not TOML names.
        assert!(parse_toml("EnrollmentToken = \"x\"", "t")
            .unwrap()
            .is_none());
    }

    #[test]
    fn no_token_is_no_managed_mode() {
        assert!(parse_toml("user_email = \"ana@example.com\"", "t")
            .unwrap()
            .is_none());
        assert!(parse_toml("", "t").unwrap().is_none());
    }

    #[test]
    fn an_empty_token_is_an_error() {
        assert!(matches!(
            parse_toml("enrollment_token = \"  \"", "t"),
            Err(ManagedConfigError::EmptyEnrollmentToken)
        ));
    }

    #[test]
    fn an_empty_email_is_no_email() {
        let text = format!("enrollment_token = \"{TOKEN}\"\nuser_email = \"\"");
        assert_eq!(parse_toml(&text, "t").unwrap().unwrap().user_email, None);
    }

    #[test]
    fn a_wrongly_typed_value_is_a_type_error() {
        let cases = [
            ("enrollment_token = 5", "EnrollmentToken", "an integer"),
            (
                "enrollment_token = \"x\"\nuser_email = true",
                "UserEmail",
                "a boolean",
            ),
            (
                "enrollment_token = \"x\"\nsharing_default = \"yes\"",
                "SharingDefault",
                "a string",
            ),
            (
                "enrollment_token = \"x\"\nallow_pause = 1",
                "AllowPause",
                "an integer",
            ),
            (
                "enrollment_token = \"x\"\ndisable_self_update = []",
                "DisableSelfUpdate",
                "an array",
            ),
            (
                "enrollment_token = \"x\"\nmemory_ceiling_percent = 50.5",
                "MemoryCeilingPercent",
                "a float",
            ),
        ];
        for (text, want_key, want_found) in cases {
            match parse_toml(text, "t") {
                Err(ManagedConfigError::WrongType { key, found, .. }) => {
                    assert_eq!((key, found), (want_key, want_found), "{text}")
                }
                other => panic!("{text}: {other:?}"),
            }
        }
    }

    #[test]
    fn malformed_toml_does_not_quote_the_file() {
        let err = parse_toml(&format!("enrollment_token = \"{TOKEN}"), "f").unwrap_err();
        assert!(matches!(err, ManagedConfigError::Malformed { .. }));
        assert!(!err.to_string().contains(TOKEN));
        assert!(!format!("{err:?}").contains(TOKEN));
    }

    #[test]
    fn a_missing_toml_file_is_none() {
        let dir = tempfile::tempdir().unwrap();
        assert!(read_toml(&dir.path().join("absent.toml"))
            .unwrap()
            .is_none());
    }

    #[test]
    fn an_explicit_file_that_is_missing_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let err = load(Some(&dir.path().join("absent.toml"))).unwrap_err();
        assert!(matches!(err, ManagedConfigError::Io { .. }));
    }

    #[test]
    fn an_explicit_file_is_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = write(
            dir.path(),
            "m.toml",
            &format!("enrollment_token = \"{TOKEN}\""),
        );
        assert_eq!(load(Some(&path)).unwrap().unwrap().enrollment_token, TOKEN);
    }

    #[test]
    fn plist_with_every_key() {
        let dir = tempfile::tempdir().unwrap();
        let (machine, _) = macos_paths(dir.path(), None);
        std::fs::write(
            &machine,
            plist_xml(&format!(
                "<key>EnrollmentToken</key><string>{TOKEN}</string>
<key>UserEmail</key><string>ana@example.com</string>
<key>SharingDefault</key><false/>
<key>AllowPause</key><false/>
<key>DisableSelfUpdate</key><false/>
<key>MemoryCeilingPercent</key><integer>70</integer>
<key>SomethingElse</key><array/>"
            )),
        )
        .unwrap();
        let config = read_macos(&machine, None).unwrap().unwrap();
        assert_eq!(
            config,
            ManagedConfig {
                enrollment_token: TOKEN.into(),
                user_email: Some("ana@example.com".into()),
                sharing_default: false,
                allow_pause: false,
                disable_self_update: false,
            }
        );
    }

    #[test]
    fn the_per_user_plist_wins_key_by_key() {
        let dir = tempfile::tempdir().unwrap();
        let (machine, per_user) = macos_paths(dir.path(), Some("ana"));
        let per_user = per_user.unwrap();
        assert_eq!(
            per_user,
            dir.path().join("ana").join("com.getnodea.app.plist")
        );
        std::fs::write(
            &machine,
            plist_xml(&format!(
                "<key>EnrollmentToken</key><string>{TOKEN}</string>
<key>UserEmail</key><string>machine@example.com</string>
<key>AllowPause</key><false/>"
            )),
        )
        .unwrap();
        std::fs::create_dir_all(per_user.parent().unwrap()).unwrap();
        std::fs::write(
            &per_user,
            plist_xml("<key>UserEmail</key><string>ana@example.com</string>"),
        )
        .unwrap();
        let config = read_macos(&machine, Some(&per_user)).unwrap().unwrap();
        assert_eq!(config.enrollment_token, TOKEN);
        assert_eq!(config.user_email.as_deref(), Some("ana@example.com"));
        assert!(!config.allow_pause, "a machine value the user file lacks");
    }

    #[test]
    fn the_per_user_plist_alone_is_enough() {
        let dir = tempfile::tempdir().unwrap();
        let (machine, per_user) = macos_paths(dir.path(), Some("ana"));
        let per_user = per_user.unwrap();
        std::fs::create_dir_all(per_user.parent().unwrap()).unwrap();
        std::fs::write(
            &per_user,
            plist_xml(&format!(
                "<key>EnrollmentToken</key><string>{TOKEN}</string>"
            )),
        )
        .unwrap();
        assert!(read_macos(&machine, Some(&per_user)).unwrap().is_some());
    }

    #[test]
    fn no_plists_is_no_managed_mode() {
        let dir = tempfile::tempdir().unwrap();
        let (machine, per_user) = macos_paths(dir.path(), Some("ana"));
        assert!(read_macos(&machine, per_user.as_deref()).unwrap().is_none());
    }

    #[test]
    fn a_binary_plist_is_read() {
        let dir = tempfile::tempdir().unwrap();
        let (machine, _) = macos_paths(dir.path(), None);
        let mut dict = plist::Dictionary::new();
        dict.insert("EnrollmentToken".into(), TOKEN.into());
        dict.insert("SharingDefault".into(), false.into());
        plist::Value::Dictionary(dict)
            .to_file_binary(&machine)
            .unwrap();
        let config = read_macos(&machine, None).unwrap().unwrap();
        assert!(!config.sharing_default);
    }

    #[test]
    fn a_wrongly_typed_plist_value_is_a_type_error() {
        let dir = tempfile::tempdir().unwrap();
        let (machine, _) = macos_paths(dir.path(), None);
        std::fs::write(
            &machine,
            plist_xml(&format!(
                "<key>EnrollmentToken</key><string>{TOKEN}</string>
<key>SharingDefault</key><string>true</string>"
            )),
        )
        .unwrap();
        match read_macos(&machine, None) {
            Err(ManagedConfigError::WrongType {
                key: "SharingDefault",
                found: "a string",
                ..
            }) => {}
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_plist_that_is_not_a_dictionary_is_malformed() {
        let dir = tempfile::tempdir().unwrap();
        let (machine, _) = macos_paths(dir.path(), None);
        std::fs::write(
            &machine,
            plist_xml("").replace("<dict>\n\n</dict>", "<string>x</string>"),
        )
        .unwrap();
        assert!(matches!(
            read_macos(&machine, None),
            Err(ManagedConfigError::Malformed { .. })
        ));
        std::fs::write(&machine, "garbage").unwrap();
        assert!(matches!(
            read_macos(&machine, None),
            Err(ManagedConfigError::Malformed { .. })
        ));
    }

    #[test]
    fn registry_style_values_map_dwords_to_booleans() {
        // What the Windows reader produces: DWORD 0/1 for booleans, other
        // DWORDs as integers.
        let mut values = Values::new();
        values.insert("EnrollmentToken", Raw::Str(TOKEN.into()));
        values.insert("AllowPause", Raw::Bool(false));
        values.insert("MemoryCeilingPercent", Raw::Int(70));
        let config = from_values(values.clone()).unwrap().unwrap();
        assert!(!config.allow_pause);
        values.insert("SharingDefault", Raw::Int(2));
        assert!(matches!(
            from_values(values),
            Err(ManagedConfigError::WrongType {
                key: "SharingDefault",
                ..
            })
        ));
    }

    #[test]
    fn debug_redacts_the_token() {
        let config = parse_toml(&format!("enrollment_token = \"{TOKEN}\""), "t")
            .unwrap()
            .unwrap();
        let shown = format!("{config:?}");
        assert!(!shown.contains(TOKEN));
        assert!(shown.contains("redacted"));
    }

    #[cfg(windows)]
    #[test]
    fn the_registry_reader_reads_strings_and_dwords() {
        use winreg::enums::HKEY_CURRENT_USER;
        let path = format!(r"Software\NodeaManagedConfigTest{}", std::process::id());
        let (key, _) = winreg::RegKey::predef(HKEY_CURRENT_USER)
            .create_subkey(&path)
            .unwrap();
        key.set_value("EnrollmentToken", &TOKEN.to_string())
            .unwrap();
        key.set_value("AllowPause", &0u32).unwrap();
        key.set_value("MemoryCeilingPercent", &70u32).unwrap();
        let config = read_registry(HKEY_CURRENT_USER, &path).unwrap().unwrap();
        winreg::RegKey::predef(HKEY_CURRENT_USER)
            .delete_subkey_all(&path)
            .unwrap();
        assert_eq!(config.enrollment_token, TOKEN);
        assert!(!config.allow_pause);
        assert!(config.sharing_default);
        assert!(read_registry(HKEY_CURRENT_USER, &path).unwrap().is_none());
    }
}
