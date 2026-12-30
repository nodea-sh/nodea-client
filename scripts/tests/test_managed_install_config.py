"""The packages for managed deployment: the MSI's managed-install fragment
(hidden properties, policy values written only when set and kept across
upgrades, a Run value only on a managed device), and the login entries the
macOS and Linux packages install, which the app looks for
(src-tauri/src/login_launch.rs)."""

import json
import plistlib
import xml.etree.ElementTree as ET
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
TAURI = REPO / "src-tauri"
WIX = "{http://schemas.microsoft.com/wix/2006/wi}"
FRAGMENT = "./windows/fragments/managed-install.wxs"


def conf() -> dict:
    return json.loads((TAURI / "tauri.conf.json").read_text())


def fragment() -> ET.Element:
    return ET.parse(TAURI / FRAGMENT).getroot()


def components() -> dict:
    return {c.get("Id"): c for c in fragment().iter(f"{WIX}Component")}


def test_the_msi_includes_the_managed_install_fragment() -> None:
    wix = conf()["bundle"]["windows"]["wix"]
    assert FRAGMENT in wix["fragmentPaths"]
    groups = {g.get("Id") for g in fragment().iter(f"{WIX}ComponentGroup")}
    assert wix["componentGroupRefs"] == ["NodeaManagedInstall"]
    assert "NodeaManagedInstall" in groups


def test_the_token_and_email_are_hidden_secure_properties() -> None:
    props = {p.get("Id"): p for p in fragment().iter(f"{WIX}Property")}
    for name in ["ENROLLMENT_TOKEN", "USER_EMAIL", "NODEA_EXISTING_TOKEN"]:
        assert props[name].get("Hidden") == "yes"
        assert props[name].get("Secure") == "yes"
        # No default: a value is only ever what the installer was given.
        assert props[name].get("Value") is None


def test_policy_values_are_written_only_when_set_and_never_logged() -> None:
    actions = {a.get("Id"): a for a in fragment().iter(f"{WIX}CustomAction")}
    sequence = {c.get("Action"): c.text for c in fragment().iter(f"{WIX}Custom")}
    for action, name, prop in [
        ("NodeaWriteEnrollmentToken", "EnrollmentToken", "ENROLLMENT_TOKEN"),
        ("NodeaWriteUserEmail", "UserEmail", "USER_EMAIL"),
    ]:
        a = actions[action]
        # As the system, with the command (which holds the value) kept out
        # of the log.
        assert a.get("Execute") == "deferred"
        assert a.get("Impersonate") == "no"
        assert a.get("HideTarget") == "yes"
        command = a.get("ExeCommand")
        assert r'add "HKLM\SOFTWARE\Policies\Nodea"' in command
        assert f'/v {name} /t REG_SZ /d "[{prop}]"' in command
        assert command.endswith("/reg:64")
        assert sequence[action] == f'{prop} AND NOT REMOVE~="ALL"'
    # The installer logs every value the Registry table writes.
    for value in fragment().iter(f"{WIX}RegistryValue"):
        assert "Policies" not in value.get("Key")


def test_the_run_value_is_machine_wide_and_only_on_a_managed_device() -> None:
    c = components()["NodeaMachineRun"]
    assert c.findtext(f"{WIX}Condition") == "ENROLLMENT_TOKEN OR NODEA_EXISTING_TOKEN"
    assert c.get("Permanent") is None
    [value] = c.iter(f"{WIX}RegistryValue")
    assert value.get("Root") == "HKLM"
    assert value.get("Key") == r"Software\Microsoft\Windows\CurrentVersion\Run"
    assert value.get("Name") == "Nodea"
    assert value.get("Value") == '"[INSTALLDIR]Nodea.exe" --autostart'


def test_the_msi_embeds_the_webview2_bootstrapper() -> None:
    assert conf()["bundle"]["windows"]["webviewInstallMode"] == {"type": "embedBootstrapper"}


def test_the_macos_launch_agent_starts_the_app_hidden_at_login() -> None:
    agent = plistlib.loads((REPO / "packaging/macos/com.getnodea.app.plist").read_bytes())
    assert agent["ProgramArguments"] == ["/Applications/Nodea.app/Contents/MacOS/Nodea", "--autostart"]
    assert agent["RunAtLoad"] is True


def test_the_sample_profile_sets_every_key_and_the_login_item_rule() -> None:
    profile = plistlib.loads((REPO / "packaging/macos/nodea-managed.sample.mobileconfig").read_bytes())
    payloads = {p["PayloadType"]: p for p in profile["PayloadContent"]}
    settings = payloads[conf()["identifier"]]
    for key in ["EnrollmentToken", "UserEmail", "SharingDefault", "AllowPause", "DisableSelfUpdate"]:
        assert key in settings
    rules = payloads["com.apple.servicemanagement"]["Rules"]
    assert {"RuleType": "Label", "RuleValue": "com.getnodea.app"} in [
        {k: r[k] for k in ("RuleType", "RuleValue")} for r in rules
    ]


def test_the_linux_packages_install_the_autostart_entry() -> None:
    linux = conf()["bundle"]["linux"]
    for kind in ["deb", "rpm"]:
        source = linux[kind]["files"]["/etc/xdg/autostart/nodea.desktop"]
        entry = (TAURI / source).read_text()
        assert f"Exec=/usr/bin/{conf()['mainBinaryName']} --autostart" in entry.splitlines()


def test_the_paths_match_what_the_app_looks_for() -> None:
    source = (TAURI / "src/login_launch.rs").read_text()
    assert '"/Library/LaunchAgents/com.getnodea.app.plist"' in source
    assert '"/etc/xdg/autostart/nodea.desktop"' in source
    assert 'WINDOWS_RUN_VALUE: &str = "Nodea"' in source
