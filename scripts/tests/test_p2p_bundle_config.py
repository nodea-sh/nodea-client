"""The desktop bundle declares what direct device links need from the OS
(p2p shared base §11): macOS local-network permission and Bonjour service,
and a Windows firewall rule for UDP on private and domain networks only."""

import json
import plistlib
import xml.etree.ElementTree as ET
from pathlib import Path

TAURI = Path(__file__).resolve().parents[2] / "src-tauri"
WIX = "{http://schemas.microsoft.com/wix/2006/wi}"


def test_macos_asks_for_local_network_and_declares_the_service() -> None:
    plist = plistlib.loads((TAURI / "Info.plist").read_bytes())
    assert plist["NSLocalNetworkUsageDescription"].strip()
    assert plist["NSBonjourServices"] == ["_nodea._udp"]


def test_the_msi_includes_the_firewall_fragment() -> None:
    wix = json.loads((TAURI / "tauri.conf.json").read_text())["bundle"]["windows"]["wix"]
    assert "./windows/fragments/p2p-firewall.wxs" in wix["fragmentPaths"]
    components = {
        c.get("Id")
        for fragment in wix["fragmentPaths"]
        for c in ET.parse(TAURI / fragment).getroot().iter(f"{WIX}Component")
    }
    assert set(wix["componentRefs"]) <= components
    assert "NodeaP2PFirewall" in components


def test_the_firewall_rule_is_udp_private_domain_and_scoped_to_the_app() -> None:
    root = ET.parse(TAURI / "windows/fragments/p2p-firewall.wxs").getroot()
    actions = {a.get("Id"): a.get("ExeCommand") for a in root.iter(f"{WIX}CustomAction")}
    add = actions["NodeaP2PFirewallAdd"]
    assert "protocol=UDP" in add
    assert "profile=private,domain" in add
    assert "public" not in add
    assert 'program="[INSTALLDIR]Nodea.exe"' in add
    conf = json.loads((TAURI / "tauri.conf.json").read_text())
    assert conf["mainBinaryName"] == "Nodea"
    assert "delete rule" in actions["NodeaP2PFirewallRemove"]
