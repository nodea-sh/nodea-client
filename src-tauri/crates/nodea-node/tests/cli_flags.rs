//! Test-only P2P flags (p2p shared base Revision 3.1, §12): `nodea-node`
//! refuses the announce overrides unless started with `--p2p-test`.

use std::process::Command;

fn run(args: &[&str]) -> (bool, String) {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nodea-node"))
        .args(["--backend", "http://127.0.0.1:9", "--device-id", "dev-x"])
        .arg("--data-dir")
        .arg(dir.path())
        .args(args)
        .env_remove("NODEA_ACCESS_TOKEN")
        .output()
        .unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn announce_overrides_need_the_test_flag() {
    for flags in [
        &["--p2p-test-announce-fake-key"][..],
        &["--p2p-test-announce-as", "dev-y"][..],
    ] {
        let (ok, stderr) = run(flags);
        assert!(!ok, "{flags:?} accepted");
        assert!(stderr.contains("need --p2p-test"), "{flags:?}: {stderr}");
    }
}

#[test]
fn the_clock_offset_switch_needs_the_test_flag() {
    let (ok, stderr) = run(&["--p2p-test-no-clock-offset"]);
    assert!(!ok);
    assert!(stderr.contains("needs --p2p-test"), "{stderr}");
}
