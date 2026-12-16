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

// The Local API flags (P2P project 2 §4.7).

/// Killed and waited for however the test ends.
struct Reaped(std::process::Child);

impl Drop for Reaped {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

fn show_local_token(dir: &std::path::Path, extra: &[&str]) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_nodea-node"))
        .arg("--show-local-token")
        .arg("--data-dir")
        .arg(dir)
        .args(extra)
        .env_remove("NODEA_ACCESS_TOKEN")
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn show_local_token_prints_the_url_and_a_lasting_token_and_exits() {
    let dir = tempfile::tempdir().unwrap();
    let first = show_local_token(dir.path(), &["--local-endpoint-port", "4891"]);
    assert!(first.contains("url: http://127.0.0.1:4891/v1"), "{first}");
    let token = first
        .lines()
        .find_map(|l| l.strip_prefix("token: "))
        .unwrap()
        .to_string();
    assert!(token.starts_with("nodea_local_"), "{token}");
    let again = show_local_token(dir.path(), &[]);
    assert!(again.contains(&format!("token: {token}")), "{again}");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(dir.path().join("local_token"))
            .unwrap()
            .permissions()
            .mode();
        assert_eq!(mode & 0o077, 0, "{mode:o}");
    }
}

#[test]
fn the_local_endpoint_port_must_be_a_port() {
    let (ok, stderr) = run(&["--local-endpoint-port", "70000"]);
    assert!(!ok);
    assert!(stderr.contains("--local-endpoint-port"), "{stderr}");
}

#[tokio::test]
async fn a_node_with_the_local_endpoint_answers_on_loopback() {
    use std::io::{BufRead, BufReader};
    let dir = tempfile::tempdir().unwrap();
    let token = show_local_token(dir.path(), &[]);
    let token = token
        .lines()
        .find_map(|l| l.strip_prefix("token: "))
        .unwrap();
    let mut node = Command::new(env!("CARGO_BIN_EXE_nodea-node"))
        // Nothing listens on port 9: the node keeps retrying, with no
        // backend and no route.
        .args(["--backend", "http://127.0.0.1:9", "--device-id", "dev-x"])
        .args([
            "--token",
            "t",
            "--mdns",
            "off",
            "--local-endpoint-port",
            "0",
        ])
        .arg("--data-dir")
        .arg(dir.path())
        .arg("--cache-dir")
        .arg(dir.path().join("cache"))
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map(Reaped)
        .unwrap();
    let stdout = BufReader::new(node.0.stdout.take().unwrap());
    let mut url = None;
    for line in stdout.lines() {
        let line = line.unwrap();
        assert!(!line.contains(token), "the token was printed: {line}");
        if let Some(rest) = line.strip_prefix("local API on ") {
            url = Some(rest.split_whitespace().next().unwrap().to_string());
            break;
        }
    }
    let url = format!("{}/chat/completions", url.expect("the local API line"));
    let body = serde_json::json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
    let client = reqwest::Client::new();
    let refused = client.post(&url).json(&body).send().await.unwrap();
    let with_token = client
        .post(&url)
        .bearer_auth(token)
        .json(&body)
        .send()
        .await
        .unwrap();
    drop(node);
    assert_eq!(refused.status(), 401);
    assert_eq!(with_token.status(), 503);
    let error: serde_json::Value = with_token.json().await.unwrap();
    assert_eq!(error["error"]["code"], "no_route");
}
