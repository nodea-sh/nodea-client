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
        .env_remove("NODEA_MANAGED_CONFIG")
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
    assert!(
        first.contains("url: http://127.0.0.1:4891/openai/v1"),
        "{first}"
    );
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

// The unattended password sign-in (NODEA_EMAIL and friends).

fn run_with_env(env: &[(&str, &str)]) -> (bool, String) {
    let dir = tempfile::tempdir().unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_nodea-node"));
    cmd.args(["--backend", "http://127.0.0.1:9", "--device-id", "dev-x"])
        .arg("--data-dir")
        .arg(dir.path())
        .arg("--cache-dir")
        .arg(dir.path().join("cache"))
        .env_remove("NODEA_ACCESS_TOKEN")
        .env_remove("NODEA_MANAGED_CONFIG");
    for var in [
        "NODEA_EMAIL",
        "NODEA_PASSWORD",
        "NODEA_SUPABASE_URL",
        "NODEA_SUPABASE_ANON_KEY",
    ] {
        cmd.env_remove(var);
    }
    let out = cmd.envs(env.iter().copied()).output().unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
fn without_a_token_or_a_password_it_says_what_is_needed() {
    let (ok, stderr) = run_with_env(&[]);
    assert!(!ok);
    assert!(stderr.contains("NODEA_EMAIL/NODEA_PASSWORD"), "{stderr}");
}

#[test]
fn a_partial_password_sign_in_names_what_is_missing() {
    let (ok, stderr) = run_with_env(&[
        ("NODEA_EMAIL", "demo+maya@nodea.ai"),
        ("NODEA_PASSWORD", "x"),
    ]);
    assert!(!ok);
    assert!(
        stderr.contains("NODEA_SUPABASE_URL, NODEA_SUPABASE_ANON_KEY"),
        "{stderr}"
    );
}

#[test]
fn a_refused_password_sign_in_exits_instead_of_retrying() {
    // A token endpoint that refuses every grant.
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        use std::io::{Read, Write};
        for stream in listener.incoming() {
            let mut s = stream.unwrap();
            let mut buf = [0u8; 4096];
            let _ = s.read(&mut buf);
            let body = r#"{"error":"invalid_grant"}"#;
            let _ = write!(
                s,
                "HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    let (ok, stderr) = run_with_env(&[
        ("NODEA_EMAIL", "demo+maya@nodea.ai"),
        ("NODEA_PASSWORD", "wrong"),
        ("NODEA_SUPABASE_URL", &url),
        ("NODEA_SUPABASE_ANON_KEY", "anon"),
    ]);
    assert!(!ok);
    assert!(stderr.contains("sign-in refused"), "{stderr}");
}

// Managed mode: the enrollment token from a managed configuration.

/// An HTTP server answering each path with a fixed status and JSON body.
fn device_api(answers: &[(&'static str, u16, &'static str)]) -> String {
    use std::io::{BufRead, BufReader, Read, Write};
    let answers: Vec<_> = answers.to_vec();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let mut s = stream.unwrap();
            let mut reader = BufReader::new(s.try_clone().unwrap());
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            let path = line.split_whitespace().nth(1).unwrap_or("").to_string();
            let mut length = 0;
            loop {
                let mut header = String::new();
                reader.read_line(&mut header).unwrap();
                if header.trim().is_empty() {
                    break;
                }
                if let Some(v) = header.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = v.trim().parse().unwrap();
                }
            }
            let mut body = vec![0; length];
            reader.read_exact(&mut body).unwrap();
            let (status, body) = answers
                .iter()
                .find(|(p, _, _)| *p == path)
                .map(|(_, s, b)| (*s, *b))
                .unwrap_or((404, "{}"));
            let _ = write!(
                s,
                "HTTP/1.1 {status} X\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len()
            );
        }
    });
    url
}

const DEVICE: &str = "7b0c0000-0000-4000-8000-0000000000aa";

fn managed(dir: &std::path::Path, args: &[&str], api: Option<&str>) -> (bool, String, String) {
    let config = dir.join("managed.toml");
    std::fs::write(
        &config,
        "enrollment_token = \"nde_cli_test_token\"\nuser_email = \"ana@example.com\"\n",
    )
    .unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_nodea-node"));
    cmd.args(["--device-id", DEVICE, "--managed-config"])
        .arg(&config)
        .arg("--data-dir")
        .arg(dir)
        .args(args)
        .env_remove("NODEA_ACCESS_TOKEN")
        .env_remove("NODEA_MANAGED_CONFIG")
        .env_remove("NODEA_API_URL");
    if let Some(api) = api {
        cmd.args(["--api-url", api]);
    }
    let out = cmd.output().unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

const PENDING: &str = r#"{"device_id":"7b0c0000-0000-4000-8000-0000000000aa","org_id":"o","org_name":"Acme","status":"pending"}"#;
const ACTIVE: &str = r#"{"device_id":"7b0c0000-0000-4000-8000-0000000000aa","org_id":"o","org_name":"Acme","status":"active"}"#;
const REVOKED: &str = r#"{"error":"device_revoked"}"#;

#[test]
fn enroll_prints_the_status_and_exits_zero_when_pending() {
    let dir = tempfile::tempdir().unwrap();
    let api = device_api(&[("/device/v1/enroll", 202, PENDING)]);
    let (ok, stdout, stderr) = managed(dir.path(), &["--enroll"], Some(&api));
    assert!(ok, "{stderr}");
    assert!(stdout.contains("enrolled in Acme"), "{stdout}");
    assert!(stdout.contains("pending"), "{stdout}");
    assert!(!stdout.contains("nde_cli_test_token") && !stderr.contains("nde_cli_test_token"));
    let state = std::fs::read_to_string(dir.path().join("enrollment.json")).unwrap();
    assert!(state.contains("\"pending\""), "{state}");
}

#[test]
fn enroll_refused_exits_non_zero() {
    let dir = tempfile::tempdir().unwrap();
    let api = device_api(&[(
        "/device/v1/enroll",
        401,
        r#"{"error":"invalid_enrollment_token"}"#,
    )]);
    let (ok, _, stderr) = managed(dir.path(), &["--enroll"], Some(&api));
    assert!(!ok);
    assert!(stderr.contains("invalid_enrollment_token"), "{stderr}");
}

#[test]
fn a_managed_configuration_needs_the_api_url() {
    let dir = tempfile::tempdir().unwrap();
    let (ok, _, stderr) = managed(dir.path(), &["--enroll"], None);
    assert!(!ok);
    assert!(stderr.contains("--api-url"), "{stderr}");
}

#[test]
fn a_missing_managed_configuration_file_is_an_error() {
    let dir = tempfile::tempdir().unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nodea-node"))
        .args(["--enroll", "--managed-config"])
        .arg(dir.path().join("absent.toml"))
        .arg("--data-dir")
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("absent.toml"));
}

#[test]
fn a_revoked_managed_node_deletes_its_key_and_enrollment_and_exits() {
    let dir = tempfile::tempdir().unwrap();
    let api = device_api(&[
        ("/device/v1/enroll", 201, ACTIVE),
        ("/device/v1/token", 403, REVOKED),
    ]);
    let cache = dir.path().join("cache");
    let (ok, stdout, stderr) = managed(
        dir.path(),
        &[
            "--backend",
            "http://127.0.0.1:9",
            "--mdns",
            "off",
            "--cache-dir",
            cache.to_str().unwrap(),
        ],
        Some(&api),
    );
    assert!(!ok);
    assert!(stdout.contains("managed: enrolling"), "{stdout}");
    assert!(stdout.contains("managed: revoked"), "{stdout}");
    assert!(stderr.contains("removed from its organization"), "{stderr}");
    assert!(!dir.path().join("device_key").exists());
    assert!(!dir.path().join("enrollment.json").exists());
}

#[test]
fn a_token_wins_over_the_managed_configuration() {
    // With --token the managed configuration is not even read: a broken one
    // changes nothing.
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("broken.toml");
    std::fs::write(&config, "enrollment_token = 3").unwrap();
    let out = Command::new(env!("CARGO_BIN_EXE_nodea-node"))
        .args(["--managed-config"])
        .arg(&config)
        .args(["--p2p-test-no-clock-offset", "--token", "t"])
        .args(["--backend", "http://127.0.0.1:9"])
        .arg("--data-dir")
        .arg(dir.path())
        .output()
        .unwrap();
    assert!(!out.status.success());
    // It got past the configuration to the next check.
    assert!(String::from_utf8_lossy(&out.stderr).contains("needs --p2p-test"));
}
