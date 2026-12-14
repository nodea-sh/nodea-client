# nodea-p2p

The P2P shared base (nodea `docs/p2p-shared-base.md`, revision 3.2): the
device key, authenticated QUIC links between devices of one organization,
sealed mDNS discovery and the prober. Projects (pool links, later ones) build
on `PeerLinks` and nothing below it.

**The `PeerLinks` API below is frozen as of base step B2.** A change to a
signature or to a behaviour described here needs a base spec revision first.

## The API

```rust
let links = PeerLinks::start(Config::new(device_id), Arc::new(device_key))?;

// Serving: register a handler, then allow named peers.
links.on_stream("my-purpose/1", PurposeLimits { max_frame: 16 << 20 }, handler);
let guard: AllowGuard = links.allow_peer(AllowEntry { /* key, device id, purpose, context */ });

// Dialing: candidates come from the backend or a project message.
links.add_candidates(peer, CandidateSource::Project, addrs, peer_spki_sha256);
let mut s: OpenedStream = links.open_stream(peer, "my-purpose/1", context).await?;
s.write_frame(&bytes).await?;
let reply = s.read_frame().await?;

let _warm: WarmGuard = links.keep_warm(peer, "pool:<pool_id>");
```

| Item | Contract |
|---|---|
| `PeerLinks::start(Config, Arc<DeviceKey>)` | Binds the UDP endpoint. TLS 1.3 only, ALPN `nodea-p2p/1`, 0-RTT refused, both sides present their device key. |
| `on_stream(purpose, PurposeLimits, impl StreamHandler)` | One handler per purpose. `StreamHandler::check(Option<&AllowEntry>, &StreamHeader)` runs before any purpose frame and returns a §5.2 code to refuse; `serve` gets a `PeerStream`. |
| `allow_peer(AllowEntry) -> AllowGuard` | An entry names the peer's key pin, its device id, the purpose and `context_match` (opaque bytes; project 1 encodes pool id, position, from-device and request id). Dropping the guard (or `withdraw()`) resets that entry's open streams with `withdrawn` (16) and closes the connection if nothing else holds it. |
| `add_candidates(peer, CandidateSource, addrs, pin)` / `retain_candidates` | Sources rank Backend > Project > Lease > Mdns; a dial pins the key of the first source present. mDNS pins are used only for `probe/1`. `Lease` (revision 3.3) holds route lease targets (project 2), apart from `Project` so neither clears the other's. |
| `open_stream(peer, purpose, context) -> Result<OpenedStream, LinkError>` | Dials or reuses one connection per peer (the lower device id keeps the dial when both dial). Returns after `StreamAccept{ok}`; a refusal is `LinkError::Refused { code, .. }`. |
| `OpenedStream` / `PeerStream` | Length-prefixed frames. `read_frame` returns `Ok(None)` at the end of the stream; a frame above the purpose's `max_frame` resets with `frame_too_large` (6). `reset(code)` on the serving side. |
| `keep_warm(peer, holder) -> WarmGuard` | Keeps the connection open past the 30 s idle reaper until dropped. |
| `link_state`, `subscribe`, `connected_peers`, `connection_info`, `os_denied` | What the node reports to the backend (`PeerLinkReport`) and shows the user. |
| `set_discovery_key`, `suspend` / `resume`, `shutdown` | Driven by nodea-node from the backend session: no key turns probes off; 60 s without the backend suspends (every entry dropped, every connection closed). |

Limits (`Config::new` defaults): 16 MiB purpose frames, 16 KiB headers, 32 MiB
per-stream and 64 MiB per-connection receive windows, a 256 MiB receive
memory cap (new streams beyond it are refused `overloaded`), 16 connections,
64 streams per connection, 10 handshakes per second per source.

### B3: PKI (appendix A, revision 3.2)

Additive and inert until `set_trust` is called; nothing above changes for a
device without B3 trust, and project 1 uses none of it.

| Item | Contract |
|---|---|
| `set_trust(Option<pki::Trust>)` / `trust()` | Our CA certificate, the trusted roots (two during a rotation), the grant keys by `kid` and the corrected clock (`pki::Clock`, from `DeviceCert.server_time_ms`). New connections present the CA certificate (same key, so pins still match). |
| Verifier path 2 | A dialer whose pin does not match still accepts the peer if its certificate chains to a trusted root, names our org and is for the device dialed, unless the pin came from mDNS: a pair found only by mDNS must match the announced key. The acceptor verifies the peer's certificate the same way when it has trust. Validity uses the corrected clock. |
| `open_stream_with_grant(peer, purpose, context, grant)` | Carries a COSE grant in `StreamHeader.grant`. A stream with no matching entry is accepted on a grant if the opener holds a valid, unrevoked certificate for the device id it claims and the grant is for its org, the opener, us and this purpose now (≤ 600 s). Otherwise `grant_invalid` (2). The peer checks the certificate it saw at the handshake, so a connection made before both ends had one (or whose certificates expired) is closed and dialed again when nothing runs on it. |
| `StreamHandler::check_grant(&Grant, &StreamHeader)` | Scope check for a grant stream. The default refuses (`grant_invalid`), so purposes that don't opt in never accept grants. `PeerStream.grant` and `PeerStream.peer_cert` say what a stream was accepted on. |
| `set_revocations(serials)` | The org's whole list (`PeerRevocations`). Connections to a revoked certificate close at once with `revoked` (19); new ones are refused. |
| `go_offline()` / `resume()` | The backend gone 60 s with trust: every allow entry dropped and every connection without a valid certificate closed, as `suspend` does for path 1. Certified connections stay until the peer's certificate expires, and grant streams are reset at their grant's `exp`. `suspend` still closes everything (P2P turned off). |
| `take_seen_certificates()` / `certified_connections()` | Peer certificates seen since the last call, each once, for `CertificateReport`; and how many live connections are on path 2. |
| `testing` (feature) | A CA with the backend's certificate profile and a grant signer, for tests here and in nodea-node. Never in a release build. |

### Deviation from the spec's sketch

`open_stream` returns `OpenedStream` (a send/recv pair that also holds the
connection open while it lives), not a bare bidirectional stream, and
`StreamHandler::check` takes `Option<&AllowEntry>` (None for `probe/1`, which
is authorised by the org proof instead). Both are recorded in the spec's
Revision 3.1 note.

## Test-only `echo/1`

`echo::Echo` writes every frame back. Only `nodea-node --p2p-test` registers
it, and the backend sends allow entries for it only when `P2P_TEST_PURPOSES=1`
(refused in production). The desktop app never registers it.

## Tests

- `tests/link.rs`: links over real QUIC on loopback (pins, allow entries,
  refusal codes, withdrawal, keep_warm, frame limits, memory cap, duplicate
  connections, suspension, 0-RTT, handshake rate, identity binding).
- `tests/probe.rs`: the prober and org proofs.
- `tests/b3.rs`: B3 over real QUIC (grants, path 2, stale pins, revocation
  within a second, offline mode, seen certificates). `src/pki.rs` and
  `src/grant.rs` unit tests include the backend's golden vector
  (`tests/fixtures/b3_golden.json`, from nodea
  `backend/tests/fixtures/make_b3_golden.py`).
- `tests/throughput.rs` (ignored): 64 × 16 MiB frames over loopback.
  `cargo test -p nodea-p2p --release --test throughput -- --ignored --nocapture`.
  On an Apple M3 Pro (11 cores, 18 GiB), release build: about 2.0 Gbit/s,
  67 ms per frame.

## Security notes

- Every connection is mutually pinned: the dialer pins the SPKI SHA-256 it
  got from the backend or a project; the acceptor admits only keys named by a
  live allow entry, or a valid org proof for `probe/1`.
- A connection speaks for one device id for its life; a header naming another
  is refused.
- B3: a grant is accepted only from a peer on path 2 whose certificate names
  the grant's `from`; a pinned key with a grant is refused. Grants can't be
  revoked before `exp`, so they stay short. The corrected clock adds the
  larger of the monotonic and the wall-clock time since the backend's
  `server_time_ms`, so neither rolling the wall clock back nor a sleep (which
  stops the monotonic clock) can make it run behind and revive a grant or a
  certificate.
- Logs carry device ids, purposes, codes and key-hash prefixes (§13), never
  keys, proofs, announcement contents or allow-entry contexts.
- The discovery key lives in memory only; the device key is in the OS key
  store where there is one (`keystore::DeviceKey::key_storage`).
