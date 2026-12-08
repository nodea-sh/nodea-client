# CLAUDE.md

Guidance for working in `nodea-client` — the standalone Nodea desktop app
(Tauri + React frontend in `src/`, Rust backend in `src-tauri/`). Merge with
any user-level instructions.

## Incremental flow and testing

- Write unit tests for new code where applicable.
- Cover happy paths with integration tests where applicable.
- Ask clarifying questions before jumping into implementation.
- Work in incremental, independently shippable steps.

## Authentication

The frontend always passes authentication tokens via headers (see
`src/lib/api.ts`).

## Testing before commit

Run the tests for the code you touched before committing, and distinguish what
you ran locally from what CI runs:

- **Rust (`src-tauri/`)** — `make test-rust` (or `cargo test`). CI runs this in
  the `rust` job of `.github/workflows/ci.yml`.
- **Frontend (`src/`)** — the frontend end-to-end suite is Playwright
  (`npm test`, specs in `tests/`, `testDir: ./tests`). CI runs this in the
  `e2e` job. The `frontend` job type-checks and builds (`tsc && vite build`).
- When a change spans both surfaces (e.g. a Rust command the frontend calls),
  run both — a type-check pass does not prove the runtime wiring works.

Other CI jobs in `ci.yml`: `scripts` (pytest over `scripts/tests/`),
`licenses`, `fmt`, and `clippy`. A suite CI does not run is decorative — if you
add one, wire it into `ci.yml` in the same PR.

## P2P network e2e (in nodea): run it for node changes

nodea's `.github/workflows/p2p-e2e.yml` builds the `nodea-node` image from this
repo (`src-tauri/crates/nodea-node/Dockerfile`) and runs real nodes on LANs
behind NAT routers against a real backend: one node serving a whole model, and
two-node pools on one LAN and across two, checking replies, the relay and each
node's layer range. Nothing in this repo's CI runs it, and nodea's runs use this
repo's `main`, so a change here is only covered if you start a run on it.

When you open a PR, or push to one, that changes any of the following:

- `src-tauri/crates/nodea-node/` (the node, its binary, its Dockerfile);
- `src-tauri/crates/nodea-inference/` (loading, cutting and running parts) or
  `src-tauri/crates/nodea-proto/`, `protos/service.proto`;
- `src-tauri/Cargo.toml` or `Cargo.lock` where it changes what the node builds
  (the llama.cpp fork pin, tonic, tokio), or `.dockerignore`;
- anything for the P2P projects (direct links, discovery, peer grants);

then, after `git push`, start the workflow on the exact commit you pushed:

    sha=$(git rev-parse HEAD)
    gh workflow run p2p-e2e.yml --repo nodea-sh/nodea --ref main -f nodea_client_ref="$sha"
    gh run list --repo nodea-sh/nodea --workflow p2p-e2e.yml --event workflow_dispatch \
      --user "$(gh api user -q .login)" --limit 1   # the run you started, and its URL

`--ref` is the nodea branch that runs the tests: use `main`, or the nodea branch
of a change that spans both repos. Put the run's URL in the PR, and before
calling the PR ready, wait for the run (`gh run watch <id> --repo
nodea-sh/nodea --exit-status`) and report its result like any other check.
Start a new run on each later push that touches these paths.

Not for changes only to the app: `src/` (the frontend), `src-tauri/src/` (the
Tauri shell: windows, tray, auth, updater), `crates/nodea-usage/`. When unsure,
run it: it costs only CI minutes.

## Inference (llama.cpp)

All model logic is in `src-tauri/crates/nodea-inference` (no Tauri, no
`.env.local`); the app's `ModelManager` only wraps it. The proto contract it
must keep is encoded in its contract suite (`tests/contract_*.rs`, checked by
`support::assert_invariants`).

- **Iterate without the app.** `make fetch-test-models` (pinned GGUFs, about
  1.5 GB), then `make test-inference` for the contract suite, or
  `make infer MODEL=tools REQ=crates/nodea-inference/examples/requests/tools-weather.json`
  to see the exact `GeneratedText` messages (`ARGS=--show-prompt` shows the
  rendered template and grammar). CI runs the suite in the `inference` job.
- **Every new behaviour needs a contract test** in
  `crates/nodea-inference/tests/contract_*.rs` that calls
  `support::assert_invariants`, and a new capability needs a row in
  `support::CAPABILITY_TESTS`.
- **`llama-cpp-4` is pinned exactly** (`=0.11.0`) because its API breaks between
  minor versions. Bump it deliberately, behind the contract suite, together
  with `llama-cpp-sys-4`. Never enable its `prebuilt` (downloads binaries at
  build time) or `native` (bakes the build CPU into the binary) features.
- **Templates and tool calls are llama.cpp's** (`llama_cpp_4::chat`). Do not
  parse model-specific markers in our code.
- **GPU backends:** macOS always builds Metal (shaders embedded in the binary);
  Windows and Linux release builds pass `--features vulkan`. Dev and CI builds
  elsewhere are CPU only. A real GPU run (Metal, Vulkan on NVIDIA, AMD and
  Intel, and the no-GPU fallback) has to be checked by hand on a release
  build: `cargo test` cannot cover it.

## No extra documentation by default

Generate only what was asked. Do not create README, docs, or explanation files
unless explicitly requested.
