# Protobuf sync

`protos/service.proto` defines the gRPC contract between this desktop app and
the Nodea backend. The backend lives in a separate, private repository (the backend repo), and that
repository is the **source of truth**: it generates the Python stubs from the same
file.

The copy in this repo is vendored. `src-tauri/crates/nodea-proto/build.rs` compiles it with
[`protoc-bin-vendored`](https://crates.io/crates/protoc-bin-vendored), so a bare
`git clone && cargo build` needs no `protoc` on the system.

## Changing the contract

Change it in the backend repo first, then copy the file here and commit it. That is
the whole procedure:

```bash
cp <backend-repo>/protos/service.proto protos/service.proto
git commit -m "Sync service.proto from the backend repo" protos/service.proto
```

Deliberately manual. A proto change usually needs matching work on both sides,
and there is no way to land that atomically across two repositories, so the
copy is a decision someone makes rather than something that happens.

## Drift detection

Both repos pin the SHA-256 of `protos/service.proto`: here in
`src-tauri/crates/nodea-proto/tests/proto_sync.rs`, in the backend repo in its
proto stub test. Each repo's own test suite fails as soon as its copy no longer
matches the pin, so an edit on one side alone cannot pass CI. A contract change
therefore updates the file and the pin in both repos together. The check needs
no access to the private backend repo, so fork PRs run it too.

## Why the package is still `ai4all.v1`

The proto package (`ai4all.v1`) and service (`AI4AllService`) predate the
rename to Nodea. They are part of the wire protocol - the gRPC method paths are
built from them - so renaming them would break every deployed client and
server at once. They stay until a versioned `v2` of the contract is worth the
migration.
