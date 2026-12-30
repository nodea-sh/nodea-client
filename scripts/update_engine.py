#!/usr/bin/env python3
"""Move our engine changes to a new official llama.cpp release.

    scripts/update_engine.py check   --work DIR [--version v1.3.0]
    scripts/update_engine.py replay  --work DIR --version v1.3.0
    scripts/update_engine.py test    --work DIR
    scripts/update_engine.py push    --work DIR [--expect HEADS]

`check` prints the newest stable release (vX.Y.Z) that contains the official
revision we are on, or nothing. `replay` puts our commits on that release,
points the bindings at the result and edits the pins in this checkout; with
`--version master` it only tries our commits on official master. `test` builds
and tests both repos. `push` publishes the branches and tags to our two forks.

.github/workflows/engine-update.yml runs these every day. By hand, run them in
order with the same --work directory, then open a pull request with the edited
pins.

`check`, `replay` and `push` only run git, never code from the release. `push`
is the only one that needs credentials.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CARGO_TOML = Path("src-tauri/Cargo.toml")
CARGO_LOCK = Path("src-tauri/Cargo.lock")
SUBMODULE = "llama-cpp-sys-4/llama.cpp"

OFFICIAL = os.environ.get("ENGINE_OFFICIAL_URL", "https://github.com/ggml-org/llama.cpp")
ENGINE = os.environ.get("ENGINE_FORK_URL", "https://github.com/nodea-sh/llama.cpp")
BINDINGS = os.environ.get("BINDINGS_FORK_URL", "https://github.com/nodea-sh/llama-cpp-rs")
# Where `push` writes. The workflow sets SSH addresses, each with its own key.
ENGINE_PUSH = os.environ.get("ENGINE_PUSH_URL", ENGINE)
BINDINGS_PUSH = os.environ.get("BINDINGS_PUSH_URL", BINDINGS)

STABLE = re.compile(r"v\d+\.\d+\.\d+")
PIN = re.compile(r'(llama-cpp-(?:sys-)?4 = \{ git = "[^"]+", tag = ")([^"]+)(" \})')
IDENTITY = {
    f"GIT_{who}_{what}": value
    for who in ("AUTHOR", "COMMITTER")
    for what, value in (("NAME", "nodea-engine-update"), ("EMAIL", "engine-update@users.noreply.github.com"))
}


class UpdateError(Exception):
    pass


def git(repo: Path, *args: str, check: bool = True, env: dict | None = None) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True, text=True, env={**os.environ, **IDENTITY, **(env or {})},
    )
    if check and done.returncode != 0:
        raise UpdateError(f"git {args[0]} failed: {done.stderr.strip()[-500:]}")
    return done.stdout.strip()


def is_ancestor(repo: Path, old: str, new: str) -> bool:
    done = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", old, new], capture_output=True)
    return done.returncode == 0


def output(**values: str) -> None:
    """Prints the values, and hands them to the next jobs when Actions runs this."""
    for key, value in values.items():
        line = f"{key}={' '.join(value.split())}"
        print(line)
        if path := os.environ.get("GITHUB_OUTPUT"):
            with open(path, "a") as f:
                f.write(line + "\n")


class Sources:
    """Clones of both repos, and what this checkout pins."""

    def __init__(self, work: Path, root: Path):
        self.engine = work / "engine"
        self.bindings = work / "bindings"
        work.mkdir(parents=True, exist_ok=True)
        for url, path in ((OFFICIAL, self.engine), (BINDINGS, self.bindings)):
            if not path.exists():
                git(work, "clone", "-q", "--no-checkout", url, str(path))
        git(self.engine, "fetch", "-q", ENGINE, "refs/tags/nodea-*:refs/tags/nodea-*")

        pins = {m[2] for m in PIN.finditer((root / CARGO_TOML).read_text())}
        if len(pins) != 1:
            raise UpdateError(f"expected one bindings tag in {CARGO_TOML}, found {sorted(pins)}")
        self.bindings_tag = pins.pop()
        self.ours = git(self.bindings, "ls-tree", self.bindings_tag, SUBMODULE).split()[2]
        self.base = git(self.engine, "merge-base", self.ours, "origin/master")

    def has_base(self, tag: str) -> bool:
        return is_ancestor(self.engine, self.base, f"refs/tags/{tag}^{{commit}}")

    def newest_release(self) -> str | None:
        releases = [t for t in git(self.engine, "tag", "--list", "v*").split() if STABLE.fullmatch(t)]
        releases.sort(key=lambda t: [int(n) for n in t[1:].split(".")], reverse=True)
        for tag in releases:
            if self.has_base(tag) and git(self.engine, "rev-parse", f"{tag}^{{commit}}") != self.base:
                return tag
        return None


def tag_head(repo: Path, version: str) -> str:
    """Tags HEAD nodea-<version>-<n>, or finds the tag an earlier run gave the same commit."""
    if done := git(repo, "tag", "--points-at", "HEAD", "--list", f"nodea-{version}-*").split():
        return done[-1]
    taken = [int(t.rsplit("-", 1)[1]) for t in git(repo, "tag", "--list", f"nodea-{version}-*").split()]
    tag = f"nodea-{version}-{max(taken, default=0) + 1}"
    git(repo, "tag", tag)
    return tag


def replay_engine(src: Sources, version: str) -> str:
    """Puts our commits on `version` and returns the new head."""
    target = "origin/master" if version == "master" else f"refs/tags/{version}^{{commit}}"
    git(src.engine, "checkout", "-q", "-f", "-B", f"nodea/{version}", src.ours)
    # a fixed date gives the same commits in every job
    date = git(src.engine, "log", "-1", "--format=%cI", target)
    try:
        # leaves out a commit that the release already has
        git(src.engine, "rebase", "-q", "--onto", target, src.base, env={"GIT_COMMITTER_DATE": date})
    except UpdateError as err:
        files = git(src.engine, "diff", "--name-only", "--diff-filter=U").split()
        subject = git(src.engine, "log", "-1", "--format=%s", "REBASE_HEAD", check=False)
        git(src.engine, "rebase", "--abort", check=False)
        if not files:
            raise
        raise UpdateError(f"'{subject}' conflicts with {version} in: {', '.join(files)}") from err
    return git(src.engine, "rev-parse", "HEAD")


def replay_bindings(src: Sources, version: str, engine_head: str, engine_tag: str) -> str:
    """Points the bindings at the new engine and returns the new tag."""
    crate = src.bindings_tag.removeprefix("nodea-").rsplit("-", 1)[0]
    # a branch per engine version: an update that was never merged does not stop the next one
    git(src.bindings, "checkout", "-q", "-f", "-B", f"nodea/{crate}-{version}", src.bindings_tag)
    git(src.bindings, "update-index", "--cacheinfo", f"160000,{engine_head},{SUBMODULE}")
    date = git(src.engine, "log", "-1", "--format=%cI", engine_head)
    git(src.bindings, "commit", "-q", "-m", f"sys: move llama.cpp to {engine_tag}",
        env={"GIT_AUTHOR_DATE": date, "GIT_COMMITTER_DATE": date})
    return tag_head(src.bindings, crate)


def edit_pins(root: Path, tag: str, commit: str) -> None:
    toml = root / CARGO_TOML
    toml.write_text(PIN.sub(rf"\g<1>{tag}\g<3>", toml.read_text()))
    lock = root / CARGO_LOCK
    text, count = re.subn(r"(llama-cpp-rs\?tag=)[^#\"]+#[0-9a-f]{40}", rf"\g<1>{tag}#{commit}", lock.read_text())
    if count != 2:
        raise UpdateError(f"expected two bindings entries in {CARGO_LOCK}, found {count}")
    lock.write_text(text)


def cmd_check(args: argparse.Namespace) -> None:
    src = Sources(args.work, args.root)
    if args.version:
        if not STABLE.fullmatch(args.version):
            raise UpdateError(f"'{args.version}' is not a stable release (vX.Y.Z)")
        if not src.has_base(args.version):
            raise UpdateError(f"{args.version} does not exist, or does not contain the revision we are on")
    output(version=args.version or src.newest_release() or "")


def cmd_replay(args: argparse.Namespace) -> None:
    src = Sources(args.work, args.root)
    head = replay_engine(src, args.version)
    if args.version == "master":
        print("our commits apply on official master")
        return
    tag = tag_head(src.engine, args.version)
    bindings_tag = replay_bindings(src, args.version, head, tag)
    bindings_head = git(src.bindings, "rev-parse", "HEAD")
    edit_pins(args.root, bindings_tag, bindings_head)
    count = git(src.engine, "rev-list", "--count", f"{src.base}..refs/tags/{args.version}")
    output(heads=f"{head},{bindings_head}", engine_tag=tag, bindings_tag=bindings_tag, commits=count, base=src.base[:9])


def run(step: str, cwd: Path, *cmd: str) -> None:
    print(f"::group::{step}", flush=True)
    code = subprocess.run(cmd, cwd=cwd).returncode
    print("::endgroup::", flush=True)
    if code != 0:
        raise UpdateError(f"{step} failed")


def failed_models(log: str) -> str:
    """The models that no longer split, from the layer-range test's output."""
    found = re.findall(r"^FAIL\s+(?:.*/)?([^/\s]+)\.gguf: (.*)$", log, re.M)
    return "; ".join(f"{model} ({reason})" for model, reason in found) or "no model named"


def cmd_test(args: argparse.Namespace) -> None:
    engine, bindings = args.work / "engine", args.work / "bindings"
    jobs = str(os.cpu_count() or 4)
    run("engine configure", engine, "cmake", "-B", "build", "-DCMAKE_BUILD_TYPE=Release", "-DGGML_NATIVE=OFF")
    run("engine build", engine, "cmake", "--build", "build", "-j", jobs)
    try:
        run("layer-range test", engine, "ctest", "--test-dir", "build", "-R", "layer-range", "--output-on-failure")
    except UpdateError as err:
        log = engine / "build/Testing/Temporary/LastTest.log"
        raise UpdateError(f"{err}: {failed_models(log.read_text())}") from err
    run("official tests", engine, "ctest", "--test-dir", "build", "-L", "main", "--output-on-failure", "--timeout", "900")

    # generated models the list does not name: a new architecture that splits can be added to it
    supported = set((engine / "tests/test-layer-range.txt").read_text().split())
    new = []
    for model in sorted((engine / "build/tests/test-models-layer-range").glob("*.gguf")):
        if model.stem not in supported:
            done = subprocess.run([engine / "build/bin/test-layer-range", model], capture_output=True)
            if done.returncode == 0:
                new.append(model.stem)

    submodule = bindings / SUBMODULE
    if not (submodule / "CMakeLists.txt").exists():
        git(bindings, "clone", "-q", "--shared", str(engine), str(submodule))
    try:
        run("bindings tests", bindings, "cargo", "test", "-p", "llama-cpp-4", "--lib")
    except UpdateError as err:
        raise UpdateError(f"{err}: if they no longer compile, move our fork to a newer crate, or fix the call") from err

    args.report.write_text(
        f"- Layer-range test: {len(supported)} model configurations pass at every cut.\n"
        "- The engine's own CPU tests and the bindings tests pass.\n"
        f"- Configurations that also split but are not in the list yet: {', '.join(new) or 'none'}.\n"
    )
    print(args.report.read_text())


def cmd_push(args: argparse.Namespace) -> None:
    engine, bindings = args.work / "engine", args.work / "bindings"
    heads = ",".join(git(repo, "rev-parse", "HEAD") for repo in (engine, bindings))
    if args.expect and heads != args.expect:
        raise UpdateError(f"the commits are {heads}, but {args.expect} were tested")
    for repo, url in ((engine, ENGINE_PUSH), (bindings, BINDINGS_PUSH)):
        branch = git(repo, "symbolic-ref", "--short", "HEAD")
        tag = git(repo, "tag", "--points-at", "HEAD", "--list", "nodea-*").split()[-1]
        git(repo, "push", "--atomic", url, f"refs/heads/{branch}", f"refs/tags/{tag}")
        print(f"pushed {branch} and {tag}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, func in (("check", cmd_check), ("replay", cmd_replay), ("test", cmd_test), ("push", cmd_push)):
        sub = commands.add_parser(name)
        sub.set_defaults(func=func)
        sub.add_argument("--work", type=Path, required=True, help="directory for the two clones")
        if name in ("check", "replay"):
            sub.add_argument("--version", required=name == "replay")
        if name == "test":
            sub.add_argument("--report", type=Path, default=Path("engine-update-report.md"))
        if name == "push":
            sub.add_argument("--expect", help="the commits that were tested, as `heads` from replay")
    args = parser.parse_args()
    args.work = args.work.resolve()
    try:
        args.func(args)
    except UpdateError as err:
        output(error=str(err))
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
