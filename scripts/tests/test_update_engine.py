"""Tests for scripts/update_engine.py, on small local copies of the repos.

A wrong answer here either adopts a release that drops commits we already
have, or publishes something other than what was tested.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from update_engine import failed_models

SCRIPT = Path(__file__).resolve().parents[1] / "update_engine.py"
SUBMODULE = "llama-cpp-sys-4/llama.cpp"
ENV = {
    "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.com",
    "GIT_CONFIG_GLOBAL": os.devnull,
}


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True, env={**os.environ, **ENV})
    return done.stdout.strip()


def commit(repo: Path, file: str, text: str) -> str:
    (repo / file).write_text(text)
    git(repo, "add", file)
    git(repo, "commit", "-q", "-m", f"edit {file}")
    return git(repo, "rev-parse", "HEAD")


class World:
    """An official repo, our two forks and a client checkout that pins them."""

    def __init__(self, tmp: Path):
        self.tmp = tmp
        self.official, self.engine, self.bindings = tmp / "official", tmp / "engine.git", tmp / "bindings.git"
        self.client = tmp / "client"
        git(tmp, "init", "-q", "-b", "master", str(self.official))
        commit(self.official, "model.cpp", "one\n")
        git(self.official, "tag", "v1.0.0")
        self.base = commit(self.official, "model.cpp", "one\ntwo\n")

        fork = tmp / "fork"
        git(tmp, "clone", "-q", str(self.official), str(fork))
        self.ours = commit(fork, "model.cpp", "one\ntwo, with ranges\n")
        git(fork, "tag", "nodea-b1-1")
        git(tmp, "clone", "-q", "--bare", str(fork), str(self.engine))

        rs = tmp / "rs"
        git(tmp, "init", "-q", "-b", "main", str(rs))
        git(rs, "update-index", "--add", "--cacheinfo", f"160000,{self.ours},{SUBMODULE}")
        git(rs, "commit", "-q", "-m", "crate")
        git(rs, "tag", "nodea-v0.13.0-1")
        git(tmp, "clone", "-q", "--bare", str(rs), str(self.bindings))

        (self.client / "src-tauri").mkdir(parents=True)
        self.toml = self.client / "src-tauri/Cargo.toml"
        self.lock = self.client / "src-tauri/Cargo.lock"
        pin = '{ git = "https://example.com/llama-cpp-rs", tag = "nodea-v0.13.0-1" }'
        self.toml.write_text(f"llama-cpp-4 = {pin}\nllama-cpp-sys-4 = {pin}\n")
        source = f'source = "git+https://example.com/llama-cpp-rs?tag=nodea-v0.13.0-1#{git(rs, "rev-parse", "HEAD")}"\n'
        self.lock.write_text(source * 2)

    def release(self, tag: str, file: str = "other.cpp", text: str = "new\n") -> None:
        commit(self.official, file, text)
        git(self.official, "tag", tag)

    def run(self, *args: str, work: str = "work") -> subprocess.CompletedProcess:
        env = {
            **os.environ, "GIT_CONFIG_GLOBAL": os.devnull,
            "ENGINE_OFFICIAL_URL": str(self.official),
            "ENGINE_FORK_URL": str(self.engine),
            "BINDINGS_FORK_URL": str(self.bindings),
        }
        env.pop("GITHUB_OUTPUT", None)
        cmd = [sys.executable, str(SCRIPT), "--root", str(self.client), args[0], "--work", str(self.tmp / work), *args[1:]]
        return subprocess.run(cmd, capture_output=True, text=True, env=env)


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path)


def values(done: subprocess.CompletedProcess) -> dict[str, str]:
    return dict(line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)


def test_nothing_to_do_without_a_release_that_contains_our_base(world: World) -> None:
    assert values(world.run("check")) == {"version": ""}


def test_the_newest_stable_release_wins(world: World) -> None:
    for tag in ("v1.9.0", "v1.10.0", "v1.11.0-rc1", "b999"):
        world.release(tag, text=tag)
    assert values(world.run("check")) == {"version": "v1.10.0"}


def test_a_release_by_hand_must_contain_our_base(world: World) -> None:
    assert "does not contain" in world.run("check", "--version", "v1.0.0").stderr
    assert "not a stable release" in world.run("check", "--version", "master; id").stderr


def test_replay_moves_our_commits_and_the_pins(world: World) -> None:
    world.release("v1.1.0")
    done = world.run("replay", "--version", "v1.1.0")
    assert done.returncode == 0, done.stderr
    out = values(done)
    assert (out["engine_tag"], out["bindings_tag"], out["commits"]) == ("nodea-v1.1.0-1", "nodea-v0.13.0-2", "1")

    engine, bindings = world.tmp / "work/engine", world.tmp / "work/bindings"
    assert (engine / "model.cpp").read_text() == "one\ntwo, with ranges\n"
    assert (engine / "other.cpp").exists()
    assert git(bindings, "ls-tree", "nodea-v0.13.0-2", SUBMODULE).split()[2] == git(engine, "rev-parse", "HEAD")
    assert out["heads"] == ",".join(git(repo, "rev-parse", "HEAD") for repo in (engine, bindings))
    assert world.toml.read_text().count('tag = "nodea-v0.13.0-2"') == 2
    assert world.lock.read_text().count(f"?tag=nodea-v0.13.0-2#{git(bindings, 'rev-parse', 'HEAD')}") == 2


def test_two_replays_give_the_same_commits(world: World) -> None:
    world.release("v1.1.0")
    before = world.toml.read_text(), world.lock.read_text()
    first = values(world.run("replay", "--version", "v1.1.0", work="a"))
    world.toml.write_text(before[0])
    world.lock.write_text(before[1])
    assert values(world.run("replay", "--version", "v1.1.0", work="b")) == first


def test_a_conflict_names_the_files_and_changes_no_pin(world: World) -> None:
    world.release("v1.1.0", "model.cpp", "one\nsomething else\n")
    before = world.toml.read_text()
    for version in ("v1.1.0", "master"):
        done = world.run("replay", "--version", version)
        assert done.returncode == 1
        assert values(done)["error"].endswith(f"conflicts with {version} in: model.cpp")
    assert world.toml.read_text() == before


def test_a_change_that_is_now_official_is_dropped(world: World) -> None:
    world.release("v1.0.5")
    world.release("v1.1.0", "model.cpp", "one\ntwo, with ranges\n")
    done = world.run("replay", "--version", "v1.1.0")
    assert done.returncode == 0, done.stderr
    assert values(done)["heads"].split(",")[0] == git(world.official, "rev-parse", "v1.1.0")


def test_push_publishes_only_what_was_tested(world: World) -> None:
    world.release("v1.1.0")
    heads = values(world.run("replay", "--version", "v1.1.0"))["heads"]
    head = heads.split(",")[0]
    assert "were tested" in world.run("push", "--expect", world.ours).stderr
    assert git(world.engine, "tag", "--list", "nodea-v1.1.0-*") == ""

    done = world.run("push", "--expect", heads)
    assert done.returncode == 0, done.stderr
    assert git(world.engine, "rev-parse", "nodea-v1.1.0-1", "nodea/v1.1.0") == f"{head}\n{head}"
    assert git(world.bindings, "tag", "--list") == "nodea-v0.13.0-1\nnodea-v0.13.0-2"


def test_an_update_that_was_not_merged_blocks_no_later_run(world: World) -> None:
    pins = world.toml.read_text(), world.lock.read_text()

    def update(version: str, work: str) -> dict[str, str]:
        world.toml.write_text(pins[0])
        world.lock.write_text(pins[1])
        out = values(world.run("replay", "--version", version, work=work))
        done = world.run("push", "--expect", out["heads"], work=work)
        assert done.returncode == 0, done.stderr
        return out

    world.release("v1.1.0")
    first = update("v1.1.0", "a")
    assert update("v1.1.0", "b") == first, "the same release again gets no new tag"

    world.release("v1.2.0", text="newer\n")
    second = update("v1.2.0", "c")
    assert (second["engine_tag"], second["bindings_tag"]) == ("nodea-v1.2.0-1", "nodea-v0.13.0-3")


def test_the_error_names_the_models_that_no_longer_split() -> None:
    log = "OK    /b//falcon.gguf: 6 cuts\nFAIL  /b//glm-dsa-moe.gguf: cut at 1: cannot load\n35 - test (Failed)\n"
    assert failed_models(log) == "glm-dsa-moe (cut at 1: cannot load)"
    assert failed_models("") == "no model named"
