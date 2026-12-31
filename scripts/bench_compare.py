#!/usr/bin/env python3
"""Compare inference speed between two builds of nodea-inference.

    scripts/bench_compare.py run --model tools [--base main] [--head .]
    scripts/bench_compare.py report --base a.json [...] --head b.json [...]

`run` builds `nodea-bench` (release) for the base ref and for the head (by
default the working tree, uncommitted changes included), runs both on the same
model, alternating base and head each round so drift such as heat hits both
sides alike, then prints a markdown report and writes it to the output
directory.

Refs are checked out in git worktrees under .cache/bench/worktrees, and this
checkout's src/bin/nodea-bench.rs is copied into them: both sides are
measured by the same harness, through the crate's public API.

`report` renders the same report from JSON files that nodea-bench wrote.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SCHEMA = 1
HARNESS = Path("src-tauri/crates/nodea-inference/src/bin/nodea-bench.rs")

# Run-level metric -> (label, higher is better, smallest change that counts).
# The floor holds however steady the runs look: an A/A comparison of two
# identical builds on a laptop moves speed by a few percent, and resident
# memory more, since it counts the mmapped model's pages.
METRICS = {
    "prefill_tps": ("prefill tok/s", True, 0.05),
    "decode_tps": ("decode tok/s", True, 0.05),
    "decode_tps_100": ("decode tok/s at token 100", True, 0.05),
    "decode_tps_8000": ("decode tok/s at token 8,000", True, 0.05),
    "throughput_tps": ("output tok/s", True, 0.05),
    "ttft_ms": ("first update ms", False, 0.05),
    "wall_s": ("wall s", False, 0.05),
    "peak_rss_mb": ("peak RSS MB", False, 0.10),
}
# The raw-speed scenarios report their rate; the rest of their row is noise.
RAW_SPEED = {"prefill_tps", "decode_tps"}
# Scenarios whose requests run one after another and differ in kind: each turn's
# time to first update gets its own row, and their sum one more.
PER_TURN = {"agent_replay", "kept_caches", "one_off"}


class BenchError(Exception):
    pass


# --- Report ----------------------------------------------------------------


def load_results(paths: list[Path]) -> list[dict]:
    results = []
    for path in paths:
        data = json.loads(path.read_text())
        if data.get("schema") != SCHEMA:
            raise BenchError(
                f"{path}: schema {data.get('schema')!r}, expected {SCHEMA}; "
                "rebuild nodea-bench from the same tree as this script"
            )
        results.append(data)
    if not results:
        raise BenchError("no result files")
    return results


def runs_by_scenario(results: list[dict]) -> dict[str, list[tuple[int, int, dict]]]:
    """Every measured run per scenario: (round, run index i.e. session, run)."""
    runs: dict[str, list[tuple[int, int, dict]]] = {}
    for round_, data in enumerate(results):
        for scenario in data["scenarios"]:
            for index, run in enumerate(scenario["runs"]):
                runs.setdefault(scenario["name"], []).append((round_, index, run))
    return runs


def summarise(rounds: list[list[float]]) -> tuple[float, float]:
    """Median of all runs, and noise as a fraction of it.

    Runs in one process agree more than separate processes do, so the noise
    is the larger of the spread of all runs and the spread of the per-round
    medians, each as half its range.
    """
    values = [v for round_ in rounds for v in round_]
    median = statistics.median(values)
    if not median:
        return median, 0.0
    medians = [statistics.median(r) for r in rounds if r]
    spread = max(max(values) - min(values), max(medians) - min(medians))
    return median, spread / 2 / median


def verdict(
    base: list[list[float]], head: list[list[float]], higher_is_better: bool, floor: float
) -> tuple[float, str]:
    """Relative change of the head's median, and whether it beats the noise.

    `base` and `head` hold one list of values per round.
    """
    base_median, base_noise = summarise(base)
    head_median, head_noise = summarise(head)
    if base_median == 0:
        return 0.0, "n/a"
    change = (head_median - base_median) / base_median
    if abs(change) <= max(floor, base_noise + head_noise):
        return change, "~"
    return change, "better" if (change > 0) == higher_is_better else "WORSE"


def output_check(base: list[tuple[int, int, dict]], head: list[tuple[int, int, dict]]) -> str:
    """Compare output hashes request by request, for the same session.

    Greedy decoding with a fixed seed should repeat exactly within a build;
    when it does not (a side disagrees with itself across rounds), a
    difference between the sides proves nothing.
    """

    def hashes(runs: list[tuple[int, int, dict]]) -> dict[tuple[int, int], set[str]]:
        found: dict[tuple[int, int], set[str]] = {}
        for _, index, run in runs:
            for position, request in enumerate(run["requests"]):
                found.setdefault((index, position), set()).add(request["output_sha"])
        return found

    base_hashes, head_hashes = hashes(base), hashes(head)
    keys = sorted(base_hashes.keys() & head_hashes.keys())
    if not keys:
        return "not compared"
    unstable = [k for k in keys if len(base_hashes[k]) > 1 or len(head_hashes[k]) > 1]
    changed = [k for k in keys if k not in unstable and base_hashes[k] != head_hashes[k]]
    if changed:
        return f"CHANGED in {len(changed)} of {len(keys)} requests"
    if unstable:
        return f"same; {len(unstable)} of {len(keys)} requests vary between runs"
    return "same"


def by_round(runs: list[tuple[int, int, dict]], metric: str) -> list[list[float]]:
    rounds: dict[int, list[float]] = {}
    for round_, _, run in runs:
        if run.get(metric) is not None:
            rounds.setdefault(round_, []).append(run[metric])
    return list(rounds.values())


def percentile(values: list[float], q: float) -> float:
    """The q-th percentile (0-100), interpolating between the closest ranks."""
    ordered = sorted(values)
    rank = (len(ordered) - 1) * q / 100
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def request_metrics(runs: list[tuple[int, int, dict]], per_turn: bool) -> list[tuple[str, list[list[float]]]]:
    """Rows computed from the requests rather than from a run's summary.

    Time to first update p50 and p95 pool every request of a round, so the
    tail is measured over all its runs: each round gives one value. For
    turn-by-turn scenarios, also each turn's time and their sum per run.
    """
    pooled: dict[int, list[float]] = {}
    for round_, _, run in runs:
        pooled.setdefault(round_, []).extend(r["ttft_ms"] for r in run["requests"])
    rows = [
        (f"TTFT p{q} ms", [[percentile(values, q)] for values in pooled.values() if values])
        for q in (50, 95)
    ]
    if per_turn:
        turns = max(len(run["requests"]) for _, _, run in runs)
        for turn in range(turns):
            rounds: dict[int, list[float]] = {}
            for round_, _, run in runs:
                if turn < len(run["requests"]):
                    rounds.setdefault(round_, []).append(run["requests"][turn]["ttft_ms"])
            rows.append((f"turn {turn + 1} TTFT ms", list(rounds.values())))
        totals: dict[int, list[float]] = {}
        for round_, _, run in runs:
            totals.setdefault(round_, []).append(sum(r["ttft_ms"] for r in run["requests"]))
        rows.append(("TTFT total ms", list(totals.values())))
    return rows


def fmt(value: float) -> str:
    if abs(value) >= 100:
        return f"{value:,.0f}"
    if abs(value) >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def describe(results: list[dict]) -> str:
    labels = sorted({r.get("label") or "-" for r in results})
    return ", ".join(labels)


def render_report(base: list[dict], head: list[dict]) -> str:
    first = base[0]
    model = first["model"]
    machine = first["machine"]
    for data in base + head:
        if data["model"].get("file") != model.get("file"):
            raise BenchError(
                f"different models: {model.get('file')} and {data['model'].get('file')}"
            )

    lines = [
        "## Inference benchmark",
        "",
        f"- **base**: {describe(base)}",
        f"- **head**: {describe(head)}",
        f"- **model**: {model.get('name')} ({model.get('file')}), "
        f"n_ctx {first['load']['n_ctx']}, gpu layers {first['load']['n_gpu_layers']}",
        # A harness that predates the field ran with an f16 cache.
        f"- **KV cache**: base {base[0]['load'].get('kv_cache', 'f16')}, "
        f"head {head[0]['load'].get('kv_cache', 'f16')}",
        f"- **machine**: {machine.get('cpu')}, {machine.get('total_memory_mb')} MB, "
        f"{machine.get('os')}/{machine.get('arch')}",
        f"- **runs per side**: {len(base)} rounds x {first['repeats']} repeats "
        f"(+{first['warmup']} warmup per round)",
        "",
        "| Scenario | Metric | base | head | change | |",
        "| --- | --- | ---: | ---: | ---: | --- |",
    ]

    load_change, load_verdict = verdict(
        [[d["load"]["load_s"]] for d in base], [[d["load"]["load_s"]] for d in head], False, 0.10
    )
    lines.append(
        f"| (load) | load s | {fmt(statistics.median(d['load']['load_s'] for d in base))} "
        f"| {fmt(statistics.median(d['load']['load_s'] for d in head))} "
        f"| {load_change:+.1%} | {load_verdict} |"
    )

    base_runs, head_runs = runs_by_scenario(base), runs_by_scenario(head)
    outputs = []
    errors = []
    for name in base_runs:
        if name not in head_runs:
            continue
        raw_speed = any(run.get(m) is not None for _, _, run in base_runs[name] for m in RAW_SPEED)
        for metric, (label, higher_is_better, floor) in METRICS.items():
            if raw_speed and metric not in RAW_SPEED | {"peak_rss_mb"}:
                continue
            b, h = by_round(base_runs[name], metric), by_round(head_runs[name], metric)
            if not any(b) or not any(h):
                continue
            change, word = verdict(b, h, higher_is_better, floor)
            b_median = statistics.median(v for r in b for v in r)
            h_median = statistics.median(v for r in h for v in r)
            lines.append(
                f"| {name} | {label} | {fmt(b_median)} | {fmt(h_median)} | {change:+.1%} | {word} |"
            )
        if not raw_speed:
            base_rows = request_metrics(base_runs[name], name in PER_TURN)
            head_rows = dict(request_metrics(head_runs[name], name in PER_TURN))
            for label, b in base_rows:
                h = head_rows.get(label)
                if not any(b) or not h or not any(h):
                    continue
                change, word = verdict(b, h, False, 0.05)
                b_median = statistics.median(v for r in b for v in r)
                h_median = statistics.median(v for r in h for v in r)
                lines.append(
                    f"| {name} | {label} | {fmt(b_median)} | {fmt(h_median)} | {change:+.1%} | {word} |"
                )
        outputs.append(f"- {name}: {output_check(base_runs[name], head_runs[name])}")
        for side, runs in (("base", base_runs[name]), ("head", head_runs[name])):
            failed = sum(run.get("errors", 0) for _, _, run in runs)
            if failed:
                errors.append(f"- {name}: {failed} failed requests on {side}")

    lines += ["", "Greedy outputs, head against base:", *outputs]
    if errors:
        lines += ["", "**Errors:**", *errors]
    lines += [
        "",
        "Medians over all runs. `~` means the change is within the runs' spread, "
        "or under 5% (10% for memory and load).",
    ]
    return "\n".join(lines) + "\n"


# --- Run -------------------------------------------------------------------


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def describe_tree(repo: Path, ref: str | None) -> str:
    """branch@sha, with +dirty for a working tree with uncommitted changes."""
    if ref is None:
        branch = git(repo, "rev-parse", "--abbrev-ref", "HEAD")
        dirty = "+dirty" if git(repo, "status", "--porcelain") else ""
        return f"{branch}@{git(repo, 'rev-parse', '--short', 'HEAD')}{dirty}"
    return f"{ref}@{git(repo, 'rev-parse', '--short', ref + '^{commit}')}"


def checkout(repo: Path, ref: str, side: str) -> Path:
    """A clean worktree of `ref` at .cache/bench/worktrees/<side>.

    One worktree per side, reused across runs and built into its own target
    dir: cargo decides what is stale by file times, so two trees sharing a
    target dir can silently get each other's build of the same crate.
    """
    sha = git(repo, "rev-parse", ref + "^{commit}")
    tree = repo / ".cache" / "bench" / "worktrees" / side
    if tree.exists():
        git(tree, "checkout", "--force", "--detach", sha)
        git(tree, "clean", "-fdq")
    else:
        tree.parent.mkdir(parents=True, exist_ok=True)
        git(repo, "worktree", "add", "--detach", str(tree), sha)
    return tree


def build(tree: Path, features: list[str], dest: Path, own_target: bool) -> Path:
    """Build nodea-bench in release and copy it out of the target dir.

    `own_target` builds into the tree's src-tauri/target, whatever
    CARGO_TARGET_DIR says; the working tree keeps the user's setting.
    """
    command = [
        "cargo", "build", "--release", "-p", "nodea-inference", "--bin", "nodea-bench",
        "--message-format=json-render-diagnostics",
    ]
    if features:
        command += ["--features", ",".join(features)]
    print(f"[bench-compare] building {tree}", file=sys.stderr)
    env = dict(os.environ)
    if own_target:
        env["CARGO_TARGET_DIR"] = str(tree / "src-tauri" / "target")
    result = subprocess.run(
        command, cwd=tree / "src-tauri", env=env, stdout=subprocess.PIPE, text=True
    )
    if result.returncode != 0:
        raise BenchError(
            f"build failed in {tree}. If only the base fails, its public API differs "
            "from the head's harness: see the bench-compare skill"
        )
    for line in result.stdout.splitlines():
        message = json.loads(line)
        if (
            message.get("reason") == "compiler-artifact"
            and message["target"]["name"] == "nodea-bench"
            and message.get("executable")
        ):
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(message["executable"], dest)
            return dest
    raise BenchError(f"cargo built no nodea-bench executable in {tree}")


def default_features() -> list[str]:
    # Release builds use Metal on macOS; elsewhere pass --features vulkan.
    return ["metal"] if platform.system() == "Darwin" else []


def run_compare(args: argparse.Namespace) -> Path:
    repo = Path(git(Path(__file__).resolve().parent, "rev-parse", "--show-toplevel"))
    out_dir = Path(args.out_dir or repo / ".cache" / "bench" / datetime.now().strftime("%Y%m%d-%H%M%S"))
    out_dir.mkdir(parents=True, exist_ok=True)
    features = default_features() if args.features is None else [f for f in args.features.split(",") if f]

    head_ref = None if args.head == "." else args.head
    head_tree = repo if head_ref is None else checkout(repo, head_ref, "head")
    base_tree = checkout(repo, args.base, "base")
    # The harness (and the JSON schema this script reads) is this checkout's,
    # unless the base keeps its own because the engine's API changed.
    harness = (repo / HARNESS).read_bytes()
    for tree in {base_tree, head_tree} - {repo}:
        if tree == base_tree and args.base_harness == "own":
            if not (tree / HARNESS).exists():
                raise BenchError(f"--base-harness own: {args.base} has no {HARNESS}")
            continue
        (tree / HARNESS).write_bytes(harness)

    sides = {
        side: (describe_tree(repo, ref), build(tree, features, out_dir / "bin" / f"{side}-nodea-bench", tree != repo))
        for side, ref, tree in (("base", args.base, base_tree), ("head", head_ref, head_tree))
    }

    env = dict(os.environ)
    # Test model names resolve against the tree a binary was built from; point
    # both at this checkout's models.
    env.setdefault("NODEA_TEST_MODELS_DIR", str(repo / ".cache" / "test-models"))
    model = args.model
    if Path(model).exists():
        model = str(Path(model).resolve())

    # One unmeasured run of each binary first: the first process after a build
    # pays for reading the model from disk and compiling GPU kernels.
    for side, (_, binary) in sides.items():
        print(f"[bench-compare] priming {side}", file=sys.stderr)
        subprocess.run(
            [str(binary), "--model", model, "--scenarios", "decode", "--repeats", "1",
             "--warmup", "0", "--n-ctx", str(args.n_ctx), "--out", os.devnull],
            env=env, stderr=subprocess.DEVNULL, check=True,
        )

    files: dict[str, list[Path]] = {"base": [], "head": []}
    for round_ in range(args.rounds):
        order = ["base", "head"] if round_ % 2 == 0 else ["head", "base"]
        for side in order:
            label, binary = sides[side]
            out = out_dir / f"{side}-r{round_}.json"
            command = [
                str(binary), "--model", model, "--label", label, "--out", str(out),
                "--repeats", str(args.repeats), "--warmup", str(args.warmup),
                "--n-ctx", str(args.n_ctx),
            ]
            if args.scenarios:
                command += ["--scenarios", args.scenarios]
            if args.gpu_layers is not None:
                command += ["--gpu-layers", str(args.gpu_layers)]
            print(f"[bench-compare] round {round_ + 1}/{args.rounds}: {side} ({label})", file=sys.stderr)
            log = out_dir / f"{side}-r{round_}.log"
            with log.open("w") as stderr:
                failed = subprocess.run(command, env=env, stderr=stderr).returncode != 0
            if failed:
                raise BenchError(f"nodea-bench failed on {side}; see {log}")
            files[side].append(out)

    report = render_report(load_results(files["base"]), load_results(files["head"]))
    (out_dir / "report.md").write_text(report)
    print(report)
    print(f"[bench-compare] results in {out_dir}", file=sys.stderr)
    return out_dir


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="build base and head, benchmark both, report")
    run.add_argument("--model", required=True, help="test model name (smoke, tools, ...) or a GGUF path")
    run.add_argument("--base", default="main", help="git ref to compare against (default main)")
    run.add_argument("--head", default=".", help="git ref, or . for the working tree (default)")
    run.add_argument("--scenarios", help="comma-separated nodea-bench scenarios (default all)")
    run.add_argument("--repeats", type=int, default=3)
    run.add_argument("--warmup", type=int, default=1)
    run.add_argument("--rounds", type=int, default=3, help="base/head alternations (default 3)")
    run.add_argument("--n-ctx", type=int, default=8192)
    run.add_argument("--gpu-layers", type=int)
    run.add_argument("--features", help="cargo features (default metal on macOS, none elsewhere)")
    run.add_argument("--out-dir", help="default .cache/bench/<timestamp>")
    run.add_argument(
        "--base-harness", choices=["head", "own"], default="head",
        help="build the base with this checkout's nodea-bench (default) or its own, "
        "when the engine's public API changed and the head's no longer compiles there",
    )

    report = commands.add_parser("report", help="report on existing nodea-bench JSON files")
    report.add_argument("--base", nargs="+", type=Path, required=True)
    report.add_argument("--head", nargs="+", type=Path, required=True)

    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            run_compare(args)
        else:
            print(render_report(load_results(args.base), load_results(args.head)), end="")
    except (BenchError, subprocess.CalledProcessError) as error:
        detail = getattr(error, "stderr", None)
        print(f"error: {error}{': ' + detail.strip() if detail else ''}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
