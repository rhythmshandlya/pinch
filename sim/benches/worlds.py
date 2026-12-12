"""Behaviour assertions on held-out worlds. Each request, including unplaceable and lost trials, counts.

    python sim/benches/worlds.py touch tricks -n 48 --json out.json
    python sim/benches/worlds.py touch -n 2 --scripted-only

Re-running the same command resumes matching records in out.json.runs.jsonl. All trials and any retries
stay in the evidence. An invalid trial blocks a clean result even when a replacement succeeds.
"""

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sim.benches.common import run_parallel, save_json
from sim.benches.integrity import (
    digest,
    manifest,
    model_digest,
    physics_error,
    positive,
    reset_error,
    sha,
    world_policies,
)
from sim.benches.stats import wilson
from sim.worlds import procthor
from sim.worlds.generate import use_procthor
from sim.worlds.scenario import all_scenarios, load, run

SEEDS = 24


def _spawn_error(sim):
    """PinchSim has already run its start motion. Replay its initial keyframe and world transform in scratch data."""
    m, w = sim.m, sim.world
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    x, y, yaw = w.crab
    d.qpos[:2] = (x, y)
    mat = w.mat
    if mat and all(abs(p - c) < half + 0.19 for p, c, half in zip((x, y), mat["xy"], mat["half"])):
        d.qpos[2] += mat["thick"]
    d.qpos[3:7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    mujoco.mj_forward(m, d)
    return reset_error(m, d, robot_only=True)


def failed(name, seed, reason, detail):
    return dict(scenario=name, seed=seed, ok=False, world=None, kind=None, error=(reason, detail), asserts=[])


def _job(args):
    path, seed, slots, scripted, realism = args
    sc = load(path)
    evidence = {}

    def validate(sim, phase):
        error = physics_error(sim.d)
        if phase == "start":
            evidence.update(world=sim.world.name, kind=sim.world.kind, model_sha256=model_digest(sim.m))
            for skill, expected in slots.items():
                if (getattr(sim.body, f"{skill}_policy") is None) != (expected is None):
                    raise ValueError(f"unexpected controller for {skill}")
            error = error or _spawn_error(sim)
        elif phase == "flip":
            error = error or reset_error(sim.m, sim.d, robot_only=True)
        if error:
            raise ValueError(f"{phase}: {error}")

    try:
        result = run(sc, seed, validate=validate, policies=not scripted, realism=realism)
    except Exception as exc:  # startup or placement before the scenario monitor begins
        result = failed(sc.name, seed, "startup", f"{type(exc).__name__}: {exc}")
    return dict(result, **evidence)


def summarise(results):
    out = {}
    for name in dict.fromkeys(r["scenario"] for r in results):
        rs = [r for r in results if r["scenario"] == name]
        k, n = sum(r["ok"] and not r["error"] for r in rs), len(rs)
        lo, hi = wilson(k, n)
        fails = Counter(a["name"] for r in rs for a in r["asserts"] if not a["ok"])
        errors = [r["error"] for r in rs if r["error"]]
        out[name] = dict(passed=k, requested=n, runs=n, rate=k / n, lo=lo, hi=hi, invalid=len(errors),
                         unplaceable=sum(e[0] == "unplaceable" for e in errors),
                         failed_asserts=dict(fails), crashes=[e[1] for e in errors if e[0] == "crash"][:3],
                         failed_worlds=[r["world"] for r in rs if not r["ok"]][:8],
                         by_kind={kd: (sum(r["ok"] and not r["error"] for r in rs if r["kind"] == kd),
                                       sum(r["kind"] == kd for r in rs)) for kd in ("desk", "table", "floor")})
    return out


def table(summary):
    lines = ["| Scenario | Passed | Rate | 95 % range | Desk / table / floor | Invalid | Failing checks |", "|---|---|---|---|---|---|---|"]
    for name, s in summary.items():
        kinds = " / ".join(f"{a}/{b}" if b else "-" for a, b in s["by_kind"].values())
        fails = ", ".join(f"{k} ({v})" for k, v in s["failed_asserts"].items()) or "-"
        lines.append(f"| {name} | {s['passed']}/{s['runs']} | {s['rate']:.0%} | {s['lo']:.0%}-{s['hi']:.0%} | {kinds} | {s['invalid']} | {fails} |")
    return "\n".join(lines)


def cache_record(key, row):
    return dict(manifest_sha256=key, result=row, result_sha256=digest(row))


def resume(path, key):
    """Ignore legacy, interrupted, stale or damaged records. Preserve the original log for inspection."""
    attempts = {}
    if path and path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
                if item["manifest_sha256"] == key and digest(item["result"]) == item["result_sha256"]:
                    r = item["result"]
                    attempts.setdefault((r["scenario"], r["seed"]), []).append(r)
            except (ValueError, KeyError, TypeError):
                continue
    return attempts


def checked(row, name, seed, checks):
    if not isinstance(row, dict) or row.get("scenario") != name or row.get("seed") != seed:
        return failed(name, seed, "lost", "missing or mismatched worker result")
    if row.get("error"):
        return dict(row, ok=False)
    assertions = row.get("asserts", [])
    if (not checks or not isinstance(assertions, list) or len(assertions) != checks or not row.get("model_sha256")
            or not row.get("world") or not row.get("kind") or "error" not in row
            or any(not isinstance(a, dict) or not a.get("name") or type(a.get("ok")) is not bool for a in assertions)
            or type(row.get("ok")) is not bool or row["ok"] != all(a.get("ok") is True for a in assertions)):
        return failed(name, seed, "incomplete", "missing evidence or inconsistent assertions")
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("only", nargs="*")
    ap.add_argument("-n", "--seeds", type=positive, default=SEEDS)
    ap.add_argument("--first-seed", type=int, default=0)
    ap.add_argument("--workers", type=positive)
    ap.add_argument("--json")
    ap.add_argument("--scripted-only", action="store_true")
    ap.add_argument("--realism", default="ideal", choices=["ideal", "datasheet"])
    a = ap.parse_args()
    scs = [s for s in all_scenarios() if not a.only or s.name in a.only]
    missing = set(a.only) - {s.name for s in scs}
    if missing or not scs or a.first_seed < 0:
        ap.error(f"expected known scenarios and nonnegative seeds, unknown: {sorted(missing)}")
    try:
        slots = world_policies(a.scripted_only)
    except ValueError as e:
        ap.error(str(e))
    seeds = range(a.first_seed, a.first_seed + a.seeds)
    homes = {}
    if use_procthor():
        for file in {"READY", "models.json", *(f"houses_{s.split}.json.gz" for s in scs)}:
            homes[file] = sha((procthor.DIR / file).read_bytes())
    meta = manifest("worlds", seeds, slots, a.realism, scripted_only=a.scripted_only, procthor=homes,
                    scenarios={s.name: sha(Path(s.path).read_bytes()) for s in scs})
    jobs = [(s.path, seed, slots, a.scripted_only, a.realism) for s in sorted(scs, key=lambda s: -s.seconds)
            for seed in seeds]
    scenarios = {s.path: s for s in scs}
    t0 = time.time()
    print(f"{len(scs)} scenarios x {a.seeds} seeds = {len(jobs)} runs on held-out test worlds")
    log = Path(a.json + ".runs.jsonl") if a.json else None
    previous = resume(log, meta["sha256"])
    if log and log.exists() and log.stat().st_size:
        with log.open("rb+") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")  # isolate a truncated last line before appending resumed results

    def identity(job):
        return scenarios[job[0]].name, job[1]

    attempts = {identity(j): [checked(r, *identity(j), len(scenarios[j[0]].asserts))
                              for r in previous.get(identity(j), [])] for j in jobs}

    def keep(job, result):
        row = checked(result, *identity(job), len(scenarios[job[0]].asserts))
        attempts[identity(job)].append(row)
        if log:
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(cache_record(meta["sha256"], row)) + "\n")

    for attempt in range(2):
        todo = [j for j in jobs if len(attempts[identity(j)]) == attempt and
                (not attempt or (attempts[identity(j)][0]["error"] or [""])[0] == "lost")]
        if not todo:
            continue
        print(f"Attempt {attempt + 1}: {len(todo)} pending")
        res = run_parallel(_job, todo, workers=a.workers, fresh_every=5, on_result=keep, keep_going=True)
        for i, job in enumerate(todo):
            if len(attempts[identity(job)]) == attempt:  # callback is skipped for lost jobs
                keep(job, res[i] if i < len(res) else None)
    results = [rows[0] for rows in attempts.values()]
    replacements = [row for rows in attempts.values() for row in rows[1:]]
    summary = summarise(results)
    valid = len(results) == len(jobs) and not any(r["error"] for r in results + replacements)
    passed = valid and all(r["ok"] for r in results)
    print(table(summary))
    print(f"{sum(r['ok'] for r in results)}/{len(jobs)} requested runs passed in {(time.time() - t0) / 60:.1f} min")
    save_json(a.json, dict(manifest=meta, valid=valid, passed=passed, requested=len(jobs), summary=summary,
                           runs=results, replacements=replacements))
    return int(not passed)


if __name__ == "__main__":
    sys.exit(main())
