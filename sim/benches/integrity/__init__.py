"""Evidence shared by CPU evaluation gates. Only identical manifests may share completed trials."""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import tomllib
from pathlib import Path

import mujoco
import numpy as np

from crab.params import PARAMS
from crab.policy_np import POLICY_DIR, SKILLS, NumpyPolicy

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "sim/models" / PARAMS.model_file
FEET = ("FL_foot", "FR_foot", "RL_foot", "RR_foot")


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("expected a positive count")
    return int(value)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def digest(obj):
    return sha(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def model_digest(m):
    buf = np.zeros(mujoco.mj_sizeModel(m), dtype=np.uint8)
    mujoco.mj_saveModel(m, None, buf)
    return sha(buf)


def policy_file(name):
    if not name or Path(name).name != name:
        raise ValueError("expected a policy name")
    path = POLICY_DIR / f"{name}.npz"
    if not path.is_file():
        raise ValueError(f"missing policies/{name}.npz (use --scripted-only for an explicit baseline)")
    return path


def policy_digest(name):
    path = policy_file(name)
    meta = path.with_suffix(".json")
    return dict(name=name, weights=sha(path.read_bytes()), metadata=sha(meta.read_bytes()) if meta.exists() else None)


def policy(name):
    """Never let a missing candidate become an implicit scripted run."""
    return NumpyPolicy.load(policy_file(name))


def world_policies(scripted_only):
    adopted = tomllib.loads((POLICY_DIR / "registry.toml").read_text(encoding="utf-8"))
    slots = {}
    for skill, slot in SKILLS.items():
        override = os.environ.get(f"PINCH_{slot.upper()}_POLICY")
        name = override if override is not None else slot
        required = slot in adopted or override is not None or (POLICY_DIR / f"{name}.npz").exists()
        slots[skill] = policy_digest(name) if required and not scripted_only else None
    return slots


def manifest(bench, seeds, policies, realism, **settings):
    def git(*args):
        return subprocess.check_output(["git", "-c", "core.safecrlf=false", *args], cwd=ROOT)

    files = git("ls-files", "-o", "--exclude-standard", "-z", "--", "sim", "crab", "pinch", "robot", "configs")
    untracked = {p: sha((ROOT / p).read_bytes()) for p in files.decode().split("\0")
                 if p.endswith((".py", ".toml", ".xml", ".npz"))}
    configs = {p.relative_to(ROOT).as_posix(): sha(p.read_bytes()) for p in (ROOT / "configs").rglob("*.toml")}
    overrides = {k: v for k, v in os.environ.items() if k.startswith("CRAB_") or k == "PINCH_WORLDS"}
    seeds = list(seeds)
    data = dict(schema=1, bench=bench, commit=git("rev-parse", "HEAD").decode().strip(),
                diff_sha256=sha(git("diff", "--no-ext-diff", "--binary", "HEAD", "--")),
                untracked_sha256=digest(untracked), configs_sha256=digest(configs), overrides_sha256=digest(overrides),
                test_sha256=sha((ROOT / f"sim/benches/{bench}.py").read_bytes()),
                cad_sha256=sha((MODEL.parent / "v2_cad.json").read_bytes()), xml_sha256=sha(MODEL.read_bytes()),
                compiled_base_sha256=model_digest(mujoco.MjModel.from_xml_path(str(MODEL))),
                policies=policies, settings=settings, realism=realism, servo="first_order",
                power="circuit" if realism == "datasheet" else "constant",
                python=platform.python_version(), numpy=np.__version__, mujoco=mujoco.__version__,
                seeds=seeds, seeds_sha256=digest(seeds))
    return dict(data, sha256=digest(data))


def physics_error(d):
    if any(d.warning.number):
        return f"MuJoCo warnings {d.warning.number.tolist()}"
    if not all(np.isfinite(a).all() for a in (d.qpos, d.qvel, d.ctrl, d.qacc)):
        return "nonfinite simulation state"
    return None


def reset_error(m, d, *, robot_only=False):
    """After mj_forward and before stepping. Ignore unrelated prop-to-surface contacts in a world."""
    if error := physics_error(d):
        return error
    for c in d.contact:
        ids = (c.geom1, c.geom2)
        if robot_only and all(m.body_rootid[m.geom_bodyid[i]] != m.body("body").id for i in ids):
            continue
        if c.dist < -1e-6:
            return f"reset penetration {m.geom(c.geom1).name}/{m.geom(c.geom2).name} ({c.dist:.6f} m)"
    return None


def accounted(jobs, results, fields):
    """Produce a row for every requested identity even on truncated output, worker loss or mismatched rows."""
    if len(results) > len(jobs):
        raise ValueError("more results than requested jobs")
    rows = []
    for i, job in enumerate(jobs):
        identity = dict(zip(fields, job))
        row = results[i] if i < len(results) else None
        if (not isinstance(row, dict) or any(row.get(k) != v for k, v in identity.items())
                or type(row.get("ok")) is not bool):
            row = dict(identity, ok=False, error="missing or mismatched worker result")
        elif not row.get("error") and ("error" not in row or not row.get("model_sha256")):
            row = dict(row, ok=False, error="incomplete worker evidence")
        if row.get("error"):
            row["ok"] = False
        rows.append(row)
    return rows
