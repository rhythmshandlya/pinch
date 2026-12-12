"""Evaluate the real Body/Crab righting path on paired, randomized CPU drops.

    python sim/benches/righting.py --policy righting --starts 200 --realism datasheet --json out.json
    python sim/benches/righting.py --scripted-only --starts 5

The clock starts after landing. Require the runtime's sustained upright report by 2 s and true upright
through the following 2 s. Late recoveries, invalid starts and worker failures stay in the denominator.
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from crab.emotes import STAND
from crab.params import JOINT_NAMES
from pinch.body import Body
from robot.backends import SimBackend
from robot.crab_robot import DT, Crab, SafetyStop
from robot.servos import Calibration
from sim.benches.common import run_parallel, save_json
from sim.benches.integrity import (
    MODEL,
    accounted,
    manifest,
    model_digest,
    physics_error,
    policy,
    policy_digest,
    positive,
    reset_error,
)
from sim.benches.stats import rate

DEADLINE, FOLLOW_UP = 2.0, 2.0


def _quat(roll, pitch, yaw):
    cr, sr, cp, sp, cy, sy = (np.cos(roll / 2), np.sin(roll / 2), np.cos(pitch / 2), np.sin(pitch / 2),
                              np.cos(yaw / 2), np.sin(yaw / 2))
    return np.array([cy * cp * cr + sy * sp * sr, cy * cp * sr - sy * sp * cr, cy * sp * cr + sy * cp * sr,
                     sy * cp * cr - cy * sp * sr])


def prepare_drop(hw, rng):
    """Sample the old 8 cm release pose. Raise it before stepping if needed to clear the floor by 1 mm."""
    m, d = hw.m, hw.d
    act = [hw.act[j] for j in JOINT_NAMES]
    qadr = [hw.qadr[j] for j in JOINT_NAMES]
    lo, hi = m.actuator_ctrlrange[act].T
    d.qpos[2] = 0.08
    d.qpos[3:7] = _quat(np.pi + rng.uniform(-0.52, 0.52), rng.uniform(-0.44, 0.44), rng.uniform(-np.pi, np.pi))
    q = np.clip(STAND + rng.uniform(-0.2, 0.2, len(JOINT_NAMES)), lo, hi)
    d.qpos[qadr] = d.ctrl[act] = q
    hw._target[:] = q
    if hw.elec is not None:
        hw.elec.delay.hist[:] = q
    hw.drive.reset()
    mujoco.mj_forward(m, d)
    floor = m.geom("floor").id
    lift = max([0.0] + [0.001 - c.dist for c in d.contact if floor in (c.geom1, c.geom2)])
    if lift:
        d.qpos[2] += lift
        mujoco.mj_forward(m, d)
    return q, lift


def recovered(after, stable_seconds):
    return after is not None and after <= DEADLINE and stable_seconds + 1e-9 >= FOLLOW_UP


def episode(args):
    ctrl, seed, name, realism = args
    pol = policy(name) if ctrl == "policy" else None
    rng = np.random.default_rng(seed)
    m = mujoco.MjModel.from_xml_path(str(MODEL))
    m.geom_friction[:, 0] *= rng.uniform(0.4, 1.2)
    m.body_mass[:] *= rng.uniform(0.85, 1.15, m.nbody)
    m.actuator_forcerange[:] *= rng.uniform(0.7, 1.1, m.nu)[:, None]
    row = dict(ctrl=ctrl, seed=seed, ok=False, error=None, after=None, stable_s=0.0, model_sha256=model_digest(m))
    hw = SimBackend(model=m, seed=seed, realism=realism)
    try:
        q, row["lift_m"] = prepare_drop(hw, rng)
        row["error"] = reset_error(m, hw.d)
        if row["error"]:
            return row
        for _ in range(round(0.3 / DT)):
            hw.wait(DT)
        root = m.body("body").id
        row["error"] = physics_error(hw.d)
        if hw.d.xmat[root, 8] > 0.85 and not row["error"]:
            row["error"] = "already upright before controller"
        if row["error"]:
            return row
        crab = Crab(hw, Calibration())
        crab.q_cmd = q.copy()
        body = Body(crab, None, righting_policy=pol)
        body.start(("right_self",))
        rates = []
        while body.busy or row["after"] is not None:
            prev = crab.q_cmd.copy()
            target = body.tick()
            row["error"] = physics_error(hw.d) if np.isfinite(target).all() else "nonfinite target"
            if row["error"]:
                break
            if row["after"] is None:
                rates.append(np.abs(crab.q_cmd - prev) / DT)
                row["after"] = next((e[2]["after"] for e in body.log if e[1] == "righted"), None)
            if row["after"] is not None:
                if hw.d.xmat[root, 8] <= 0.85:
                    break
                row["stable_s"] = round(body.t - row["after"], 3)
                if row["stable_s"] >= FOLLOW_UP:
                    row["ok"] = body.ok and recovered(row["after"], row["stable_s"])
                    break
        if rates:
            row["slew_p95"], row["slew_peak"] = np.percentile(rates, (95, 100)).tolist()
        return row
    except SafetyStop as e:
        return dict(row, error=f"stop: {e.kind}")
    finally:
        hw.close()


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--policy", default="righting", help="policies/<name>.npz")
    mode.add_argument("--scripted-only", action="store_true")
    ap.add_argument("--starts", type=positive, default=200)
    ap.add_argument("--jobs", type=positive, default=12)
    ap.add_argument("--json")
    ap.add_argument("--realism", default="ideal", choices=["ideal", "datasheet"])
    a = ap.parse_args()
    ctrls = ["swing"] if a.scripted_only else ["swing", "policy"]
    try:
        policies = {} if a.scripted_only else {"righting": policy_digest(a.policy)}
    except ValueError as e:
        ap.error(str(e))
    seeds = range(5000, 5000 + a.starts)
    meta = manifest("righting", seeds, policies, a.realism, controllers=ctrls, deadline=DEADLINE, follow_up=FOLLOW_UP)
    jobs = [(c, s, a.policy, a.realism) for c in ctrls for s in seeds]
    rows = accounted(jobs, run_parallel(episode, jobs, a.jobs, keep_going=True), ("ctrl", "seed"))
    summary = {}
    for c in ctrls:
        group = [r for r in rows if r["ctrl"] == c]
        passed = sum(r["ok"] for r in group)
        invalid = sum(bool(r.get("error")) for r in group)
        late = sum(r.get("after") is not None and r["after"] > DEADLINE for r in group)
        summary[c] = dict(passed=passed, requested=a.starts, invalid=invalid, late_reports=late)
        print(f"{c}: upright by 2 s and held for 2 s {rate(passed, a.starts)}, {late} late reports, {invalid} invalid")
    valid = not any(r.get("error") for r in rows)
    passed = None if a.scripted_only else valid and a.starts >= 200 and summary["policy"]["passed"] >= 0.98 * a.starts
    print("scripted baseline" if passed is None else f"98% gate (minimum 200 starts): {'PASS' if passed else 'FAIL'}")
    save_json(a.json, dict(manifest=meta, requested=len(jobs), valid=valid, passed=passed, summary=summary, runs=rows))
    return int(not valid or passed is False)


if __name__ == "__main__":
    sys.exit(main())
