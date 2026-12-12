"""CPU obstacle screen with the runtime walk controller. The initial gap is measured from the actual feet.

    python sim/benches/hurdles.py --policy gait --json out.json
    python sim/benches/hurdles.py --scripted-only --seeds 1

All foot edges must clear the far face within 15 s, then settle with stable support on the destination.
The default three trials per cell screen regressions. They cannot establish a reliable maximum height.
"""

import argparse
import sys
from functools import cache
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from pinch.body import Body
from robot.backends import SimBackend
from robot.crab_robot import DT, Crab, SafetyStop
from robot.servos import Calibration
from sim.benches.common import run_parallel, save_json
from sim.benches.integrity import (
    FEET,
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

HURDLES_MM = (4, 6, 8, 10, 12, 15, 18, 20)
RAMPS_DEG = (5, 10, 15, 20, 25)
START_GAP, SPEED = 0.03, 0.035
TIMEOUT, SETTLE, SUPPORT = 15.0, 1.5, 0.4  # include the runtime's 0.6 s settle and handover before testing support
STOP_MARGIN = 0.02        # keep walking through the first toe swing across the line before requesting a stop


@cache
def reach(way):
    m = mujoco.MjModel.from_xml_path(str(MODEL))
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
    mujoco.mj_forward(m, d)
    axis = {"forward": 0, "sideways": 1}[way]
    return max(d.geom(f).xpos[axis] + m.geom(f).size[0] for f in FEET)


def world(kind, size, way, seed):
    spec = mujoco.MjSpec.from_file(str(MODEL))
    near = reach(way) + START_GAP
    along = np.array((1.0, 0.0)) if way == "forward" else np.array((0.0, 1.0))
    yaw = 0.0 if way == "forward" else np.pi / 2
    q = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    if kind == "hurdle":
        h = size / 1000
        c = along * (near + 0.006)
        spec.worldbody.add_geom(name="bar", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.006, 0.6, h / 2], pos=[c[0], c[1], h / 2],
                                quat=q, friction=[0.8, 0.02, 0.001])
    else:
        th = np.radians(size)
        L = 0.05
        top = 2 * L * np.sin(th)
        c = along * (near + L * np.cos(th) + 0.003 * np.sin(th))
        qp = [np.cos(-th / 2), 0, np.sin(-th / 2), 0]                     # pitch: rises along +x
        qr = _qmul(q, qp)
        spec.worldbody.add_geom(name="slope", type=mujoco.mjtGeom.mjGEOM_BOX, size=[L, 0.6, 0.003],
                                pos=[c[0], c[1], L * np.sin(th) - 0.003 * np.cos(th)], quat=qr,
                                friction=[0.8, 0.02, 0.001])
        c2 = along * (near + 2 * L * np.cos(th) + 0.30)
        spec.worldbody.add_geom(name="plateau", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.30, 0.6, max(top, 0.001) / 2 + 0.0005],
                                pos=[c2[0], c2[1], max(top, 0.001) / 2 - 0.0005], quat=q, friction=[0.8, 0.02, 0.001])
    m = spec.compile()
    if seed:
        rng = np.random.default_rng(seed)
        m.geom_friction[:, 0] = rng.uniform(0.5, 1.2)
        m.body_mass[:] *= rng.uniform(0.85, 1.15, m.nbody)
        m.actuator_forcerange[:] *= rng.uniform(0.8, 1.1, m.nu)[:, None]
    return m, along, near


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def clearance(m, d, feet, along, far):
    """Signed distance of the rearmost spherical foot edge past the finish."""
    return float(np.min(d.geom_xpos[feet, :2] @ along - m.geom_size[feet, 0]) - far)


def supported(m, d, feet, ground):
    # With a pyramidal friction cone a single constraint row is not the normal force.
    contacts, force = set(), np.zeros(6)
    for i, c in enumerate(d.contact):
        if ground in (c.geom1, c.geom2) and c.efc_address >= 0:
            mujoco.mj_contactForce(m, d, i, force)
            if force[0] > 0:
                contacts.add(int(c.geom1 if c.geom2 == ground else c.geom2))
    return len(contacts.intersection(feet)) >= 3


def case(args, on_tick=None):
    """on_tick(m, d, t) is used by sim/clips.py. Six-element jobs retain the ideal sensor profile."""
    kind, size, way, ctrl, seed, name, *options = args
    realism = options[0] if options else "ideal"
    pol = policy(name) if ctrl == "policy" else None
    m, along, near = world(kind, size, way, seed)
    far = near + (0.012 if kind == "hurdle" else 0.1 * np.cos(np.radians(size)))
    ground = m.geom("floor" if kind == "hurdle" else "plateau").id
    feet = [m.geom(f).id for f in FEET]
    root = m.body("body").id
    hw = SimBackend(model=m, seed=seed, realism=realism)
    d = hw.d
    row = dict(kind=kind, size=size, way=way, ctrl=ctrl, seed=seed, fell=False, crossed=False, ok=False,
               t=0.0, near_m=near, far_m=far, reason=None, error=reset_error(m, d), model_sha256=model_digest(m))
    try:
        if row["error"]:
            return row
        body = Body(Crab(hw, Calibration()), None, walk_policy=pol)
        body.start(("walk", *(SPEED * along), 0.0, TIMEOUT))
        stop = None
        for tick in range(1, round((TIMEOUT + SETTLE) / DT) + 1):
            target = body.tick()
            row["t"] = round(tick * DT, 3)
            row["error"] = physics_error(d) if np.isfinite(target).all() else "nonfinite target"
            if row["error"]:
                break
            if on_tick is not None:
                on_tick(m, d, row["t"])
            if d.xmat[root, 8] < 0.5 or d.qpos[2] < 0.37 * m.key("stand").qpos[2]:
                row["fell"] = True
                row["reason"] = "fell"
                break
            gap = row["clearance_m"] = clearance(m, d, feet, along, far)
            if stop is None:
                if gap > STOP_MARGIN or (gap > 0 and row["t"] >= TIMEOUT):
                    stop = tick
                    row["cleared_s"] = row["t"]
                    body.start(("walk", 0.0, 0.0, 0.0, 0.0))  # runtime settle and hold
                elif row["t"] >= TIMEOUT:
                    row["reason"] = "timeout"
                    break
            elif gap <= 0:
                row["reason"] = "foot returned over finish"
                break
            elif tick - stop >= round((SETTLE - SUPPORT) / DT):
                if d.xmat[root, 8] <= 0.85 or not supported(m, d, feet, ground):
                    row["reason"] = "unstable stop"
                    break
                if tick - stop >= round(SETTLE / DT):
                    row["crossed"] = row["ok"] = True
                    break
        return row
    except SafetyStop as e:
        return dict(row, error=f"stop: {e.kind}")
    finally:
        hw.close()


def main():
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--policy", default="gait")
    mode.add_argument("--scripted-only", action="store_true")
    ap.add_argument("--seeds", type=positive, default=3)
    ap.add_argument("--jobs", type=positive, default=14)
    ap.add_argument("--realism", default="ideal", choices=["ideal", "datasheet"])
    ap.add_argument("--json")
    ap.add_argument("--bar-mm", type=int, choices=HURDLES_MM, help="optional policy screen at this bar height")
    ap.add_argument("--ramp-deg", type=int, choices=RAMPS_DEG, help="optional policy screen at this ramp angle")
    ap.add_argument("--min-rate", type=float, help="required fraction in each selected cell and direction (0 to 1)")
    ap.add_argument("--markdown", help="optional report path, e.g. docs/HURDLES.md")
    a = ap.parse_args()
    screen = {"hurdle": a.bar_mm, "ramp": a.ramp_deg}
    if any(screen.values()) != (a.min_rate is not None):
        ap.error("supply --min-rate with --bar-mm and/or --ramp-deg")
    if a.min_rate is not None and (a.scripted_only or not 0 < a.min_rate <= 1):
        ap.error("policy screening needs a policy and a rate in (0, 1]")
    ctrls = ["scripted"] if a.scripted_only else ["scripted", "policy"]
    try:
        policies = {} if a.scripted_only else {"walk": policy_digest(a.policy)}
    except ValueError as e:
        ap.error(str(e))
    seeds = range(a.seeds)
    meta = manifest("hurdles", seeds, policies, a.realism, controllers=ctrls, speed=SPEED, gap=START_GAP,
                    timeout=TIMEOUT, settle=SETTLE, support=SUPPORT, bars_mm=HURDLES_MM, ramps_deg=RAMPS_DEG,
                    stop_margin=STOP_MARGIN, screen=screen, min_rate=a.min_rate)
    cells = [(kind, size, way, ctrl) for kind, sizes in (("hurdle", HURDLES_MM), ("ramp", RAMPS_DEG))
             for size in sizes for way in ("forward", "sideways") for ctrl in ctrls]
    jobs = [(*cell, seed, a.policy, a.realism) for cell in cells for seed in seeds]
    fields = ("kind", "size", "way", "ctrl", "seed")
    rows = accounted(jobs, run_parallel(case, jobs, a.jobs, keep_going=True), fields)
    summary = []
    lines = ["# Obstacle screen (simulation)", "", f"Profile: {a.realism}. Policy: {a.policy if policies else 'none'}.",
             "Four feet clear within 15 s, followed by a supported stop. Small samples do not show reliability.", "",
             "| Obstacle | Direction | Controller | Passed | Falls | Invalid |", "|---|---|---|---|---|---|"]
    for cell in cells:
        group = [r for r in rows if tuple(r[k] for k in fields[:-1]) == cell]
        passed = sum(r["ok"] for r in group)
        falls = sum(bool(r.get("fell")) for r in group)
        invalid = sum(bool(r.get("error")) for r in group)
        kind, size, way, ctrl = cell
        summary.append(dict(zip(fields, cell), passed=passed, requested=a.seeds, falls=falls, invalid=invalid))
        unit = "mm" if kind == "hurdle" else "deg"
        lines.append(f"| {kind} {size} {unit} | {way} | {ctrl} | {passed}/{a.seeds} | {falls} | {invalid} |")
    valid = not any(r.get("error") for r in rows)
    required = [s for s in summary if s["ctrl"] == "policy" and s["size"] == screen[s["kind"]]]
    passed = None if a.min_rate is None else valid and bool(required) and all(
        s["passed"] >= a.min_rate * a.seeds for s in required)
    lines += ["", "Diagnostic only" if passed is None else
              f"Policy screen {screen} at {a.min_rate:.1%} in both directions: {'PASS' if passed else 'FAIL'}"]
    if not valid:
        lines.append("INVALID evaluation. Check the recorded errors.")
    text = "\n".join(lines)
    print(text)
    if a.markdown:
        Path(a.markdown).write_text(text + "\n", encoding="utf-8")
    save_json(a.json, dict(manifest=meta, requested=len(jobs), valid=valid, passed=passed, summary=summary, runs=rows))
    return int(not valid or passed is False)


if __name__ == "__main__":
    sys.exit(main())
