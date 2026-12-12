"""A bench must earn its successes and preserve the complete requested denominator."""

import contextlib
import io
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot.backends import SimBackend
from sim.benches import hurdles, integrity, righting, worlds


def test_explicit_candidates_are_required():
    environment = SimpleNamespace(environ={"PINCH_GAIT_POLICY": "absent-test-policy"})
    for bench, args in [(hurdles, ["--policy", "absent-test-policy"]), (righting, ["--policy", "absent-test-policy"]),
                        (righting, ["--starts", "0"]), (worlds, ["unknown-test-scenario"]), (worlds, ["touch"])]:
        with patch.object(integrity, "os", environment), patch.object(sys, "argv", ["bench", *args]), \
                contextlib.redirect_stderr(io.StringIO()), patch.object(bench, "run_parallel") as pool:
            try:
                bench.main()
            except SystemExit as exc:
                assert exc.code == 2
            else:
                raise AssertionError("invalid invocation did not fail")
            pool.assert_not_called()
    with patch.object(integrity, "os", environment):
        assert all(p is None for p in integrity.world_policies(scripted_only=True).values())


def test_hurdle_reach_and_finish_are_measured_from_feet():
    for way in ("forward", "sideways"):
        m, along, near = hurdles.world("hurdle", 18, way, 0)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key("stand").id)
        mujoco.mj_forward(m, d)
        assert integrity.reset_error(m, d) is None
        feet = [m.geom(f).id for f in integrity.FEET]
        reach = max(d.geom_xpos[feet, :2] @ along + m.geom_size[feet, 0])
        assert abs(near - reach - 0.03) < 1e-9
        assert abs(d.geom("bar").xpos[:2] @ along - 0.006 - near) < 1e-9
        d.qpos[:2] += along * 0.04
        mujoco.mj_forward(m, d)
        assert "penetration" in integrity.reset_error(m, d)
        if way == "sideways":
            d.qpos[:2] = along * (near + 0.121)    # old body-centre finish leaves trailing feet behind
            mujoco.mj_forward(m, d)
            assert hurdles.clearance(m, d, feet, along, near + 0.012) < 0
            d.qpos[:2] += along * 0.1
            mujoco.mj_forward(m, d)
            assert hurdles.clearance(m, d, feet, along, near + 0.012) > 0


def test_righting_clear_drop_and_physics_tripwires():
    m = mujoco.MjModel.from_xml_path(str(integrity.MODEL))
    rng = np.random.default_rng(5006)
    rng.uniform(size=1 + m.nbody + m.nu)  # match the friction, mass and strength draws
    hw = SimBackend(model=m)
    try:
        _, lift = righting.prepare_drop(hw, rng)
        assert lift > 0.07
        assert integrity.reset_error(m, hw.d) is None
        hw.d.qpos[2] -= lift
        mujoco.mj_forward(m, hw.d)
        assert "penetration" in integrity.reset_error(m, hw.d)
        hw.d.warning[0].number = 1
        assert "warning" in integrity.physics_error(hw.d)
        hw.d.warning[0].number = 0
        hw.d.qvel[0] = np.nan
        assert "nonfinite" in integrity.physics_error(hw.d)
    finally:
        hw.close()


def test_recovery_deadline_and_hold():
    assert righting.recovered(2.0, 2.0)
    assert not righting.recovered(2.02, 2.0)
    assert not righting.recovered(1.0, 1.98)
    assert not righting.recovered(None, 10.0)


def test_righting_requires_full_evidence_and_196_of_200():
    for starts, successes, invalid, expected in [(2, 2, False, 1), (200, 195, False, 1),
                                                  (200, 196, False, 0), (200, 196, True, 1)]:
        jobs = [(ctrl, 5000 + i) for ctrl in ("swing", "policy") for i in range(starts)]
        rows = [dict(ctrl=c, seed=s, ok=c == "policy" and s - 5000 < successes,
                     model_sha256="digest", error=None) for c, s in jobs]
        if invalid:
            rows[0] = None  # paired baseline worker lost, even if the policy met its target
        with patch.object(sys, "argv", ["righting", "--starts", str(starts)]), \
                patch.object(righting, "run_parallel", return_value=rows), patch.object(righting, "manifest"), \
                patch.object(righting, "policy_digest"), contextlib.redirect_stdout(io.StringIO()):
            assert righting.main() == expected


def test_motion_cannot_drop_a_seed_or_accept_a_mismatch():
    jobs = [("policy", i) for i in range(4)]
    rows = integrity.accounted(jobs, [dict(ctrl="policy", seed=0, ok=True, error=None, model_sha256="digest"),
                                    dict(ctrl="policy", seed=2, ok=True),
                                    dict(ctrl="policy", seed=2, ok=True, error=None)], ("ctrl", "seed"))
    assert [r["seed"] for r in rows] == list(range(4))
    assert sum(r["ok"] for r in rows) == 1
    assert rows[2]["error"] == "incomplete worker evidence"
    assert all(r["error"] for r in rows[1:])


def test_manifest_binds_cache_to_inputs():
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / "runs.jsonl"
        with patch.object(integrity.subprocess, "check_output", side_effect=[b"", b"commit", b"diff"]):
            meta = integrity.manifest("worlds", [0], {"walk": "abc"}, "ideal", scenario="touch")
        key = meta.pop("sha256")
        assert integrity.digest(meta) == key
        r = worlds.failed("touch", 0, "unplaceable", "no room")
        record = worlds.cache_record(key, r)
        tampered = dict(record, result=dict(r, ok=True))
        log.write_text("\n".join(map(json.dumps, [r, record, tampered])) + '\n{"truncated"', encoding="utf-8")
        assert len(worlds.resume(log, key)[("touch", 0)]) == 1
        for k in ("commit", "diff_sha256", "compiled_base_sha256", "cad_sha256", "policies", "settings", "realism",
                  "configs_sha256", "seeds", "mujoco"):
            assert not worlds.resume(log, integrity.digest(dict(meta, **{k: "changed"})))


def test_worlds_retain_lost_and_unplaceable_runs_and_replacements():
    sc = next(s for s in worlds.all_scenarios() if s.name == "touch")

    def workers(fn, jobs, **kwargs):
        if len(jobs) == 2:
            return [worlds.failed("touch", 0, "unplaceable", "no room")]  # truncated result list
        return [dict(scenario="touch", seed=1, ok=True, error=None, asserts=[dict(name="touch", ok=True)] * len(sc.asserts),
                     model_sha256="digest", world="test-0037", kind="desk")]

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "out.json"
        argv = ["worlds", "touch", "-n", "2", "--scripted-only", "--json", str(path)]
        with patch.object(sys, "argv", argv), patch.object(worlds, "run_parallel", side_effect=workers) as pool, \
                contextlib.redirect_stdout(io.StringIO()), patch.object(worlds, "manifest", return_value={"sha256": "v1"}):
            assert worlds.main() == 1
            assert worlds.main() == 1
            assert pool.call_count == 2  # second invocation resumed the original failures and replacement
        report = json.loads(path.read_text(encoding="utf-8"))
        assert report["requested"] == len(report["runs"]) == report["summary"]["touch"]["runs"] == 2
        assert report["summary"]["touch"]["invalid"] == 2
        assert report["summary"]["touch"]["passed"] == 0
        assert report["replacements"][0]["ok"]
        assert not report["valid"] and not report["passed"]
