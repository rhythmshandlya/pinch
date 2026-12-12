"""Bench records and calibration profiles, entirely offline. Positive controls use temporary fixtures."""

import io
import json
import sys
from contextlib import contextmanager, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from robot import bench, calibrate, servos
from robot.backends import BusBackend, bus_models
from robot.bus_emulator import EmulatedPort
from robot.feetech_bus import BusError

raises = TestCase().assertRaises


@contextmanager
def _files():
    with TemporaryDirectory() as temp:
        root = Path(temp)
        with (patch.object(bench, "RESULTS", root / "phase3.json"),
              patch.object(bench, "ELECTRONICS", root / "electronics.toml"),
              patch.object(servos, "CAL_FILE", root / "calibration.json")):
            bench.ELECTRONICS.write_text("[measured]\n", encoding="utf-8")
            yield


def _control():
    # Exercise the real writer and JSON round trip. The records only claim measurement in the isolated test folder.
    bench.save("regulator", dict(module="test fixture", min_input_v=6.0, readings={"6.0": 4.7, "6.5": 4.75, "7.0": 5.0}),
               rehearse=False)
    for sid, v, trace in ((1, 7.4, "a"), (13, 5.0, "b")):
        rows = [dict(t=t, temperature=30 + t // 600, voltage=v, load=0.15, position=1.57) for t in range(0, 3601, 5)]
        bench.save("heat", dict(minutes=60, every_s=5, limit_c=70, peak_c=36, surface_c=35, log=rows),
                   sid=sid, rehearse=False)
        bench.save("track", dict(logs=1, traces=[trace * 64], deg_rms=2.0), sid=sid, rehearse=False)
        bench.save("delay", dict(read_rtt_ms=1.0, command_to_motion_ms=5.0, repeats=20, motions=20),
                   sid=sid, rehearse=False)
        bench.record_measured(f"servo{sid}_command_to_motion_ms", 5.0, "test fixture")
    return bench.load()


def _report(records):
    out = io.StringIO()
    with patch.object(bench, "load", return_value=records), redirect_stdout(out):
        status = bench.report(None)
    assert status in (0, 1)
    if status:
        assert "open" in out.getvalue()
    return status


def test_short_legacy_record_cannot_pass():
    sample = dict(track={"deg_rms": 1}, heat_1={"minutes": 0.1, "limit_c": 70, "peak_c": 30, "surface_c": 30},
                  regulator={"ok": True, "readings": {"6.5": 5.0}}, delay_1={"command_to_motion_ms": None})
    with _files():
        assert _report(sample) == 1
        assert _report({}) == 1
        assert _report(None) == 1
        bench.RESULTS.write_text("{", encoding="utf-8")
        with redirect_stdout(io.StringIO()):
            assert bench.report(None) == 1


def test_complete_control_and_each_required_record():
    with _files():
        records = _control()
        assert len(records) == 7 and _report(records) == 0
        for key, record in records.items():
            assert _report({k: v for k, v in records.items() if k != key}) == 1, key
            for bad in (None, {}, dict(record, source="rehearsal"), dict(record, source="synthetic")):
                assert _report({**records, key: bad}) == 1, key
            if key.endswith("_13"):
                assert _report({**records, key: dict(record, id=1)}) == 1
                assert _report({**records, key: dict(record, actuator="sts3215")}) == 1
        bench.record_measured("servo1_command_to_motion_ms", 6, "mismatch")
        assert _report(records) == 1


def test_report_recomputes_checks_from_observations():
    with _files():
        records = _control()

        def reject(key, **changes):
            assert _report({**records, key: {**records[key], **changes}}) == 1, key

        for value in (None, 0, -1, True, "5", float("nan"), float("inf")):
            reject("delay_1", command_to_motion_ms=value)
            reject("delay_13", read_rtt_ms=value)
        reject("delay_1", motions=19)
        reject("track_13", traces=records["track_1"]["traces"])
        reject("track_1", logs=2, traces=["a" * 64, "a" * 64])
        reject("track_1", logs=0)
        for rms in (-0.1, 2.1, "1.2", float("nan")):
            reject("track_13", deg_rms=rms)
        rows = records["heat_1"]["log"]
        reject("heat_1", minutes=0.1)
        reject("heat_1", log=rows[:-1])
        reject("heat_1", log=rows[-5:])
        reject("heat_1", log=rows[:10] + rows[100:])
        reject("heat_1", log=[dict(rows[0], voltage=8.4), *rows[1:]])
        reject("heat_1", log=[dict(rows[0], temperature=70), *rows[1:]])
        reject("heat_13", surface_c=48.1)
        reject("heat_13", limit_c=36)
        reject("regulator", module="7Semi BO-10188")
        reject("regulator", module="7Semi AP64500")
        reject("regulator", min_input_v=7.0)
        reject("regulator", readings={"6.5": 5.0}, ok=True)
        reject("regulator", readings={"6.0": 4.8, "6.5": 4.74, "7.0": 5.0}, ok=True)


def test_rehearsal_has_separate_files_and_cannot_replace_measurements():
    with _files(), redirect_stdout(io.StringIO()):
        records = _control()
        before = bench.ELECTRONICS.read_bytes()
        with patch.object(sys, "argv", ["bench", "heat", "--id", "13", "--rehearse", "--minutes", "0.0001"]):
            bench.main()
        assert bench.load() == records
        assert bench.ELECTRONICS.read_bytes() == before
        rehearsal = json.loads(bench.RESULTS.with_name("phase3_rehearsal.json").read_text(encoding="utf-8"))
        assert rehearsal["heat_13"]["source"] == "rehearsal"
        assert _report({**records, **rehearsal}) == 1


def test_full_hour_and_delay_collectors_round_trip_using_emulated_port():
    # Fast-forward the clock and inject movement only on a goal. No serial port or project files.
    args = SimpleNamespace(id=1, rehearse=True, verified_supply=True, angle=1.0, minutes=60, every=5, repeats=2)
    bus = bench.open_bus(args)
    args.rehearse = False
    servo = bus.port.servos[1]
    servo._put("present_voltage", 74)

    def move(goals):
        servo._put("present_position", servo.m.rad_to_raw(goals[1]))

    clock = SimpleNamespace(monotonic=iter(range(0, 3601, 5)).__next__, sleep=lambda _: None,
                            perf_counter=iter(i / 1000 for i in range(20)).__next__, strftime=lambda _: "fixture")
    with (_files(), patch.object(bench, "time", clock), patch.object(bench, "open_bus", return_value=bus),
          patch.object(bus, "goal_positions", side_effect=move), redirect_stdout(io.StringIO())):
        _control()
        with patch("builtins.input", return_value="34"):
            bench.heat(args)
        assert bench.delay(args) == 0
        records = bench.load()
        assert records["heat_1"]["peak_c"] == 32 and len(records["heat_1"]["log"]) == 721
        assert records["delay_1"]["motions"] == 2
        assert _report(records) == 0
        assert servo._get("torque_enable") == 0


def test_imported_bam_logs_stay_separate_and_require_declared_source():
    # The protocol is shared. Each actuator needs its own measured trajectory.
    def logs(folder):
        return SimpleNamespace(logs=[{"entries": [{"position": 0.1 if folder == "leg" else 0.2}]}])

    def rollout(log, **kwargs):
        return [log["entries"][0]["position"]], None, None

    fake = {"bam.logs": SimpleNamespace(Logs=logs), "bam.model": SimpleNamespace(load_model=lambda _: None),
            "bam.simulate": SimpleNamespace(Simulator=lambda _: SimpleNamespace(rollout_log=rollout))}
    with _files(), patch.dict(sys.modules, fake), redirect_stdout(io.StringIO()):
        args = SimpleNamespace(params="sts3215.json", logdir="leg", id=None, measured=False)
        bench.track(args)
        assert not bench.RESULTS.exists()
        args.measured = True
        bench.track(args)
        args.id = 13
        with raises(ValueError):
            bench.track(args)
        args.params, args.logdir = "sts3032.json", "arm"
        bench.track(args)
        records = bench.load()
        assert set(records) == {"track_1", "track_13"}
        assert all(bench._track_ok(r) for r in records.values())
        assert records["track_1"]["traces"] != records["track_13"]["traces"]


def test_motor_guard_checks_before_enable_and_releases_even_on_exception():
    args = SimpleNamespace(id=1, rehearse=True, verified_supply=False)
    bus = bench.open_bus(args)
    args.rehearse = False
    with patch.object(bench, "open_bus", return_value=bus) as opened:
        with raises(ValueError), bench._motor(args):
            raise AssertionError("missing independent supply verification accepted")
        opened.assert_not_called()
        args.verified_supply = True
        bus.port.servos[1]._put("present_voltage", 84)
        with patch.object(bus, "write", wraps=bus.write) as writes:
            with raises(ValueError), bench._motor(args):
                raise AssertionError("out-of-range supply accepted")
            assert not any(c.args[1:] == ("torque_enable", 1) for c in writes.call_args_list)
        bus.port.servos[1]._put("present_voltage", 74)
        with raises(OSError), bench._motor(args):
            assert bus.port.servos[1]._get("torque_enable") == 1
            raise OSError("read failed")
        assert bus.port.servos[1]._get("torque_enable") == 0


def _backend(count):
    specs = bus_models()
    return BusBackend(EmulatedPort(specs, range(1, count + 1)), specs, clock=lambda _dt: None)


def test_backbone_uses_only_required_ids_and_never_replaces_full_calibration():
    with _files():
        full = calibrate.measure_offsets(_backend(18), samples=1)
        assert len(full.offset) == len(full.sign) == 18
        full.save()
        before = servos.CAL_FILE.read_bytes()
        hw = _backend(12)
        legs = calibrate.measure_offsets(hw, profile="legs-only", samples=2)
        assert len(legs.offset) == len(legs.sign) == 12
        assert all(ids == tuple(range(1, 13)) for _, ids in hw.bus.port.log)
        legs.save(calibrate.calibration_path("legs-only"))
        assert servos.CAL_FILE.read_bytes() == before
        with raises(ValueError):
            calibrate.check_directions(hw, legs, ask=lambda _: None)
        with raises(BusError):
            calibrate.measure_offsets(hw, samples=1)  # explicit legs-only must not weaken the next full check


def test_missing_stale_or_motionless_required_servos_fail_calibration():
    for count, profile in ((17, "full"), (11, "legs-only")):
        with raises(BusError):
            calibrate.measure_offsets(_backend(count), profile=profile, samples=1)
    hw = _backend(12)
    cal = calibrate.measure_offsets(hw, profile="legs-only", samples=1)
    with raises(ValueError):
        calibrate.check_directions(hw, cal, ask=lambda _: None, log=lambda _: None, profile="legs-only")
    del hw.bus.port.servos[2]
    with raises(ValueError):
        calibrate.measure_offsets(hw, profile="legs-only", samples=1)
