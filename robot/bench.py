"""Offline checks for the two reference servos and the regulator. No report authorizes hardware use.

    python robot/bench.py plan
    python robot/bench.py heat --id 1 --rehearse --minutes 0.01
    python robot/bench.py delay --id 13 --rehearse --repeats 1
    python robot/bench.py report

Heat and delay read the servo bus. Physical runs require --verified-supply after independent
verification of the exact part and supply. The software can only check sampled feedback.
For BAM tracking and regulator imports, --measured attests that the source is an actual
bench measurement. Without that flag, imported data stays in the rehearsal file.
The report checks provenance declarations and internal consistency. It cannot authenticate
an edited file or independently establish which servo was attached.
"""

import argparse
import hashlib
import json
import math
import statistics
import sys
import time
import tomllib
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from robot.feetech_bus import MODELS, FeetechBus  # noqa: E402
from robot.servos import supply_range  # noqa: E402

RESULTS = ROOT / ".ops" / "bench" / "phase3.json"
ELECTRONICS = ROOT / "configs" / "electronics.toml"
CHECKS = dict(track_deg_rms=2.0, surface_c=48.0, rail_v_min=4.75, rail_input_v=6.5)
# IDs and product labels identify the bench specimens. Both use the STS3215 protocol.
ACTUATORS = {1: "sts3215", 13: "sts3032"}
RAIL_POINTS = ("6.0", "6.5", "7.0")


def load():
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}


def save(key, value, *, rehearse, sid=None):
    path = RESULTS.with_name("phase3_rehearsal.json") if rehearse else RESULTS
    path.parent.mkdir(parents=True, exist_ok=True)
    records = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if sid is not None:
        key = f"{key}_{sid}"
        value = dict(value, id=sid, actuator=ACTUATORS[sid])
    records[key] = dict(value, source="rehearsal" if rehearse else "measured")
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(records, indent=1, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def record_measured(name, value, note):
    """Write `name = value  # note` into configs/electronics.toml's [measured] table (added at the end if missing)."""
    lines = ELECTRONICS.read_text(encoding="utf-8").splitlines()
    entry = f"{name} = {value}  # {note}"
    if "[measured]" not in lines:
        lines += ["", "[measured]", entry]
    else:
        i = lines.index("[measured]") + 1
        j = i
        while j < len(lines) and not lines[j].startswith("["):
            j += 1
        block = [ln for ln in lines[i:j] if not ln.startswith(f"{name} =")]
        lines[i:j] = block[:len(block) - (1 if block and not block[-1].strip() else 0)] + [entry] + ([""] if j < len(lines) else [])
    ELECTRONICS.write_text("\n".join(lines) + "\n", encoding="utf-8")


def open_bus(a):
    model = MODELS["sts3215"]                    # the STS series shares one register map (STS3215 and STS3032)
    if a.rehearse:
        from robot.bus_emulator import EmulatedPort
        return FeetechBus(EmulatedPort(model, [a.id]), model)
    import serial  # pip install pyserial
    return FeetechBus(serial.Serial(a.port, baudrate=1_000_000, timeout=0.05), model)


def plan(_a):
    print("""Bench evidence checklist
  * STS3215 leg ID 1 and STS3032 arm ID 13 each need separate tracking, heat and delay records.
  * Keep hardware off until the exact part, supply and protection are verified. Do not use a
    full 2S pack directly on the selected leg servo. An EEPROM limit is not a voltage rating.
  * Use --rehearse with heat or delay for offline checks. Report ignores rehearsal files.
  * Compare each set of measured pendulum logs with its own fitted BAM model, for example
      python robot/bench.py track --id 1 --logdir bench/logs --params bench/sts3215.json --measured
      python robot/bench.py track --id 13 --logdir bench/logs_arm --params bench/sts3032.json --measured
  * The configured regulator module has a 7 V minimum input. The historical low-input check
    remains open until a compatible module has independent measurements. Import existing
    qualified records only with regulator --measured.
  * Use report to check the records. Physical release requires separate engineering review.""")


def _number(x):
    try:
        return type(x) in (int, float) and math.isfinite(x)
    except OverflowError:
        return False


def _voltage_ok(sid, v):
    lo, hi = supply_range(sid)
    return _number(v) and lo <= v <= hi


def _state(bus, sid, limit):
    s = bus.state(sid)
    if not _voltage_ok(sid, s["voltage"]):
        raise ValueError(f"ID {sid} supply outside the bench window")
    if not _number(s["temperature"]) or not 0 <= s["temperature"] < limit:
        raise ValueError(f"ID {sid} invalid temperature or protection limit reached")
    return s


@contextmanager
def _motor(a):
    if not a.rehearse and not a.verified_supply:
        raise ValueError("verify the exact actuator and supply before using --verified-supply")
    bus = open_bus(a)
    try:
        limit = bus.read(a.id, "max_temp")
        s = _state(bus, a.id, limit)
        # Avoid resuming an old target when torque returns.
        bus.goal_positions({a.id: s["position"]})
        bus.write(a.id, "torque_enable", 1)
        yield bus, limit
    finally:
        try:
            bus.write(a.id, "torque_enable", 0)
        finally:
            if hasattr(bus.port, "close"):
                bus.port.close()


def heat(a):
    if not all(_number(x) and x > 0 for x in (a.minutes, a.every)) or not _number(a.angle):
        raise ValueError("heat needs positive duration and sample interval and a finite angle")
    rows = []
    with _motor(a) as (bus, limit):
        bus.goal_positions({a.id: a.angle})
        t0 = None
        while True:
            s = _state(bus, a.id, limit)
            now = time.monotonic()
            if t0 is None:
                t0 = now
            elapsed = now - t0
            rows.append(dict(t=elapsed, **{k: s[k] for k in ("temperature", "voltage", "load", "position")}))
            print(f"\r{elapsed / 60:5.1f} min  {s['temperature']:4.0f} C  {s['voltage']:4.1f} V  load {s['load']:+.2f}", end="")
            remaining = a.minutes * 60 - elapsed
            if remaining <= 0:
                break
            time.sleep(min(a.every, remaining))
    print()
    peak = max(r["temperature"] for r in rows)
    surface = None if a.rehearse else float(input("Highest measured case or nearby printed surface temperature (C)? "))
    save("heat", dict(minutes=a.minutes, every_s=a.every, peak_c=peak, limit_c=limit, surface_c=surface, log=rows),
         rehearse=a.rehearse, sid=a.id)
    print(f"peak {peak:.0f} C (limit {limit} C), surface {surface} C")


def delay(a):
    if a.repeats <= 0:
        raise ValueError("delay needs positive repeats")
    rtt, motion = [], []
    with _motor(a) as (bus, limit):
        for _ in range(a.repeats):
            t = time.perf_counter()
            bus.read(a.id, "present_position")
            rtt.append(time.perf_counter() - t)
        for k in range(a.repeats):
            start = _state(bus, a.id, limit)["position"]
            goal = start + (0.2 if k % 2 == 0 else -0.2)
            t = time.perf_counter()
            bus.goal_positions({a.id: goal})
            while time.perf_counter() - t < 0.5:
                if abs(_state(bus, a.id, limit)["position"] - start) > 0.009:
                    motion.append(time.perf_counter() - t)
                    break
            time.sleep(0.3)
    r = dict(read_rtt_ms=1000 * statistics.median(rtt), repeats=a.repeats, motions=len(motion),
             command_to_motion_ms=1000 * statistics.median(motion) if motion else None)
    save("delay", r, rehearse=a.rehearse, sid=a.id)
    print(r)
    if not _delay_ok(r):
        return 1
    if not a.rehearse:
        record_measured(f"servo{a.id}_command_to_motion_ms", r["command_to_motion_ms"],
                        f"robot/bench.py delay, median of {len(motion)}, {time.strftime('%Y-%m-%d')}")
    return 0


def regulator(a):
    print("Import existing data only. The 7Semi BO-10188 minimum is 7 V, above the two lowest test points.")
    module = input("Qualified replacement regulator part number? ").strip()
    min_v = float(input("Replacement module's documented minimum input voltage? "))
    if not _replacement(module, min_v):
        raise ValueError("identify a compatible replacement for the 7Semi BO-10188")
    rows = {vin: float(input(f"Recorded rail voltage at {vin} V input? ")) for vin in RAIL_POINTS}
    save("regulator", dict(module=module, min_input_v=min_v, readings=rows), rehearse=not a.measured)
    return 0 if _rail_ok(rows) else 1


def track(a):
    """Compare with BAM (github.com/Rhoban/bam) using the measured positions in each processed log."""
    import numpy as np
    from bam.logs import Logs
    from bam.model import load_model
    from bam.simulate import Simulator
    label = Path(a.params).stem.lower()
    inferred = next((i for i, name in ACTUATORS.items() if name == label), None)
    sid = a.id if a.id is not None else inferred
    if sid is None or (inferred is not None and inferred != sid):
        raise ValueError("tracking requires a matching --id and fitted actuator")
    model = load_model(a.params)
    errs, traces = [], []
    for log in Logs(a.logdir).logs:
        q, _, _ = Simulator(model).rollout_log(log, reset_period=None, simulate_control=True)
        positions = np.asarray([e["position"] for e in log["entries"]], dtype="<f8")
        if not positions.size or positions.shape != np.shape(q):
            raise ValueError("empty or mismatched BAM log")
        traces.append(hashlib.sha256(positions.tobytes()).hexdigest())
        errs.append(np.asarray(q) - positions)
    if not errs:
        raise ValueError("no BAM logs")
    e = np.degrees(np.sqrt(np.mean(np.concatenate(errs) ** 2)))
    save("track", dict(deg_rms=float(e), logs=len(errs), traces=traces), rehearse=not a.measured, sid=sid)
    print(f"model vs measured: {e:.2f} deg RMS over {len(errs)} logs (check <= {CHECKS['track_deg_rms']})")


def _measured(record, sid=None):
    if not isinstance(record, dict) or record.get("source") != "measured":
        return False
    if record.get("rehearse") or record.get("synthetic"):
        return False
    return sid is None or (type(record.get("id")) is int and record["id"] == sid and record.get("actuator") == ACTUATORS[sid])


def _track_ok(r):
    traces = r.get("traces")
    return (_number(r.get("deg_rms")) and 0 <= r["deg_rms"] <= CHECKS["track_deg_rms"]
            and type(r.get("logs")) is int and r["logs"] > 0
              and isinstance(traces, list) and len(traces) == r["logs"]
              and all(isinstance(t, str) and len(t) == 64 and all(c in "0123456789abcdef" for c in t) for t in traces)
              and len(set(traces)) == len(traces))


def _heat_ok(r, sid):
    rows = r.get("log")
    if not (isinstance(rows, list) and len(rows) >= 3
            and all(_number(r.get(k)) for k in ("minutes", "every_s", "peak_c", "limit_c", "surface_c"))
            and r["minutes"] >= 60 and r["every_s"] > 0 and 0 <= r["surface_c"] <= CHECKS["surface_c"]
            and 0 <= r["peak_c"] < r["limit_c"]):
        return False
    for row in rows:
        if not (isinstance(row, dict) and all(_number(row.get(k)) for k in ("t", "voltage", "temperature", "load", "position"))
                and _voltage_ok(sid, row["voltage"]) and row["temperature"] >= 0):
            return False
    # A nominal hour and the last few samples do not establish coverage. Allow one sampling interval of jitter.
    return (rows[0]["t"] == 0 and rows[-1]["t"] >= r["minutes"] * 60
            and all(0 < b["t"] - a["t"] <= 2 * r["every_s"] for a, b in zip(rows, rows[1:]))
            and r["peak_c"] == max(row["temperature"] for row in rows))


def _delay_ok(r):
    return (type(r.get("repeats")) is int and type(r.get("motions")) is int and r["motions"] == r["repeats"] > 0
            and all(_number(r.get(k)) and r[k] > 0 for k in ("read_rtt_ms", "command_to_motion_ms")))


def _replacement(name, min_v):
    if not isinstance(name, str) or not name.strip() or not _number(min_v) or not 0 < min_v <= float(RAIL_POINTS[0]):
        return False
    # BO-10188 has a 7 V minimum (configs/electronics.toml, regulator_5v.module_min_input_v).
    part = "".join(c for c in name.lower() if c.isalnum())
    return "bo10188" not in part and "7semiap64500" not in part


def _rail_ok(rows):
    # The old boolean 'ok' could disagree with the actual readings.
    return (isinstance(rows, dict) and all(_number(rows.get(v)) and 0 < rows[v] <= float(v) for v in RAIL_POINTS)
            and rows[str(CHECKS["rail_input_v"])] >= CHECKS["rail_v_min"])


def report(_a):
    try:
        records = load()
        measured = tomllib.loads(ELECTRONICS.read_text(encoding="utf-8")).get("measured", {})
    except (OSError, ValueError) as exc:
        print(f"open  unreadable bench or electronics file: {exc}")
        return 1
    if not isinstance(records, dict) or not isinstance(measured, dict):
        print("open  malformed bench or measured electronics records")
        return 1
    checks = []
    seen = set()
    for sid, actuator in ACTUATORS.items():
        for kind in ("track", "heat", "delay"):
            key = f"{kind}_{sid}"
            r = records.get(key)
            if not _measured(r, sid):
                checks.append((False, f"{key} missing measured {actuator} record for ID {sid}"))
            elif kind == "track":
                ok = _track_ok(r)
                checks.append((ok and seen.isdisjoint(r["traces"]), f"{key} distinct measured logs, RMS <= 2 degrees"))
                if ok:
                    seen.update(r["traces"])
            elif kind == "heat":
                checks.append((_heat_ok(r, sid), f"{key} complete hour within limits, surface <= 48 C"))
            else:
                v = measured.get(f"servo{sid}_command_to_motion_ms")
                checks.append((_delay_ok(r) and _number(v) and v == r["command_to_motion_ms"],
                               f"{key} positive round trip and all motions, matching electronics.toml"))
    rail = records.get("regulator")
    checks.append((_measured(rail) and _replacement(rail.get("module"), rail.get("min_input_v")) and _rail_ok(rail.get("readings")),
                   "replacement regulator only, >= 4.75 V at 6.5 V in"))
    print("The historical rail check cannot qualify the 7Semi BO-10188 (7 V minimum input).")
    for ok, name in checks:
        print(f"{'PASS' if ok else 'open':5s} {name}")
    return 0 if all(ok for ok, _ in checks) else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "report"):
        sub.add_parser(name)
    h = sub.add_parser("heat")
    d = sub.add_parser("delay")
    for p in (h, d):
        p.add_argument("--id", type=int, choices=ACTUATORS, required=True)
        p.add_argument("--port", default="/dev/ttyUSB0")
        p.add_argument("--rehearse", action="store_true")
        p.add_argument("--verified-supply", action="store_true",
                       help="confirm exact actuator and independent verification of supply throughout the test")
    h.add_argument("--minutes", type=float, default=60.0)
    h.add_argument("--angle", type=float, default=1.5708, help="rad: the pendulum level")
    h.add_argument("--every", type=float, default=5.0)
    d.add_argument("--repeats", type=int, default=20)
    t = sub.add_parser("track")
    t.add_argument("--logdir", required=True)
    t.add_argument("--params", required=True)
    t.add_argument("--id", type=int, choices=ACTUATORS, help="defaults to the ID for sts3215.json or sts3032.json")
    for p in (t, sub.add_parser("regulator")):
        p.add_argument("--measured", action="store_true", help="attest that imported data is from the physical bench")
    a = ap.parse_args()
    try:
        return {"plan": plan, "heat": heat, "delay": delay, "regulator": regulator, "track": track, "report": report}[a.cmd](a)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))


if __name__ == "__main__":
    sys.exit(main() or 0)
