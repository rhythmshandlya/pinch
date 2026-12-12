"""Run the crab: real robot (on the Radxa ZERO 3W) or the simulated stand-in.

    python robot/run.py --sim                    # demo in the MuJoCo viewer
    python robot/run.py --sim --emote happy
    python robot/run.py --check                  # list servos + sensors, torque stays off
    Real motion requires a local --arm request. The physical power design remains on hold.
"""

import argparse
import logging
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crab.emotes import EMOTES, STAND  # noqa: E402
from crab.gait import _S, _T  # noqa: E402
from crab.params import JOINT_NAMES, PARAMS, servo_for  # noqa: E402
from robot.crab_robot import TEMP_STOP, V_NOMINAL, V_STOP, Crab, SafetyStop  # noqa: E402
from robot.servos import SERVO_IDS, supply_range  # noqa: E402

V, W = _S / _T, 1 / _T          # demo speeds scaled to this robot's size


def hardware_check(hw, out=print):
    """Ping all 18 bus servos and read the sensors. Torque is never switched on. Returns True if all is well."""
    ok = True
    try:
        states = hw.read_state()
    except OSError as exc:
        out(f"servo feedback unavailable: {exc}")
        bus = getattr(hw, "bus", None)
        if bus is not None:
            for joint, sid in SERVO_IDS.items():
                if not bus.ping(sid):
                    out(f"{sid:3d}  {joint:18s} MISSING")
        return False
    out(f"{'ID':>3s}  {'joint':18s} {'servo':8s} {'position':>9s} {'volts':>6s} {'temp':>5s}")
    for j in JOINT_NAMES:
        sid = SERVO_IDS[j]
        if sid not in states:
            out(f"{sid:3d}  {j:18s} {servo_for(j).name:8s}   MISSING - check its cable, ID and the hub")
            ok = False
            continue
        s = vars(states[sid])
        ok &= math.isfinite(s["position"]) and math.isfinite(s["temperature"]) and s["temperature"] <= TEMP_STOP
        if getattr(hw, "local_arm_required", False):
            low, high = supply_range(sid)
            ok &= max(low, V_STOP * V_NOMINAL[sid]) <= s["voltage"] <= high
        out(f"{sid:3d}  {j:18s} {servo_for(j).name:8s} {s['position']:8.2f}r {s['voltage']:5.1f}V {s['temperature']:4.0f}C")
    gyro, grav = hw.read_imu()
    level = grav[2] < -0.9
    out(f"IMU gravity {grav.round(2)} -> {'level' if level else 'NOT level (or IMU missing / mounted wrong way)'}")
    ok &= bool(level)
    batt = hw.battery_voltage() if hasattr(hw, "battery_voltage") else None
    if batt is None or not math.isfinite(batt):
        ok = False
        out("battery monitor unavailable (INA219)")
    else:
        ok &= PARAMS.battery_stop < batt <= 8.5
        out(f"battery {batt:.2f} V ({batt / 2:.2f} V per cell)" + ("  <- charge it" if batt < 7.0 else ""))
    if hasattr(hw, "monitor_fault") and (fault := hw.monitor_fault(fresh=True)):
        ok = False
        out(fault)
    out("ALL OK" if ok else "PROBLEMS FOUND (see above)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="use the simulator instead of the real servos")
    ap.add_argument("--emote", choices=sorted(EMOTES), help="play one emote and exit")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--check", action="store_true", help="list servos and sensors, then exit (torque stays off)")
    ap.add_argument("--arm", action="store_true", help="request the real demo locally after health checks")
    a = ap.parse_args()
    if not a.sim and not a.check and not a.arm:
        ap.error("the real demo requires an explicit --arm request")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    if a.sim:
        from robot.backends import SimBackend
        hw = SimBackend(render=True)
    else:
        from robot.backends import RealBackend
        hw = RealBackend(port=a.port)

    if a.check:
        try:
            return 0 if hardware_check(hw) else 1
        finally:
            hw.close()

    crab = Crab(hw)
    try:
        if a.sim:
            crab.start()
        elif crab.resume():
            crab.move_to(STAND, 2.0)
        else:
            return 1
        if a.emote:
            crab.play_emote(a.emote)
        else:
            for name in ("wave", "happy"):
                crab.play_emote(name)
            crab.walk((0.08 * V, 0, 0), 3)
            crab.walk((0, 0.10 * V, 0), 3)
            crab.walk((0, -0.10 * V, 0), 3)
            crab.walk((0, 0, 0.6 * W), 3)
            crab.play_emote("angry")
    except SafetyStop as e:
        logging.error("stopped for safety: %s", e)
        return 1
    except BaseException:
        crab.pause("demo interrupted")
        raise
    finally:
        crab.shutdown()


if __name__ == "__main__":
    sys.exit(main())
