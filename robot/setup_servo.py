"""Prepare ONE new servo at a time, before it goes into the robot.

    python robot/setup_servo.py --id 2 --rehearse      # emulated new servo

1. Use rehearsal until the exact servo and compatible supply have been verified. The proposed raw
   2S pack exceeds the listed leg servo rating. Do not power either variant directly from that pack.
2. The script sets its ID, writes the settings below (its voltage limits, and for an arm servo its torque limit),
   and leaves torque off. Physical setup requires --verified-supply.
3. Centering and horn installation await a reviewed mechanical procedure.

Register values are explained in hardware/electronics.md.
"""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crab.params import PARAMS, servo_for  # noqa: E402
from robot.feetech_bus import MODELS, FeetechBus  # noqa: E402
from robot.servos import SERVO_IDS, supply_range  # noqa: E402

SETTINGS = {           # register -> value
    "p_gain": 32, "i_gain": 0, "d_gain": 0,
    "return_delay": 0,
}
# The claw servos: a squeeze held past the overload threshold drops to the protective torque, so a stalled grip (a toy,
# or a child's finger) does not hold the full limit. LeRobot's SO-101 follower and DeepMind's mujoco_playground SO-101
# write Overload_Torque 25 into their gripper servo for the same reason ("25 % torque when overloaded")
CLAW_SETTINGS = {"overload_torque": 25}
# read back from every servo and logged: the dead band feeds the simulator's servo model, the protection values tell
# whether a leg can lose torque in a long hard hold (the get-up)
REPORT = ("cw_dead_zone", "ccw_dead_zone", "overload_torque", "protection_time", "protective_torque")
# Registers 14/15 use tenths of a volt. A protection setting cannot extend a rated supply range.


def voltage_limits(sid):
    """(max, min) input voltage in 0.1 V for the servo that gets this ID (robot/servos.py SERVO_IDS)."""
    joint = {v: k for k, v in SERVO_IDS.items()}.get(sid)
    if joint is None:
        raise SystemExit(f"ID {sid} is not one of the robot's servos (1-{len(SERVO_IDS)})")
    low, high = supply_range(sid)
    if servo_for(joint).name == "STS3215M6":
        low = max(low, 5.5)  # retain the existing conservative leg undervoltage setting
    return round(high * 10), round(low * 10)


def setup(bus: FeetechBus, target_id: int, current_id: int = 1, log=print, torque_permille=None, claw=False):
    """... torque_permille: the arm servos' child-safety torque limit (configs/electronics.toml
    arm_servo.torque_limit_permille), written to the EEPROM maximum (kept at power-up) and the live limit.
    claw: also write CLAW_SETTINGS (the stalled-grip protection)."""
    if not bus.ping(current_id):
        raise SystemExit(f"no servo answers at ID {current_id} - is exactly one servo connected and powered?")
    bus.write(current_id, "torque_enable", 0)
    if bus.read(current_id, "torque_enable") != 0:
        raise SystemExit("cannot confirm torque off")
    if current_id != target_id:
        bus.set_id(current_id, target_id)
        time.sleep(0.02)
    sid = target_id
    if not bus.ping(sid):
        raise SystemExit("ID change failed")
    bus.write(sid, "lock", 0)
    for reg, val in {**SETTINGS, **(CLAW_SETTINGS if claw else {})}.items():
        bus.write(sid, reg, val)
    vmax, vmin = voltage_limits(sid)
    bus.write(sid, "max_voltage", vmax)
    bus.write(sid, "min_voltage", vmin)
    if torque_permille is not None:
        bus.write(sid, "max_torque", int(torque_permille))
    bus.write(sid, "lock", 1)
    if torque_permille is not None:
        bus.write(sid, "torque_limit", int(torque_permille))
        log(f"torque limited to {torque_permille / 10:.0f} % (arm servo)")
    got = {r: bus.read(sid, r) for r in REPORT if r in bus.model_of(sid).reg}
    if got:
        step = 360.0 / bus.model_of(sid).steps
        log(f"dead zone {got['cw_dead_zone']}/{got['ccw_dead_zone']} steps (+-{max(got['cw_dead_zone'], got['ccw_dead_zone']) * step:.2f} deg); "
            f"overload: above {got['overload_torque']} % for {got['protection_time'] * 10} ms -> {got['protective_torque']} % "
            f"(write these into the bench log)")
    if bus.read(sid, "torque_enable") != 0:
        raise SystemExit("cannot confirm torque off after setup")
    names = {v: k for k, v in SERVO_IDS.items()}
    log(f"servo is now ID {sid} ({names.get(sid, '?')}), settings written, torque off.")
    return sid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", type=int, required=True, help="target ID (see the ID map)")
    ap.add_argument("--port", default="/dev/ttyUSB0")
    ap.add_argument("--current-id", type=int, default=1, help="ID the servo has now (new = 1)")
    ap.add_argument("--rehearse", action="store_true", help="run against an emulated brand-new servo")
    ap.add_argument("--verified-supply", action="store_true", help="confirm the exact part and supply were verified")
    a = ap.parse_args()
    if not a.rehearse and not a.verified_supply:
        ap.error("verify the exact servo and compatible supply before setup, or use --rehearse")
    vmax, vmin = voltage_limits(a.id)
    from robot.backends import bus_models
    joint = {v: k for k, v in SERVO_IDS.items()}.get(a.id)
    model = bus_models().get(a.id, MODELS[PARAMS.servo.bus_model])     # every servo speaks the STS protocol
    print(f"servo ID {a.id}: {model.name} protocol")
    tl = None
    if joint and servo_for(joint).name == "STS3032T":                 # v2 arm servos: the 40 % torque limit
        from crab.electronics import Data
        tl = round(float(Data()("arm_servo.torque_limit_permille")))
    if a.rehearse:
        from robot.bus_emulator import EmulatedPort
        port = EmulatedPort(model, [a.current_id])
    else:
        import serial  # pip install pyserial
        port = serial.Serial(a.port, baudrate=1_000_000, timeout=0.05)
    bus = FeetechBus(port, model)
    if not a.rehearse and not vmin <= 10 * bus.state(a.current_id)["voltage"] <= vmax:
        raise SystemExit("servo voltage outside setup limits, no configuration written")
    setup(bus, a.id, a.current_id, torque_permille=tl, claw=bool(joint and joint.endswith("_claw")))


if __name__ == "__main__":
    main()
