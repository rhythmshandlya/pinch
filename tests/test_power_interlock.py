"""Drive the real supervisor and serial logic against memory-only devices."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from crab.electronics import Data
from robot.backends import BNO055, INA219, BusBackend, bus_models
from robot.bus_emulator import EmulatedPort
from robot.crab_robot import Crab, SafetyStop
from robot.firmware.core import FirmwareCore
from robot.hw_real import RealHardware
from robot.run import hardware_check
from robot.servos import Calibration, NotCalibrated


class Monitor:
    def __init__(self, value):
        self.value = value
        self.failed = False

    def read(self):
        if self.failed:
            raise OSError("monitor timeout")
        return self.value


def _fixture():
    models = bus_models()
    port = EmulatedPort(models, list(models))
    for sid, servo in port.servos.items():
        servo._put("present_voltage", 74 if sid <= 12 else 50)
    hw = BusBackend(port, models, imu=Monitor(([0, 0, 0], [0, 0, -1])), battery=Monitor(7.5), clock=lambda dt: None)
    hw.local_arm_required = True
    return hw, Crab(hw, Calibration())


def _off(hw):
    return not any(s._get("torque_enable") for s in hw.bus.port.servos.values())


def _expect_stop(robot, action, kind):
    try:
        action()
    except SafetyStop as exc:
        assert exc.kind == kind, exc
    else:
        raise AssertionError("expected a latched safety stop")
    assert robot.stopped and _off(robot.hw)
    assert not robot.resume()


def test_stop_before_start_and_service_restart_cannot_enable_torque():
    hw, robot = _fixture()
    hw.local_arm_required = False  # exercise a path normally permitted to start automatically
    robot = Crab(hw, Calibration())
    with patch.object(hw, "torque", wraps=hw.torque) as torque:
        robot.pause()
        robot.start()
        assert robot.paused and _off(hw)
        assert not any(call.args[0] for call in torque.call_args_list)
    hw.local_arm_required = True
    reboot = Crab(hw, Calibration())
    reboot.start()
    assert reboot.paused and _off(hw)
    assert reboot.resume() and not _off(hw)
    reboot.pause()
    assert _off(hw)


def test_later_stop_cancels_a_queued_arm_and_a_preflight_in_progress():
    hw, robot = _fixture()
    old = robot.stop_epoch
    robot.pause()
    assert not robot.resume(epoch=old)

    def interrupt():
        robot.pause()
        return 7.5

    with patch.object(hw.battery, "read", interrupt), patch.object(hw, "torque", wraps=hw.torque) as writes:
        assert not robot.resume()
        assert _off(hw) and not any(call.args[0] for call in writes.call_args_list)


def test_disconnected_monitor_cannot_arm_on_a_previous_good_value():
    for source in ("battery", "imu"):
        hw, robot = _fixture()
        assert hardware_check(hw, out=lambda _: None)
        getattr(hw, source).failed = True
        assert not hardware_check(hw, out=lambda _: None)
        _expect_stop(robot, robot.resume, "monitor")
        getattr(hw, source).failed = False
        robot.start()
        assert _off(hw)


def test_invalid_and_missing_inputs_never_look_healthy():
    for source, value in (("imu", ([0, 0, 0], [0, 0, 0])), ("imu", ([0, np.nan, 0], [0, 0, -1])),
                          ("battery", float("nan")), ("battery", -0.1), ("battery", 18.0)):
        hw, robot = _fixture()
        getattr(hw, source).value = value
        assert not hardware_check(hw, out=lambda _: None)
        _expect_stop(robot, robot.resume, "monitor")
    hw, robot = _fixture()
    hw.imu = hw.battery = None
    assert not np.isfinite(hw.read_imu()[1]).any() and hw.battery_voltage() is None
    try:
        RealHardware.battery_fraction(SimpleNamespace(backend=hw))
    except OSError:
        pass
    else:
        raise AssertionError("missing pack monitor was presented as a battery estimate")
    _expect_stop(robot, robot.resume, "monitor")


def test_zero_voltage_and_a_failed_read_are_distinct():
    hw, robot = _fixture()
    hw.battery.value = 0
    assert hw.battery_voltage() == 0 and not hardware_check(hw, out=lambda _: None)
    _expect_stop(robot, robot.resume, "battery")


def test_monitor_dropout_expires_by_elapsed_time_even_without_a_tick():
    for source in ("imu", "battery"):
        hw, robot = _fixture()
        with patch("robot.backends.time.monotonic", return_value=1.0) as now:
            assert robot.resume()
            device = getattr(hw, source)
            device.failed = True
            now.return_value = 1.05
            assert hw.battery_voltage() == 7.5 and hw.read_imu()[1][2] == -1
            assert hw.monitor_fault() is None and hw.monitor_fault(fresh=True)
            device.failed = False
            now.return_value = 1.10
            hw.battery_voltage()
            hw.read_imu()
            assert hw.monitor_fault(fresh=True) is None
            device.failed = True
            now.return_value = 1.11 + hw.MAX_SENSOR_AGE
            hw.battery_voltage()
            hw.read_imu()
            assert source in hw.monitor_fault()
            with patch.object(hw, "write_positions") as send:
                _expect_stop(robot, lambda r=robot: r.tick(r.q_cmd), "monitor")
                send.assert_not_called()


def test_stale_servo_on_resume_is_rejected_even_with_cached_positions():
    hw, robot = _fixture()
    assert robot.resume()
    robot.pause()
    del hw.bus.port.servos[4]
    _expect_stop(robot, robot.resume, "monitor")


def test_incomplete_servo_reads_cannot_extend_the_age_of_cached_positions():
    hw, robot = _fixture()
    with patch("robot.backends.time.monotonic", return_value=1.0) as now:
        assert robot.resume()
        del hw.bus.port.servos[4]
        now.return_value = 1.0 + hw.MAX_SENSOR_AGE + 0.01
        hw.read_imu()
        hw.battery_voltage()
        hw.read_state()
        assert "servo" in hw.monitor_fault()
        with patch.object(hw, "write_positions") as send:
            _expect_stop(robot, lambda: robot.tick(robot.q_cmd), "monitor")
            send.assert_not_called()


def test_http_cannot_enable_physical_outputs():
    from http.client import HTTPConnection

    from robot.http_api import serve
    hw, robot = _fixture()
    fw = SimpleNamespace(hw=SimpleNamespace(backend=hw), resume=robot.resume)
    server = serve(fw, port=0)
    client = HTTPConnection(*server.server_address, timeout=3)
    try:
        assert server.server_address[0] == "127.0.0.1"
        client.request("POST", "/resume", body=b"{}")
        assert client.getresponse().status == 403
        assert robot.paused and _off(hw)
    finally:
        client.close()
        server.shutdown()
        server.server_close()


def test_physical_supply_range_blocks_raw_pack_and_wrong_arm_rail():
    for sid, raw in ((1, 84), (13, 47), (13, 61)):
        hw, robot = _fixture()
        hw.bus.port.servos[sid]._put("present_voltage", raw)
        assert not hardware_check(hw, out=lambda _: None)
        _expect_stop(robot, robot.resume, "monitor")


def test_imu_rejects_zero_gravity_instead_of_inventing_level():
    imu = BNO055.__new__(BNO055)
    imu.bus = SimpleNamespace(read_i2c_block_data=lambda addr, reg, n: [0] * n)
    try:
        imu.read()
    except ValueError:
        return
    raise AssertionError("zero gravity appeared level")


def test_current_uses_the_same_signed_shunt_as_the_circuit():
    assert INA219.SHUNT_OHM == Data()("shunt.ohm") == 0.002
    for raw, expected in ((0, 0), (1, 0.005), (-1, -0.005), (1000, 5), (-1000, -5)):
        data = int(raw).to_bytes(2, "big", signed=True)
        bus = SimpleNamespace(read_i2c_block_data=lambda addr, reg, n, sample=data: sample)
        assert abs(INA219(smbus=bus).current() - expected) < 1e-10


def test_firmware_stop_cancels_a_local_rearm_request():
    hw, robot = _fixture()
    fw = FirmwareCore.__new__(FirmwareCore)
    fw.running, fw.crab, fw.stats = True, robot, {}
    fw.body = SimpleNamespace(cancel=lambda **kw: None)
    fw.mind = SimpleNamespace(motion_cancelled=lambda: None)
    fw._request_arm(None, None)
    assert fw._arm_request == 0
    fw.estop()
    assert fw._arm_request is None and fw.mind.estopped and _off(hw)
    assert fw.mind.gen is None and fw.mind.activity is None and not fw.mind.resume_stack

    def shutdown():
        fw._on_sigterm(None, None)
        return 7.5

    with patch.object(hw.battery, "read", shutdown):
        assert not fw.resume() and not fw.running and _off(hw)


def test_rearm_replaces_old_goals_before_enabling_and_verifies_readback():
    hw, robot = _fixture()
    servo = hw.bus.port.servos[1]
    servo._put("goal_position", 1234)
    servo._put("present_position", 2060)
    original = hw.torque

    def observe(enable):
        if enable:
            assert servo._get("goal_position") == 2060
        original(enable)

    with patch.object(hw, "torque", observe):
        assert robot.resume()
    robot.pause()
    servo._put("goal_position", 1234)
    with patch.object(hw.bus, "goal_positions"):  # dropped broadcast
        _expect_stop(robot, robot.resume, "servo_bus")


def test_physical_motion_rejects_unusable_calibration_and_changing_pose():
    hw, robot = _fixture()
    with TemporaryDirectory() as tmp, patch("robot.servos.CAL_FILE", Path(tmp) / "calibration.json"):
        cal = Calibration()
        for problem in ("missing", "sign", "offset", "partial"):
            if problem != "missing":
                cal = Calibration()
                if problem == "sign":
                    cal.sign["FL_coxa"] = 0
                elif problem == "offset":
                    cal.offset["FL_coxa"] = float("nan")
                else:
                    del cal.sign["R_claw"]
                cal.save()
            try:
                Crab(hw)
            except NotCalibrated:
                continue
            raise AssertionError(problem)
    hw.bus.port.servos[1]._put("present_position", 4095)
    _expect_stop(robot, robot.resume, "servo_bus")
    hw, robot = _fixture()

    def moved():
        hw.bus.port.servos[1]._put("present_position", 2250)
        return 7.5

    with patch.object(hw.battery, "read", moved):
        _expect_stop(robot, robot.resume, "servo_bus")


def test_physical_write_errors_stop_and_a_failed_disable_blocks_rearm():
    hw, robot = _fixture()
    assert robot.resume()
    with patch.object(hw.bus, "goal_positions", side_effect=OSError("offline")):
        _expect_stop(robot, lambda: robot.tick(robot.q_cmd), "servo_bus")
    hw, robot = _fixture()
    assert robot.resume()
    with patch.object(hw.bus.port, "write", return_value=0):
        robot.pause()
    assert not _off(hw)  # a software stop cannot cut power over a broken link
    assert robot.stopped and not robot.resume()
    robot.shutdown()
    assert _off(hw)


def test_implausible_raw_gravity_is_rejected_before_normalization():
    imu = BNO055.__new__(BNO055)
    imu.bus = SimpleNamespace(read_i2c_block_data=lambda addr, reg, n: [0, 0, 0, 0, 1, 0])
    try:
        imu.read()
    except ValueError:
        return
    raise AssertionError("tiny gravity sample appeared level")
