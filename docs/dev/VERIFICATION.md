# Verifying Pinch before hardware

**Physical work is on hold.** Keep the robot, servo fixture and dock unpowered. The current circuit
and supplier list are simulation inputs. See the [electrical review](../../hardware/electronics.md)
and [decisions 121–123](../DECISIONS.md). No software result on this page releases a build.

## Reproduce the offline checks

Run from the project root inside the development environment.

```bash
python -m ops check
python tests/run.py power_interlock supervisor servo_setup bench_records evaluation_integrity
python robot/setup_servo.py --id 2 --rehearse
python robot/calibrate.py --sim --profile legs-only
python robot/calibrate.py --sim
python robot/bench.py plan
python robot/bench.py report
```

The last command should exit with status 1 on a fresh checkout. It lists missing physical measurements.
The 12-joint profile explicitly addresses IDs 1–12 and uses a separate `*.legs-only.json` file.
The default full profile requires IDs 1–18. Neither simulation rehearsal writes a physical calibration.
Rehearse the JAX comparison separately in the training environment with `python tests/run.py gait_jax ops`.

## What a stop guarantees in software

- Physical firmware boots disarmed, including after a service restart. It requires full calibration.
  Setup leaves torque off and no longer centers a servo. A local `SIGUSR1` queues an arm request
  for the running Linux firmware. A newer stop invalidates that request. The separate demo has
  its own explicit `--arm` request. Neither mechanism proves the operator is physically present.
- The preflight needs complete fresh servo feedback, valid pack and gravity readings and a permitted
  posture. Old actuator targets are replaced with the measured positions and checked before enable.
  During motion, the provisional maximum age of a critical sample is 300 ms. This is a software
  timeout derived from the 200 ms check interval with scheduling margin. It needs timing measurements.
- HTTP listens on loopback. `POST /stop` requests torque off. Physical `POST /resume` returns 403.
  Local API access still needs an access-control review before deployment. A fault latches motion off.
  A later valid sample alone cannot restart the controller.
- **A failed connection can leave actuators powered.** The emulator test for a short serial write
  reproduces that case. Require an independent cutoff, external fault handling, measured stop times
  and a supervised test plan before any physical use. Software cannot protect unpowered electronics
  against the wrong supply when someone connects it.

## What counts as a measurement

`robot/bench.py` keeps rehearsals separate. Each of the two reference actuators needs its own measured
tracking traces, one-hour heat record and command delay data. The report checks sample coverage,
limits, distinct trace fingerprints, actuator identity and the recorded delay against the electronics
configuration. It also requires a compatible regulator record. The configured board's published input
range excludes part of the historical test. Leave that item open.

`--verified-supply` and `--measured` are operator declarations. They do not authenticate a device
or a file. Keep instrument logs, exact part drawings and fixture details for independent review.
The modeled discharge shunt gives no proof of charge current on a separate path. Autonomous return
to a simulated marker and verified electrical charging require separate evidence.

## Reproducible motion comparisons

These local CPU examples use the existing weights. Run in a Git checkout and write results to an
ignored directory. The trials can take several minutes.

```bash
python sim/benches/worlds.py touch right_self -n 2 --workers 2 --json media/worlds-check.json
python sim/benches/righting.py --starts 200 --jobs 4 --realism datasheet --json media/recovery.json
python sim/benches/hurdles.py --seeds 3 --jobs 4 --realism datasheet --json media/terrain.json
```

| Evaluation | How to read it |
|---|---|
| Worlds | Every requested scenario and seed counts. A matching manifest and intact result digest allow resume. Original failures remain in the denominator. Replacements are reported separately. |
| Recovery | For 200 starts the candidate needs at least 196 recoveries within 2 s, each held for another 2 s. A smaller sample cannot pass. Any invalid trial in either controller blocks a pass. |
| Terrain | The last foot must clear the obstacle and the robot must stop upright with support. Default output is diagnostic. To set an explicit requirement, supply `--min-rate` with `--bar-mm` or `--ramp-deg`. Both directions must meet the selected rate. |

Both motion comparisons include a scripted reference. Use `--scripted-only` for a standalone
reference. Missing candidate files, invalid starts, solver warnings and lost jobs require investigation.
Check `valid`, `passed` and individual rows in the JSON. A null verdict is a diagnostic run.
The manifest identifies source, simulation inputs, policies, test settings and seeds. Each executed
trial records its compiled model digest. The datasheet profile still models the provisional electrical
design and first-order actuators. These tests do not measure performance on real floors.
