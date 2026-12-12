# Building Pinch

> **MODEL ONLY / HOLD** - Do not order, print, wire, power or charge from this revision.
> The v2.1 assembly sequence still needs a physical build and independent electrical review.

- [Parts and prices](BOM.md) record the three historical cost groups. All three are on hold.
- [Electrical blockers](electronics.md#safety-rules-read-before-first-power-up) cover the unsupported
  direct battery feed, regulator range and unapproved charging path. Keep the dock unpowered.
- [Body CAD](../cad/v2/) produces candidate parts in `cad/out/v2/print/`. Hinge alignment, display fit,
  fastener access and battery retention must be resolved before print release.
- Rehearse setup offline with `python robot/setup_servo.py --id 2 --rehearse`.
  Keep torque disabled. Calibration, software installation and service restart do not authorize motion.
