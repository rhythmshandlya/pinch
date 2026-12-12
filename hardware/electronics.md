# Electronics design (Pinch: 12 x STS3215 legs, 6 x STS3032 arms, HDMI face)

> **MODEL ONLY / HOLD** - Do not purchase, assemble, power or charge from this revision.
> The raw pack exceeds the proposed leg servo rating, both 5 V modules can fall outside their input range
> and no charger is approved. Read the [release conditions](#safety-rules-read-before-first-power-up).

The tables and [diagram](wiring.svg) describe a simulation baseline. `python -m crab.wiring` checks
`configs/wiring_v2.toml` against the configured assumptions. `python hardware/wiring_diagram.py` redraws
the diagram. Neither check verifies a physical assembly. The [cost model](BOM.md), `configs/layout_v2.toml`
and `cad/v2/` still require reconciliation with exact part drawings and the firmware.

| Place | What |
|---|---|
| **Belly** (x -45..-5, across the body) | the 2S1P 18650 pack with its BMS (Samsung 25R, 7.4 V 2500 mAh, about 100 g), the XT60 and the fuse beside it |
| **Belly, front** | servo hub (perfboard about 55 x 36 mm: 12 leg headers + 6 arm headers, 2 x 1000 uF), Waveshare bus servo driver board, INA219 with its 0.002 ohm shunt |
| **Over the pack** | Radxa ZERO 3W with its heatsink, the two 5 V regulators, BNO055 IMU (back, under the dome), MPR121 |
| **Back wall** | main switch (20 A rocker), one VL53L0X (rear cliff beam), two pairs of dock pogo pins (four pins) with the reverse guard board behind |
| **Front wall, low** | 160 degree camera (lens at z -19.5 mm flush with the wall, its 25 x 24 mm board behind), VL53L5CX 8x8 above it |
| **Front wall, corners** | two VL53L0X (front cliff beams), each in an angled pocket |
| **Side walls** | two VL53L0X (side cliff beams), at x = 0 between the hip servos |
| **Front, on top** | the face: a hinged lid with the Waveshare 6.25 inch HDMI panel (144.18 x 66.6 mm lit, 0.15 kg wanted, 0.30 kg listed worst case), on a printed friction hinge (M3 bolt, wave washers, nylock nut); the micro-HDMI flat cable and the USB-C power lead run through the hinge |
| **Under the dome** | speaker, two I2S microphones 70 mm apart, six copper touch pads, MAX98357A amplifier |

## Block diagram of the model only

```mermaid
flowchart LR
    BAT["2S Li-ion pack 7.4 V (6.4-8.4 V)<br/>2500 mAh, BMS inside"] --> XT["XT60"]
    XT --> FUSE["15 A fuse"]
    FUSE --> INA["INA219 + 0.002 ohm shunt<br/>discharge path only"]
    INA --> SW["Main switch 20 A"]
    SW -- "HOLD: unsupported raw pack" --> HUB["Servo hub<br/>12 leg headers 6.4-8.4 V<br/>6 arm headers 5 V<br/>one 1 Mbaud bus, 18 servos"]
    SW --> REGA["5 V 5 A regulator A<br/>Radxa + audio + sensors"]
    SW --> REGB["5 V 5 A regulator B<br/>6 arm servos, torque-limited"]
    REGB --> HUB
    URT["Waveshare driver board<br/>USB -> servo bus"] -- "signal + GND only" --> HUB
    HUB -- "12 cables, 900 mm" --> LEGS["12 leg servos STS3215, IDs 1-12"]
    HUB -- "6 cables, 500 mm" --> ARMS["6 arm servos STS3032, IDs 13-18"]
    REGA --> PI["Radxa ZERO 3W"]
    PI -- "USB-C to USB-C" --> URT
    PI -- "I2C4 (hardware), alone" --> IMU["BNO055 IMU"]
    PI -- "i2c-gpio, pins 3/5" --> INA
    PI -- "i2c-gpio, pins 3/5" --> TOUCH["MPR121 touch, 6 pads"]
    PI -- "micro-HDMI through the lid hinge" --> FACE["6.25 in HDMI panel, 5 V 2 W from regulator A"]
    PI -- "I2C5 + 6 reset pins" --> TOF["5 x VL53L0X + VL53L5CX"]
    PI -- "I2S" --> AMP["MAX98357A amp -> speaker"]
    PI -- "I2S (stereo)" --> MIC["2 x I2S microphone (L/R)"]
    PI -- "CSI" --> CAM["160 degree camera"]
    DOCK["HOLD: no approved charger"] -. "separate path bypasses shunt" .-> BAT
```

## Power and protection blockers

- **Leg rail.** The proposed pack reaches 8.4 V. [Waveshare SKU 33014](https://docs.waveshare.com/ST3215_Servo)
  specifies 4-7.4 V, 5 kgf.cm rated load and 2.5 A stall at 7.4 V. Confirm which revision the seller's
  WVSH0593 actually supplies. Do not connect the pack directly to either servo type, even for a short test.
  A simulation fit, firmware threshold or similarly named motor cannot extend the rating. Recheck the
  proposed rail, load and thermal margins with the exact part and duty cycle.
- **Computer and arm rails.** Both [7Semi BO-10188 modules](https://7semi.com/7semi-ap64500-dc-dc-buck-converter-7v-40v-input-5v-5a-output/)
  specify 7-40 V input. The modeled pack drops to 6.4 V before wiring losses. Qualify the complete
  power design over the full range, including startup, load steps, heat, shutdown margin and reserve.
  A lower limit on the bare chip cannot qualify this board.
- **Fault protection.** The 15 A fuse, 20 A switch, battery protection, capacitors and conductors
  are model inputs. Review the real fault currents, trip curves, connectors, board traces, temperature
  limits and failure modes together. The pack listing describes a T-plug while the model assumes XT60.
  Driver board supply and isolation also need confirmation.
- **Current measurement.** The [TI INA219](https://www.ti.com/lit/ds/symlink/ina219.pdf#page=12) has
  a 10 microvolt shunt count. With the proposed 0.002 ohm shunt that gives 5 mA per signed raw count
  and 0.45 W dissipation at 15 A. Verify actual resistance, board and terminal ratings, heat and accuracy
  against a reference. The discharge shunt is between the fuse and switch. The separate `charge_edge`
  route bypasses it, so the reading cannot confirm charging or net battery current while docked.
- **Charging.** Neither the barrel-plug charger nor the dock module has a documented match to pack
  1483665. Its charging port, allowed current, balance function, thermal protection, contact ratings,
  fault response and independent charge indication remain open. Keep the dock unpowered.

## Signals and actuators

- The model assigns one cable per header. The 18 signal pins share a 1 Mbaud bus. The two positive
  supplies stay separate. Wire lengths, connector fit, signal quality and startup behavior need review.
- **The BNO055 gets a bus of its own.** It holds the clock line low for long; on a shared bus it would block the others
  (`docs/research/audit/ext_runtime_power.md` section 6). Radxa's pin table lists I2C4 on pins 27/28 and I2C5 on 29/31, and **no I2C function on
  pins 3/5**: the INA219 and MPR121 therefore share a kernel `i2c-gpio` bus on pins 3/5 (400 kHz, 2 % busy now that the OLED is gone).
- **Arm identity.** Feetech lists STS3032 as [23.2 x 12.1 x 28.5 mm and 4.8-6 V](https://www.feetechrc.com/Data/feetechrc/upload/file/%E9%A3%9E%E7%89%B9%E4%BC%81%E4%B8%9A%E7%94%BB%E5%86%8C20200430-%E5%B7%B2%E5%8E%8B%E7%BC%A9/%E9%A3%9E%E7%89%B9%E4%BC%81%E4%B8%9A%E7%94%BB%E5%86%8C20200430-%E5%B7%B2%E5%8E%8B%E7%BC%A9.pdf#page=10)
  and [32 x 12 x 27.5 mm and 4-7.4 V](https://www.feetechrc.com/Data/feetechrc/upload/file/20230218/%E4%BA%A7%E5%93%81%E6%89%8B%E5%86%8C20230217.pdf#page=11)
  in different catalogues. The model uses the narrower supply window. Obtain the drawing, register map
  and connector specification for the exact 501-STS3032 revision before releasing the arm design.
- **Arm limits.** The 40% torque setting is a simulation assumption. Measure combined current, contact
  force and stopping time with a reviewed fixture. The setting provides no guarantee of contact safety.
- The model budgets 2 W for the 6.25 inch HDMI face on rail A. Verify bare panel mass, mounting
  width, cable clearance, actual driver support and peak draw. The model includes a Radxa ZERO 3W
  and a home server. A network outage must leave local safety checks available.

## Historical simulation estimates

These results used the unapproved raw pack, a scripted 10 cm/s trot and the reference servo model.
The first three cases exceed the candidate leg servo voltage limit even at the lowest reported voltage.

| Activity | Pack current, mean / peak (10 ms) | Lowest leg-servo voltage |
|---|---|---|
| Standing, torque on | 1.1 A / 1.1 A | 8.28 V |
| Walking forward | 1.6 A / 2.2 A | 8.13 V |
| Walking sideways | 1.8 A / 3.1 A | 7.95 V |
| Get-up attempt (peak, short) | 3.7 A / 16 A | 6.59 V |

The earlier 92-minute mixed-use estimate cannot establish runtime. Repeat `python sim/circuit_check.py`
with the reviewed rails and board limits enforced. Verify reserve and shutdown under actual loads later.

## Wiring table for model review only

The wiring below records the existing netlist for comparison. **Do not wire or energize it.**

| From | To | Wire / connector | Notes |
|---|---|---|---|
| Battery pack | XT60 socket | 14 AWG, 150 mm pigtail | HOLD. Pack connector mismatch. |
| XT60 | Fuse holder | 14 AWG | **15 A** ATC fuse |
| Fuse | INA219 VIN+ | 14 AWG | the **0.002 ohm** shunt across VIN+ / VIN-; GND goes straight through |
| INA219 VIN- | Main switch | 14 AWG | |
| Switch | Servo hub leg rail | 14 AWG trunk | **HOLD. Direct 6.4-8.4 V exceeds the proposed servo rating.** |
| Switch | Regulator A / B input | 20 AWG each | 1000 uF across each input |
| Regulator A output / GND | Radxa pins 2 + 4 (5 V) and 6 + 9 (GND), amp VIN | 22 AWG, two wires each way to the Radxa | HOLD. Module input range incompatible. |
| Regulator B output / GND | Hub arm-servo headers (V+ and GND) | 20 AWG | HOLD. Separate rail with unverified input range and combined load. |
| Hub leg headers (12) | the 12 leg servos | the bought 900 mm 3-wire cable each (24 AWG, 5264 connectors) | one servo per header; signal pins joined on the hub |
| Hub arm headers (6) | the 6 arm servos (STS3032) | one of the 18 bought cables each, cut to about 500 mm | V+ from regulator B, signal on the shared bus. **Check the servo's plug against the cable on arrival** (the SCS / STS3032 class often has a smaller 1.25 mm plug: not verified) |
| Waveshare driver board servo port | Hub **signal + GND only** | Servo cable | HOLD. Board revision and supply requirements unknown. |
| Driver board USB-C | Radxa USB-C host port | short USB-C to USB-C data cable | a serial port; 1 Mbaud |
| BNO055 | Radxa pins 1 (3.3 V), 27 (SDA), 28 (SCL), GND | 28 AWG | I2C4, address 0x28, **alone on its bus** |
| INA219 | 3.3 V, GND, pin 3 (SDA), pin 5 (SCL) | 28 AWG | `i2c-gpio` bus, address 0x40 |
| MPR121 touch | 3.3 V, GND, pin 3, pin 5 | 28 AWG | address 0x5A; electrodes E0-E5 to the six pads, E6 / E7 through the arms to the claws |
| Face panel (6.25 inch HDMI) | Radxa micro-HDMI port | thin micro-HDMI flat cable through the lid hinge | allow INR 600; it must survive the hinge: test at the bench |
| Face panel power | regulator A 5 V and GND | 22 AWG to the panel's USB-C power lead, through the hinge | 2 W (0.4 A); not through the Radxa header |
| VL53L0X x 5 | 3.3 V, GND, pins 31 (SDA), 29 (SCL); XSHUT: front left 11, front right 13, rear 15, side left 22, side right 36 | 28 AWG | model assigns 0x30-0x34 after reset at 0x29. Six-sensor firmware startup unverified |
| VL53L5CX | 3.3 V, GND, pins 31, 29, LPn pin 32 | 28 AWG, Qwiic-style | model assigns 0x35 after reset at 0x29. Confirm LPn and address isolation |
| MAX98357A | 5 V (regulator A), GND, BCLK pin 12, LRC pin 35, DIN pin 40 | 28 AWG | Speaker on its + / - terminals |
| I2S microphones x 2 | both: 3.3 V, GND, SCK pin 12, WS pin 35, SD pin 38. Left SEL to GND, right to 3.3 V | 28 AWG | One stereo stream |
| Camera (160 degrees, OV5647) | Radxa 22-pin CSI connector | its own flex | Measure its board first |
| Dock pogo pins (2 pairs) | Reverse guard, polyfuses, then the pack's charge lead | 22 AWG | HOLD. No approved charger or verified contact protection. |

All header pins are used once (the netlist check enforces it). Power pins: 3.3 V on 1 and 17, 5 V in on 2 and 4, GND on 6, 9, 14, 20, 25, 30, 34, 39.

### Arm servos (bus, not PWM)

The six arm servos share the leg servos' bus (IDs 13-18, hub arm headers in the same order) and are powered from regulator B. No PWM overlay is needed any
more; header pins 7, 16, 18, 19, 21 and 24 are free. Each hub header has its own cable (a star).

## Servo ID map (matches `crab/params.py` JOINT_NAMES order and the hub's header order)

| ID | Joint | Servo | ID | Joint | Servo |
|---|---|---|---|---|---|
| 1 | FL_coxa | STS3215 | 7 | RL_coxa | STS3215 |
| 2 | FL_femur | STS3215 | 8 | RL_femur | STS3215 |
| 3 | FL_tibia | STS3215 | 9 | RL_tibia | STS3215 |
| 4 | FR_coxa | STS3215 | 10 | RR_coxa | STS3215 |
| 5 | FR_femur | STS3215 | 11 | RR_femur | STS3215 |
| 6 | FR_tibia | STS3215 | 12 | RR_tibia | STS3215 |
| 13 | L_shoulder_yaw (swing) | STS3032 | 16 | R_shoulder_yaw | STS3032 |
| 14 | L_shoulder_pitch (lift) | STS3032 | 17 | R_shoulder_pitch | STS3032 |
| 15 | L_claw | STS3032 | 18 | R_claw | STS3032 |

## Servo setup in rehearsal

Use `python robot/setup_servo.py --id 2 --rehearse` offline. Setup leaves torque disabled.
Confirm register units, readback, persistence and fault behavior on the exact revision before any
physical release. The thresholds in `robot/setup_servo.py` are in tenths of a volt.

| Parameter | Leg IDs 1-12 | Arm IDs 13-18 |
|---|---|---|
| Minimum / maximum voltage settings | 55 / 74 (5.5-7.4 V) | 48 / 60 (4.8-6 V) |
| P / I / D gains | 32 / 0 / 0 | 32 / 0 / 0 |
| Return delay | 0 | 0 |
| Configured arm torque limit | N/A | 400 of 1000 |

## Safety rules (read before first power-up)

1. **Hold all physical tests.** Require exact part documentation, a reviewed schematic and a separate
   approved test plan covering supplies, fault protection, thermal limits and safe isolation.
2. **Keep torque off.** Isolate power before handling hardware. A service restart, calibration file
   or remote command cannot authorize rearming. Require fresh sensor checks and deliberate local release.
3. **No charging from this design.** Any future supervised test requires an approved pack and charger
   pairing and the manufacturer's instructions. Never charge unattended or while asleep.
   See [London Fire Brigade guidance](https://www.london-fire.gov.uk/incidents/2026/july/flat-fire-maida-vale/).
4. **Keep autonomous movement and powered docking disabled.** Verify the sensor inventory, display,
   camera pose, stopping behavior and charge indication separately before considering those functions.
