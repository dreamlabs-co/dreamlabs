# Dream Single-Arm SO-101 Sim (`so101-mujoco`)

Self-contained MuJoCo tabletop example for a **single-arm 5-DoF SO-101** at tabletop `(0, 0, 0)` running `dreamlabs/dream-1-beta` through `dream.DreamClient`.

## Quick Start

```bash
# Headless offline install & degree/crop check (no API key or display required)
dreamcli example so101-mujoco --self-test

# Interactive viewer: 1-arm SO-101 at base (0,0,0) on Dream-1's universal 2-arm right-slot wire (open-mouth TCP)
dreamcli example so101-mujoco

# Headless script run of the one-arm request a one-arm SO-101 station sends
python so101_mujoco.py --headless --mode native-one-arm --task "pick up the red block"
```

## Key SO-101 Contracts Verified Here

1. **Universal Right-Slot Wire & Open-Mouth Grasp TCP (`assets/so101_one_arm.json`):** Standard two-arm `dreamlabs/dream-1-beta` serves read two arms and three cameras (returning `DA-4000` on 1-arm observations unless one-arm serving is enabled on that site). `--mode right-slot` (default, `30 Hz`) uses `assets/so101_one_arm.json` (`tcp=[0.0161, 0.0, -0.09653]` in `finger_lf` on `served_base`) so SO-101's one-sided hinged jaw centers its open mouth around target objects rather than pushing them with the fixed jaw, while sending parked `LEFT_PARK_RAD` and `BLACK_FRAME_640X360` on `video.wrist_l`. `--mode native-one-arm` sends the arm alone, as a one-arm SO-101 station does; in this scene it lifts the block less often (4 of 18 runs against 18 of 18, `dreamlabs/dream-1-beta`, 2026-12-23).
2. **LeRobot `use_degrees=True` -> Radians & 30 Hz Pacing:** Runs at `30 Hz` (`1.0x` trained speed, override with `--hz 20`), reads 5 joint angles in degrees (`SO101FollowerConfig(..., use_degrees=True)`), and converts with `np.deg2rad(...)`, preventing the `1.8x` (`80 deg`) Joint-5 `wrist_roll` error from LeRobot's `-100..+100` mode.
3. **`0..100` -> `0.0..1.0` Proportional Hinged Jaw & 16:9 Framing:** Divides LeRobot's `0..100` jaw opening by `100.0` (`0.0` closed, `1.0` open), passes Dream-1's grip through proportionally (a clamp below `0.45` latched the jaw shut during Dream-1's `25-45%` pre-grasps), and center-crops `640x480` 4:3 USB views to `16:9` (`640x360`).
