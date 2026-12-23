# Dream Franka Droid Sim (`droid-mujoco`)

Self-contained MuJoCo tabletop example for a single-arm **Franka Panda / FR3 (7-DoF) + Robotiq 2F-85** Droid station running `dreamlabs/dream-1-beta` through `dream.DreamClient`.

## Quick Start

```bash
# Headless offline install & kinematics check (no API key or display required)
dreamcli example droid-mujoco --self-test

# Interactive viewer (one arm at 30 Hz, 2 cameras)
dreamcli example droid-mujoco

# Headless script run saving a 3-view rollout MP4
python droid_mujoco.py --headless --task "put apple into the bowl" --video droid_rollout.mp4
```

## Key Droid Integration Contracts Verified Here

1. **One arm on the client's IK (`assets/franka_droid.json`):** The example sends the arm's 7 joints and grip, `video.overhead` and `video.wrist_r`, and nothing for a left arm; `DreamClient` adds the hand pose, solves the answer and returns `q_r_chunk`. The arm file runs from `panda_link0` (`+x` forward, `+y` left, `+z` up) to `panda_hand` (`180 deg` from `panda_link8`, Droid's Robotiq mount: jaw line along the flange `-y`, wrist camera on the flange `-x` side) with closed Robotiq 2F-85 fingertip `tcp = [0.0, 0.0, 0.165]`, `approach = [0.0, 0.0, 1.0]`, and `jaw = [0.0, -1.0, 0.0]`. On physical hardware, generate and confirm your own arm file with `dreamcli tcp`.
2. **Inverted Droid Gripper, Unbiased Proportional Opening & Binary Hysteresis:** Maps Droid state (`0.0 = open, 1.0 = closed`) to Dream (`1.0 - droid_pos`) for proportional `0..85 mm` Robotiq 2F-85 control, ramping `5 mm/finger` squeeze over-travel only above `0.85` closure so mid-range openings stay unbiased, and applies `[0.36, 0.52]` hysteresis under `--binary-gripper`.
3. **16:9 Camera Framing & Async 30 Hz Pacing:** Center-crops `640x480` RGB views to `16:9` (`640x360`), converts RGB to BGR JPEG, and prefetches chunks asynchronously via `client.refill_due(...)` (override the rate with `--hz`).
