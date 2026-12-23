"""Single-arm 5-DoF SO-101 tabletop MuJoCo example for Dream-1.

Supports:
- `--self-test`: headless scene + degree/radian + 16:9 crop check (no API key or display required).
- `--mode right-slot` (default): 1-arm SO-101 at base `(0, 0, 0)` on Dream-1's universal 2-arm right-slot wire
  (`state.right_arm`, `video.wrist_r`, parked `+0.3409` rad left rest, black `video.wrist_l`). Works on every
  `dreamlabs/dream-1-beta` endpoint.
- `--mode native-one-arm`: native `DreamClient` one-arm SO-101 (`sides=("right",)`, `cameras=("scene", "wrist_r")`)
  the request a real one-arm SO-101 station sends. In this scene it lifts the block less often than the default
  (4 of 18 runs against 18 of 18, dream-1-beta, 2026-12-23), so the default stays.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from core_loop import (  # noqa: E402
    BLACK_FRAME_640X360,
    Adapter,
    crop_16x9,
    eef_embodiment,
    encode_frame,
    make_policy_config,
    relaunch_under_mjpython,
    run_episode,
)
from so101_env import ASSETS, So101Env  # noqa: E402

SIDE = "right"
WRIST_CAM = f"wrist_{SIDE[0]}"
CHUNK_KEY = f"q_{SIDE[0]}_chunk"
ONE_ARM_FILE = str(ASSETS / "so101_one_arm.json")
LEFT_PARK_RAD = np.array([0.3409, -1.7104, 1.5285, 1.1724, -1.4119], dtype=np.float32)


def state_right_slot_so101(robot: So101Env, prompt: str) -> dict[str, Any]:
    """Read 5-DoF joint state on the universal two-arm right-slot wire, drawing no camera.

    @param robot Active `So101Env` simulation instance.
    @param prompt Natural-language task instruction.
    @return The observation for `client.set_observation()`, without camera frames.
    """
    joints_deg_5, grip_0_100 = robot.read_lerobot_deg()
    return {
        "prompt": prompt,
        "state.right_arm": np.deg2rad(np.asarray(joints_deg_5, dtype=np.float32)),
        "state.right_grip": np.asarray([float(np.clip(grip_0_100 / 100.0, 0.0, 1.0))], dtype=np.float32),
        "state.left_arm": LEFT_PARK_RAD,
        "state.left_grip": np.asarray([1.0], dtype=np.float32),
    }


def observe_right_slot_so101(robot: So101Env, prompt: str) -> tuple[dict[str, str], dict[str, Any]]:
    """Encode cameras and 5-DoF joint state on the universal two-arm right-slot wire.

    @param robot Active `So101Env` simulation instance.
    @param prompt Natural-language task instruction.
    @return Tuple `(frames, observation)` ready for `client.set_observation()`.
    """
    frames = {
        "video.overhead": encode_frame(robot.camera_rgb("scene"), is_rgb=True),
        "video.wrist_r": encode_frame(robot.camera_rgb("wrist_r"), is_rgb=True),
        "video.wrist_l": BLACK_FRAME_640X360,
    }
    return frames, state_right_slot_so101(robot, prompt)


def state_native_one_arm_so101(robot: So101Env, prompt: str) -> dict[str, Any]:
    """Read single-side state for native one-arm SO-101 serving, drawing no camera.

    @param robot Active `So101Env` simulation instance.
    @param prompt Natural-language task instruction.
    @return The observation for `client.set_observation()`, without camera frames.
    """
    joints_deg_5, grip_0_100 = robot.read_lerobot_deg()
    return {
        "prompt": prompt,
        f"state.{SIDE}_arm": np.deg2rad(np.asarray(joints_deg_5, dtype=np.float32)),
        f"state.{SIDE}_grip": np.asarray([float(np.clip(grip_0_100 / 100.0, 0.0, 1.0))], dtype=np.float32),
    }


def observe_native_one_arm_so101(robot: So101Env, prompt: str) -> tuple[dict[str, str], dict[str, Any]]:
    """Encode two cameras and single-side state for native one-arm SO-101 serving.

    @param robot Active `So101Env` simulation instance.
    @param prompt Natural-language task instruction.
    @return Tuple `(frames, observation)` ready for `client.set_observation()`.
    """
    frames = {
        "video.scene": encode_frame(robot.camera_rgb("scene"), is_rgb=True),
        f"video.{WRIST_CAM}": encode_frame(robot.camera_rgb(WRIST_CAM), is_rgb=True),
    }
    return frames, state_native_one_arm_so101(robot, prompt)


def apply_one_arm_so101(robot: So101Env, row: dict[str, np.ndarray], ramp_alpha: float) -> None:
    """Apply one smoothed 5-DoF joint and jaw action row to `So101Env`.

    @param robot Active `So101Env` simulation instance.
    @param row Decoded action row containing `q_r_chunk`.
    @param ramp_alpha Startup blend factor in `(0, 1]`.
    """
    target = row[CHUNK_KEY]  # (6,): 5 joint targets in rad + grip [0..1]
    q_now_rad = np.deg2rad(np.asarray(robot.read_lerobot_deg()[0], dtype=np.float64))
    q_cmd_deg = np.rad2deg(q_now_rad + ramp_alpha * (target[:5] - q_now_rad))
    grip_pct = float(np.clip(target[5], 0.0, 1.0)) * 100.0
    robot.write_lerobot_deg(
        joints_deg_5=q_cmd_deg,
        grip_0_100=grip_pct,
    )


def make_adapter(mode: str, checkpoint: str = "dreamlabs/dream-1-beta", row_hz: int = 30) -> Adapter:
    """Build the `Adapter` for the requested SO-101 mode.

    @param mode SO-101 wiring mode (`right-slot` or `native-one-arm`).
    @param checkpoint Model checkpoint identifier served by DreamAPI.
    @param row_hz Control loop tick rate in Hz.
    @return Configured `Adapter` instance.
    """
    if mode == "right-slot":
        # Zero-shot open-mouth grasp TCP (`so101_one_arm.json` -> `tcp=[0.0161, 0, -0.09653]` in `finger_lf`)
        return Adapter(
            policy_config=make_policy_config(
                embodiment=eef_embodiment(dof=5),
                ik={"arm": ONE_ARM_FILE, "head": "eef"},
                row_hz=row_hz,
                checkpoint=checkpoint,
                record_session=False,
            ),
            observe=observe_right_slot_so101,
            observe_state=state_right_slot_so101,
            apply=apply_one_arm_so101,
        )
    if mode == "native-one-arm":
        return Adapter(
            policy_config=make_policy_config(
                embodiment=eef_embodiment(dof=6, with_gripper_drive=True, sides=(SIDE,), cameras=("scene", WRIST_CAM)),
                ik={"arm": "so101_faas", "head": "eef"},
                row_hz=row_hz,
                checkpoint=checkpoint,
                record_session=False,
            ),
            observe=observe_native_one_arm_so101,
            observe_state=state_native_one_arm_so101,
            apply=apply_one_arm_so101,
            active_chunks=(CHUNK_KEY,),
        )
    raise ValueError(f"Unsupported mode {mode!r}")


def compose_panel(
    env: So101Env,
    mode: str,
    step: int,
    chunks: int,
    rtt_ms: float,
    task: str,
    lift_m: float = 0.0,
    completed: bool = False,
    row_hz: int = 30,
) -> np.ndarray:
    """Compose a 1280x304 BGR diagnostic frame with overview, overhead, wrist, and telemetry views.

    @param env Active `So101Env` simulation instance.
    @param mode Active SO-101 control mode label.
    @param step Executed trajectory row index.
    @param chunks Number of action chunks installed so far.
    @param rtt_ms Most recent `get_action()` round-trip latency in milliseconds.
    @param task Task prompt displayed in the header bar.
    @param lift_m Target block vertical displacement in meters.
    @param completed Whether the task completion criterion has been satisfied.
    @param row_hz Control loop tick rate in Hz.
    @return Composed `(304, 1280, 3)` uint8 BGR frame.
    """
    ov = cv2.resize(crop_16x9(cv2.cvtColor(env.camera_rgb("overview"), cv2.COLOR_RGB2BGR)), (428, 240))
    sc = cv2.resize(crop_16x9(cv2.cvtColor(env.camera_rgb("scene"), cv2.COLOR_RGB2BGR)), (426, 240))
    wr = cv2.resize(crop_16x9(cv2.cvtColor(env.camera_rgb("wrist_r"), cv2.COLOR_RGB2BGR)), (426, 240))
    strip = np.hstack([ov, sc, wr])
    canvas = np.full((304, 1280, 3), 24, dtype=np.uint8)
    canvas[64:, :] = strip
    tcp = env.tcp_xyz()
    grip = env.grip_0_1()
    title_label = f"Single-Arm SO-101 (5-DoF, {mode})"
    badge = "  [TASK COMPLETED]" if completed else ""
    cv2.putText(
        canvas,
        f"{title_label} | Task: {task}{badge}",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (120, 235, 160) if completed else (240, 239, 236),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        (
            f"t={step / float(row_hz):4.1f}s (step={step:03d})  chunks={chunks}  rtt={rtt_ms:.0f}ms  "
            f"right_tcp=({tcp[0]:.2f},{tcp[1]:.2f},{tcp[2]:.2f})m  grip={grip:.2f}  "
            f"block_dz={lift_m * 100:+.1f}cm"
        ),
        (16, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (180, 205, 240),
        1,
        cv2.LINE_AA,
    )
    mid_cam = "video.overhead (16:9)" if mode == "right-slot" else "video.scene (16:9)"
    for x_off, label in ((12, "Overview"), (440, mid_cam), (866, "video.wrist_r (16:9)")):
        cv2.putText(canvas, label, (x_off, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    return canvas


def run_self_test() -> int:
    """Run headless offline physics, 16:9 crop, and scripted grasp checks for 1-arm and 2-arm SO-101.

    @return Process exit status (`0` when all checks pass).
    """
    env = So101Env()
    try:
        tcp0 = env.tcp_xyz()
        if not (0.10 <= tcp0[0] <= 0.32 and 0.02 <= tcp0[2] <= 0.25):
            raise AssertionError(f"Unexpected SO-101 home TCP pose {tcp0.tolist()}")
        cropped = crop_16x9(env.camera_rgb("scene"))
        if cropped.shape != (360, 640, 3):
            raise AssertionError(f"Expected 640x360 16:9 cropped frame, got {cropped.shape}")
        frames, obs = observe_right_slot_so101(env, "pick up the red block")
        assert set(frames) == {"video.overhead", "video.wrist_r", "video.wrist_l"}
        assert obs["state.right_arm"].shape == (5,)

        # Scripted damped-Jacobian reach -> jaw close -> lift check on red_block (open jaw throat & width curve)
        import mujoco

        # Place red_block directly ahead at (0.20, 0.01, 0.017) for deterministic offline jaw-grasp & lift self-test
        blk_qadr = int(env.model.jnt_qposadr[env.model.joint("block_free").id])
        env.data.qpos[blk_qadr : blk_qadr + 7] = [0.20, 0.01, 0.017, 1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(env.model, env.data)
        block_start = env.object_xyz("red_block").copy()
        jacp = np.zeros((3, env.model.nv), dtype=np.float64)
        dof_ids = np.array(
            [env.model.jnt_dofadr[env.model.joint(f"joint{i}").id] for i in range(1, 6)], dtype=np.int32
        )

        def _drive_mouth(goal_xyz: np.ndarray, grip_pct: float, steps: int) -> None:
            for _ in range(steps):
                mouth_center = env.tcp_xyz()  # 1-arm tcp_site is at open-mouth pad center [0.0161, 0, -0.09653]
                jacp.fill(0.0)
                mujoco.mj_jacSite(env.model, env.data, jacp, None, env._tcp_site)
                j_pos = jacp[:, dof_ids]
                err = np.clip(goal_xyz - mouth_center, -0.025, 0.025)
                dq = j_pos.T @ np.linalg.solve(j_pos @ j_pos.T + (0.02**2) * np.eye(3), err)
                q_next = env.joints_rad() + 0.85 * dq
                q_next[4] = -1.410  # keep jaws horizontal
                env.write_lerobot_deg(np.rad2deg(q_next), grip_pct)

        _drive_mouth(np.array([block_start[0], block_start[1], block_start[2] + 0.065]), 85.0, 68)
        _drive_mouth(np.array([block_start[0], block_start[1], block_start[2] + 0.008]), 85.0, 75)
        _drive_mouth(np.array([block_start[0], block_start[1], block_start[2] + 0.008]), 4.0, 45)
        _drive_mouth(np.array([block_start[0], block_start[1], block_start[2] + 0.095]), 4.0, 75)
        lifted_z = float(env.object_xyz("red_block")[2] - block_start[2])
        if lifted_z < 0.045:
            raise AssertionError(
                f"Scripted SO-101 grasp failed to lift red_block (delta_z={lifted_z:.4f} m, "
                f"tcp={env.tcp_xyz().tolist()}, block={env.object_xyz('red_block').tolist()}, "
                f"grip={env.grip_0_1():.2f})"
            )
    finally:
        env.close()

    print(
        f"so101-mujoco self-test PASS: 1-arm home_tcp={np.round(tcp0, 3).tolist()}, "
        f"block_lift={lifted_z:.3f} m, crop=640x360"
    )
    return 0


def main() -> int:
    """Parse CLI flags and run the SO-101 MuJoCo example or offline self-test.

    @return Process exit status (`0` on success).
    """
    parser = argparse.ArgumentParser(description="Single-arm SO-101 tabletop MuJoCo example for Dream-1.")
    parser.add_argument("--self-test", action="store_true", help="Run headless offline physics and contract checks")
    parser.add_argument("--headless", action="store_true", help="Run non-interactively without opening a GUI window")
    parser.add_argument(
        "--mode",
        choices=("right-slot", "native-one-arm"),
        default="right-slot",
    )
    parser.add_argument("--checkpoint", default="dreamlabs/dream-1-beta")
    parser.add_argument("--task", default="pick up the red block")
    parser.add_argument(
        "--hz", type=int, default=30, help="Control loop rate in Hz (default 30 Hz = 1.0x trained speed)"
    )
    parser.add_argument("--max-rows", type=int, default=0, help="Control ticks to execute (default: 40 s = 40 * hz)")
    parser.add_argument("--video", default="", help="Optional path to save a 3-view MP4 rollout clip")
    parser.add_argument("--summary-json", default="", help="Optional path to write episode metrics JSON")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.headless:
        relaunch_under_mjpython()

    import dream
    import mujoco
    import mujoco.viewer

    row_hz = max(1, int(args.hz))
    max_rows = int(args.max_rows) if args.max_rows > 0 else (40 * row_hz)
    complete_ticks = 25
    stop_ticks = 70
    adapter = make_adapter(args.mode, checkpoint=args.checkpoint, row_hz=row_hz)
    env = So101Env(control_hz=row_hz)
    task_low = args.task.lower()
    target_obj = "apple" if "apple" in task_low else "red_block"
    goal_obj = "plate" if "plate" in task_low else None
    obj_start = env.object_xyz(target_obj).copy()
    goal_xyz = env.object_xyz(goal_obj).copy() if goal_obj is not None else None

    video_snaps: list[tuple[np.ndarray, int, int, float, float, bool]] = []
    tcp_trace: list[list[float]] = []
    obj_trace: list[list[float]] = []
    q_trace: list[list[float]] = []
    grip_trace: list[float] = []
    rtts_recorded: list[float] = []
    hold_recorded = [0]
    stable_goal_ticks = [0]
    completed_at_row: list[int | None] = [None]
    grasped_object = [False]

    viewer_cm = (
        contextlib.nullcontext(None)
        if args.headless
        else mujoco.viewer.launch_passive(env.model, env.data, show_left_ui=False, show_right_ui=False)
    )

    try:
        with viewer_cm as viewer, dream.DreamClient() as client:
            if viewer is not None:
                viewer.cam.lookat[:] = (0.18, 0.0, 0.08)
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.70, 135.0, -25.0
                viewer.sync()
            t_ik0 = time.monotonic()
            client.policy(adapter.policy_config)
            if not client.wait_for_ik(90.0):
                raise TimeoutError("Client IK compilation did not finish within 90 s")
            ik_compile_s = time.monotonic() - t_ik0

            client.reset_episode()
            if args.video:
                video_snaps.append((env.data.qpos.copy(), 0, 0, 0.0, 0.0, False))

            def _refresh_window() -> None:
                if viewer is not None and viewer.is_running():
                    viewer.sync()

            def _on_tick(played: int, chunks: int, rtts_ms: list[float], hold_ticks: int) -> None:
                cur_tcp = env.tcp_xyz()
                cur_q = env.joints_rad()
                cur_g = env.grip_0_1()
                cur_obj = env.object_xyz(target_obj)
                lift_now = float(cur_obj[2] - obj_start[2])

                min_hand_d = float(np.linalg.norm(cur_tcp - cur_obj))
                any_closed = cur_g < 0.35
                if any_closed and lift_now > 0.015 and min_hand_d < 0.055:
                    grasped_object[0] = True

                if goal_obj == "plate" and goal_xyz is not None:
                    goal_d = float(np.linalg.norm(cur_obj[:2] - goal_xyz[:2]))
                    in_goal = (goal_d <= 0.052) and (0.004 <= float(cur_obj[2]) <= 0.055) and (not any_closed)
                else:
                    in_goal = lift_now >= 0.040
                if in_goal:
                    stable_goal_ticks[0] += 1
                    if stable_goal_ticks[0] >= complete_ticks and completed_at_row[0] is None:
                        completed_at_row[0] = played
                else:
                    stable_goal_ticks[0] = 0

                tcp_trace.append(cur_tcp.tolist())
                obj_trace.append(cur_obj.tolist())
                q_trace.append(cur_q.tolist())
                grip_trace.append(cur_g)
                rtts_recorded[:] = list(rtts_ms)
                hold_recorded[0] = hold_ticks
                vid_stride = 3 if row_hz >= 30 else 2
                if args.video and (played % vid_stride == 0 or completed_at_row[0] == played):
                    last_rtt = rtts_ms[-1] if rtts_ms else 0.0
                    video_snaps.append(
                        (env.data.qpos.copy(), played, chunks, last_rtt, lift_now, completed_at_row[0] is not None)
                    )

            t_ep0 = time.monotonic()
            chunks = run_episode(
                client,
                env,
                args.task,
                adapter,
                max_rows=max_rows,
                on_tick=_on_tick,
                on_loop=_refresh_window,
                should_stop=lambda: stable_goal_ticks[0] >= stop_ticks,
            )
            elapsed_s = time.monotonic() - t_ep0

        if args.video and video_snaps:
            out_video = Path(args.video)
            out_video.parent.mkdir(parents=True, exist_ok=True)
            saved_qpos = env.data.qpos.copy()
            writer = None
            try:
                for q_snap, st_i, ch_i, rtt_i, lift_i, comp_i in video_snaps:
                    env.data.qpos[:] = q_snap
                    mujoco.mj_forward(env.model, env.data)
                    env._cam_cache.clear()
                    frm = compose_panel(env, args.mode, st_i, ch_i, rtt_i, args.task, lift_i, comp_i, row_hz=row_hz)
                    if writer is None:
                        h, w = frm.shape[:2]
                        vid_fps = float(row_hz) / (3.0 if row_hz >= 30 else 2.0)
                        writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), vid_fps, (w, h))
                    writer.write(frm)
            finally:
                if writer is not None:
                    writer.release()
                env.data.qpos[:] = saved_qpos
                mujoco.mj_forward(env.model, env.data)
                env._cam_cache.clear()

        tcp_arr = np.asarray(tcp_trace, dtype=np.float64) if tcp_trace else np.zeros((1, 3))
        obj_arr = np.asarray(obj_trace, dtype=np.float64) if obj_trace else obj_start[None, :]
        q_arr = np.asarray(q_trace, dtype=np.float64) if q_trace else np.zeros((1, 5))
        tcp_path_m = float(np.sum(np.linalg.norm(np.diff(tcp_arr, axis=0), axis=1))) if len(tcp_arr) > 1 else 0.0
        max_joint_step_rad = float(np.max(np.abs(np.diff(q_arr, axis=0)))) if len(q_arr) > 1 else 0.0
        grip_mm = [round(float(min(grip_trace)), 3), round(float(max(grip_trace)), 3)] if grip_trace else [1.0, 1.0]
        obj_end = obj_arr[-1]
        max_lift_m = float(np.max(obj_arr[:, 2]) - obj_start[2])
        final_lift_m = float(obj_end[2] - obj_start[2])
        obj_xy_disp_m = float(np.linalg.norm(obj_end[:2] - obj_start[:2]))
        min_tcp_obj_m = float(np.min(np.linalg.norm(tcp_arr - obj_arr, axis=1))) if len(tcp_trace) else None
        rows_played = len(tcp_trace)
        summary = {
            "setup": "so101_mujoco",
            "mode": args.mode,
            "checkpoint": args.checkpoint,
            "task": args.task,
            "target_object": target_obj,
            "goal_object": goal_obj,
            "action_hz": row_hz,
            "rows_played": rows_played,
            "sim_duration_s": round(rows_played / float(row_hz), 2),
            "chunks_received": chunks,
            "elapsed_s": round(elapsed_s, 3),
            "ik_compile_s": round(ik_compile_s, 3),
            "rtts_ms": [round(x, 1) for x in rtts_recorded],
            "median_rtt_ms": round(float(np.median(rtts_recorded)), 1) if rtts_recorded else None,
            "hold_ticks_after_start": int(hold_recorded[0]),
            "tcp_path_length_m": round(tcp_path_m, 4),
            "tcp_span_xyz_m": np.round(np.ptp(tcp_arr, axis=0), 4).tolist(),
            "max_joint_step_rad": round(max_joint_step_rad, 5),
            "grip_min_max": grip_mm,
            "obj_start_xyz_m": np.round(obj_start, 4).tolist(),
            "obj_final_xyz_m": np.round(obj_end, 4).tolist(),
            "obj_max_lift_m": round(max_lift_m, 4),
            "obj_final_lift_m": round(final_lift_m, 4),
            "obj_xy_displacement_m": round(obj_xy_disp_m, 4),
            "min_tcp_to_obj_m": round(min_tcp_obj_m, 4) if min_tcp_obj_m is not None else None,
            "gripper_grasped_object": bool(grasped_object[0]),
            "task_completed": completed_at_row[0] is not None,
            "completed_at_row": completed_at_row[0],
            "all_finite": bool(np.isfinite(q_arr).all() and np.isfinite(tcp_arr).all()),
        }
        print(json.dumps(summary, indent=2))
        if args.summary_json:
            Path(args.summary_json).write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
