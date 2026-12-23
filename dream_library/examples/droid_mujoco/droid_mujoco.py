"""Franka Panda (7-DoF) + Robotiq 2F-85 Droid MuJoCo example for Dream-1.

Supports:
- `--self-test`: headless scene + scripted grasp/lift verification (no API key or display required).
- one arm on `DreamClient`'s IK (`assets/franka_droid.json`), with the overhead and right wrist cameras, at 30 Hz.
- `--headless --task "..." [--video out.mp4]`: non-interactive closed-loop episode against the public Dream-1 API.
- Interactive terminal + passive MuJoCo viewer when run with a display and no `--headless` / `--self-test`.
"""

from __future__ import annotations

import argparse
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
    Adapter,
    crop_16x9,
    eef_embodiment,
    encode_frame,
    make_policy_config,
    relaunch_under_mjpython,
    run_episode,
)
from droid_env import (  # noqa: E402
    ASSETS,
    MAX_FINGER_SLIDE_M,
    SQUEEZE_OVERTRAVEL_M,
    SQUEEZE_RAMP_START,
    DroidEnv,
    gripper_slide_target,
)

ARM_FILE = str(ASSETS / "franka_droid.json")
TCP_OFFSET_M = 0.165
R_D2DREAM = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def droid_grip_hysteresis(dream_grip_cmd: float, prev_droid_closed: bool) -> float:
    """Apply binary-driver hysteresis so pre-grasps stay open and fruit grasps stay closed.

    @param dream_grip_cmd Commanded Dream gripper width in `[0, 1]` (`0` closed, `1` open).
    @param prev_droid_closed Whether the binary Droid gripper was closed on the previous tick.
    @return Binary Droid gripper command (`1` closed or `0` open).
    """
    if dream_grip_cmd < 0.36:
        return 1.0
    if dream_grip_cmd > 0.52:
        return 0.0
    return 1.0 if prev_droid_closed else 0.0


def state_franka(robot: DroidEnv, prompt: str) -> dict[str, Any]:
    """Read 7-DoF joint state for client-side `franka_droid.json` IK, drawing no camera.

    @param robot Active `DroidEnv` simulation instance.
    @param prompt Natural-language task instruction.
    @return The observation for `client.set_observation()`, without camera frames.
    """
    dream_grip = float(np.clip(1.0 - float(robot.droid_gripper_0_1()), 0.0, 1.0))
    return {
        "prompt": prompt,
        "state.right_arm": np.asarray(robot.joints_rad(), dtype=np.float32),
        "state.right_grip": np.asarray([dream_grip], dtype=np.float32),
    }


def observe_franka(robot: DroidEnv, prompt: str) -> tuple[dict[str, str], dict[str, Any]]:
    """Encode cameras and 7-DoF joint state for client-side `franka_droid.json` IK.

    @param robot Active `DroidEnv` simulation instance.
    @param prompt Natural-language task instruction.
    @return Tuple `(frames, observation)` ready for `client.set_observation()`.
    """
    frames = {
        "video.overhead": encode_frame(robot.camera_rgb("exterior"), is_rgb=True),
        "video.wrist_r": encode_frame(robot.camera_rgb("wrist"), is_rgb=True),
    }
    return frames, state_franka(robot, prompt)


def apply_franka(robot: DroidEnv, row: dict[str, np.ndarray], ramp_alpha: float) -> None:
    """Apply one smoothed 7-DoF joint + gripper action row to `DroidEnv`.

    @param robot Active `DroidEnv` simulation instance.
    @param row Decoded action row containing `q_r_chunk`.
    @param ramp_alpha Startup blend factor in `(0, 1]`.
    """
    right = row["q_r_chunk"]  # (8,): 7 joint targets in rad + Dream grip [0=closed, 1=open]
    q_now = np.asarray(robot.joints_rad(), dtype=np.float64)
    q_cmd = q_now + ramp_alpha * (right[:7] - q_now)
    g_dream = float(np.clip(right[7], 0.0, 1.0))
    droid_g = (
        droid_grip_hysteresis(g_dream, prev_droid_closed=bool(robot.droid_gripper_0_1() > 0.5))
        if robot.binary_gripper_snap
        else (1.0 - g_dream)
    )
    robot.step_joint_position(joints_rad_7=q_cmd, droid_gripper_0_1=droid_g)


def make_adapter(checkpoint: str = "dreamlabs/dream-1-beta", row_hz: int = 30) -> Adapter:
    """Build the `Adapter` for one Franka Droid arm, sent alone, as Dream-1 trained on Droid.

    @param checkpoint Model checkpoint identifier served by DreamAPI.
    @param row_hz Control loop tick rate in Hz.
    @return Configured `Adapter` instance.
    """
    return Adapter(
        policy_config=make_policy_config(
            embodiment=eef_embodiment(dof=7, sides=("right",), cameras=("overhead", "wrist_r")),
            ik={"arm": ARM_FILE, "head": "eef"},
            row_hz=row_hz,
            checkpoint=checkpoint,
            record_session=False,
        ),
        observe=observe_franka,
        observe_state=state_franka,
        apply=apply_franka,
        active_chunks=("q_r_chunk",),
    )


def compose_panel(
    env: DroidEnv,
    step: int,
    chunks: int,
    rtt_ms: float,
    task: str,
    lift_m: float = 0.0,
    goal_dist_m: float | None = None,
    completed: bool = False,
    row_hz: int = 30,
) -> np.ndarray:
    """Compose a 1280x304 BGR diagnostic frame with overview, exterior, wrist, and telemetry views.

    @param env Active `DroidEnv` simulation instance.
    @param step Executed trajectory row index.
    @param chunks Number of action chunks installed so far.
    @param rtt_ms Most recent `get_action()` round-trip latency in milliseconds.
    @param task Task prompt displayed in the header bar.
    @param lift_m Target object vertical displacement in meters.
    @param goal_dist_m Optional horizontal distance from target object to goal in meters.
    @param completed Whether the task completion criterion has been satisfied.
    @param row_hz Control loop tick rate in Hz.
    @return Composed `(304, 1280, 3)` uint8 BGR frame.
    """
    ov = cv2.resize(crop_16x9(cv2.cvtColor(env.camera_rgb("overview"), cv2.COLOR_RGB2BGR)), (428, 240))
    ex = cv2.resize(crop_16x9(cv2.cvtColor(env.camera_rgb("exterior"), cv2.COLOR_RGB2BGR)), (426, 240))
    wr = cv2.resize(crop_16x9(cv2.cvtColor(env.camera_rgb("wrist"), cv2.COLOR_RGB2BGR)), (426, 240))
    strip = np.hstack([ov, ex, wr])
    canvas = np.full((304, 1280, 3), 24, dtype=np.uint8)
    canvas[64:, :] = strip
    tcp = env.tcp_xyz()
    grip_dream = 1.0 - env.droid_gripper_0_1()
    badge = "  [TASK COMPLETED]" if completed else ""
    cv2.putText(
        canvas,
        f"Franka Droid 7-DoF | Task: {task}{badge}",
        (16, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.60,
        (120, 235, 160) if completed else (240, 239, 236),
        1,
        cv2.LINE_AA,
    )
    goal_str = f"  goal_xy={goal_dist_m * 100:.1f}cm" if goal_dist_m is not None else ""
    cv2.putText(
        canvas,
        (
            f"t={step / float(row_hz):4.1f}s (step={step:03d})  chunks={chunks}  rtt={rtt_ms:.0f}ms  "
            f"tcp=({tcp[0]:.2f},{tcp[1]:.2f},{tcp[2]:.2f})m  grip={grip_dream:.2f}  "
            f"dz={lift_m * 100:+.1f}cm{goal_str}"
        ),
        (16, 50),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (180, 205, 240),
        1,
        cv2.LINE_AA,
    )
    for x_off, title in ((12, "Overview"), (440, "video.overhead (16:9)"), (866, "video.wrist_r (16:9)")):
        cv2.putText(canvas, title, (x_off, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (245, 245, 245), 1, cv2.LINE_AA)
    return canvas


def run_self_test() -> int:
    """Run headless offline physics, frame-transform, hysteresis, and grasp checks.

    @return Process exit status (`0` when all checks pass).
    """
    env = DroidEnv(binary_gripper_snap=True)
    try:
        flange_xyz, r_droid = env.flange_pose_in_base()
        r_dream = r_droid @ R_D2DREAM
        rot6 = np.concatenate([r_dream[:, 0], r_dream[:, 1]])
        # DROID's reset: tool straight down, jaw line along -y, wrist camera toward the base (-x), as in its data
        expected_down = np.array([0.0, -1.0, 0.0, -1.0, 0.0, 0.0])
        if np.max(np.abs(rot6 - expected_down)) > 1e-3:
            raise AssertionError(f"Expected straight-down Dream rot6 {expected_down}, got {rot6}")
        tcp_from_flange = flange_xyz + r_droid[:, 2] * TCP_OFFSET_M
        if np.linalg.norm(tcp_from_flange - env.tcp_xyz()) > 1e-4:
            raise AssertionError("Flange + 0.165 m offset does not match tcp_site")
        if droid_grip_hysteresis(0.55, prev_droid_closed=False) != 0.0:
            raise AssertionError("0.55 pre-grasp must stay open (0.0) under binary Droid hysteresis")
        if droid_grip_hysteresis(0.38, prev_droid_closed=True) != 1.0:
            raise AssertionError("0.38 carry command must remain closed (1.0) under binary Droid hysteresis")
        for g_mid in (0.0, 0.5, 0.8, SQUEEZE_RAMP_START):
            expected_slide = (1.0 - g_mid) * MAX_FINGER_SLIDE_M
            got_slide = gripper_slide_target(g_mid)
            if abs(got_slide - expected_slide) > 1e-9:
                raise AssertionError(
                    f"Proportional gripper slide biased at g={g_mid}: got {got_slide}, expected {expected_slide}"
                )
        if abs(gripper_slide_target(1.0) - (-SQUEEZE_OVERTRAVEL_M)) > 1e-9:
            raise AssertionError("Full closure (g=1.0) must apply full squeeze over-travel")

        # Scripted Cartesian reach -> grasp -> lift on red_block at (0.33, -0.07, 0.020)
        # Note: flange_xyz = tcp_xyz - r_droid[:, 2] * TCP_OFFSET_M (where r_droid[:, 2] points down -z)
        block_start = env.object_xyz("red_block")
        for _ in range(82):
            tcp_goal = np.array([block_start[0], block_start[1], block_start[2] + 0.07])
            env.step_cartesian_flange(tcp_goal - r_droid[:, 2] * TCP_OFFSET_M, r_droid, 0.0)
        for _ in range(75):
            tcp_goal = np.array([block_start[0], block_start[1], block_start[2] + 0.002])
            env.step_cartesian_flange(tcp_goal - r_droid[:, 2] * TCP_OFFSET_M, r_droid, 0.0)
        for _ in range(38):
            tcp_goal = np.array([block_start[0], block_start[1], block_start[2] + 0.002])
            env.step_cartesian_flange(tcp_goal - r_droid[:, 2] * TCP_OFFSET_M, r_droid, 1.0)
        for _ in range(82):
            tcp_goal = np.array([block_start[0], block_start[1], block_start[2] + 0.12])
            env.step_cartesian_flange(tcp_goal - r_droid[:, 2] * TCP_OFFSET_M, r_droid, 1.0)
        lifted_z = float(env.object_xyz("red_block")[2] - block_start[2])
        if lifted_z < 0.05:
            raise AssertionError(
                f"Scripted Robotiq 2F-85 grasp failed to lift red_block (delta_z={lifted_z:.4f} m, "
                f"tcp={env.tcp_xyz().tolist()}, block={env.object_xyz('red_block').tolist()}, "
                f"grip={env.droid_gripper_0_1():.2f})"
            )
        frames, obs = observe_franka(env, "pick up the red block")
        assert set(frames) == {"video.overhead", "video.wrist_r"}
        assert obs["state.right_arm"].shape == (7,)

        # Also verify apple grasp -> lift -> placement inside bowl cavity
        env.reset()
        _, r_droid0 = env.flange_pose_in_base()
        apple_start = env.object_xyz("apple")
        bowl_pos = env.object_xyz("bowl")
        for _ in range(82):
            tcp_goal = np.array([apple_start[0], apple_start[1], apple_start[2] + 0.08])
            env.step_cartesian_flange(tcp_goal - r_droid0[:, 2] * TCP_OFFSET_M, r_droid0, 0.0)
        for _ in range(75):
            tcp_goal = np.array([apple_start[0], apple_start[1], apple_start[2] - 0.004])
            env.step_cartesian_flange(tcp_goal - r_droid0[:, 2] * TCP_OFFSET_M, r_droid0, 0.0)
        for _ in range(38):
            tcp_goal = np.array([apple_start[0], apple_start[1], apple_start[2] - 0.004])
            env.step_cartesian_flange(tcp_goal - r_droid0[:, 2] * TCP_OFFSET_M, r_droid0, 1.0)
        for _ in range(68):
            tcp_goal = np.array([apple_start[0], apple_start[1], 0.16])
            env.step_cartesian_flange(tcp_goal - r_droid0[:, 2] * TCP_OFFSET_M, r_droid0, 1.0)
        apple_lifted = float(env.object_xyz("apple")[2] - apple_start[2])
        for _ in range(75):
            tcp_goal = np.array([bowl_pos[0], bowl_pos[1], 0.16])
            env.step_cartesian_flange(tcp_goal - r_droid0[:, 2] * TCP_OFFSET_M, r_droid0, 1.0)
        for _ in range(52):
            tcp_goal = np.array([bowl_pos[0], bowl_pos[1], 0.12])
            env.step_cartesian_flange(tcp_goal - r_droid0[:, 2] * TCP_OFFSET_M, r_droid0, 0.0)
        apple_end = env.object_xyz("apple")
        bowl_xy_err = float(np.linalg.norm(apple_end[:2] - bowl_pos[:2]))
        if apple_lifted < 0.06 or bowl_xy_err > 0.055:
            raise AssertionError(
                f"Scripted apple-to-bowl check failed "
                f"(apple_lifted={apple_lifted:.3f} m, bowl_xy_err={bowl_xy_err:.3f} m)"
            )
        rot_err = np.max(np.abs(rot6 - expected_down))
        print(
            f"droid-mujoco self-test PASS: rot6_err={rot_err:.5f}, block_lift={lifted_z:.3f} m, "
            f"apple_lift={apple_lifted:.3f} m, bowl_xy_err={bowl_xy_err:.3f} m"
        )
        return 0
    finally:
        env.close()


def main() -> int:
    """Parse CLI flags and run the Franka Droid MuJoCo example or offline self-test.

    @return Process exit status (`0` on success).
    """
    parser = argparse.ArgumentParser(description="Franka Droid 7-DoF + Robotiq 2F-85 MuJoCo example for Dream-1.")
    parser.add_argument("--self-test", action="store_true", help="Run headless offline physics and contract checks")
    parser.add_argument("--headless", action="store_true", help="Run non-interactively without opening a GUI window")
    parser.add_argument("--binary-gripper", action="store_true", help="Emulate binary 0.5-snap Droid gripper driver")
    parser.add_argument("--checkpoint", default="dreamlabs/dream-1-beta")
    parser.add_argument("--task", default="put apple into the bowl")
    parser.add_argument("--hz", type=int, default=30, help="Control loop rate in Hz")
    parser.add_argument("--max-rows", type=int, default=0, help="Control ticks to execute (default: 60 s = 60 * hz)")
    parser.add_argument("--video", default="", help="Optional path to save a 3-view MP4 rollout clip")
    parser.add_argument("--summary-json", default="", help="Optional path to write episode metrics JSON")
    args = parser.parse_args()

    if args.self_test:
        return run_self_test()
    if not args.headless:
        relaunch_under_mjpython()

    import contextlib

    import dream
    import mujoco
    import mujoco.viewer

    row_hz = max(1, int(args.hz))
    max_rows = int(args.max_rows) if args.max_rows > 0 else (60 * row_hz)
    complete_ticks = 25
    stop_ticks = 70
    adapter = make_adapter(checkpoint=args.checkpoint, row_hz=row_hz)
    env = DroidEnv(binary_gripper_snap=args.binary_gripper, control_hz=row_hz)
    task_low = args.task.lower()
    target_obj = "red_block" if "block" in task_low else ("banana" if "banana" in task_low else "apple")
    goal_obj = "bowl" if "bowl" in task_low else ("plate" if "plate" in task_low else None)
    obj_start = env.object_xyz(target_obj).copy()
    goal_xyz = env.object_xyz(goal_obj).copy() if goal_obj is not None else None

    video_snaps: list[tuple[np.ndarray, int, int, float, float, float | None, bool]] = []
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
                viewer.cam.lookat[:] = (0.34, 0.10, 0.14)
                viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 1.15, 135.0, -24.0
                viewer.sync()
            t_ik0 = time.monotonic()
            client.policy(adapter.policy_config)
            if not client.wait_for_ik(90.0):
                raise TimeoutError("Client IK compilation did not finish within 90 s")
            ik_compile_s = time.monotonic() - t_ik0

            client.reset_episode()
            init_goal_d = float(np.linalg.norm(obj_start[:2] - goal_xyz[:2])) if goal_xyz is not None else None
            if args.video:
                video_snaps.append((env.data.qpos.copy(), 0, 0, 0.0, 0.0, init_goal_d, False))

            def _refresh_window() -> None:
                if viewer is not None and viewer.is_running():
                    viewer.sync()

            def _on_tick(played: int, chunks: int, rtts_ms: list[float], hold_ticks: int) -> None:
                cur_tcp = env.tcp_xyz()
                cur_obj = env.object_xyz(target_obj)
                droid_holding = env.droid_gripper_0_1() > 0.22
                lift_now = float(cur_obj[2] - obj_start[2])
                if droid_holding and lift_now > 0.020 and float(np.linalg.norm(cur_tcp - cur_obj)) < 0.068:
                    grasped_object[0] = True
                goal_d: float | None = None
                if goal_obj == "bowl" and goal_xyz is not None:
                    goal_d = float(np.linalg.norm(cur_obj[:2] - goal_xyz[:2]))
                    # Apple resting inside bowl cavity (radius <= 7.2 cm, z in [6 mm, 75 mm], TCP cleared or released)
                    released = (not droid_holding) or (float(cur_tcp[2] - cur_obj[2]) > 0.035)
                    in_goal = (goal_d <= 0.072) and (0.006 <= float(cur_obj[2]) <= 0.075) and released
                elif goal_obj == "plate" and goal_xyz is not None:
                    goal_d = float(np.linalg.norm(cur_obj[:2] - goal_xyz[:2]))
                    released = (not droid_holding) or (float(cur_tcp[2] - cur_obj[2]) > 0.035)
                    in_goal = (goal_d <= 0.068) and (0.004 <= float(cur_obj[2]) <= 0.060) and released
                else:
                    in_goal = lift_now >= 0.050
                if in_goal:
                    stable_goal_ticks[0] += 1
                    if stable_goal_ticks[0] >= complete_ticks and completed_at_row[0] is None:
                        completed_at_row[0] = played
                else:
                    stable_goal_ticks[0] = 0

                tcp_trace.append(cur_tcp.tolist())
                obj_trace.append(cur_obj.tolist())
                q_trace.append(env.joints_rad().tolist())
                grip_trace.append(float(1.0 - env.droid_gripper_0_1()))
                rtts_recorded[:] = list(rtts_ms)
                hold_recorded[0] = hold_ticks
                vid_stride = 3 if row_hz >= 30 else 2
                if args.video and (played % vid_stride == 0 or completed_at_row[0] == played):
                    last_rtt = rtts_ms[-1] if rtts_ms else 0.0
                    video_snaps.append(
                        (
                            env.data.qpos.copy(),
                            played,
                            chunks,
                            last_rtt,
                            lift_now,
                            goal_d,
                            completed_at_row[0] is not None,
                        )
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
                for q_snap, st_i, ch_i, rtt_i, lift_i, gd_i, comp_i in video_snaps:
                    env.data.qpos[:] = q_snap
                    mujoco.mj_forward(env.model, env.data)
                    env._cam_cache.clear()
                    frm = compose_panel(
                        env, st_i, ch_i, rtt_i, args.task, lift_i, gd_i, comp_i, row_hz=row_hz
                    )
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
        q_arr = np.asarray(q_trace, dtype=np.float64) if q_trace else np.zeros((1, 7))
        tcp_path_m = float(np.sum(np.linalg.norm(np.diff(tcp_arr, axis=0), axis=1))) if len(tcp_arr) > 1 else 0.0
        max_joint_step_rad = float(np.max(np.abs(np.diff(q_arr, axis=0)))) if len(q_arr) > 1 else 0.0
        obj_end = obj_arr[-1]
        max_lift_m = float(np.max(obj_arr[:, 2]) - obj_start[2])
        final_lift_m = float(obj_end[2] - obj_start[2])
        obj_xy_disp_m = float(np.linalg.norm(obj_end[:2] - obj_start[:2]))
        min_tcp_obj_m = float(np.min(np.linalg.norm(tcp_arr - obj_arr, axis=1))) if len(tcp_trace) else None
        final_goal_xy_m = float(np.linalg.norm(obj_end[:2] - goal_xyz[:2])) if goal_xyz is not None else None
        rows_played = len(tcp_trace)
        summary = {
            "setup": "droid_mujoco",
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
            "grip_min_max": [round(float(min(grip_trace)), 3), round(float(max(grip_trace)), 3)]
            if grip_trace
            else [1.0, 1.0],
            "obj_start_xyz_m": np.round(obj_start, 4).tolist(),
            "obj_final_xyz_m": np.round(obj_end, 4).tolist(),
            "obj_max_lift_m": round(max_lift_m, 4),
            "obj_final_lift_m": round(final_lift_m, 4),
            "obj_xy_displacement_m": round(obj_xy_disp_m, 4),
            "min_tcp_to_obj_m": round(min_tcp_obj_m, 4) if min_tcp_obj_m is not None else None,
            "final_goal_xy_dist_m": round(final_goal_xy_m, 4) if final_goal_xy_m is not None else None,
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
