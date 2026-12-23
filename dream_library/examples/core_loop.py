"""Shared production async control loop for Dream-1 policies."""

from __future__ import annotations

import base64
import collections
import dataclasses
import os
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import dream
import numpy as np

FRAME_SIZE = (640, 360)  # 16:9 width x height (planner reads 640x360; action head downscales to 320x176)
CHUNK_KEYS = ("q_r_chunk", "q_l_chunk")
CAMERA_HZ = 5.0  # frames per second the dream client keeps for the model (its `obs_fps` default); it drops the rest


def relaunch_under_mjpython() -> None:
    """On macOS, replace this process with the same command under `mjpython`, which MuJoCo's live window requires.

    Returns without doing anything on other systems, when `mjpython` already runs this process, and when none is
    installed beside this Python (`launch_passive()` then says what is missing).
    """
    if sys.platform != "darwin":
        return
    import mujoco.viewer

    mjpython = Path(sys.executable).with_name("mjpython")
    if getattr(mujoco.viewer, "_MJPYTHON", None) is not None or not mjpython.is_file():
        return
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(str(mjpython), [str(mjpython), *sys.argv])


def crop_16x9(image: np.ndarray) -> np.ndarray:
    """Center-crop any non-empty HxW image (such as 640x480 4:3) to 16:9.

    @param image Source HxW grayscale or multi-channel image array.
    @return Center-cropped 16:9 view of `image`.
    """
    if image.size == 0:
        raise ValueError("Camera image is empty")
    h, w = image.shape[:2]
    target_h = max(1, w * 9 // 16)
    if h > target_h:
        top = (h - target_h) // 2
        return image[top : top + target_h]
    target_w = max(1, h * 16 // 9)
    if w > target_w:
        left = (w - target_w) // 2
        return image[:, left : left + target_w]
    return image


def encode_frame(image: np.ndarray, *, is_rgb: bool = False, crop: bool = True) -> str:
    """Convert uint8 camera image to BGR, crop to 16:9, resize to 640x360, and base64-encode JPEG.

    @param image Source uint8 camera frame.
    @param is_rgb Whether `image` uses RGB/RGBA channel ordering rather than BGR/BGRA.
    @param crop Whether to center-crop `image` to 16:9 before resizing to 640x360.
    @return ASCII base64-encoded 640x360 JPEG string without a `data:` prefix.
    """
    if image.dtype != np.uint8:
        raise ValueError(f"Camera frame must be uint8 (0..255), got {image.dtype}")
    if image.ndim == 2 or (image.ndim == 3 and image.shape[2] == 1):
        bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR if is_rgb else cv2.COLOR_BGRA2BGR)
    elif image.ndim == 3 and image.shape[2] == 3:
        bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if is_rgb else image
    else:
        raise ValueError(f"Unsupported frame shape {image.shape}")
    framed = crop_16x9(bgr) if crop else bgr
    resized = cv2.resize(framed, FRAME_SIZE, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return base64.b64encode(buf.tobytes()).decode("ascii")


BLACK_FRAME_640X360 = encode_frame(np.zeros((360, 640, 3), dtype=np.uint8))


def eef_embodiment(
    dof: int,
    *,
    with_gripper_drive: bool = False,
    sides: tuple[str, ...] = ("right", "left"),
    cameras: tuple[str, ...] = ("overhead", "wrist_l", "wrist_r"),
    video_keys: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Build a strict-mode EEF embodiment config for zero-shot dreamlabs/dream-1-beta runs.

    @param dof Number of revolute or prismatic arm joints per side.
    @param with_gripper_drive Whether the internal IK chain includes an extra 1-slot gripper drive.
    @param sides Active arm side names in order.
    @param cameras Camera role names sent in each observation.
    @param video_keys Optional explicit mapping from camera role to dataset video key.
    @return Embodiment dictionary suitable for `DreamClient.policy()`.
    """
    extra_drive = (("gripper", 1),) if with_gripper_drive else ()
    state_parts = (("arm", dof), *extra_drive, ("grip", 1), ("eef_xyz", 3), ("eef_rot6", 6))
    action_parts = (("eef_xyz", 3), ("eef_rot6", 6), ("grip", 1), ("arm", dof))
    state, action, idx_s, idx_a = {}, {}, 0, 0
    for side in sides:
        for part, width in state_parts:
            state[f"{side}_{part}"] = [idx_s, idx_s + width]
            idx_s += width
        for part, width in action_parts:
            action[f"{side}_{part}"] = [idx_a, idx_a + width]
            idx_a += width
    video = video_keys or {role: f"observation.images.{role}" for role in cameras}
    cfg: dict[str, Any] = {"state": state, "action": action, "video": video}
    if "overhead" not in video:
        cfg["head_camera"] = next(iter(video))
    return cfg


def make_policy_config(
    *,
    embodiment: dict[str, Any] | None,
    ik: dict[str, Any] | None = None,
    robot: str | None = None,
    row_hz: int = 30,
    checkpoint: str = "dreamlabs/dream-1-beta",
    record_session: bool = True,
) -> dict[str, Any]:
    """Build an asynchronous `DreamClient.policy()` configuration dictionary.

    @param embodiment Strict-mode state/action/video layout, or None for registered fine-tunes.
    @param ik Client-side IK configuration dictionary, or None when external IK is used.
    @param robot Explicit robot identifier when `ik` is omitted.
    @param row_hz Control loop tick rate in Hz.
    @param checkpoint Model checkpoint identifier served by DreamAPI.
    @param record_session Whether the server should record session frames and telemetry.
    @return Policy configuration dictionary for `client.policy()`.
    """
    cfg: dict[str, Any] = {
        "checkpoint": checkpoint,
        "action_hz": row_hz,
        "execution_horizon": 24 if row_hz >= 30 else 30,
        "sync_above_ms": 900,
    }
    if not record_session:
        cfg["_record"] = False
    if embodiment is not None:
        cfg["embodiment"] = embodiment
    if ik is not None:
        cfg["ik"] = ik
    if robot is not None:
        cfg["robot"] = robot
    return cfg


def default_decode_chunk(action: dict[str, Any]) -> list[dict[str, np.ndarray]]:
    """Unpack `q_r_chunk` and/or `q_l_chunk` into per-tick row dictionaries.

    @param action Raw reply dictionary returned by `client.get_action()`.
    @return List of per-tick action row dictionaries across the chunk horizon.
    """
    keys = [k for k in CHUNK_KEYS if action.get(k) is not None]
    if not keys:
        raise ValueError(f"Reply lacks {CHUNK_KEYS} (got {sorted(action)}); set Adapter.decode_chunk")
    arrays = {k: np.asarray(action[k], dtype=np.float64) for k in keys}
    horizon = len(arrays[keys[0]])
    return [{k: arrays[k][i] for k in keys} for i in range(horizon)]


@dataclasses.dataclass(frozen=True)
class Adapter:
    """Per-embodiment wiring plugged into run_episode().

    `observe` returns the camera frames and the state. Give `observe_state`, the state alone, when drawing the cameras
    is slow: the loop then calls `observe` only at the rate the client keeps frames, and `observe_state` in between.
    """

    policy_config: dict[str, Any]
    observe: Callable[[Any, str], tuple[dict[str, str], dict[str, Any]]]
    apply: Callable[[Any, dict[str, np.ndarray], float], None]
    active_chunks: tuple[str, ...] = CHUNK_KEYS
    decode_chunk: Callable[[dict[str, Any]], list[dict[str, np.ndarray]]] = default_decode_chunk
    observe_state: Callable[[Any, str], dict[str, Any]] | None = None


class Planner:
    """Runs one non-blocking get_action() call at a time off the real-time tick thread."""

    def __init__(self, client: dream.DreamClient, decode_fn=default_decode_chunk) -> None:
        """Initialize an asynchronous single-flight chunk prefetch worker.

        @param client Connected `DreamClient` session.
        @param decode_fn Callable converting a `get_action()` reply into per-tick row dicts.
        """
        self.client = client
        self.decode_fn = decode_fn
        self.thread: threading.Thread | None = None
        self.result: Any = None
        self.lock = threading.Lock()
        self.rtts_ms: list[float] = []

    def busy(self) -> bool:
        """Check whether a background `get_action()` call is currently running.

        @return True while an inference request thread is alive.
        """
        return self.thread is not None and self.thread.is_alive()

    def request(self, commanded: dict[str, np.ndarray] | None = None) -> None:
        """Launch one background `get_action()` request for the latest observation.

        @param commanded Most recently applied chunk row for seam smoothing, or None.
        """
        if self.busy():
            raise RuntimeError("get_action() is already in flight")
        t_obs = time.monotonic()

        def _call() -> None:
            try:
                raw = self.client.get_action(commanded=commanded)
                rtt_ms = (time.monotonic() - t_obs) * 1000.0
                out: Any = (t_obs, rtt_ms, self.decode_fn(raw))
            except Exception as err:  # surface any SDK or decode_fn failure onto the control thread
                out = err
            with self.lock:
                self.result = out

        t = threading.Thread(target=_call, daemon=True)
        t.start()
        self.thread = t

    def take(self) -> Any:
        """Pop the completed chunk tuple or exception from the worker, if ready.

        @return `(t_obs, rtt_ms, rows)`, a raised `Exception`, or None if still pending.
        """
        with self.lock:
            out, self.result = self.result, None
        if isinstance(out, tuple) and len(out) == 3:
            self.rtts_ms.append(float(out[1]))
        return out

    def wait(self) -> None:
        """Block until any in-flight background `get_action()` thread exits."""
        if self.thread is not None:
            self.thread.join()


def run_episode(
    client: dream.DreamClient,
    robot: Any,
    prompt: str,
    adapter: Adapter,
    *,
    max_rows: int = 3600,
    max_consecutive_errors: int = 8,
    on_tick: Callable[[int, int, list[float], int], None] | None = None,
    should_stop: Callable[[], bool] | None = None,
    on_loop: Callable[[], None] | None = None,
) -> int:
    """Execute one asynchronous policy episode at `adapter.policy_config['action_hz']` Hz.

    @param client Configured `DreamClient` instance.
    @param robot Robot or simulation environment passed to `adapter.observe` and `adapter.apply`.
    @param prompt Natural-language task instruction.
    @param adapter Per-embodiment observation, action, and policy adapter.
    @param max_rows Maximum number of trajectory rows to execute before stopping.
    @param max_consecutive_errors Maximum consecutive retryable server errors before raising.
    @param on_tick Optional per-row telemetry callback `(played, chunks, rtts_ms, hold_ticks)`.
    @param should_stop Optional predicate returning True when the episode should stop early.
    @param on_loop Optional callback after every control tick, held and idle ones included (a live window's refresh).
    @return Total number of action chunks installed during the episode.
    """
    row_hz = int(adapter.policy_config["action_hz"])
    row_s = 1.0 / row_hz
    ramp_span = max(1, round(2.0 * row_hz))
    planner = Planner(client, decode_fn=adapter.decode_chunk)
    plan_buffer: collections.deque[dict[str, np.ndarray]] = collections.deque()
    installed_rows = rows_since_obs = played = chunks = ramp_ticks = errors_in_a_row = hold_ticks = 0
    retry_at = 0.0
    last_cmd: dict[str, np.ndarray] | None = None
    hold_row: dict[str, np.ndarray] | None = None
    next_tick = time.monotonic()
    camera_s = 1.0 / float(adapter.policy_config.get("obs_fps", CAMERA_HZ))
    frames: dict[str, str] = {}
    frames_at = camera_due = next_tick

    try:
        while played < max_rows:
            now = time.monotonic()
            if adapter.observe_state is None or not frames or now >= camera_due - row_s / 2:
                # The next frame is due one period after this one was, or after now when the loop fell behind.
                camera_due = (camera_due if now < camera_due + camera_s / 2 else now) + camera_s
                frames_at = now
                frames, observation = adapter.observe(robot, prompt)
            else:
                observation = adapter.observe_state(robot, prompt)
            # Between camera ticks the frames keep their own time, so the client takes the new state and keeps no
            # frame twice.
            client.set_observation(frames, observation, timestamp=frames_at)
            now = time.monotonic()

            result = planner.take()
            if isinstance(result, tuple):
                t_obs, _rtt_ms, rows = result
                errors_in_a_row = 0
                # Clamp elapsed skip by rows_since_obs so Call 0 (robot holding still) never drops Chunk 0.
                skipped = min(rows_since_obs, round((now - t_obs) * row_hz))
                if skipped < len(rows):
                    plan_buffer = collections.deque(rows[skipped:])
                    installed_rows = len(plan_buffer)
                    chunks += 1
                else:
                    plan_buffer.clear()
                    installed_rows = 0
            elif isinstance(result, dream.DreamSessionExpired):
                plan_buffer.clear()
                installed_rows = 0
                last_cmd = None
                ramp_ticks = 0  # re-arm 2.0 s smooth blend into the replacement session
            elif isinstance(
                result, (dream.DreamServerError, dream.DreamTimeout, dream.DreamProtocolError)
            ) and getattr(result, "retryable", True):
                reason = getattr(result, "reason", None)
                if reason in ("pool_warming", "rate_limited"):
                    errors_in_a_row = 0
                else:
                    errors_in_a_row += 1
                    if errors_in_a_row >= max_consecutive_errors:
                        raise result
                backoff_s = min(4.0, 0.75 * (1.5 ** max(0, errors_in_a_row - 1)))
                retry_at = now + (getattr(result, "retry_after_s", None) or backoff_s)
            elif result is not None:
                if (
                    isinstance(result, dream.DreamServerError)
                    and getattr(result, "code", None) == "DA-5000"
                    and not getattr(result, "retryable", True)
                ):
                    break  # clean stop signal from `python -m dream.check`
                raise result

            remaining = len(plan_buffer)
            if now >= retry_at and not planner.busy() and client.refill_due(installed_rows - remaining, remaining):
                rows_since_obs = 0
                planner.request(commanded=last_cmd)

            if plan_buffer:
                row = plan_buffer.popleft()
                rows_since_obs += 1
                ramp_ticks += 1
                ramp_alpha = min(1.0, ramp_ticks / ramp_span)
                last_cmd = {k: row[k] for k in adapter.active_chunks if k in row} or None
                hold_row = row
                adapter.apply(robot, row, ramp_alpha)
                played += 1
                if on_tick is not None:
                    on_tick(played, chunks, planner.rtts_ms, hold_ticks)
                if should_stop is not None and should_stop():
                    break
            elif hold_row is not None:
                # Keep CAN-watchdog motors fed while waiting on a slow network round trip.
                hold_ticks += 1
                adapter.apply(robot, hold_row, 1.0)
            else:
                # Before Call 0 returns, keep physics stepping cleanly at rest if robot exposes step_idle().
                if hasattr(robot, "step_idle"):
                    robot.step_idle()
            if on_loop is not None:
                on_loop()

            next_tick += row_s
            now_end = time.monotonic()
            if next_tick < now_end - 3.0 * row_s:
                next_tick = now_end  # prevent catch-up bursts after a multi-tick camera stall
            time.sleep(max(0.0, next_tick - now_end))
    finally:
        planner.wait()
    return chunks
