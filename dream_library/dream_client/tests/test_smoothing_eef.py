"""Seam smoothing of end-effector chunks, C-42m: an EEF fine-tune's hands and torso, under `per_key`.

A synthetic pair of chunks as an EEF fine-tune answers them at 30 rows a second: each hand's path a smooth curve with
about 3 mm of independent noise per row, the 6D rotation turning slowly with noise of its own, and the second chunk
2.5 cm off the first where they overlap, as consecutive chunks of a real fine-tune are. The joined chunk must
continue the first in position and velocity at the seam, and lose most of the noise above 5 Hz.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from conftest import FakeDreamAPI, make_observation

import dream
from dream import seam_join, smoothing
from dream.errors import DreamObservationError

## Rows per chunk and the loop's row rate, as an Astribot S1 fine-tune runs.
ROWS = 48
HZ = 30.0

## Rows the first chunk has run when the second's observation is taken, and the round trip, seconds (15 rows).
ANCHOR = 12
RTT_S = 0.5
CLOCK = 15

## Noise per row on every position column, metres, and on every 6D rotation number.
NOISE_M = 0.003
NOISE_ROT6 = 0.003

## How far the second chunk is off the first where they overlap, metres.
SEAM_STEP_M = 0.025

XYZ, ROT6, GRIP = "action.right_eef_xyz", "action.right_eef_rot6", "action.right_grip"


def path(t: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The hand's clean path at times `t` (seconds), `[len(t), 3]` metres: a slow reach with a sideways sway."""
    return np.column_stack([0.36 + 0.08 * t, -0.2 + 0.03 * np.sin(2.0 * t), -0.25 + 0.02 * t * t])


def rot6(t: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The hand's clean rotation at times `t`, `[len(t), 6]`: turning about z at 0.3 rad/s, as its two columns."""
    c, s = np.cos(0.3 * t), np.sin(0.3 * t)
    zero = np.zeros_like(t)
    return np.column_stack([c, s, zero, -s, c, zero])


def chunk_pair(seed: int = 0) -> tuple[dict[str, Any], dict[str, Any]]:
    """Two `per_key` replies: the first from t=0, the second from the row the first has run at its observation."""
    rng = np.random.default_rng(seed)
    replies = []
    for start, offset in ((0, 0.0), (ANCHOR, SEAM_STEP_M)):
        t = (start + np.arange(ROWS)) / HZ
        xyz = path(t) + np.array([offset, 0.0, 0.0]) + rng.normal(0.0, NOISE_M, (ROWS, 3))
        rotation = rot6(t) + rng.normal(0.0, NOISE_ROT6, (ROWS, 6))
        torso = np.column_stack([0.5 + 0.1 * t, -1.0 + 0.0 * t, 0.5 + 0.05 * t, 0.02 + 0.0 * t])
        torso = torso + rng.normal(0.0, 0.003, torso.shape) + (0.03 if offset else 0.0)
        replies.append(
            {
                XYZ: xyz.tolist(),
                ROT6: rotation.tolist(),
                GRIP: rng.random(ROWS).tolist(),
                "action.torso": torso.tolist(),
            }
        )
    return replies[0], replies[1]


def high_rms(rows: npt.NDArray[np.float64], hz: float = HZ, cutoff_hz: float = 5.0) -> float:
    """RMS, over rows, of the norm of what `rows` hold above `cutoff_hz`: per column, the line through the ends taken
    off (so the window's edges add no step), then the spectrum's bins from `cutoff_hz` on transformed back."""
    count = rows.shape[0]
    ramp = np.linspace(0.0, 1.0, count)[:, None]
    detrended = rows - (rows[:1] + ramp * (rows[-1:] - rows[:1]))
    spectrum = np.fft.rfft(detrended, axis=0)
    spectrum[np.fft.rfftfreq(count, 1.0 / hz) < cutoff_hz] = 0.0
    high = np.fft.irfft(spectrum, n=count, axis=0)
    return float(np.sqrt((np.linalg.norm(high, axis=1) ** 2).mean()))


def joined_pair(seed: int = 0) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """The first reply as the smoother hands it back, the second raw, and the second as handed back."""
    first, second = chunk_pair(seed)
    smoother = smoothing.SeamSmoother(action_hz=HZ)
    out_first = smoother.smooth({}, {"per_key": first}, 0.0, RTT_S)["per_key"]
    pose = np.asarray(out_first[XYZ])[ANCHOR]
    observation = {"state.right_eef_xyz": pose.tolist(), "state.torso": np.asarray(out_first["action.torso"])[ANCHOR]}
    out_second = smoother.smooth(observation, {"per_key": second}, 0.0, RTT_S)["per_key"]
    return out_first, second, out_second


def test_c42m_an_eef_seam_is_continuous_in_position_and_velocity() -> None:
    """C-42m: at the clock row the hand is where the first plan goes next, moving as it moved; raw, it jumps 2.5 cm."""
    out_first, raw_second, out_second = joined_pair()
    old = np.asarray(out_first[XYZ])
    raw = np.asarray(raw_second[XYZ])
    new = np.asarray(out_second[XYZ])
    at = ANCHOR + CLOCK
    # Raw, the loop's swap is a 2.5 cm step (give or take the noise).
    assert np.linalg.norm(raw[CLOCK] - old[at]) > 0.015
    # Joined, the rows before the clock row are the first plan's, and the clock row is where it goes next (its
    # motion's fit through its filtered rows there, within the noise the filter leaves: about a millimetre).
    assert np.allclose(new[:CLOCK], old[ANCHOR:at], atol=1e-12)
    assert np.linalg.norm(new[CLOCK] - old[at]) < 0.0015
    # The first step is the old motion's velocity (its fit through the rows the join continues), give or take the
    # blend's first weight; raw, it is millimetres off.
    _, velocity = seam_join.fit_motion(old[at - 1 : at + 3], np.array(seam_join.OLD_PATH_TIMES))
    assert np.linalg.norm((new[CLOCK + 1] - new[CLOCK]) - velocity) < 0.0006
    assert np.linalg.norm((raw[CLOCK + 1] - raw[CLOCK]) - velocity) > 0.002

    # The 2.5 cm is taken up over the window with no kick: the largest acceleration of the commanded rows is well
    # under the raw chunk's (about 2 cm/row^2, which is the noise).
    def peak_acceleration(rows: npt.NDArray[np.float64]) -> float:
        return float(np.linalg.norm(np.diff(rows[CLOCK:], n=2, axis=0), axis=1).max())

    assert peak_acceleration(new) < 0.5 * peak_acceleration(raw)
    # After the window the rows are the filtered second plan's: the join lands on it.
    plan = smoothing.filter_from(np.column_stack([raw, np.asarray(raw_second[ROT6])]), CLOCK)
    end = CLOCK + seam_join.RAMP_ROWS
    assert np.allclose(new[end:], plan[end:, :3], atol=1e-12)


def test_c42m_eef_noise_above_5_hz_drops() -> None:
    """C-42m: the filter removes most of the per-row noise above 5 Hz from the rows the loop commands."""
    _, raw_second, out_second = joined_pair()
    rows = slice(CLOCK, ROWS)
    raw = high_rms(np.asarray(raw_second[XYZ])[rows])
    smoothed = high_rms(np.asarray(out_second[XYZ])[rows])
    assert raw > 0.002  # about 3 mm a row, of which most is above 5 Hz at 30 rows a second
    assert smoothed < 0.5 * raw
    raw_rot = high_rms(np.asarray(raw_second[ROT6])[rows])
    assert high_rms(np.asarray(out_second[ROT6])[rows]) < 0.5 * raw_rot


def test_c42m_the_rotation_takes_over_at_the_position_anchor_and_stays_a_rotation() -> None:
    """C-42m: the rotation is joined at the row the position is (its clock row is the first plan's rotation there),
    and every row is two orthonormal vectors again."""
    out_first, _, out_second = joined_pair()
    old = np.asarray(out_first[ROT6])
    new = np.asarray(out_second[ROT6])
    assert np.allclose(new[:CLOCK], old[ANCHOR : ANCHOR + CLOCK], atol=1e-12)
    assert np.abs(new[CLOCK] - old[ANCHOR + CLOCK]).max() < 0.001
    for rows in (old, new):
        a1, a2 = rows[:, :3], rows[:, 3:]
        assert np.allclose(np.linalg.norm(a1, axis=1), 1.0, atol=1e-12)
        assert np.allclose(np.linalg.norm(a2, axis=1), 1.0, atol=1e-12)
        assert np.allclose((a1 * a2).sum(axis=1), 0.0, atol=1e-12)
    # Rotation follows the clean path to within the noise's leftovers.
    t = (ANCHOR + np.arange(ROWS)) / HZ
    assert np.abs(new - rot6(t)).max() < 0.01


def test_c42m_grips_are_untouched_and_the_torso_is_joined() -> None:
    """C-42m: the grips are the model's values as sent; the torso is joined on its own pose like an arm's joints."""
    out_first, raw_second, out_second = joined_pair()
    assert out_second[GRIP] is raw_second[GRIP]
    old = np.asarray(out_first["action.torso"])
    new = np.asarray(out_second["action.torso"])
    assert np.allclose(new[:CLOCK], old[ANCHOR : ANCHOR + CLOCK], atol=1e-12)
    assert np.abs(new[CLOCK] - old[ANCHOR + CLOCK]).max() < 0.001
    assert np.linalg.norm(np.asarray(raw_second["action.torso"])[CLOCK] - old[ANCHOR + CLOCK]) > 0.04


def test_c42m_a_hand_off_its_plan_or_without_a_measured_position_is_filtered_only() -> None:
    """C-42m: beyond #MAX_OFFSET_M of every row, or with no `state.<side>_eef_xyz`, there is no join."""
    first, second = chunk_pair()
    filtered = smoothing.filter_from(np.column_stack([np.asarray(second[XYZ]), np.asarray(second[ROT6])]), 0)
    for observation in ({"state.right_eef_xyz": [5.0, 5.0, 5.0]}, {}):
        smoother = smoothing.SeamSmoother(action_hz=HZ)
        smoother.smooth({}, {"per_key": first}, 0.0, RTT_S)
        out = smoother.smooth(observation, {"per_key": second}, 0.0, RTT_S)["per_key"]
        assert np.allclose(np.asarray(out[XYZ]), filtered[:, :3], atol=1e-12)


def test_c42m_parts_off_leaves_per_key_alone() -> None:
    """C-42m: with `parts` off (client IK solves joints from the hands as answered) `per_key` is the model's."""
    first, _ = chunk_pair()
    action = {"per_key": first}
    assert smoothing.SeamSmoother(action_hz=HZ, parts=False).smooth({}, action, 0.0, RTT_S)["per_key"] is first


def test_c42m_an_eef_fine_tune_is_joined_through_get_action(server: FakeDreamAPI, config: dict[str, Any]) -> None:
    """C-42m through the client: an EEF embodiment config's reply comes back joined, its grips as answered."""
    body = {
        "state": {"right_eef_xyz": [0, 3], "right_eef_rot6": [3, 9], "right_grip": [9, 10], "torso": [10, 14]},
        "action": {"right_eef_xyz": [0, 3], "right_eef_rot6": [3, 9], "right_grip": [9, 10], "torso": [10, 14]},
        "video": {"overhead": "observation.images.overhead"},
    }
    replies = list(chunk_pair())

    def handler(request: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        status, reply = server.default_reply(request)
        if reply.get("actions") is not None:
            reply["actions"] = {"per_key": replies.pop(0)}
        return status, reply

    server.handler = handler
    frame = make_observation()["image_window.top"]

    def observation(xyz: npt.NDArray[np.float64], torso: npt.NDArray[np.float64]) -> dict[str, Any]:
        return {
            "state.right_eef_xyz": xyz.astype(np.float32),
            "state.right_eef_rot6": np.array([1, 0, 0, 0, 1, 0], dtype=np.float32),
            "state.right_grip": np.ones(1, dtype=np.float32),
            "state.torso": torso.astype(np.float32),
            "video.overhead": frame,
            "prompt": "restock the shelf",
        }

    raw_second = chunk_pair()[1]
    with dream._open_policy({**config, "embodiment": body, "action_hz": HZ}) as client:
        first = client.get_action(observation(np.array([0.36, -0.2, -0.25]), np.array([0.5, -1.0, 0.5, 0.02])))
        old = np.asarray(first["per_key"][XYZ])
        torso = np.asarray(first["per_key"]["action.torso"])[ANCHOR]
        second = client.get_action(observation(old[ANCHOR], torso))["per_key"]
    new = np.asarray(second[XYZ])
    # Joined: whatever the fake's round trip made the clock row, the chunk starts on the first plan's rows.
    assert np.linalg.norm(new[0] - old[ANCHOR]) < 0.001
    assert np.linalg.norm(np.diff(new[:20], axis=0), axis=1).max() < 0.006
    assert second[GRIP] == raw_second[GRIP]


def test_c42m_the_commanded_position_anchors_the_join_whatever_the_hand_trails_by() -> None:
    """C-42m: with the position the loop last commanded, the join starts at the row after it, not at the row nearest
    a hand that trails its command (about 4 rows on Theseus' Astribot), which would step the target back."""
    first, second = chunk_pair()
    smoother = smoothing.SeamSmoother(action_hz=HZ)
    old = np.asarray(smoother.smooth({}, {"per_key": first}, 0.0, RTT_S)["per_key"][XYZ])
    lagging = {"state.right_eef_xyz": old[ANCHOR - 4].tolist()}
    commanded = {XYZ: old[ANCHOR - 1]}
    new = np.asarray(smoother.smooth(lagging, {"per_key": second}, 0.0, RTT_S, commanded)["per_key"][XYZ])
    assert np.allclose(new[:CLOCK], old[ANCHOR : ANCHOR + CLOCK], atol=1e-12)
    # A command farther than MAX_OFFSET_M from the measured hand: off the plan, filtered only.
    far = {XYZ: old[ANCHOR - 1] + smoothing.MAX_OFFSET_M + 0.01}
    smoother._previous[XYZ] = np.column_stack([old, np.asarray(first[ROT6])])
    out = smoother.smooth(lagging, {"per_key": second}, 0.0, RTT_S, far)["per_key"]
    raw = np.column_stack([np.asarray(second[XYZ]), np.asarray(second[ROT6])])
    assert np.allclose(np.asarray(out[XYZ]), smoothing.filter_from(raw, 0)[:, :3], atol=1e-12)


def test_c42m_get_action_takes_a_commanded_hand_position_and_refuses_a_wrong_width(
    server: FakeDreamAPI, config: dict[str, Any]
) -> None:
    """C-42m: `commanded` takes `action.<side>_eef_xyz` (3 numbers) and `action.torso` (its state's width)."""
    body = {
        "state": {"right_eef_xyz": [0, 3], "right_eef_rot6": [3, 9], "right_grip": [9, 10], "torso": [10, 14]},
        "action": {"right_eef_xyz": [0, 3], "right_eef_rot6": [3, 9], "right_grip": [9, 10], "torso": [10, 14]},
        "video": {"overhead": "observation.images.overhead"},
    }
    frame = make_observation()["image_window.top"]
    observation = {
        "state.right_eef_xyz": np.array([0.36, -0.2, -0.25], dtype=np.float32),
        "state.right_eef_rot6": np.array([1, 0, 0, 0, 1, 0], dtype=np.float32),
        "state.right_grip": np.ones(1, dtype=np.float32),
        "state.torso": np.array([0.5, -1.0, 0.5, 0.02], dtype=np.float32),
        "video.overhead": frame,
        "prompt": "restock the shelf",
    }
    replies = list(chunk_pair())

    def handler(request: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        status, reply = server.default_reply(request)
        if reply.get("actions") is not None:
            reply["actions"] = {"per_key": replies[0]}
        return status, reply

    server.handler = handler
    with dream._open_policy({**config, "embodiment": body, "action_hz": HZ}) as client:
        client.get_action(observation, commanded={XYZ: [0.36, -0.2, -0.25], "action.torso": [0.5, -1.0, 0.5, 0.02]})
        with pytest.raises(DreamObservationError, match="commanded 'action.right_eef_xyz' must be the 3 finite"):
            client.get_action(observation, commanded={XYZ: [0.36, -0.2]})
        with pytest.raises(DreamObservationError, match="is not a chunk key"):
            client.get_action(observation, commanded={ROT6: [1, 0, 0, 0, 1, 0]})


## Closed-loop simulation (C-42m): a loop plays chunks at HZ, asks for the next one every REFILL_ROWS rows, installs it
## a round trip (CLOCK rows) later at its clock row, and the hand reaches each command LAG_ROWS rows after it is
## commanded, as Theseus' Astribot trails by about 0.11 s.
REFILL_ROWS = 26
LAG_ROWS = 3
CHUNKS = 30

## How far each chunk's whole plan sits off the true path, metres per axis (about 2.5 cm in norm, as consecutive
## chunks of a real fine-tune disagree by).
PLAN_BIAS_M = 0.015


def loop_path(t: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """The hand's clean path over a long run, `[len(t), 3]` metres: bounded loops at up to about 10 cm/s, the speeds
    the captures show (about 3 mm a row at 30 rows a second)."""
    return np.column_stack(
        [0.4 + 0.05 * np.sin(0.8 * t), -0.2 + 0.05 * np.cos(0.6 * t), -0.25 + 0.03 * np.sin(1.1 * t)]
    )


def simulate(mode: str, seed: int = 0) -> tuple[npt.NDArray[np.float64], list[int]]:
    """The commands a loop sends, one per tick, and the ticks it swapped chunks at.

    @param mode "raw" (chunks as the model answered), "measured" (joined, anchored on the lagging hand) or
        "commanded" (joined, anchored on the position the loop last commanded).
    @param seed The model's noise.
    @return `[ticks, 3]` commanded positions, and the tick of each swap after the first chunk.
    """
    rng = np.random.default_rng(seed)
    smoother = smoothing.SeamSmoother(action_hz=HZ)
    ticks = REFILL_ROWS * CHUNKS + CLOCK
    commands = np.zeros((ticks, 3))
    chunk: npt.NDArray[np.float64] | None = None
    installed_at, row0 = 0, 0
    pending: tuple[int, npt.NDArray[np.float64]] | None = None
    swaps: list[int] = []
    for tick in range(ticks):
        if tick % REFILL_ROWS == 0:
            # The observation: where the hand is (the command LAG_ROWS ago) and, for "commanded", the last command.
            raw = (
                loop_path((tick + np.arange(ROWS)) / HZ)
                + rng.normal(0.0, PLAN_BIAS_M, 3)
                + rng.normal(0, NOISE_M, (ROWS, 3))
            )
            hand = commands[max(tick - LAG_ROWS, 0)] if tick else loop_path(np.zeros(1))[0]
            observation = {"state.right_eef_xyz": hand.tolist()}
            last = {XYZ: commands[tick - 1]} if mode == "commanded" and tick else None
            reply = {"per_key": {XYZ: raw.tolist()}}
            rtt_s = 0.0 if tick == 0 else RTT_S
            rows = (
                raw
                if mode == "raw"
                else np.asarray(smoother.smooth(observation, reply, 0.0, rtt_s, last)["per_key"][XYZ])
            )
            if tick == 0:
                chunk, installed_at, row0 = rows, 0, 0
            else:
                pending = (tick + CLOCK, rows)
        if pending is not None and tick == pending[0]:
            chunk, installed_at, row0 = pending[1], tick, CLOCK
            swaps.append(tick)
            pending = None
        assert chunk is not None
        commands[tick] = chunk[min(row0 + tick - installed_at, ROWS - 1)]
    return commands, swaps


def swap_jumps(commands: npt.NDArray[np.float64], swaps: list[int]) -> npt.NDArray[np.float64]:
    """At each swap, how far the first new command is from where the old motion was heading (its linear step on)."""
    return np.array([np.linalg.norm(commands[s] - (2 * commands[s - 1] - commands[s - 2])) for s in swaps])


def test_c42m_in_a_closed_loop_with_a_lagging_hand_commanded_removes_the_swap_jump_and_the_jitter() -> None:
    """C-42m, closed loop: raw chunks jump at every swap and carry the model's noise; joined chunks anchored on the
    lagging hand still step back by its lag; anchored on the last command, the swap is as smooth as any other row and
    the noise above 5 Hz of what the loop sends drops by more than half."""
    results = {mode: simulate(mode) for mode in ("raw", "measured", "commanded")}
    jumps = {mode: float(np.median(swap_jumps(*result))) for mode, result in results.items()}
    noise = {mode: high_rms(result[0][CLOCK:]) for mode, result in results.items()}
    commands, swaps = results["commanded"]
    ordinary = float(np.median(np.linalg.norm(np.diff(commands, n=2, axis=0), axis=1)))
    assert jumps["raw"] > 0.015  # the plans' 2.5 cm disagreement, at every swap
    assert jumps["measured"] > 0.004  # stepped back along the plan by the hand's lag (3 rows at ~3 mm a row)
    assert jumps["commanded"] < 0.15 * jumps["raw"]
    assert jumps["commanded"] < 0.5 * jumps["measured"]
    assert jumps["commanded"] < 3.0 * ordinary  # a swap row is no rougher than a few ordinary rows
    assert noise["commanded"] < 0.5 * noise["raw"]
