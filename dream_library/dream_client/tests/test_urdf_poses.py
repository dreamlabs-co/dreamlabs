"""Serving a fine-tune whose plan trained gripper poses computed from the joints through the robot's URDF: the client
reads the file (`policy()`'s `urdf`), checks it against the config's SHA-256, and sends each arm's pose computed from
the observed joints beside them, the way the data service computed the dataset's."""

import copy
import hashlib
import pathlib
from typing import Any

import numpy as np
import pytest
from conftest import FRAME_B64, HORIZON, FakeDreamAPI
from shared.datasets import embodiments

import dream
from dream.errors import DreamActionError, DreamConfigError

## The YAM's URDF as dream's IK ships it (vendored byte for byte).
YAM_URDF: pathlib.Path = pathlib.Path(__file__).resolve().parents[2] / "vendor/dream_ik/src/dream/ik/assets/yam.urdf"

## A YAM joint pose and dream's `yam_fk` of it at dream 4c630476 (`shared/tests/datasets/test_kinematics.py`).
YAM_Q = [0.975052, 3.27483, 2.427896, -0.863289, -0.627798, 1.564741]
YAM_Q_XYZ = [0.175167831206, 0.436349302886, -0.284429801587]
YAM_Q_ROT6 = [0.551887131675, 0.822845966126, -0.135444121032, 0.627458218311, -0.516720244238, -0.58249152223]
YAM_ZERO_XYZ = [0.24499694517, 2.00775715643e-06, 0.164001719383]

_LAYOUT = {"left_arm": [0, 6], "left_jaw": [6, 7], "right_arm": [7, 13], "right_jaw": [13, 14]}
_PARTS: dict[str, Any] = {
    f"{side}_{part}": {"kind": "arm", "side": side}
    if part == "arm"
    else {"kind": "gripper", "side": side, "closed": 0.0, "open": 0.044}
    for side in ("left", "right")
    for part in ("arm", "jaw")
}


def _config() -> dict[str, Any]:
    """Two YAM arms with jaws, joint targets, and the URDF: the right arm's first value reversed, dream's TCP."""
    return {
        "state": _LAYOUT,
        "action": dict(_LAYOUT),
        "video": {"head": "observation.images.head"},
        "parts": {"state": copy.deepcopy(_PARTS), "action": copy.deepcopy(_PARTS)},
        "actions": "absolute",
        "urdf": {
            "sha256": hashlib.sha256(YAM_URDF.read_bytes()).hexdigest(),
            "joints": {f"{side}_arm": [f"joint{i}" for i in range(1, 7)] for side in ("left", "right")},
            "reversed": {"right_arm": [0]},
            "grasp": {side: {"link": "link_6", "xyz": [0, 0, 0.1347], "rpy": [0, 0, 0]} for side in ("left", "right")},
        },
    }


def _observation() -> dict[str, Any]:
    """The left arm at #YAM_Q, the right at zero, jaws half open, one frame, a prompt."""
    return {
        "state.left_arm": np.array(YAM_Q),
        "state.left_jaw": [0.022],
        "state.right_arm": np.zeros(6),
        "state.right_jaw": [0.022],
        "video.head": [FRAME_B64],
        "prompt": "pick up the cup",
    }


def _serve(server: FakeDreamAPI, poses_from_urdf: bool) -> None:
    """Makes the fake answer every slot of the plan read with or without poses from the URDF."""
    body = embodiments.parse(_config(), poses_from_urdf)
    assert body.plan is not None
    answer = {f"action.{slot.name}": [[0.5] * slot.width] * HORIZON for slot in body.plan.action}

    def handler(request: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        status, reply = server.default_reply(request)
        reply["actions"] = {"per_key": answer}
        return status, reply

    server.handler = handler


@pytest.fixture
def connection(server: FakeDreamAPI) -> dict[str, Any]:
    """The connection keys and the checkpoint against `server`."""
    return {"host": server.host, "port": server.port, "scheme": "http", "timeout_ms": 2000, "checkpoint": "ft"}


def test_the_poses_sent_are_the_urdfs_from_the_observed_joints_and_the_reply_is_the_bodys(
    server: FakeDreamAPI, connection: dict[str, Any]
) -> None:
    """Each arm's pose goes beside its joints, as dream's yam_fk computes it (the right arm's reversed value at zero
    changes nothing); the reply comes back in the body's own parts, its poses left out."""
    _serve(server, poses_from_urdf=True)

    with dream._open_policy({**connection, "embodiment": _config(), "urdf": str(YAM_URDF)}) as client:
        action = client.get_action(_observation())

    sent = server.requests[0].body["observation"]
    assert sent["state.left_eef_xyz"] == pytest.approx(YAM_Q_XYZ, abs=1e-9)
    assert sent["state.left_eef_rot6"] == pytest.approx(YAM_Q_ROT6, abs=1e-9)
    assert sent["state.right_eef_xyz"] == pytest.approx(YAM_ZERO_XYZ, abs=1e-9)
    assert sent["state.left_arm"] == pytest.approx(YAM_Q)
    assert set(action["per_key"]) == {f"action.{part}" for part in _LAYOUT}


def test_without_the_urdf_the_same_body_sends_no_pose(server: FakeDreamAPI, connection: dict[str, Any]) -> None:
    """A model trained before poses were computed from the URDF is served as before: joints only."""
    _serve(server, poses_from_urdf=False)

    with dream._open_policy({**connection, "embodiment": _config()}) as client:
        client.get_action(_observation())

    assert not [key for key in server.requests[0].body["observation"] if "eef" in key]


def test_a_model_that_trained_no_poses_is_refused_when_served_with_the_urdf(
    server: FakeDreamAPI, connection: dict[str, Any]
) -> None:
    """The reply lacks the pose slots the URDF's plan reads, so it is refused rather than run."""
    _serve(server, poses_from_urdf=False)

    with dream._open_policy({**connection, "embodiment": _config(), "urdf": str(YAM_URDF)}) as client:
        with pytest.raises(DreamActionError, match="eef"):
            client.get_action(_observation())


def test_a_model_that_trained_poses_is_refused_when_served_without_the_urdf(
    server: FakeDreamAPI, connection: dict[str, Any]
) -> None:
    """The reply carries pose slots the plan without the URDF does not train, so it is refused, naming the key."""
    _serve(server, poses_from_urdf=True)

    with dream._open_policy({**connection, "embodiment": _config()}) as client:
        with pytest.raises(DreamActionError, match="config key 'urdf'"):
            client.get_action(_observation())


def test_a_urdf_that_is_not_the_configs_or_has_no_body_is_refused_before_anything_is_sent(
    server: FakeDreamAPI, connection: dict[str, Any], tmp_path: pathlib.Path
) -> None:
    """Another file (by SHA-256), a path that cannot be read, a value that is no path, and a config without `urdf`."""
    edited = tmp_path / "yam.urdf"
    edited.write_bytes(YAM_URDF.read_bytes() + b"\n")
    no_urdf = {key: value for key, value in _config().items() if key != "urdf"}
    cases: list[tuple[dict[str, Any], str]] = [
        ({"embodiment": _config(), "urdf": str(edited)}, "SHA-256"),
        ({"embodiment": _config(), "urdf": str(tmp_path / "missing.urdf")}, "cannot be read"),
        ({"embodiment": _config(), "urdf": 3}, "must be the path"),
        ({"embodiment": no_urdf, "urdf": str(YAM_URDF)}, "with parts and urdf"),
    ]
    for extra, message in cases:
        with pytest.raises(DreamConfigError, match=message):
            dream._open_policy({**connection, **extra})
    assert not server.requests
