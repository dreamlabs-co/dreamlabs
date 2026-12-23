"""One arm on a station: an SO-101 whose station file names one follower, sent to the model as one arm.

A station file that names one arm (`follower_l` or `follower_r` alone, SO-101 only, `robots.config.load`) runs on
the same two-arm loop, and the request the dream client sends is a one-arm request (robots #700): nothing is stood in
for the arm or the camera the rig does not have.

- Inside the station, the arm it does not have is a #ParkedArm: it reports the side's rest pose with the gripper
  open and takes no target (#parked_arm), so the loop, its clamp and its trace run on two arms as before.
- On the wire (#OneArmWire), that side is left out: the `embodiment` names the one arm's parts alone, so the dream
  client solves and sends that arm alone (`dream.client_ik.body_sides`); the observation carries nothing of the
  parked side; and the reply's one chunk is that arm's, the parked side's rows being the parked pose.
- The cameras are the rig's own, and a one-arm station needs two (#check_cameras): its arm's wrist camera and the
  fixed camera over the table. The serve answers one arm with exactly those two (robots #700, on dream-1-beta), the
  way one-arm data trained; a wrist camera alone is refused there, so it is refused here first, by name.
- The prompt goes as typed: the serve names the arm "the arm" itself, as one-arm data is labelled.

Nothing here runs unless the config names one arm: `robots.run`, `robots.station` and `robots.home` ask #is_standin
per side, and `robots.run` asks #wire_for and #check_cameras per run; every other body keeps both arms as before.

One arm is offered per environment: the platform the station's credentials name says whether in its
`GET /v1/meta`, as `so101_one_arm` (`PLATFORM_SO101_ONE_ARM`, off when unset). `dreamcli robot up` and `dreamcli
robot run` ask it (#check_offered) before an arm opens and refuse a one-arm file where it is off; `dreamcli setup`
offers One arm only where it is on (#offered). A platform from before the switch says nothing, which is off.
`dreamcli robot home` and `down` move or stop the one arm without asking: they send the model nothing.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
from dream import credentials

from robots import adapter, config, errors, followers, types

_log = logging.getLogger(__name__)

## The two sides, as the loop keys its arms.
SIDES: tuple[str, str] = ("left", "right")

## Each side's chunk key in the dream client's reply (`robots.adapter.ACTION_KEYS`, right first).
CHUNK_KEY: dict[str, str] = dict(zip(("right", "left"), adapter.ACTION_KEYS, strict=True))

## Each side's wrist camera role on a base model's embodiment (`robots.adapter.ZERO_SHOT_CAMERAS`).
WRIST_ROLE: dict[str, str] = {"left": "wrist_l", "right": "wrist_r"}

## Every name a side's wrist camera role goes by: the short form, then the long form an account embodiment may use
## (`robots.adapter`, `robots.setup_cameras`).
WRIST_NAMES: dict[str, tuple[str, ...]] = {"left": ("wrist_l", "left_wrist"), "right": ("wrist_r", "right_wrist")}

## The fixed camera's role on a base model's embodiment; an account embodiment may call it otherwise (`head`,
## `overhead`): #fixed_role() reads the wire's.
SCENE_ROLE: str = "scene"


## The field of the platform's `GET /v1/meta` that says whether it offers a one-arm SO-101 (`PLATFORM_SO101_ONE_ARM`).
OFFERED_FIELD: str = "so101_one_arm"

## The switch behind #OFFERED_FIELD, named in what a refusal says.
OFFERED_SWITCH: str = "PLATFORM_SO101_ONE_ARM"

## Seconds to wait for the platform's `GET /v1/meta`.
META_TIMEOUT_S: float = 10.0


def offered(platform_url: str) -> bool:
    """Whether the platform offers a one-arm SO-101: #OFFERED_FIELD is true in its `GET /v1/meta` (#meta_flag).

    @param platform_url The platform, `http(s)://<host>[:<port>]` (the credentials').
    @return True only when the field is true; a platform that does not carry the field (one from before the switch)
        is False.
    @throws OSError, ValueError The platform could not be asked, or answered no JSON object.
    """
    return meta_flag(platform_url, OFFERED_FIELD)


def meta_flag(platform_url: str, field: str) -> bool:
    """Whether a switch the platform serves in its `GET /v1/meta` is on.

    @param platform_url The platform, `http(s)://<host>[:<port>]` (the credentials').
    @param field The field: #OFFERED_FIELD, or another station switch (`robots.no_top_camera.OFFERED_FIELD`).
    @return True only when the field is true; a platform that does not carry the field (one from before the switch)
        is False.
    @throws OSError, ValueError The platform could not be asked, or answered no JSON object.
    """
    with urllib.request.urlopen(f"{platform_url.rstrip('/')}/v1/meta", timeout=META_TIMEOUT_S) as reply:
        meta = json.load(reply)
    if not isinstance(meta, dict):
        raise ValueError(f"{platform_url}/v1/meta answered {type(meta).__name__}, not a JSON object")
    return meta.get(field) is True


def check_offered(app: config.AppConfig, platform_url: str | None = None) -> None:
    """Refuses a one-arm station file where the station's platform does not offer one arm (#offered).

    Asked by `dreamcli robot up` and `dreamcli robot run` before an arm opens; a two-arm file asks nothing.

    @param app The parsed application config.
    @param platform_url The platform to ask; None reads it from the credentials (`dream.credentials.load()`).
    @throws ConfigError The file names one arm and the platform does not offer one arm, or could not be asked: the
        message names the platform, the switch and what to do.
    """
    if app.single_arm is None:
        return
    if platform_url is None:
        platform_url = credentials.load().platform_url
    try:
        ok = offered(platform_url)
    except (OSError, ValueError) as exc:
        raise errors.ConfigError(
            f"this station file names one arm (the {app.single_arm}), and {platform_url} could not be asked whether "
            f"it offers one arm ({exc}); check this computer's network, then start again"
        ) from None
    if not ok:
        raise errors.ConfigError(
            f"this station file names one arm (the {app.single_arm}), and {platform_url} does not offer a one-arm "
            f"SO-101 yet ({OFFERED_FIELD} is off in its /v1/meta, {OFFERED_SWITCH}); run two arms: set up again "
            "with dreamcli setup, or copy back the two-arm file setup kept beside this one (station.two-arm.yaml)"
        )
    _log.info("single arm: %s offers one arm; the %s arm is stood in for", platform_url, other(app.single_arm))


def other(side: str) -> str:
    """The other side.

    @param side `"left"` or `"right"`.
    @return `"right"` or `"left"`.
    """
    return "right" if side == "left" else "left"


def is_standin(app: config.AppConfig, side: str) -> bool:
    """Whether `side` is the arm the config does not have.

    @param app The parsed application config.
    @param side `"left"` or `"right"`.
    @return True when the file names one arm and it is the other side.
    """
    return app.single_arm is not None and app.single_arm != side


class ParkedArm(followers.Driver):
    """The arm the rig does not have: reads as parked with the gripper open, takes no target, never fails."""

    drops_when_limp = False

    def __init__(self, home_rad: npt.NDArray[np.float64]) -> None:
        """Parks at `home_rad`.

        @param home_rad The parked pose, one value per joint slot.
        """
        self._home = np.asarray(home_rad, dtype=np.float64).copy()

    def read(self) -> followers.Reading:
        """The parked pose, at rest, gripper open.

        @return The reading.
        """
        return followers.Reading(
            positions_rad=self._home.copy(), velocities_rad_s=np.zeros_like(self._home), gripper=1.0
        )

    def write(self, positions_rad: npt.NDArray[np.float64], gripper: float) -> None:
        """Drops the target: nothing is there to move.

        @param positions_rad Ignored.
        @param gripper Ignored.
        """

    def close(self) -> None:
        """Nothing to release."""

    def torque_off(self) -> None:
        """Nothing to switch off."""

    def disengage(self) -> bool:
        """Always disengaged.

        @return True.
        """
        return True


def parked_arm(side: str, home_rad: Any) -> followers.FollowerArm:
    """The stand-in arm for `side`, as the loop takes it.

    @param side `"left"` or `"right"`.
    @param home_rad The parked pose, one value per joint slot of the body (6 on an SO-101, the sixth 0).
    @return A `FollowerArm` over a #ParkedArm.
    """
    home = np.asarray(home_rad, dtype=np.float64)
    _log.info(
        "one-arm station: the station file names the %s arm alone, so the %s arm is stood in for (parked, never "
        "opened); a two-arm station file has both follower_l and follower_r",
        other(side),
        side,
    )
    return followers.FollowerArm(side, ParkedArm(home), home_rad=home)


def open_arms(
    app: config.AppConfig, open_arm: Callable[[config.ArmConfig, str], followers.FollowerArm]
) -> dict[str, followers.FollowerArm]:
    """Opens the config's arms, the stand-in for the side the config does not have.

    @param app The parsed application config.
    @param open_arm Opens one real arm from its config and side.
    @return The arms keyed `"left"` and `"right"`, the stand-in among them when the file names one arm.
    """
    arms: dict[str, followers.FollowerArm] = {}
    for side, arm_cfg in (("left", app.follower_l), ("right", app.follower_r)):
        arms[side] = parked_arm(side, arm_cfg.home) if is_standin(app, side) else open_arm(arm_cfg, side)
    return arms


def wire_roles(app: config.AppConfig) -> tuple[str, ...]:
    """The camera roles of the body's wire: the embodiment's video roles on an SO-101.

    @param app The parsed application config.
    @return The roles, as `robots.adapter.Wire.camera_roles` lists them.
    """
    from robots import bodies  # here, not at import: bodies pulls in the dream client

    return tuple(bodies.for_config(app).wire().camera_roles)


def is_wrist(role: str) -> bool:
    """Whether a camera role is a wrist camera's, under either of its names (#WRIST_NAMES).

    @param role The camera role.
    @return True for a left or right wrist role.
    """
    return any(role in names for names in WRIST_NAMES.values())


def wrist_role(side: str, roles: tuple[str, ...]) -> str:
    """A side's wrist camera role as the wire names it.

    @param side `"left"` or `"right"`.
    @param roles The wire's camera roles.
    @return The role among `roles` that is this side's wrist (#WRIST_NAMES); #WRIST_ROLE's when it names neither.
    """
    return next((role for role in roles if role in WRIST_NAMES[side]), WRIST_ROLE[side])


def fixed_role(roles: tuple[str, ...]) -> str:
    """The fixed camera's role among the wire's: the one that is no wrist (`scene`, `head`, `overhead`).

    @param roles The wire's camera roles.
    @return The role; #SCENE_ROLE when the wire names no fixed camera.
    """
    fixed = [role for role in roles if not is_wrist(role)]
    return fixed[0] if fixed else SCENE_ROLE


def check_cameras(app: config.AppConfig, roles: tuple[str, ...] | None = None) -> None:
    """Refuses a one-arm station file whose cameras are not the two a one-arm request is answered with.

    The serve answers one arm with its wrist camera and the fixed camera over the table, and nothing else (robots
    #700): the way one-arm data trained. Without the fixed camera it refuses the request, and with the other arm's
    wrist camera there is a camera the request has no place for, so both are said here, before an arm opens.

    @param app The parsed application config.
    @param roles The wire's camera roles (#wire_roles when None).
    @throws errors.ConfigError The file names one arm, and its cameras lack that arm's wrist or the fixed camera, or
        name the other arm's wrist.
    """
    if app.single_arm is None:
        return
    if roles is None:
        roles = wire_roles(app)
    names = {camera.name for camera in app.cameras}
    side = app.single_arm
    wrist, fixed, extra = wrist_role(side, roles), fixed_role(roles), wrist_role(other(side), roles)
    missing = [role for role in (wrist, fixed) if role not in names]
    if missing:
        raise errors.ConfigError(
            f"config key 'cameras' names no {' or '.join(repr(role) for role in missing)} camera: a one-arm station "
            f"needs two cameras, the {side} arm's wrist camera ({wrist!r}) and a camera over the table ({fixed!r}), "
            "the two the model answers one arm with"
        )
    if extra in names:
        raise errors.ConfigError(
            f"config key 'cameras' names {extra!r}, the wrist camera of the {other(side)} arm, which this one-arm "
            f"station does not have: remove it, or name both follower_l and follower_r for two arms"
        )


def _one_side(parts: Mapping[str, list[int]], parked: str) -> dict[str, list[int]]:
    """An embodiment's `state` or `action` with the parked side's parts left out, the rest spanning from 0 in order.

    @param parts The two-arm parts, `<side>_<kind>: [start, end]`.
    @param parked The side left out.
    @return New lists, the kept parts in their order of `start`.
    """
    kept = sorted(
        ((part, span) for part, span in parts.items() if not part.startswith(f"{parked}_")), key=lambda p: p[1][0]
    )
    out: dict[str, list[int]] = {}
    start = 0
    for part, span in kept:
        width = span[1] - span[0]
        out[part] = [start, start + width]
        start += width
    return out


class OneArmWire:
    """A wire that sends one arm: the parked side is left out of the request, and its rows are the parked pose.

    The `embodiment` names the real side's parts alone, which makes the dream client a one-arm client
    (`dream.client_ik.body_sides`): it sends that arm's state and hand pose, the fixed camera and that arm's wrist,
    and returns that arm's chunk alone. Everything else is the wrapped wire's (`robots.adapter.Wire`).
    """

    def __init__(self, wire: adapter.Wire, side: str, home_rad: Any) -> None:
        """Wraps `wire`, leaving `side` out and pinning its rows to `home_rad`.

        @param wire The body's wire.
        @param side The parked side, `"left"` or `"right"`.
        @param home_rad The parked pose, one value per joint slot.
        """
        self._wire = wire
        self._side = side
        self._home = np.asarray(home_rad, dtype=np.float64)
        self.camera_roles = wire.camera_roles

    def to_dream(self, obs: types.Observation, task: str) -> tuple[dict[str, str], dict[str, Any]]:
        """The wrapped wire's to_dream(), with no state part of the parked side.

        @param obs This tick's observation.
        @param task The prompt.
        @return The frames and the observation for `set_observation()`.
        """
        frames, payload = self._wire.to_dream(obs, task)
        parked = f"state.{self._side}_"
        return frames, {key: value for key, value in payload.items() if not key.startswith(parked)}

    def embodiment(self, camera_names: list[str], horizon: int) -> dict[str, Any]:
        """The wrapped wire's embodiment(), its `state` and `action` the real side's parts alone (#_one_side).

        @param camera_names The config's camera names: the real arm's wrist and the fixed camera.
        @param horizon The action horizon.
        @return The `embodiment` block.
        """
        block = self._wire.embodiment(camera_names, horizon)
        return {
            **block,
            "state": _one_side(block["state"], self._side),
            "action": _one_side(block["action"], self._side),
        }

    def from_dream(self, action: dict[str, Any], observed_at_s: float, horizon: int) -> types.ActionChunk:
        """The real side's chunk as the wrapped wire reads it, the parked side's rows the parked pose, gripper open.

        @param action The client's `get_action()` reply: the real side's chunk key alone.
        @param observed_at_s When the observation it answers was taken.
        @param horizon The action horizon.
        @return The chunk.
        @throws errors.ControlLoopError The reply has no chunk for the real side.
        """
        real = CHUNK_KEY[other(self._side)]
        if real not in action:
            raise errors.ControlLoopError(f"action chunk is missing key '{real}'; got keys {sorted(action)}")
        # The parked side's key is filled with a chunk of the real one's shape only so the wrapped wire reads the
        # reply as it reads any other; every row of it is then the parked pose.
        filled = {**action, CHUNK_KEY[self._side]: np.zeros_like(np.asarray(action[real], dtype=np.float64))}
        chunk = self._wire.from_dream(filled, observed_at_s, horizon)
        parked = types.ArmCommand(positions_rad=self._home.copy(), gripper=1.0)
        rows = [dataclasses.replace(row, **{self._side: parked}) for row in chunk.actions]
        return dataclasses.replace(chunk, actions=rows)

    def commanded(self, action: types.Action | None) -> dict[str, npt.NDArray[np.float64]]:
        """The wrapped wire's commanded(), the real side's alone.

        @param action The last row submitted, or None.
        @return What `get_action(commanded=...)` takes.
        """
        commanded = self._wire.commanded(action)
        return {key: value for key, value in commanded.items() if key != CHUNK_KEY[self._side]}

    def for_arms(self, dofs: Mapping[str, int]) -> adapter.Wire:
        """The wrapped wire bound to the arms, wrapped again.

        @param dofs Per arm, its joints.
        @return The bound wire.
        """
        return OneArmWire(self._wire.for_arms(dofs), self._side, self._home)


def wire_for(app: config.AppConfig, wire: adapter.Wire) -> adapter.Wire:
    """The body's wire, sending one arm when the config names one arm.

    @param app The parsed application config.
    @param wire The body's wire.
    @return `wire` itself on a two-arm config; a #OneArmWire over it otherwise.
    """
    if app.single_arm is None:
        return wire
    side = other(app.single_arm)
    home = app.follower_l.home if side == "left" else app.follower_r.home
    return OneArmWire(wire, side, home)
