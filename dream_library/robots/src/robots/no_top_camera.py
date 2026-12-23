"""No top camera on an SO-101: wrist cameras only, one arm or two, the top camera's slot sent as black frames.

The model reads a camera over the table and the wrist cameras (`robots.adapter.ZERO_SHOT_CAMERAS`), and the serve
refuses a request without the camera over the table. A station with none says so in its station file: that camera's
entry is `blank: true` (`robots.config.CameraConfig.blank`), and the station opens a `robots.cameras.BlankSource` in
its place, black frames at the entry's size and rate. Everything after the camera reader (the loop, the dream client,
the serve) gets the cameras it always gets, so nothing else changes; the model sees nothing from above and performs
worse, which `dreamcli setup` says before it writes such a file. Only the camera over the table may be blank, never a
wrist camera (#check_cameras); a one-arm station (`robots.single_arm`) may have it blank too.

It is offered per environment: the platform the station's credentials name says whether in its `GET /v1/meta`, as
`so101_no_top_camera` (`PLATFORM_SO101_NO_TOP_CAMERA`, off when unset). `dreamcli robot up` and `dreamcli robot run`
ask it (#check_offered) before an arm opens and refuse a file with a blank camera where it is off; `dreamcli setup`
offers No top camera only where it is on.
"""

from __future__ import annotations

import logging

from dream import credentials

from robots import config, errors, single_arm

_log = logging.getLogger(__name__)

## The field of the platform's `GET /v1/meta` that says whether it offers an SO-101 with no top camera.
OFFERED_FIELD: str = "so101_no_top_camera"

## The switch behind #OFFERED_FIELD, named in what a refusal says.
OFFERED_SWITCH: str = "PLATFORM_SO101_NO_TOP_CAMERA"


def blank_camera(app: config.AppConfig) -> str | None:
    """The name of the config's blank camera (`blank: true`).

    @param app The parsed application config.
    @return The camera's name; None when every camera is real (`robots.config.load` allows one blank at most).
    """
    return next((camera.name for camera in app.cameras if camera.blank), None)


def offered(platform_url: str) -> bool:
    """Whether the platform offers an SO-101 with no top camera: #OFFERED_FIELD is true in its `GET /v1/meta`.

    @param platform_url The platform, `http(s)://<host>[:<port>]` (the credentials').
    @return True only when the field is true; a platform from before the switch does not carry it, which is False.
    @throws OSError, ValueError The platform could not be asked, or answered no JSON object.
    """
    return single_arm.meta_flag(platform_url, OFFERED_FIELD)


def check_offered(app: config.AppConfig, platform_url: str | None = None) -> None:
    """Refuses a station file with a blank camera where the station's platform does not offer it (#offered).

    Asked by `dreamcli robot up` and `dreamcli robot run` before an arm opens; a file with no blank camera asks
    nothing.

    @param app The parsed application config.
    @param platform_url The platform to ask; None reads it from the credentials (`dream.credentials.load()`).
    @throws ConfigError The file has a blank camera and the platform does not offer it, or could not be asked: the
        message names the platform, the switch and what to do.
    """
    name = blank_camera(app)
    if name is None:
        return
    if platform_url is None:
        platform_url = credentials.load().platform_url
    try:
        ok = offered(platform_url)
    except (OSError, ValueError) as exc:
        raise errors.ConfigError(
            f"this station file has no top camera (camera {name!r} is blank), and {platform_url} could not be asked "
            f"whether it offers that ({exc}); check this computer's network, then start again"
        ) from None
    if not ok:
        raise errors.ConfigError(
            f"this station file has no top camera (camera {name!r} is blank), and {platform_url} does not offer an "
            f"SO-101 with no top camera ({OFFERED_FIELD} is off in its /v1/meta, {OFFERED_SWITCH}); add a camera "
            "over the table and set up again with dreamcli setup"
        )
    _log.warning(
        "no top camera: camera %r is blank, so the model sees black frames in place of a camera over the table and "
        "performs worse than with one",
        name,
    )


def check_cameras(app: config.AppConfig, roles: tuple[str, ...]) -> None:
    """Refuses a blank wrist camera: only the camera over the table may be blank.

    A name that is no camera role of the wire at all is refused with every other camera's (`robots.run.policy_config`).

    @param app The parsed application config.
    @param roles The wire's camera roles, for the message.
    @throws errors.ConfigError The blank camera is a wrist camera.
    """
    name = blank_camera(app)
    if name is None or not single_arm.is_wrist(name):
        return
    raise errors.ConfigError(
        f"config key 'cameras' has {name!r} blank: only the camera over the table "
        f"({single_arm.fixed_role(roles)!r}) may be 'blank: true'; every wrist camera must be a real camera"
    )
