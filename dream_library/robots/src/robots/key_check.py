"""The station's API key, asked of the platform before an arm opens.

`dreamcli robot up` used to check only that the credentials hold a key: a revoked one opened the arms and the cameras,
the station said it was ready, and the key was first refused when a run asked the model for an action. check() asks
the platform the credentials name whether the key is still good, once, before `robots.station.serve` takes the arms,
and lets the refusal (`dream.DreamAuthError`) end the start; `robots.startup_failure` turns it into the line `robot up`
prints, naming the API Keys page.

The question is one authenticated `GET /v1/models` (`dream.models.list_models`), which the platform answers 401 for a
key it does not know, or that was revoked or suspended. It is asked only where the platform switches it on: its
`GET /v1/meta` carries #SWITCH_FIELD true (`PLATFORM_STATION_KEY_CHECK`, off when unset; a platform from before the
switch says nothing, which is off). The check never stops a station for anything but a refused key: a platform that
cannot be reached, or answers anything else, is logged and the station starts as before, since the run itself still
asks with the same key.
"""

from __future__ import annotations

import json
import logging
import urllib.request

import dream
from dream import credentials
from dream import models as dream_models

_log = logging.getLogger(__name__)

## The field of the platform's `GET /v1/meta` that says whether a station asks about its key before it opens.
SWITCH_FIELD: str = "station_key_check"

## The platform switch behind #SWITCH_FIELD, named in the log lines.
SWITCH: str = "PLATFORM_STATION_KEY_CHECK"

## Seconds to wait for the platform's `GET /v1/meta`.
META_TIMEOUT_S: float = 10.0


def switched_on(platform_url: str) -> bool:
    """Whether the platform asks stations to check their key: #SWITCH_FIELD is true in its `GET /v1/meta`.

    @param platform_url The platform, `http(s)://<host>[:<port>]` (the credentials').
    @return True only when the field is true; a platform that does not carry the field is False.
    @throws OSError, ValueError The platform could not be asked, or answered no JSON object.
    """
    with urllib.request.urlopen(f"{platform_url.rstrip('/')}/v1/meta", timeout=META_TIMEOUT_S) as reply:
        meta = json.load(reply)
    if not isinstance(meta, dict):
        raise ValueError(f"{platform_url}/v1/meta answered {type(meta).__name__}, not a JSON object")
    return meta.get(SWITCH_FIELD) is True


def check(account: credentials.Credentials) -> None:
    """Refuses to go on with a key the platform refuses, where the platform switches the check on.

    Asked by `robots.station.serve` before the arms are taken; credentials without a key ask nothing.

    @param account The station's credentials (`dream.credentials.load()`).
    @throws dream.DreamAuthError The platform refused the key: unknown, revoked or suspended. Its message names the
        platform that was asked.
    """
    if not account.api_key:
        return
    try:
        on = switched_on(account.platform_url)
    except (OSError, ValueError) as exc:
        _log.warning(
            "key check: %s could not say whether to check the key (%s); not checked", account.platform_url, exc
        )
        return
    if not on:
        return
    try:
        dream_models.list_models(api_key=account.api_key)
    except dream.DreamAuthError:
        raise
    except dream.DreamError as exc:
        _log.warning("key check: %s could not check the key (%s); not checked", account.platform_url, exc)
        return
    _log.info("key check: %s accepts the station's key", account.platform_url)
