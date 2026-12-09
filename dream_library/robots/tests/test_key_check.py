"""Pins `robots.key_check`: where the platform switches it on, a station asks whether its key is still good
before an arm opens, and a refused key ends `dreamcli robot up` with a `dream.DreamAuthError`; anything else leaves
the start as it was."""

import pathlib
from typing import Any

import conftest
import dream
import pytest
import test_station
from dream import credentials

from robots import key_check, startup_failure, station

## `key_check.switched_on` before conftest's autouse fixture replaces it.
ORIGINAL_SWITCHED_ON = key_check.switched_on

## A refusal as `dream.models.list_models` raises it for a revoked key.
REVOKED = dream.DreamAuthError(
    "This api key is not valid.; called https://platform.example.com", code="invalid_api_key"
)


class _Meta:
    """A platform's `GET /v1/meta` answer, as `urllib.request.urlopen` hands it back."""

    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self) -> "_Meta":
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def read(self, *args: Any) -> bytes:
        return self.body


@pytest.fixture
def listed(monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """Stands in for `dream.models.list_models`; the keys it was asked with."""
    asked: list[str | None] = []
    monkeypatch.setattr(key_check.dream_models, "list_models", lambda *, api_key=None: asked.append(api_key) or [])
    return asked


def switch(monkeypatch: pytest.MonkeyPatch, on: bool) -> None:
    monkeypatch.setattr(key_check, "switched_on", lambda platform_url: on)


def refuse(monkeypatch: pytest.MonkeyPatch, exc: Exception) -> None:
    def list_models(*, api_key: str | None = None) -> list[Any]:
        raise exc

    monkeypatch.setattr(key_check.dream_models, "list_models", list_models)


@pytest.mark.parametrize(
    "body,expected",
    [
        (b'{"station_key_check": true}', True),
        (b'{"station_key_check": false}', False),
        (b'{"so101_guide": true}', False),
    ],
)
def test_switched_on_reads_station_key_check_from_the_platforms_meta(
    monkeypatch: pytest.MonkeyPatch, body: bytes, expected: bool
) -> None:
    """PLATFORM_STATION_KEY_CHECK: on only when the platform says so; a platform from before the switch says nothing,
    which is off."""
    asked: list[str] = []
    monkeypatch.setattr(key_check.urllib.request, "urlopen", lambda url, timeout: asked.append(url) or _Meta(body))
    assert ORIGINAL_SWITCHED_ON("https://platform.example/") is expected
    assert asked == ["https://platform.example/v1/meta"]


def test_switched_off_the_key_is_not_asked_about(monkeypatch: pytest.MonkeyPatch, listed: list[str | None]) -> None:
    switch(monkeypatch, False)
    key_check.check(credentials.load())
    assert listed == []


def test_switched_on_an_accepted_key_is_asked_about_once(
    monkeypatch: pytest.MonkeyPatch, listed: list[str | None]
) -> None:
    switch(monkeypatch, True)
    key_check.check(credentials.load())
    assert listed == ["test-key"]


def test_switched_on_a_revoked_key_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    switch(monkeypatch, True)
    refuse(monkeypatch, REVOKED)
    with pytest.raises(dream.DreamAuthError, match="not valid"):
        key_check.check(credentials.load())


@pytest.mark.parametrize(
    "exc",
    [
        dream.DreamProtocolError("cannot reach the Dream service"),
        dream.DreamServerError("the Dream service answered 503", retryable=True),
    ],
    ids=["unreachable", "5xx"],
)
def test_a_platform_that_cannot_check_the_key_does_not_stop_the_station(
    monkeypatch: pytest.MonkeyPatch, exc: Exception
) -> None:
    switch(monkeypatch, True)
    refuse(monkeypatch, exc)
    key_check.check(credentials.load())


def test_a_platform_whose_meta_cannot_be_read_leaves_the_key_unasked(
    monkeypatch: pytest.MonkeyPatch, listed: list[str | None]
) -> None:
    def unreachable(platform_url: str) -> bool:
        raise OSError("no route to host")

    monkeypatch.setattr(key_check, "switched_on", unreachable)
    key_check.check(credentials.load())
    assert listed == []


def test_credentials_without_a_key_ask_nothing(
    monkeypatch: pytest.MonkeyPatch, credentials_path: pathlib.Path, listed: list[str | None]
) -> None:
    credentials_path.write_text("DREAM_API_URL=https://platform.example.com\n", encoding="utf-8")
    asked: list[str] = []
    monkeypatch.setattr(key_check, "switched_on", lambda platform_url: asked.append(platform_url) or True)
    key_check.check(credentials.load())
    assert asked == [] and listed == []


def test_serve_with_a_revoked_key_opens_no_arm(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """The ticket's case: `dreamcli robot up` with a revoked key ends before the arms or the cameras open."""
    switch(monkeypatch, True)
    refuse(monkeypatch, REVOKED)
    opened: list[bool] = []
    test_station.serve_on_fakes(monkeypatch)
    monkeypatch.setattr(
        station.StationController, "from_config", staticmethod(lambda *args, **kwargs: opened.append(True))
    )
    with pytest.raises(dream.DreamAuthError):
        test_station.serve_fakes(conftest.make_app_config(), tmp_path)
    assert opened == []


def test_a_refused_key_is_named_with_the_api_keys_page() -> None:
    said = startup_failure.describe(REVOKED, conftest.make_app_config())
    assert said["device"] == "the API key"
    assert "not valid" in said["error"]
    assert "API Keys page" in said["fix"] and said["fix"].endswith("then run dreamcli robot up again.")
