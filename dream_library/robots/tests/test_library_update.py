"""`robots.library_update`: whether a newer dream library is out, asked of the platform at most once a day."""

import http.client
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading

import pytest

from robots import cli, library_update

PLATFORM = "https://platform.example.com"
DAY = library_update.CHECK_EVERY_S


class Asker:
    """Answers `library_latest` in turn (a version, None, or an exception to raise) and counts the asks."""

    def __init__(self, *answers: str | None | Exception) -> None:
        self.answers = list(answers)
        self.asked = 0

    def __call__(self, platform_url: str) -> str | None:
        assert platform_url == PLATFORM
        self.asked += 1
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.mark.parametrize(
    ("installed", "latest", "offered"),
    [
        ("1.0.53", "1.0.60", True),
        ("1.0.9", "1.0.10", True),
        ("1.0.53+g1f100a0fc975", "1.0.60", True),
        ("1.0.60", "1.0.60", False),
        ("1.0.61", "1.0.60", False),
        ("1.0.53", None, False),
        (None, "1.0.60", False),
        ("unknown", "1.0.60", False),
        ("1.0.64rc1", "1.0.64", True),
        ("1.0.64", "1.0.65rc1", True),
        ("1.0.64", "1.0.64rc1", False),
        ("1.0", "1.0.0", False),
        ("4.0.0+g1f100a0fc975", "1.0.64", True),
    ],
)
def test_pending_offers_only_a_newer_release(installed: str | None, latest: str | None, offered: bool) -> None:
    assert (library_update.pending(installed, latest) is not None) is offered


def test_a_4x_install_is_told_to_uninstall_it_before_the_upgrade() -> None:
    pip = f"{sys.executable} -m pip"
    command = library_update.Update("4.0.0+g1f100a0fc975", "1.0.64").command
    assert command == f"{pip} uninstall -y dreamlabs dreamlabs-client && {pip} install --upgrade dreamlabs"


def test_the_line_names_both_versions_and_this_installs_own_pip() -> None:
    line = library_update.Update("1.0.53", "1.0.60").line
    assert line == (
        f"dreamlabs 1.0.53 is installed; 1.0.60 is available. To update, run: {sys.executable} -m pip install "
        "--upgrade dreamlabs"
    )


def test_the_platform_is_asked_once_a_day(tmp_path: pathlib.Path) -> None:
    cache, ask = tmp_path / library_update.CACHE_NAME, Asker("1.0.60", "1.0.61")
    assert library_update.known_latest(PLATFORM, cache, now=0, ask=ask) == "1.0.60"
    assert library_update.known_latest(PLATFORM, cache, now=DAY - 1, ask=ask) == "1.0.60"
    assert library_update.known_latest(PLATFORM, cache, now=DAY, ask=ask) == "1.0.61"
    assert ask.asked == 2


@pytest.mark.parametrize(
    "failure",
    [OSError("unreachable"), ValueError("not json"), http.client.IncompleteRead(b"")],
    ids=["unreachable", "not-json", "not-http"],
)
def test_a_failed_ask_keeps_the_last_version_and_waits_a_day(tmp_path: pathlib.Path, failure: Exception) -> None:
    cache, ask = tmp_path / library_update.CACHE_NAME, Asker("1.0.60", failure)
    library_update.known_latest(PLATFORM, cache, now=0, ask=ask)
    assert library_update.known_latest(PLATFORM, cache, now=DAY, ask=ask) == "1.0.60"
    assert library_update.known_latest(PLATFORM, cache, now=DAY + 1, ask=ask) == "1.0.60" and ask.asked == 2


def test_an_ask_that_hangs_is_given_up_after_the_timeout(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(library_update, "ASK_TIMEOUT_S", 0.05)
    released = threading.Event()

    def hang(platform_url: str) -> str | None:
        released.wait(5.0)
        return "9.9.9"

    try:
        assert library_update.known_latest(PLATFORM, tmp_path / library_update.CACHE_NAME, now=0, ask=hang) is None
    finally:
        released.set()


class Reply(io.BytesIO):
    def __enter__(self) -> "Reply":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


@pytest.mark.parametrize("body", [b"[]", b'"1.0.60"', b'{"library_latest": 1}'], ids=["list", "string", "number"])
def test_ask_platform_refuses_an_answer_that_is_not_the_object_expected(
    body: bytes, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(library_update.urllib.request, "urlopen", lambda url, timeout: Reply(body))
    with pytest.raises(ValueError):
        library_update.ask_platform(PLATFORM)


def test_ask_platform_reads_library_latest(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        library_update.urllib.request, "urlopen", lambda url, timeout: Reply(b'{"library_latest": "1.0.6"}')
    )
    assert library_update.ask_platform(PLATFORM) == "1.0.6"


def test_credentials_for_another_platform_ask_again(tmp_path: pathlib.Path) -> None:
    cache = tmp_path / library_update.CACHE_NAME
    cache.write_text(json.dumps({"platform_url": "https://other.example.com", "latest": "9.9.9", "asked_at": 0}))
    assert library_update.known_latest(PLATFORM, cache, now=1, ask=Asker("1.0.60")) == "1.0.60"


def test_a_malformed_cache_is_asked_again(tmp_path: pathlib.Path) -> None:
    cache = tmp_path / library_update.CACHE_NAME
    cache.write_text("not json")
    assert library_update.known_latest(PLATFORM, cache, now=1, ask=Asker("1.0.60")) == "1.0.60"


def test_a_missing_credentials_folder_is_made_so_the_answer_is_kept(tmp_path: pathlib.Path) -> None:
    cache, ask = tmp_path / ".dreamlabs" / library_update.CACHE_NAME, Asker("1.0.60")
    library_update.known_latest(PLATFORM, cache, now=0, ask=ask)
    assert library_update.known_latest(PLATFORM, cache, now=1, ask=ask) == "1.0.60" and ask.asked == 1


def test_the_terminal_line_is_printed_once_a_day(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clock = [0.0]
    monkeypatch.setattr(library_update.time, "time", lambda: clock[0])
    monkeypatch.setattr(library_update, "installed_version", lambda: "1.0.53")
    monkeypatch.setattr(library_update, "ask_platform", Asker("1.0.60", "1.0.60"))
    credentials_path = tmp_path / "credentials"
    assert library_update.terminal_notice(PLATFORM, credentials_path) == library_update.Update("1.0.53", "1.0.60").line
    clock[0] = DAY - 1
    assert library_update.terminal_notice(PLATFORM, credentials_path) is None
    clock[0] = DAY
    assert library_update.terminal_notice(PLATFORM, credentials_path) is not None


def test_the_terminal_is_told_even_when_setup_asked_first(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(library_update, "installed_version", lambda: "1.0.53")
    monkeypatch.setattr(library_update, "ask_platform", Asker())
    credentials_path = tmp_path / "credentials"
    cache = library_update.cache_beside(credentials_path)
    library_update.known_latest(PLATFORM, cache, now=library_update.time.time(), ask=Asker("1.0.60"))
    assert library_update.terminal_notice(PLATFORM, credentials_path) == library_update.Update("1.0.53", "1.0.60").line


needs_permissions = pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root writes through a folder's mode"
)


def _notices(credentials_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, times: list[float]) -> tuple[int, int]:
    """Runs terminal_notice() at each of `times` against a platform naming 1.0.60 for a 1.0.53 install.

    @return The asks made and the lines printed.
    """
    clock = [0.0]
    ask = Asker(*["1.0.60"] * len(times))
    monkeypatch.setattr(library_update.time, "time", lambda: clock[0])
    monkeypatch.setattr(library_update, "installed_version", lambda: "1.0.53")
    monkeypatch.setattr(library_update, "ask_platform", ask)
    printed = 0
    for now in times:
        clock[0] = now
        printed += library_update.terminal_notice(PLATFORM, credentials_path) is not None
    return ask.asked, printed


@needs_permissions
def test_a_credentials_folder_that_cannot_be_written_keeps_the_cache_in_the_fallback(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "station"
    folder.mkdir()
    folder.chmod(0o500)
    try:
        assert _notices(folder / "credentials", monkeypatch, [0, 1, 2]) == (1, 1)
    finally:
        folder.chmod(0o700)
    assert library_update.fallback_cache() == pathlib.Path.home() / ".cache" / "dreamlabs" / library_update.CACHE_NAME
    assert not (folder / library_update.CACHE_NAME).exists()


@needs_permissions
def test_a_cache_that_can_be_read_but_not_replaced_is_outlived_by_the_fallback(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "station"
    folder.mkdir()
    left = folder / library_update.CACHE_NAME
    left.write_text(json.dumps({"platform_url": PLATFORM, "latest": "1.0.59", "asked_at": -DAY, "told_at": -DAY}))
    left.chmod(0o400)
    folder.chmod(0o500)
    try:
        assert _notices(folder / "credentials", monkeypatch, [0, 1, 2]) == (1, 1)
    finally:
        folder.chmod(0o700)
        left.chmod(0o600)


@needs_permissions
def test_with_the_first_two_places_unwritable_the_temp_folder_keeps_the_cache(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read-only home and credentials folder (an account without a home, a container): told once, asked once."""
    folder = tmp_path / "station"
    folder.mkdir()
    folder.chmod(0o500)
    pathlib.Path.home().chmod(0o500)
    try:
        assert _notices(folder / "credentials", monkeypatch, [0, 1, 2]) == (1, 1)
    finally:
        folder.chmod(0o700)
        pathlib.Path.home().chmod(0o700)
    assert library_update.last_resort_cache() is not None and library_update.last_resort_cache().exists()


@needs_permissions
def test_with_no_place_writable_every_command_asks_and_none_is_told(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "station"
    folder.mkdir()
    places = [folder, pathlib.Path.home(), pathlib.Path(tempfile.gettempdir())]
    for place in places:
        place.chmod(0o500)
    try:
        assert _notices(folder / "credentials", monkeypatch, [0, 1]) == (2, 0)
    finally:
        for place in places:
            place.chmod(0o700)


@needs_permissions
@pytest.mark.parametrize(
    ("asked_at", "home_mode", "expected"),
    [(-60.0, 0o700, (0, 1)), (-DAY, 0o500, (3, 0))],
    ids=["fresh-fallback-writable", "day-old-neither-writable"],
)
def test_a_record_this_user_cannot_replace_is_not_told_on_every_command(
    asked_at: float,
    home_mode: int,
    expected: tuple[int, int],
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A record another account left (a `sudo -E dreamcli setup` whose page asked), untold: told once when the
    fallback can keep the tell, and never when nothing can (it would be told on every command); `home_mode` is the
    mode of the home and the temp folder both, the second and third places."""
    folder = tmp_path / "station"
    folder.mkdir()
    left = folder / library_update.CACHE_NAME
    left.write_text(json.dumps({"platform_url": PLATFORM, "latest": "1.0.60", "asked_at": asked_at, "told_at": None}))
    left.chmod(0o400)
    folder.chmod(0o500)
    temp = pathlib.Path(tempfile.gettempdir())
    pathlib.Path.home().chmod(home_mode)
    temp.chmod(home_mode)
    try:
        assert _notices(folder / "credentials", monkeypatch, [0, 1, 2]) == expected
    finally:
        temp.chmod(0o700)
        pathlib.Path.home().chmod(0o700)
        folder.chmod(0o700)
        left.chmod(0o600)


@needs_permissions
@pytest.mark.parametrize("planted", ["link", "others-can-write", "another-owner"])
def test_a_temp_folder_this_user_does_not_own_alone_is_never_used(
    planted: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The temp folder is shared: a `dreamlabs-<uid>` someone else made first is not read or written."""
    uid = os.geteuid()
    folder = pathlib.Path(tempfile.gettempdir()) / f"dreamlabs-{uid}"
    if planted == "link":
        (tmp_path / "elsewhere").mkdir(mode=0o700)
        folder.symlink_to(tmp_path / "elsewhere")
    else:
        folder.mkdir(mode=0o700)
        if planted == "others-can-write":
            folder.chmod(0o777)
        else:
            monkeypatch.setattr(library_update.os, "geteuid", lambda: uid + 1)
            folder = folder.rename(folder.with_name(f"dreamlabs-{uid + 1}"))
    (folder / library_update.CACHE_NAME).write_text(
        json.dumps({"platform_url": PLATFORM, "latest": "9.9.9", "asked_at": 0, "told_at": None})
    )
    assert library_update.last_resort_cache(make=True) is None
    assert library_update.known_latest(PLATFORM, tmp_path / library_update.CACHE_NAME, now=1, ask=Asker("1.0.60")) == (
        "1.0.60"
    )


@needs_permissions
def test_a_cache_another_account_left_in_a_folder_of_this_users_is_replaced(tmp_path: pathlib.Path) -> None:
    """A read-only file in a folder this user can write is replaced in one step, and nothing is left beside it."""
    cache = tmp_path / library_update.CACHE_NAME
    cache.write_text(json.dumps({"platform_url": PLATFORM, "latest": "1.0.59", "asked_at": -DAY}))
    cache.chmod(0o400)
    library_update.known_latest(PLATFORM, cache, now=0, ask=Asker("1.0.60"))
    assert json.loads(cache.read_text())["latest"] == "1.0.60"
    assert sorted(path.name for path in tmp_path.iterdir()) == [library_update.CACHE_NAME, library_update.LOCK_NAME]
    assert library_update.fallback_cache() is not None and not library_update.fallback_cache().exists()


def test_a_command_finding_the_lock_held_neither_asks_nor_tells(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    credentials_path = tmp_path / "credentials"
    with library_update._turn(library_update.cache_beside(credentials_path), wait=0.0) as mine:
        assert mine
        assert _notices(credentials_path, monkeypatch, [0]) == (0, 0)
    assert _notices(credentials_path, monkeypatch, [0]) == (1, 1)


def test_setup_waits_for_the_lock_then_reads_the_cache_unasked(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(library_update, "ASK_TIMEOUT_S", 0.05)
    cache = tmp_path / library_update.CACHE_NAME
    cache.write_text(json.dumps({"platform_url": PLATFORM, "latest": "1.0.59", "asked_at": -DAY}))
    ask = Asker()
    with library_update._turn(cache, wait=0.0):
        assert library_update.known_latest(PLATFORM, cache, now=0, ask=ask) == "1.0.59"
    assert ask.asked == 0


_ONE_COMMAND = """
import pathlib, sys, time
from robots import library_update

def ask(platform_url):
    with open(sys.argv[2], "a") as asks:
        asks.write("asked\\n")
    time.sleep(0.3)
    return "1.0.60"

library_update.installed_version = lambda: "1.0.53"
library_update.ask_platform = ask
print(library_update.terminal_notice("https://platform.example.com", pathlib.Path(sys.argv[1])) is not None)
"""


@pytest.mark.skipif(library_update.fcntl is None, reason="no fcntl: commands go unlocked")
def test_commands_started_together_ask_and_tell_once(tmp_path: pathlib.Path) -> None:
    """Six `dreamcli` commands at once: one asks and tells, whatever order they reach the lock in, and the cache is
    whole after."""
    script, asks = tmp_path / "one_command.py", tmp_path / "asks"
    script.write_text(_ONE_COMMAND)
    env = {**os.environ, "HOME": str(pathlib.Path.home()), "TMPDIR": tempfile.gettempdir()}
    env.pop("XDG_CACHE_HOME", None)
    commands = [
        subprocess.Popen(
            [sys.executable, str(script), str(tmp_path / "credentials"), str(asks)],
            env=env,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(6)
    ]
    told = [command.communicate(timeout=60)[0].strip() for command in commands]
    assert told.count("True") == 1 and told.count("False") == 5
    assert asks.read_text().splitlines() == ["asked"]
    assert json.loads((tmp_path / library_update.CACHE_NAME).read_text())["latest"] == "1.0.60"


def test_the_fallback_follows_an_absolute_xdg_cache_home(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert library_update.fallback_cache() == tmp_path / "xdg" / "dreamlabs" / library_update.CACHE_NAME
    monkeypatch.setenv("XDG_CACHE_HOME", "relative/cache")
    assert library_update.fallback_cache() == pathlib.Path.home() / ".cache" / "dreamlabs" / library_update.CACHE_NAME


def test_the_newer_of_the_two_records_wins(tmp_path: pathlib.Path) -> None:
    cache = tmp_path / library_update.CACHE_NAME
    cache.write_text(json.dumps({"platform_url": PLATFORM, "latest": "1.0.59", "asked_at": 0}))
    fallback = library_update.fallback_cache()
    assert fallback is not None
    fallback.parent.mkdir(parents=True)
    fallback.write_text(json.dumps({"platform_url": PLATFORM, "latest": "1.0.60", "asked_at": DAY}))
    assert library_update.known_latest(PLATFORM, cache, now=DAY + 1, ask=Asker()) == "1.0.60"


def test_a_source_checkout_asks_nothing(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(library_update, "installed_version", lambda: None)
    monkeypatch.setattr(library_update, "ask_platform", Asker())
    assert library_update.terminal_notice(PLATFORM, tmp_path / "credentials") is None


class Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


@pytest.mark.parametrize("terminal", [True, False], ids=["terminal", "pipe"])
def test_dreamcli_prints_the_line_on_stderr_only_to_a_terminal(
    terminal: bool, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("DREAM_API_KEY", "dl-test")
    monkeypatch.setattr(library_update, "terminal_notice", lambda platform_url, path: "a newer dreamlabs")
    stderr = Terminal() if terminal else io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr)
    cli._print_library_update()
    assert stderr.getvalue() == ("a newer dreamlabs\n" if terminal else "")


def test_dreamcli_runs_its_command_with_stderr_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A command started with its stderr closed (`2>&-`), whose `sys.stderr` is None, still runs."""

    def never(platform_url: str, path: pathlib.Path) -> str | None:
        raise AssertionError("asked the platform with no terminal to tell")

    monkeypatch.setattr(library_update, "terminal_notice", never)
    monkeypatch.setattr(sys, "stderr", None)
    cli._print_library_update()


def test_dreamcli_asks_nothing_on_a_station_without_a_key(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("DREAM_API_KEY", raising=False)
    monkeypatch.delenv("DREAM_CREDENTIALS", raising=False)

    def never(platform_url: str, path: pathlib.Path) -> str | None:
        raise AssertionError("asked the platform without a key")

    monkeypatch.setattr(library_update, "terminal_notice", never)
    monkeypatch.setattr(sys, "stderr", Terminal())
    cli._print_library_update()
    assert sys.stderr.getvalue() == ""


def test_a_ctrl_c_while_dreamcli_asks_stops_with_one_line(monkeypatch: pytest.MonkeyPatch) -> None:
    def interrupted() -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_print_library_update", interrupted)
    stderr = io.StringIO()
    monkeypatch.setattr(sys, "stderr", stderr)
    with pytest.raises(SystemExit) as stopped:
        cli.main(["--help"])
    assert stopped.value.code == 130 and stderr.getvalue() == "\nstopped by Ctrl-C\n"
