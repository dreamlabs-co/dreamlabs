"""Whether a newer dream library is out, and the command that installs it.

The platform names the newest `dreamlabs` release on PyPI as `library_latest` in its public `GET /v1/meta`
(`PLATFORM_LIBRARY_LATEST`, off when unset, is the switch for all of this); a platform that does not, or names none,
makes everything here say nothing. The answer is kept in #CACHE_NAME for #CHECK_EVERY_S, in the first of three places
that takes it (beside the credentials file, the user's cache folder fallback_cache(), then a folder of this user's own
under the temp folder last_resort_cache()), so the platform is asked at most once a day per station, the way `gh` and
`pip` check for their own updates:

- `dreamcli`, every command (`robots.cli.main()`), prints `Update.line` on stderr while the install is older, at most
  once every #CHECK_EVERY_S whoever asked, and only to a terminal, so a script, a service or a pipe never sees it;
- `dreamcli setup` shows the same notice at the top of its page while the install is older (`GET /api/state`'s
  `library_update`).

A failed ask is remembered like an answer, keeping the version it last knew, so a station without the network waits
for the platform once a day, not on every command. The ask runs on its own thread and is given up after
#ASK_TIMEOUT_S, name lookup included, so a station whose DNS hangs starts its command late by that much at most.

The cache is written only after the ask, so a command stopped mid-ask never puts back an older record, and whether a
place can be written is learnt by writing to it, never guessed beforehand (a guess is wrong for a symlinked file and
under macOS ACLs). A write goes to a temporary file in the same folder that then replaces the cache in one step, so no
command ever reads a half-written one. Every place is read; the newer record wins, and of two records of the same ask
the one told later, so a record another account left (a `sudo -E dreamcli setup`) that this user can read but not
replace is told once, from the next place. The line is printed only once a place has kept that it was told; a user who
can write to no place at all is asked on every command and never told.

One command at a time asks and tells: a command takes the cache's lock (#LOCK_NAME, in the first place it can be made)
without waiting, and one that finds it held says nothing, since the command holding it will; `dreamcli setup`'s page
waits for it instead. Where no place can hold the lock (or on a platform without `fcntl`), commands go unlocked.
"""

import contextlib
import dataclasses
import http.client
import importlib.metadata
import json
import math
import os
import pathlib
import re
import stat
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable, Iterator

try:
    import fcntl
except ImportError:  # Windows: commands go unlocked
    fcntl = None  # type: ignore[assignment]

## The file, beside the credentials file (or in fallback_cache()'s or last_resort_cache()'s folder), that keeps the
## platform's last answer and when it was asked and told.
CACHE_NAME = "library-update.json"

## The file whose lock one command holds while it asks and tells, in the first place it can be made.
LOCK_NAME = "library-update.lock"

## Seconds between tries while `dreamcli setup`'s page waits for the lock.
_LOCK_POLL_S = 0.05

## Seconds before the platform is asked again, and before the terminal says the same thing again.
CHECK_EVERY_S = 24 * 60 * 60

## Seconds the ask may take, name lookup included; it runs before a command starts, so it stays short.
ASK_TIMEOUT_S = 3.0

## The leading release of a version and whether a pre-release follows it (`1.0.53` of `1.0.53+g1f100a0fc975`,
## `1.0.64` and `rc` of `1.0.64rc1`); a version without a release is never compared.
_VERSION = re.compile(r"v?(?P<release>[0-9]+(?:\.[0-9]+)*)(?P<pre>[-_.]?(?:a|b|c|rc|alpha|beta|pre|preview|dev))?")

## The major of the wheels installed by file before the PyPI releases (`dream_library/README.md`, Versions): pip
## counts 4.x as newer than any 1.x on PyPI, but it is the older numbering, so it is always offered the update.
_LEGACY_MAJOR = 4

## What a failed ask raises: no answer, an answer that is not HTTP, or one that is not the JSON object expected.
ASK_FAILURES = (OSError, ValueError, http.client.HTTPException)

## Asks a platform for `library_latest`; raises one of #ASK_FAILURES when it cannot say.
Asker = Callable[[str], str | None]


@dataclasses.dataclass(frozen=True)
class Update:
    """A newer release than this install's.

    Attributes:
    - installed: This install's `dreamlabs` version (installed_version()).
    - latest: The newest release the platform names.
    """

    installed: str
    latest: str

    @property
    def command(self) -> str:
        """The command that upgrades this install: its own Python's pip, which works without activating anything.

        A 4.x install (#_LEGACY_MAJOR) is uninstalled first: pip counts 4.x as newer than any PyPI release, so
        `--upgrade` alone would leave it in place (`dream_library/README.md`, Versions).
        """
        pip = f"{sys.executable} -m pip"
        upgrade = f"{pip} install --upgrade dreamlabs"
        return f"{pip} uninstall -y dreamlabs dreamlabs-client && {upgrade}" if _legacy(self.installed) else upgrade

    @property
    def line(self) -> str:
        """The one line the terminal shows."""
        return f"dreamlabs {self.installed} is installed; {self.latest} is available. To update, run: {self.command}"


@dataclasses.dataclass(frozen=True)
class _Held:
    """What #CACHE_NAME keeps: the platform's last answer, when it was asked, and when the terminal was last told."""

    platform_url: str
    latest: str | None
    asked_at: float
    told_at: float | None


def installed_version() -> str | None:
    """The installed `dreamlabs` distribution's version, the one the upgrade command replaces.

    @return The version, such as `1.0.53`; None when `dreamlabs` is not installed (a source checkout runs
        `dream-robots`, whose version says nothing about what PyPI has), and then nothing is offered.
    """
    try:
        return importlib.metadata.version("dreamlabs")
    except importlib.metadata.PackageNotFoundError:
        return None


def pending(installed: str | None, latest: str | None) -> Update | None:
    """The update to offer, if any.

    @param installed This install's `dreamlabs` version (installed_version()), or None.
    @param latest The newest release, or None.
    @return An #Update when `latest` is newer than `installed` (a pre-release ranks below its release, and a 4.x
        install below any release of another major); None when it is not, or either is None or has no release.
    """
    if installed is None or latest is None:
        return None
    ours, theirs = _order(installed), _order(latest)
    if ours is None or theirs is None:
        return None
    legacy = _legacy(installed) and not _legacy(latest)
    return Update(installed, latest) if legacy or theirs > ours else None


def known_latest(platform_url: str, cache: pathlib.Path, *, now: float, ask: Asker | None = None) -> str | None:
    """The newest release, from the cache while it is fresh, else asked of the platform and cached.

    @param platform_url The platform the credentials name.
    @param cache The cache file, #CACHE_NAME beside the credentials file.
    @param now Seconds since the epoch.
    @param ask Asks the platform; ask_platform() when None. Tests pass their own.
    @return The version; None when the platform names none or has never answered. A failed ask keeps the cached
        version and waits #CHECK_EVERY_S like an answer. While another command holds the lock for longer than its ask
        can take, the cached version, unasked.
    """
    with _turn(cache, wait=ASK_TIMEOUT_S + 1.0) as mine:
        if not mine:
            held = _read_cache(cache, platform_url)
            return held.latest if held is not None else None
        return _known_latest(platform_url, cache, now=now, ask=ask)


def _known_latest(platform_url: str, cache: pathlib.Path, *, now: float, ask: Asker | None = None) -> str | None:
    """known_latest() for a caller that holds the lock."""
    held = _read_cache(cache, platform_url)
    if held is not None and now - held.asked_at < CHECK_EVERY_S:
        return held.latest
    try:
        latest = _ask_within(ask or ask_platform, platform_url)
    except ASK_FAILURES:
        latest = held.latest if held is not None else None
    told_at = held.told_at if held is not None else None
    _write_cache(cache, _Held(platform_url, latest, asked_at=now, told_at=told_at))
    return latest


def ask_platform(platform_url: str) -> str | None:
    """`library_latest` of the platform's `GET /v1/meta`.

    @param platform_url The platform, `http(s)://<host>[:<port>]`.
    @return The version; None when the platform names none (its switch off, or a platform from before it).
    @throws OSError The platform could not be reached or answered an error status.
    @throws http.client.HTTPException The answer is not well-formed HTTP.
    @throws ValueError The answer is not a JSON object, or `library_latest` is neither a string nor null.
    """
    with urllib.request.urlopen(f"{platform_url.rstrip('/')}/v1/meta", timeout=ASK_TIMEOUT_S) as reply:
        meta = json.load(reply)
    if not isinstance(meta, dict):
        raise ValueError(f"/v1/meta is not an object: {meta!r}")
    latest = meta.get("library_latest")
    if latest is not None and not isinstance(latest, str):
        raise ValueError(f"library_latest is not a version: {latest!r}")
    return latest


def cache_beside(credentials_path: pathlib.Path) -> pathlib.Path:
    """The cache file for a credentials file.

    @param credentials_path The credentials file (`dream.credentials`' `path`).
    @return #CACHE_NAME in the same folder.
    """
    return credentials_path.parent / CACHE_NAME


def fallback_cache() -> pathlib.Path | None:
    """Where the cache goes when the folder of the credentials file cannot be written, the second place.

    @return #CACHE_NAME in `dreamlabs/` under `$XDG_CACHE_HOME` when that is an absolute path, else under `~/.cache`;
        None when this user has no home directory.
    """
    base = os.environ.get("XDG_CACHE_HOME", "")
    if not os.path.isabs(base):
        try:
            base = str(pathlib.Path.home() / ".cache")
        except (RuntimeError, KeyError):
            return None
    return pathlib.Path(base) / "dreamlabs" / CACHE_NAME


def last_resort_cache(*, make: bool = False) -> pathlib.Path | None:
    """Where the cache goes when neither of the first two places can be written, the third and last place.

    That is a read-only home or an account without one; the place is `dreamlabs-<uid>/` under the temp folder, which
    this user can nearly always write. The temp folder is shared on Linux, so the folder is used only when it is a
    directory (not a link) that this user owns and that no one else can write; anyone could have made one by that
    name first.

    @param make Whether to make the folder (mode 700) when it is missing; a read has nothing to read there if it is.
    @return #CACHE_NAME in that folder; None when it is not a folder of this user's own, cannot be made, or this
        platform has no user ids.
    """
    if not hasattr(os, "geteuid"):
        return None
    uid = os.geteuid()
    folder = pathlib.Path(tempfile.gettempdir()) / f"dreamlabs-{uid}"
    try:
        if make:
            folder.mkdir(mode=0o700, exist_ok=True)
        found = os.lstat(folder)
    except OSError:
        return None
    if not stat.S_ISDIR(found.st_mode) or found.st_uid != uid or found.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        return None
    return folder / CACHE_NAME


def terminal_notice(platform_url: str, credentials_path: pathlib.Path) -> str | None:
    """The line `dreamcli` prints while the install is older, at most once every #CHECK_EVERY_S.

    The time it was last told is kept in the cache, so a platform asked by `dreamcli setup`'s page still gets its
    line to the terminal the next time a command runs there.

    @param platform_url The platform the credentials name.
    @param credentials_path The credentials file; the cache sits beside it.
    @return `Update.line`, or None when `dreamlabs` is not installed, nothing is newer, the terminal was told within
        #CHECK_EVERY_S, no place keeps that it was told now (it would be told on every command), or another command
        holds the lock (that one tells).
    """
    installed = installed_version()
    if installed is None:
        return None
    cache, now = cache_beside(credentials_path), time.time()
    with _turn(cache, wait=0.0) as mine:
        if not mine:
            return None
        update = pending(installed, _known_latest(platform_url, cache, now=now))
        held = _read_cache(cache, platform_url)
        if update is None or held is None or (held.told_at is not None and now - held.told_at < CHECK_EVERY_S):
            return None
        if not _write_cache(cache, dataclasses.replace(held, told_at=now)):
            return None
        return update.line


def _ask_within(ask: Asker, platform_url: str) -> str | None:
    """Runs `ask` on a daemon thread and gives up after #ASK_TIMEOUT_S, which urlopen's timeout alone does not do for
    the name lookup; a thread given up on is left to finish on its own and cannot hold the process open."""
    answers: list[str | None] = []
    failures: list[Exception] = []

    def run() -> None:
        try:
            answers.append(ask(platform_url))
        except ASK_FAILURES as exc:
            failures.append(exc)

    thread = threading.Thread(target=run, name="library-update", daemon=True)
    thread.start()
    thread.join(ASK_TIMEOUT_S)
    if failures:
        raise failures[0]
    if not answers:
        raise TimeoutError(f"{platform_url} did not answer within {ASK_TIMEOUT_S:g} s")
    return answers[0]


def _legacy(version: str) -> bool:
    """Whether a version is of the wheels installed by file before the PyPI releases (#_LEGACY_MAJOR)."""
    order = _order(version)
    return order is not None and order[0][0] == _LEGACY_MAJOR


def _order(version: str) -> tuple[tuple[int, ...], int] | None:
    found = _VERSION.match(version.strip().lower())
    if found is None:
        return None
    release = [int(part) for part in found.group("release").split(".")]
    while len(release) > 1 and release[-1] == 0:
        release.pop()  # 1.0 and 1.0.0 are the same release
    return tuple(release), 0 if found.group("pre") else 1


def _places(cache: pathlib.Path, *, make: bool = False) -> list[pathlib.Path]:
    """The cache beside the credentials file, then fallback_cache(), then last_resort_cache(), each once.

    @param cache The cache beside the credentials file.
    @param make Whether last_resort_cache() makes its folder; a write does, a read does not.
    @return The places, in the order they are written to.
    """
    places = [cache]
    for place in (fallback_cache(), last_resort_cache(make=make)):
        if place is not None and place not in places:
            places.append(place)
    return places


def _read_cache(cache: pathlib.Path, platform_url: str) -> _Held | None:
    """The newer record for `platform_url` of the places (_places()), or None when none holds one.

    Of two records of the same ask, the one told later wins: a tell is written to the first place that takes it, so
    when the newer record is one this user cannot replace, its tell is in the fallback under the same `asked_at`.
    """
    held = [found for place in _places(cache) if (found := _read_one(place, platform_url)) is not None]
    return max(
        held, key=lambda found: (found.asked_at, -math.inf if found.told_at is None else found.told_at), default=None
    )


def _read_one(cache: pathlib.Path, platform_url: str) -> _Held | None:
    try:
        held = json.loads(cache.read_text())
        if held["platform_url"] != platform_url:
            return None  # credentials for another platform since: ask it
        latest, asked_at, told_at = held["latest"], float(held["asked_at"]), held.get("told_at")
        told_at = None if told_at is None else float(told_at)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return _Held(platform_url, latest if isinstance(latest, str) else None, asked_at=asked_at, told_at=told_at)


def _write_cache(cache: pathlib.Path, held: _Held) -> bool:
    """Writes `held` to the first of the places (_places()) that takes it.

    @return Whether one did; when none does, nothing is kept.
    """
    for place in _places(cache, make=True):
        try:
            _replace(place, json.dumps(dataclasses.asdict(held)))
        except OSError:
            continue
        return True
    return False


def _replace(place: pathlib.Path, text: str) -> None:
    """Writes `text` to a temporary file beside `place` that then replaces it in one step, so a reader sees the old
    record or the new one, never half of one; the temporary file is removed when the write fails.

    @throws OSError The folder cannot be made or written, or `place` cannot be replaced (another user's file in a
        sticky folder, say).
    """
    place.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=place.parent, prefix=f".{place.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as out:
            out.write(text)
        os.replace(temporary, place)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(temporary)
        raise


@contextlib.contextmanager
def _turn(cache: pathlib.Path, *, wait: float) -> Iterator[bool]:
    """Holds the lock that lets one command at a time ask and tell, in the first place (_places()) its file can be
    made or opened; a lock file another account left that this user can read still locks.

    @param cache The cache beside the credentials file.
    @param wait Seconds to wait for a lock another command holds; 0 tries once.
    @return (yields) True while this command holds the lock, or when no place can hold one and commands go unlocked;
        False when another command held it throughout `wait`.
    """
    if fcntl is None:
        yield True
        return
    fd = None
    for place in _places(cache, make=True):
        try:
            place.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            fd = os.open(place.parent / LOCK_NAME, os.O_RDONLY | os.O_CREAT, 0o600)
        except OSError:
            continue
        break
    if fd is None:
        yield True
        return
    try:
        deadline = time.monotonic() + wait
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    yield False
                    return
                time.sleep(_LOCK_POLL_S)
            except OSError:
                yield True  # a file system without locks: go unlocked
                return
        yield True
    finally:
        os.close(fd)
