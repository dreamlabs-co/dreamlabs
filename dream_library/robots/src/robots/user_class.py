"""A class of your own the station file names, `package.module:Class` or `/path/to/file.py:Class`.

Two keys name one: a robot of your own's driver (`custom.driver`, #robots.bodies.load_driver) and a camera of your
own (`cameras[i].source`, #robots.cameras.CameraReader.from_config). path() checks the name when the file is read,
and load() imports the class when it is needed.
"""

import importlib
import importlib.util
import os
import pathlib
import stat
import sys
from typing import Any

from shared.contracts import station

from robots import errors

## Whether this process is the setup page (`dreamcli setup`), which `robots.setup_wizard.main` sets as it starts: its
## loads are checked while `station.SAFE_SOURCES` is on, every other process's while `station.SAFE_CLASS_FILES` is.
IN_SETUP: bool = False


def path(value: str, key: str, base: pathlib.Path) -> str:
    """The class name a config key gives, checked, a `file.py`'s path made absolute.

    @param value `package.module:Class`, or `file.py:Class` (relative to `base` unless absolute).
    @param key The config key, for the message.
    @param base The directory a relative file is read from: the config file's.
    @return `value`, with a file's path resolved.
    @throws ConfigError The value is not `module:Class` or `file.py:Class`.
    """
    module, _, name = value.rpartition(":")
    if not module or not name.isidentifier():
        raise errors.ConfigError(f"config key '{key}' must be package.module:Class or file.py:Class, got {value!r}")
    if module.endswith(".py"):
        return f"{(base / pathlib.Path(module).expanduser()).resolve()}:{name}"
    return value


def load(name: str, what: str) -> Any:
    """The class itself, imported now.

    A `file.py` is executed again on each call; its folder goes at the end of `sys.path`, so the file imports the files
    beside it (a helper module) and none of them shadows an installed module.

    @param name `package.module:Class`, or `/path/to/file.py:Class`.
    @param what What the class is, for messages: `driver` or `camera`.
    @return The class.
    @throws ConfigError The module or file does not load, or has no such name, or check_owned() refuses its file (on
        the setup page while `station.SAFE_SOURCES` is on, elsewhere while `station.SAFE_CLASS_FILES` is).
    """
    module_name, _, attribute = name.rpartition(":")
    if module_name.endswith(".py") and (station.SAFE_SOURCES if IN_SETUP else station.SAFE_CLASS_FILES):
        check_owned(pathlib.Path(module_name), what)
    try:
        if module_name.endswith(".py"):
            folder = str(pathlib.Path(module_name).resolve().parent)
            if folder not in sys.path:
                sys.path.append(folder)
            # Its own name in sys.modules, so a dataclass in the file resolves and no installed module is shadowed.
            spec = importlib.util.spec_from_file_location(
                f"_robots_{what}_{pathlib.Path(module_name).stem}", module_name
            )
            if spec is None or spec.loader is None:
                raise ImportError(f"no Python module at {module_name}")
            module = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = module
            spec.loader.exec_module(module)
        else:
            module = importlib.import_module(module_name)
    except ModuleNotFoundError as exc:
        missing = (exc.name or "").partition(".")[0]
        if not missing or module_name == exc.name or module_name.startswith(f"{exc.name}."):
            raise errors.ConfigError(f"your {what}'s module {module_name!r} does not load here: {exc}") from exc
        # The module loads but imports a package this environment lacks: name it and the install for this Python.
        raise errors.ConfigError(
            f"your {what}'s module {module_name!r} needs the Python package {missing!r}, which is not installed in "
            f"this environment ({sys.prefix}): run {sys.executable} -m pip install {missing} (or the package that "
            f"provides {missing!r}), then run the command again"
        ) from exc
    except (ImportError, OSError) as exc:
        raise errors.ConfigError(f"your {what}'s module {module_name!r} does not load here: {exc}") from exc
    if not hasattr(module, attribute):
        raise errors.ConfigError(f"your {what}'s module {module_name!r} has no {attribute!r}")
    return getattr(module, attribute)


def check_owned(file: pathlib.Path, what: str) -> None:
    """Refuses a class's file that someone other than this account could have written.

    The file is run as this account, so it must be this account's (or root's), writable by no other account, and in a
    folder where no other account may put a file of its own in its place: one that only this account or root may write,
    or a shared one with the sticky bit (`/tmp`), where each account may replace only its own files. Group write is
    allowed, as a group is chosen. A system without owners (Windows) is not checked.

    @param file The `.py` file, as the station file or the setup page names it.
    @param what What the class is, for messages: `driver` or `camera`.
    @throws ConfigError The file is missing, not a regular file, or another account could have written it.
    """
    if not hasattr(os, "getuid"):
        return
    path = file.resolve()
    try:
        info = path.stat()
        folder = path.parent.stat()
    except OSError as exc:
        raise errors.ConfigError(f"your {what}'s file {str(file)!r} does not load here: {exc}") from exc
    if not stat.S_ISREG(info.st_mode):
        raise errors.ConfigError(f"your {what}'s file {str(path)!r} is not a regular file")
    owners = {os.getuid(), 0}
    switch = "DREAM_SAFE_SOURCES" if IN_SETUP else "DREAM_SAFE_CLASS_FILES"
    fix = f"chown it to this account and chmod o-w it, or move it into a folder of your own ({switch} is on)"
    if info.st_uid not in owners:
        raise errors.ConfigError(f"your {what}'s file {str(path)!r} belongs to another account: {fix}")
    if info.st_mode & stat.S_IWOTH:
        raise errors.ConfigError(f"your {what}'s file {str(path)!r} is writable by every account: {fix}")
    swappable = folder.st_uid not in owners or (folder.st_mode & stat.S_IWOTH and not folder.st_mode & stat.S_ISVTX)
    if swappable:
        raise errors.ConfigError(
            f"your {what}'s file {str(path)!r} is in {str(path.parent)!r}, where another account can put a file in "
            f"its place: {fix}"
        )
