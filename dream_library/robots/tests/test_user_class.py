"""Tests for `robots.user_class.load`: what a driver or camera class that will not load says."""

import os
import pathlib
import sys

import pytest
from shared.contracts import station

from robots import errors, user_class


def test_a_driver_that_imports_a_missing_package_names_it_and_the_install_for_this_environment(
    tmp_path: pathlib.Path,
) -> None:
    """A driver whose own import is missing here (a motor SDK installed by hand in an older environment) says which
    package, and the pip line for this very Python, not just "does not load here"."""
    driver = tmp_path / "driver.py"
    driver.write_text("import motorbridge_not_installed.bus\n\nclass MyArm:\n    pass\n", encoding="utf-8")
    with pytest.raises(errors.ConfigError) as raised:
        user_class.load(f"{driver}:MyArm", "driver")
    said = str(raised.value)
    assert "needs the Python package 'motorbridge_not_installed'" in said, said
    assert f"run {sys.executable} -m pip install motorbridge_not_installed" in said, said
    assert sys.prefix in said, said


def test_a_driver_module_that_is_not_there_still_says_it_does_not_load() -> None:
    """A dotted module name that is not installed at all is the driver itself missing, not one of its imports."""
    with pytest.raises(errors.ConfigError, match=r"module 'no_such_driver_pkg\.driver' does not load here"):
        user_class.load("no_such_driver_pkg.driver:MyArm", "driver")


def _camera_file(folder: pathlib.Path) -> pathlib.Path:
    """A camera class file of this account's, writable by it alone."""
    folder.mkdir(exist_ok=True)
    file = folder / "cams.py"
    file.write_text("class Cam:\n    pass\n", encoding="utf-8")
    file.chmod(0o644)
    return file


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="file owners are a POSIX thing")
def test_the_setup_page_loads_a_class_file_only_this_account_could_have_written(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On the setup page with DREAM_SAFE_SOURCES on (its default), a class's file is run only when no other account
    could have written it or put it there: one of this account's, in a folder of its own or a sticky shared one such as
    /tmp, loads; a file every account may write, one in a folder every account may swap files in, or another
    account's, is refused, naming the switch."""
    monkeypatch.setattr(user_class, "IN_SETUP", True)
    monkeypatch.setattr(station, "SAFE_SOURCES", True)
    monkeypatch.setattr(station, "SAFE_CLASS_FILES", False)
    own = tmp_path / "own"
    file = _camera_file(own)
    own.chmod(0o755)
    assert user_class.load(f"{file}:Cam", "camera").__name__ == "Cam"
    sticky = tmp_path / "sticky"
    file = _camera_file(sticky)
    sticky.chmod(0o1777)
    assert user_class.load(f"{file}:Cam", "camera").__name__ == "Cam"

    file.chmod(0o666)
    with pytest.raises(errors.ConfigError, match=r"is writable by every account.*\(DREAM_SAFE_SOURCES is on\)"):
        user_class.load(f"{file}:Cam", "camera")
    shared = tmp_path / "shared"
    file = _camera_file(shared)
    shared.chmod(0o777)
    with pytest.raises(errors.ConfigError, match="where another account can put a file in its place"):
        user_class.load(f"{file}:Cam", "camera")
    file = _camera_file(tmp_path / "theirs")
    monkeypatch.setattr(os, "getuid", lambda: os.stat(file).st_uid + 1)
    if os.stat(file).st_uid != 0:
        with pytest.raises(errors.ConfigError, match="belongs to another account"):
            user_class.load(f"{file}:Cam", "driver")


def test_the_setup_page_with_safe_sources_off_loads_any_class_file_as_before(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """DREAM_SAFE_SOURCES=0 turns the setup page's check off: a file every account may write loads again."""
    monkeypatch.setattr(user_class, "IN_SETUP", True)
    monkeypatch.setattr(station, "SAFE_SOURCES", False)
    shared = tmp_path / "shared"
    file = _camera_file(shared)
    file.chmod(0o666)
    shared.chmod(0o777)
    assert user_class.load(f"{file}:Cam", "camera").__name__ == "Cam"


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="file owners are a POSIX thing")
def test_robot_up_checks_the_station_files_classes_only_with_safe_class_files_on(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Outside the setup page (`dreamcli robot up`, `run`), DREAM_SAFE_SOURCES does not apply: a file every account
    may write loads while DREAM_SAFE_CLASS_FILES is off (its default), and is refused, naming that switch, once on."""
    monkeypatch.setattr(user_class, "IN_SETUP", False)
    monkeypatch.setattr(station, "SAFE_SOURCES", True)
    monkeypatch.setattr(station, "SAFE_CLASS_FILES", False)
    shared = tmp_path / "shared"
    file = _camera_file(shared)
    file.chmod(0o666)
    shared.chmod(0o755)
    assert user_class.load(f"{file}:Cam", "driver").__name__ == "Cam"
    monkeypatch.setattr(station, "SAFE_CLASS_FILES", True)
    with pytest.raises(errors.ConfigError, match=r"is writable by every account.*\(DREAM_SAFE_CLASS_FILES is on\)"):
        user_class.load(f"{file}:Cam", "driver")
