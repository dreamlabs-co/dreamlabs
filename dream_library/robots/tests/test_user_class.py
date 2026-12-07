"""Tests for `robots.user_class.load`: what a driver or camera class that will not load says."""

import pathlib
import sys

import pytest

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
