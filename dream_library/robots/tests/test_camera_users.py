"""The programs holding a camera open (`robots.camera_users`), read from a `/proc` laid out in a temporary folder."""

import os
import pathlib

import pytest

from robots import camera_users, setup_devices


def _proc(tmp_path: pathlib.Path, pid: int, name: str, command: list[str], opened: list[pathlib.Path]) -> None:
    """One process under `tmp_path/proc`: its name, its command line and a descriptor linking to each file opened."""
    entry = tmp_path / "proc" / str(pid)
    (entry / "fd").mkdir(parents=True)
    (entry / "comm").write_text(name + "\n")
    (entry / "cmdline").write_bytes(b"\0".join(part.encode() for part in command) + b"\0")
    for number, target in enumerate(opened, start=3):
        (entry / "fd" / str(number)).symlink_to(target)


@pytest.fixture
def dev(tmp_path: pathlib.Path) -> pathlib.Path:
    """Two camera nodes and a by-id link to the first, as udev makes them."""
    folder = tmp_path / "dev"
    (folder / "v4l" / "by-id").mkdir(parents=True)
    for name in ("video0", "video2"):
        (folder / name).write_text("")
    (folder / "v4l" / "by-id" / "usb-Cam_123-video-index0").symlink_to(folder / "video0")
    return folder


def test_a_program_holding_a_camera_is_named_with_its_node_and_command(
    tmp_path: pathlib.Path, dev: pathlib.Path
) -> None:
    _proc(tmp_path, 1234, "zoom", ["/opt/zoom/zoom", "--meeting"], [dev / "video0", tmp_path / "unrelated"])
    _proc(tmp_path, 77, "bash", ["bash"], [tmp_path / "unrelated"])
    nodes = camera_users.nodes(dev)
    found = camera_users.users(nodes, proc=tmp_path / "proc", own_pid=1)
    video0 = os.path.realpath(dev / "video0")
    assert found == [camera_users.CameraUser(video0, 1234, "zoom", "/opt/zoom/zoom --meeting")]
    assert camera_users.describe(found) == f"zoom (pid 1234) has {video0} open"


def test_this_process_and_a_free_camera_are_not_reported(tmp_path: pathlib.Path, dev: pathlib.Path) -> None:
    _proc(tmp_path, 4321, "python3", ["python3", "-m", "robots.setup_wizard"], [dev / "video0"])
    assert camera_users.users(camera_users.nodes(dev), proc=tmp_path / "proc", own_pid=4321) == []
    assert camera_users.users([os.path.realpath(dev / "video2")], proc=tmp_path / "proc", own_pid=1) == []


def test_a_process_that_cannot_be_read_is_skipped_and_no_proc_means_nothing(
    tmp_path: pathlib.Path, dev: pathlib.Path
) -> None:
    (tmp_path / "proc" / "555").mkdir(parents=True)  # no fd folder: another user's process, or one that ended
    assert camera_users.users(camera_users.nodes(dev), proc=tmp_path / "proc", own_pid=1) == []
    assert camera_users.users(camera_users.nodes(dev), proc=tmp_path / "nowhere", own_pid=1) == []


def test_a_long_command_line_is_cut(tmp_path: pathlib.Path, dev: pathlib.Path) -> None:
    _proc(tmp_path, 9, "chrome", ["chrome"] + ["--flag"] * 40, [dev / "video2"])
    (user,) = camera_users.users(camera_users.nodes(dev), proc=tmp_path / "proc", own_pid=1)
    assert len(user.command) == camera_users.MAX_COMMAND_CHARS and user.command.endswith("...")


def test_an_entry_value_names_its_node(dev: pathlib.Path) -> None:
    assert camera_users.node_of(str(dev / "v4l" / "by-id" / "usb-Cam_123-video-index0")) == os.path.realpath(
        dev / "video0"
    )
    assert camera_users.node_of("2", dev) == os.path.realpath(dev / "video2")
    assert camera_users.node_of("/dev/v4l/no-such-camera", dev) is None


def test_a_camera_that_fails_names_the_program_holding_it_or_asks(monkeypatch: pytest.MonkeyPatch) -> None:
    holder = camera_users.CameraUser("/dev/video0", 1234, "zoom", "zoom")
    monkeypatch.setattr(camera_users, "node_of", lambda value: "/dev/video0")
    monkeypatch.setattr(camera_users, "users", lambda devices: [holder])
    assert setup_devices.in_use_note("0") == "; zoom (pid 1234) has /dev/video0 open: close it and try again"
    monkeypatch.setattr(camera_users, "users", lambda devices: [])
    assert setup_devices.in_use_note("0") == " (is another program, such as a video call, using it?)"
    with pytest.raises(ValueError, match="no-such-device: cannot be opened by OpenCV .is another program"):
        setup_devices.preview_jpeg("device", "/dev/v4l/no-such-device", 64, 48, 30)
