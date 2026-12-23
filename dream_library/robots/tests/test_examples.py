"""`dreamcli example`: an example is found where the wheel or a checkout puts it, started in place of dreamcli, listed,
and self-tested headless."""

import io
import pathlib
import sys
import time
import types
from typing import Any

import pytest

from robots import cli, errors, examples

## The yam-mujoco example in this checkout, the copy a source run uses.
YAM_MUJOCO = examples.EXAMPLES["yam-mujoco"]
CHECKOUT_DIR = pathlib.Path(__file__).resolve().parents[2] / "examples" / YAM_MUJOCO.directory


def test_a_checkout_runs_the_example_itself() -> None:
    assert examples.example_dir(YAM_MUJOCO) == CHECKOUT_DIR
    assert (CHECKOUT_DIR / YAM_MUJOCO.entry).is_file()
    assert (CHECKOUT_DIR / YAM_MUJOCO.self_test[0]).is_file()


def test_an_installed_wheel_runs_its_own_copy_first(tmp_path: pathlib.Path) -> None:
    module = tmp_path / "site-packages" / "robots" / "examples.py"
    module.parent.mkdir(parents=True)
    module.touch()
    installed = tmp_path / "site-packages" / examples.WHEEL_DIR / YAM_MUJOCO.directory
    installed.mkdir(parents=True)
    (installed / YAM_MUJOCO.entry).touch()
    assert examples.example_dir(YAM_MUJOCO, module) == installed


def test_a_robots_without_the_examples_says_where_they_come_from(tmp_path: pathlib.Path) -> None:
    module = tmp_path / "a" / "b" / "robots" / "examples.py"
    module.parent.mkdir(parents=True)
    with pytest.raises(errors.ConfigError, match="pip install --upgrade dreamlabs"):
        examples.example_dir(YAM_MUJOCO, module)


def test_dreamcli_example_alone_lists_the_examples() -> None:
    out = io.StringIO()
    assert cli.run(["example"], out=out) == 0
    assert "yam-mujoco" in out.getvalue() and "dreamcli example <name>" in out.getvalue()


def test_an_unknown_example_is_refused_with_the_list() -> None:
    out = io.StringIO()
    assert cli.run(["example", "nope"], out=out) == 1
    assert "yam-mujoco" in out.getvalue()


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no exec; the example runs as a child there")
def test_dreamcli_example_replaces_itself_with_the_examples_script(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(examples.os, "execv", lambda path, argv: calls.append((path, argv)))
    assert cli.run(["example", "yam-mujoco", "--verbose"], out=io.StringIO()) == 0
    assert calls == [(sys.executable, [sys.executable, str(CHECKOUT_DIR / YAM_MUJOCO.entry), "--verbose"])]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows has no exec; the example runs as a child there")
def test_dreamcli_example_passes_a_scene_seed_on(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(examples.os, "execv", lambda path, argv: calls.append((path, argv)))
    assert cli.run(["example", "yam-mujoco", "--seed", "7"], out=io.StringIO()) == 0
    assert calls == [(sys.executable, [sys.executable, str(CHECKOUT_DIR / YAM_MUJOCO.entry), "--seed", "7"])]


@pytest.mark.parametrize("seed", ["-1", "abc", "1.5"])
def test_dreamcli_example_refuses_a_seed_that_is_not_0_or_more(seed: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.run(["example", "yam-mujoco", "--seed", seed], out=io.StringIO())
    assert exit_info.value.code == 2
    assert "0 or more" in capsys.readouterr().err


def test_dreamcli_example_self_test_builds_and_steps_the_scene() -> None:
    assert cli.run(["example", "yam-mujoco", "--self-test"], out=io.StringIO()) == 0


def test_droid_and_so101_examples_are_registered_and_present() -> None:
    for name in ("droid-mujoco", "so101-mujoco"):
        ex = examples.EXAMPLES[name]
        folder = examples.example_dir(ex)
        assert (folder / ex.entry).is_file()
        assert (folder / ex.self_test[0]).is_file()


@pytest.fixture
def core_loop(monkeypatch: pytest.MonkeyPatch) -> types.ModuleType:
    """The loop the droid-mujoco and so101-mujoco examples share, imported as their scripts import it."""
    monkeypatch.syspath_prepend(str(CHECKOUT_DIR.parent))
    import core_loop

    return core_loop


class SlowClient:
    """A dream client with the real frame window, whose every action takes `reply_s` and is `rows` rows long."""

    def __init__(self, reply_s: float, rows: int) -> None:
        from dream import _window

        self.window, self.reply_s, self.rows = _window.Window(_window.OBS_WINDOW, 1.0 / _window.OBS_FPS), reply_s, rows
        self.kept: list[tuple[str, float]] = []
        self.sent: list[dict[str, Any]] = []

    def set_observation(self, frames: Any, observation: Any, *, timestamp: float | None = None) -> None:
        at = time.monotonic() if timestamp is None else timestamp
        if self.window.add(frames, observation, at):
            self.kept.append((frames["video.overhead"], at))

    def get_action(self, *, commanded: Any = None) -> dict[str, Any]:
        self.sent.append(self.window.build_observation())
        time.sleep(self.reply_s)
        return {"q_r_chunk": [[0.0]] * self.rows}

    def refill_due(self, executed: int, remaining: int) -> bool:
        return remaining == 0


def test_the_loop_draws_only_the_frames_the_client_keeps_and_sends_the_newest_state(
    core_loop: types.ModuleType,
) -> None:
    ticks, drawn, refreshed = [0], [0], [0]

    def state(robot: Any, prompt: str) -> dict[str, Any]:
        return {"prompt": prompt, "state.tick": ticks[0]}

    def observe(robot: Any, prompt: str) -> tuple[dict[str, str], dict[str, Any]]:
        drawn[0] += 1
        return {"video.overhead": f"frame {drawn[0]}"}, state(robot, prompt)

    def step(*_: Any) -> None:
        ticks[0] += 1

    def refresh() -> None:
        refreshed[0] += 1

    client = SlowClient(reply_s=0.2, rows=15)
    adapter = core_loop.Adapter(policy_config={"action_hz": 30}, observe=observe, observe_state=state, apply=step)
    robot = types.SimpleNamespace(step_idle=step)
    core_loop.run_episode(client, robot, "wave", adapter, max_rows=45, on_loop=refresh)

    assert [frame for frame, _ in client.kept] == [f"frame {i + 1}" for i in range(drawn[0])]  # none stale or unused
    assert drawn[0] <= ticks[0] / 4  # 5 a second in a 30 Hz loop, with room for a slow machine
    assert refreshed[0] == ticks[0] > 45  # the window is refreshed on held and idle ticks too
    states = [sent["state.tick"] for sent in client.sent]
    assert states[0] == 0
    assert states[1] >= 15  # read after the first chunk was played, not when its last frame was drawn


def test_the_loop_observes_every_tick_without_observe_state(core_loop: types.ModuleType) -> None:
    observed, applied = [0], [0]

    def observe(robot: Any, prompt: str) -> tuple[dict[str, str], dict[str, Any]]:
        observed[0] += 1
        return {"video.overhead": "frame"}, {"prompt": prompt}

    def step(*_: Any) -> None:
        applied[0] += 1

    adapter = core_loop.Adapter(policy_config={"action_hz": 30}, observe=observe, apply=step)
    robot = types.SimpleNamespace(step_idle=step)
    core_loop.run_episode(SlowClient(0.05, 10), robot, "wave", adapter, max_rows=12)
    assert observed[0] == applied[0]


def test_a_live_window_on_macos_restarts_the_script_under_mjpython(
    core_loop: types.ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    viewer = types.ModuleType("mujoco.viewer")
    mujoco = types.ModuleType("mujoco")
    mujoco.viewer = viewer
    monkeypatch.setitem(sys.modules, "mujoco", mujoco)
    monkeypatch.setitem(sys.modules, "mujoco.viewer", viewer)
    calls: list[tuple[str, list[str]]] = []
    monkeypatch.setattr(core_loop.os, "execv", lambda path, argv: calls.append((path, argv)))
    monkeypatch.setattr(sys, "executable", str(tmp_path / "python"))
    monkeypatch.setattr(sys, "argv", ["droid_mujoco.py", "--task", "wave"])
    mjpython = tmp_path / "mjpython"

    monkeypatch.setattr(sys, "platform", "darwin")
    core_loop.relaunch_under_mjpython()
    assert calls == []  # none installed: launch_passive() says so
    mjpython.touch()
    core_loop.relaunch_under_mjpython()
    assert calls == [(str(mjpython), [str(mjpython), "droid_mujoco.py", "--task", "wave"])]
    viewer._MJPYTHON = object()
    core_loop.relaunch_under_mjpython()
    monkeypatch.setattr(sys, "platform", "linux")
    viewer._MJPYTHON = None
    core_loop.relaunch_under_mjpython()
    assert len(calls) == 1  # already under it, or not a Mac
