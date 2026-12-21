"""One SO-101 arm on the station (`robots.single_arm`): a file that names one `follower_*` loads with a parked
stand-in for the other side inside the station, needs that arm's wrist camera and the table camera, and is sent to
the model as one arm: an embodiment of that arm's parts alone, nothing of the parked side, the reply's one chunk
read, and the prompt as typed."""

import asyncio
import pathlib
import time
from typing import Any

import conftest
import numpy as np
import pytest
import so101_fakes
import test_so101
import yaml

from robots import adapter, bodies, cameras, config, errors, feetech, home, run, single_arm, types

RIGHT_ONLY_KEYS = ("follower_r",)


def one_arm_file(tmp_path: pathlib.Path, side: str = "right", *, scene: bool = True) -> dict[str, Any]:
    """An SO-101 file naming one arm and its wrist camera, plus a scene camera unless `scene` is False."""
    document = test_so101.so101_file(tmp_path)
    del document["follower_l" if side == "right" else "follower_r"]
    roles = [f"wrist_{side[0]}"] + (["scene"] if scene else [])
    document["cameras"] = [{"name": role, "device": i, "width": 64, "height": 48} for i, role in enumerate(roles)]
    return document


def load(tmp_path: pathlib.Path, document: dict[str, Any]) -> config.AppConfig:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return config.load(path)


@pytest.fixture
def so101_embodiment(monkeypatch: Any) -> None:
    bodies.so101_body.cache_clear()
    monkeypatch.setattr(bodies, "embodiment_config", lambda name, key: adapter.zero_shot_embodiment(6, True))


# ---------------------------------------------------------------------------------------------- config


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
def real_offered(monkeypatch: Any) -> list[str]:
    """`single_arm.offered` as shipped (conftest stands one in), on a fake urlopen; the URLs it asked."""
    monkeypatch.setattr(single_arm, "offered", ORIGINAL_OFFERED)
    asked: list[str] = []
    monkeypatch.setattr(single_arm.urllib.request, "urlopen", lambda url, timeout: asked.append(url) or META[0])
    return asked


## What the fake urlopen of #real_offered answers; a test sets META[0].
META: list[Any] = [None]

## `single_arm.offered` before conftest's autouse fixture replaces it.
ORIGINAL_OFFERED = single_arm.offered


@pytest.mark.parametrize(
    "body,expected",
    [(b'{"so101_one_arm": true}', True), (b'{"so101_one_arm": false}', False), (b'{"so101_guide": true}', False)],
)
def test_offered_reads_so101_one_arm_from_the_platforms_meta(
    real_offered: list[str], body: bytes, expected: bool
) -> None:
    """PLATFORM_SO101_ONE_ARM: on only when the platform says so; a platform from before the switch says
    nothing, which is off."""
    META[0] = _Meta(body)
    assert single_arm.offered("https://platform.example/") is expected
    assert real_offered == ["https://platform.example/v1/meta"]


def test_a_two_arm_file_asks_the_platform_nothing(
    tmp_path: pathlib.Path, real_offered: list[str], so101_embodiment: None
) -> None:
    cfg = load(tmp_path, test_so101.so101_file(tmp_path))
    single_arm.check_offered(cfg, "https://platform.example")
    assert real_offered == []


def test_a_one_arm_file_is_refused_where_the_platform_does_not_offer_one_arm(
    tmp_path: pathlib.Path, real_offered: list[str]
) -> None:
    META[0] = _Meta(b'{"so101_one_arm": false}')
    cfg = load(tmp_path, one_arm_file(tmp_path, "left"))
    with pytest.raises(errors.ConfigError, match="PLATFORM_SO101_ONE_ARM") as caught:
        single_arm.check_offered(cfg, "https://platform.example")
    assert "https://platform.example does not offer a one-arm SO-101" in str(caught.value)
    assert "station.two-arm.yaml" in str(caught.value)


def test_a_one_arm_file_is_refused_when_the_platform_cannot_be_asked(tmp_path: pathlib.Path, monkeypatch: Any) -> None:
    def unreachable(platform_url: str) -> bool:
        raise OSError("no route to host")

    monkeypatch.setattr(single_arm, "offered", unreachable)
    cfg = load(tmp_path, one_arm_file(tmp_path))
    with pytest.raises(errors.ConfigError, match="could not be asked whether it offers one arm"):
        single_arm.check_offered(cfg, "https://platform.example")


def test_a_one_arm_run_stops_before_an_arm_opens_where_one_arm_is_off(
    tmp_path: pathlib.Path, monkeypatch: Any, so101_embodiment: None
) -> None:
    """`dreamcli robot run` asks before anything opens: no camera, client or bus."""
    monkeypatch.setattr(single_arm, "offered", lambda platform_url: False)
    opened: list[str] = []
    monkeypatch.setattr(run, "make_cameras", lambda app: opened.append("cameras") or [])
    monkeypatch.setattr(run, "open_client", lambda dream_config: opened.append("client"))
    cfg = load(tmp_path, {**one_arm_file(tmp_path, "right"), "task": "Pick up the bottle"})
    with pytest.raises(errors.ConfigError, match="does not offer a one-arm SO-101"):
        asyncio.run(run.main(cfg, "dreamlabs/dream-1-beta", dry_run=True, home_duration_s=0.0))
    assert opened == []


def test_a_one_arm_file_is_its_own_switch(tmp_path: pathlib.Path) -> None:
    """`dreamcli robot` commands read a one-arm file as it is: no variable or option on the station turns one arm on
    (whether the platform offers it is the platform's switch, below)."""
    cfg = load(tmp_path, one_arm_file(tmp_path))
    assert cfg.single_arm is not None
    assert single_arm.is_standin(cfg, single_arm.other(cfg.single_arm))


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_one_arm_file_loads_with_a_stand_in_for_the_other_side(tmp_path: pathlib.Path, side: str) -> None:
    cfg = load(tmp_path, one_arm_file(tmp_path, side))
    other = single_arm.other(side)
    real = cfg.follower_l if side == "left" else cfg.follower_r
    standin = cfg.follower_r if side == "left" else cfg.follower_l
    assert cfg.single_arm == side
    assert real.can_channel == test_so101.PORT or real.can_channel.startswith("/dev/serial/by-id/")
    assert standin.can_channel == config.STANDIN_CHANNEL
    assert standin.home == config.SO101_REST_RAD[other] and standin.calibration is None
    assert single_arm.is_standin(cfg, other) and not single_arm.is_standin(cfg, side)


def test_a_two_arm_file_is_unchanged(tmp_path: pathlib.Path, so101_embodiment: None) -> None:
    cfg = load(tmp_path, test_so101.so101_file(tmp_path))
    assert cfg.single_arm is None
    assert cfg.follower_l.can_channel != config.STANDIN_CHANNEL
    wire = bodies.for_config(cfg).wire()
    assert single_arm.wire_for(cfg, wire) is wire
    single_arm.check_cameras(cfg, ("scene", "wrist_l", "wrist_r"))  # nothing to check on two arms


def test_a_one_arm_file_is_for_the_so101_only(tmp_path: pathlib.Path) -> None:
    example = pathlib.Path(__file__).resolve().parents[1] / "configs" / "yam.example.yaml"
    document = yaml.safe_load(example.read_text(encoding="utf-8"))
    del document["follower_l"]
    with pytest.raises(errors.ConfigError) as refused:
        load(tmp_path, document)
    assert "'body: so101' only" in str(refused.value)


# ---------------------------------------------------------------------------------------------- stand-ins


def test_the_parked_arm_reads_parked_and_takes_no_target() -> None:
    arm = single_arm.parked_arm("left", config.SO101_REST_RAD["left"])
    before = arm.read()
    arm.write(types.ArmCommand(positions_rad=np.full(6, 0.5), gripper=0.0))
    after = arm.read()
    np.testing.assert_array_equal(before.positions_rad, config.SO101_REST_RAD["left"])
    np.testing.assert_array_equal(after.positions_rad, before.positions_rad)
    assert after.gripper == 1.0 and arm.dof == 6 and arm.is_alive()
    arm.torque_off()


# ---------------------------------------------------------------------------------------------- cameras

ROLES = ("scene", "wrist_l", "wrist_r")


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_one_arm_file_with_its_wrist_and_the_table_camera_passes(tmp_path: pathlib.Path, side: str) -> None:
    single_arm.check_cameras(load(tmp_path, one_arm_file(tmp_path, side, scene=True)), ROLES)


def test_a_wrist_camera_alone_is_refused_naming_the_table_camera(tmp_path: pathlib.Path) -> None:
    """The serve answers one arm with its wrist and the table camera only (robots #700): a wrist alone is said here."""
    cfg = load(tmp_path, one_arm_file(tmp_path, "right", scene=False))
    with pytest.raises(errors.ConfigError) as refused:
        single_arm.check_cameras(cfg, ROLES)
    assert "'scene'" in str(refused.value) and "two cameras" in str(refused.value)


def test_a_one_arm_file_without_the_wrist_camera_is_refused(tmp_path: pathlib.Path) -> None:
    document = one_arm_file(tmp_path, "right", scene=True)
    document["cameras"] = [{"name": "scene", "device": 0, "width": 64, "height": 48}]
    with pytest.raises(errors.ConfigError) as refused:
        single_arm.check_cameras(load(tmp_path, document), ROLES)
    assert "'wrist_r'" in str(refused.value)


def test_the_other_arms_wrist_camera_is_refused(tmp_path: pathlib.Path) -> None:
    document = one_arm_file(tmp_path, "right", scene=True)
    document["cameras"].append({"name": "wrist_l", "device": 2, "width": 64, "height": 48})
    with pytest.raises(errors.ConfigError) as refused:
        single_arm.check_cameras(load(tmp_path, document), ROLES)
    assert "'wrist_l'" in str(refused.value) and "left arm" in str(refused.value)


def test_the_cameras_go_by_the_embodiments_own_roles(tmp_path: pathlib.Path) -> None:
    """An embodiment that names its fixed camera `head` and its wrists `left_wrist` / `right_wrist` checks those."""
    document = one_arm_file(tmp_path, "right", scene=True)
    document["cameras"][0]["name"], document["cameras"][1]["name"] = "right_wrist", "head"
    cfg = load(tmp_path, document)
    roles = ("head", "left_wrist", "right_wrist")
    assert single_arm.wrist_role("left", roles) == "left_wrist" and single_arm.wrist_role("right", ()) == "wrist_r"
    assert single_arm.fixed_role(roles) == "head"
    assert single_arm.is_wrist("left_wrist") and not single_arm.is_wrist("head")
    single_arm.check_cameras(cfg, roles)
    document["cameras"] = document["cameras"][:1]
    with pytest.raises(errors.ConfigError) as refused:
        single_arm.check_cameras(load(tmp_path, document), roles)
    assert "'head'" in str(refused.value)


# ------------------------------------------------------------------------------------------- the one-arm wire


def one_arm_wire(cfg: config.AppConfig) -> Any:
    return single_arm.wire_for(cfg, bodies.for_config(cfg).wire()).for_arms({"left": 6, "right": 6})


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_embodiment_names_the_one_arm_alone(tmp_path: pathlib.Path, so101_embodiment: None, side: str) -> None:
    """The dream client reads a state naming one side as a one-arm robot (`dream.client_ik.body_sides`)."""
    cfg = load(tmp_path, one_arm_file(tmp_path, side))
    block = one_arm_wire(cfg).embodiment(["scene", f"wrist_{side[0]}"], cfg.action_horizon)
    other = single_arm.other(side)
    for key in ("state", "action"):
        assert block[key] and all(part.startswith(f"{side}_") for part in block[key]), block[key]
        spans = sorted(block[key].values())
        assert spans[0][0] == 0 and all(a[1] == b[0] for a, b in zip(spans, spans[1:], strict=False))
    assert not any(part.startswith(f"{other}_") for part in (*block["state"], *block["action"]))
    assert set(block["video"]) == {"scene", f"wrist_{side[0]}"}


def test_the_observation_carries_nothing_of_the_parked_side(tmp_path: pathlib.Path, so101_embodiment: None) -> None:
    cfg = load(tmp_path, one_arm_file(tmp_path, "right"))
    arm = types.ArmState(
        positions_rad=np.full(6, 0.1),
        velocities_rad_s=np.zeros(6),
        gripper=0.5,
        commanded_rad=None,
        commanded_gripper=None,
    )
    state = types.RobotState(left=arm, right=arm, timestamp_s=0.0)
    obs = types.Observation(state=state, images={}, timestamp_s=0.0)
    _, payload = one_arm_wire(cfg).to_dream(obs, "pick up the bottle")
    assert payload["prompt"] == "pick up the bottle", "the prompt goes as typed"
    assert [key for key in payload if key.startswith("state.")]
    assert not [key for key in payload if key.startswith("state.left_")]


def test_the_one_chunk_is_the_arms_and_the_parked_side_rows_are_pinned(
    tmp_path: pathlib.Path, so101_embodiment: None
) -> None:
    """The client returns the one arm's chunk alone; the parked side's rows are the parked pose, gripper open."""
    cfg = load(tmp_path, one_arm_file(tmp_path, "right"))
    wire = one_arm_wire(cfg)
    rows = np.column_stack([np.full((4, 5), 0.3), np.full(4, 0.2)])
    chunk = wire.from_dream({"q_r_chunk": rows}, 0.0, 4)
    for action in chunk.actions:
        np.testing.assert_array_equal(action.right.positions_rad, [0.3] * 5 + [0.0])
        np.testing.assert_array_equal(action.left.positions_rad, config.SO101_REST_RAD["left"])
        assert action.left.gripper == 1.0 and action.right.gripper == pytest.approx(0.2)
    assert set(wire.commanded(chunk.actions[-1])) == {"q_r_chunk"}, "the client is told only the one arm's joints"
    assert wire.camera_roles == bodies.for_config(cfg).wire().camera_roles
    with pytest.raises(errors.ControlLoopError) as refused:
        wire.from_dream({"q_l_chunk": rows}, 0.0, 4)
    assert "'q_r_chunk'" in str(refused.value)


def test_policy_config_sends_one_arm_and_its_two_cameras(tmp_path: pathlib.Path, so101_embodiment: None) -> None:
    cfg = load(tmp_path, one_arm_file(tmp_path, "right", scene=True))
    dream_config = run.policy_config(cfg, "dreamlabs/dream-1-beta")
    embodiment = dream_config["embodiment"]
    assert set(embodiment["video"]) == {"scene", "wrist_r"}
    assert all(part.startswith("right_") for part in embodiment["state"])
    settings = run.loop_settings(cfg)
    assert "prompt_prefix" not in settings
    assert isinstance(settings["wire"], single_arm.OneArmWire)


def test_policy_config_refuses_a_wrist_camera_alone(tmp_path: pathlib.Path, so101_embodiment: None) -> None:
    """`run.policy_config` is what the wizard's Save checks a file with, so the page refuses it too."""
    cfg = load(tmp_path, one_arm_file(tmp_path, "right", scene=False))
    with pytest.raises(errors.ConfigError) as refused:
        run.policy_config(cfg, "dreamlabs/dream-1-beta")
    assert "two cameras" in str(refused.value)


@pytest.mark.parametrize("side", ["left", "right"])
def test_the_station_and_the_dream_client_make_the_one_arm_request(
    tmp_path: pathlib.Path, so101_embodiment: None, side: str
) -> None:
    """The station's one-arm embodiment and observation, through the real dream client's IK on dream-1-beta: the
    client solves that arm alone and sends what robots #700's serve answers, that arm's pose and grip with the table
    camera and that arm's wrist, nothing of the other arm."""
    pytest.importorskip("dream_ik", reason="dream's IK needs Python 3.11 or newer")
    import datetime

    import test_types_adapter
    from dream import client_ik, models

    cfg = load(tmp_path, one_arm_file(tmp_path, side, scene=True))
    dream_config = run.policy_config(cfg, "dreamlabs/dream-1-beta")
    base = models.Model(
        id="dreamlabs/dream-1-beta",
        owner="public",
        base_model=None,
        embodiment="yam",
        servable=True,
        created_at=datetime.datetime(2026, 10, 1, tzinfo=datetime.timezone.utc),
        cameras=["overhead", "wrist_l", "wrist_r"],
    )
    ik = client_ik.ClientIK(dream_config["ik"], 30.0, dream_config["embodiment"], base)
    assert tuple(ik._solver.sides) == (side,), "the client solves the one arm alone"

    wrist = f"wrist_{side[0]}"
    observation = test_types_adapter.make_observation(camera_names=("scene", wrist))
    sent = ik.observe(test_types_adapter.sent(one_arm_wire(cfg).to_dream(observation, "pick up the bottle")))

    other = single_arm.other(side)
    assert not [key for key in sent if key.startswith(f"state.{other}_")], "nothing of the arm the rig lacks"
    for part in ("eef_xyz", "eef_rot6", "grip"):
        assert np.isfinite(np.asarray(sent[f"state.{side}_{part}"], dtype=float)).all(), part
    assert ik.cameras == {"scene": "overhead", wrist: wrist}


# ---------------------------------------------------------------------------------------------- the run


def test_home_opens_the_one_arm_and_parks_the_other(tmp_path: pathlib.Path) -> None:
    cfg = load(tmp_path, one_arm_file(tmp_path, "left"))
    opened: list[str] = []

    def build_arm(arm_cfg: config.ArmConfig, side: str) -> Any:
        opened.append(side)
        return single_arm.parked_arm(side, arm_cfg.home)  # stands for the real arm; only which side opens matters

    arms = single_arm.open_arms(cfg, build_arm)
    assert opened == ["left"]
    assert isinstance(arms["right"].read(), types.ArmState)
    np.testing.assert_array_equal(arms["right"].read().positions_rad, config.SO101_REST_RAD["right"])
    assert home.return_to_home(arms, duration_s=0.0)


def test_a_dry_run_with_one_arm_sends_one_arm_and_two_cameras(
    tmp_path: pathlib.Path, monkeypatch: Any, so101_embodiment: None
) -> None:
    """`dreamcli robot run --dry-run` on a one-arm SO-101: the real arm opens read only on the fake bus, the stand-in
    opens none, and what the client is handed is one arm, its wrist and the table camera, and the prompt as typed."""
    pytest.importorskip("dream_ik", reason="dream's IK needs Python 3.11 or newer")
    factory = so101_fakes.FakeFeetechFactory()
    monkeypatch.setattr(feetech, "open_bus", factory)
    cfg = load(tmp_path, {**one_arm_file(tmp_path, "right", scene=True), "task": "Pick up the bottle"})
    client = test_so101.So101Client(horizon=cfg.action_horizon)
    readers = [
        cameras.CameraReader(name, conftest.FakeCaptureSource(), cfg.stale_after_s, face_blur=False)
        for name in ("wrist_r", "scene")
    ]
    monkeypatch.setattr(run, "make_cameras", lambda app: readers)
    monkeypatch.setattr(run, "open_client", lambda dream_config: client)

    async def scenario() -> None:
        stop = asyncio.Event()
        main = asyncio.create_task(
            run.main(cfg, "dreamlabs/dream-1-beta", dry_run=True, stop=stop, home_duration_s=0.0)
        )
        deadline_s = time.monotonic() + 30.0
        while client.calls < 2 and not main.done() and time.monotonic() < deadline_s:
            await asyncio.sleep(0.01)
        stop.set()
        await main

    asyncio.run(scenario())

    assert client.calls >= 2
    sent = client.observations[-1]
    assert sent["prompt"] == "Pick up the bottle"
    assert np.asarray(sent["state.right_arm"]).shape == (5,)
    assert not [key for key in sent if key.startswith("state.left_")]
    frames = client.ticks[-1][0]
    assert set(frames) == {"video.scene", "video.wrist_r"}
    assert list(factory.buses) == [test_so101.PORT], "the stand-in opened a bus"


@pytest.mark.parametrize("side", ["left", "right"])
def test_a_one_arm_run_records_its_one_arm_and_not_the_stand_in(tmp_path: pathlib.Path, side: str) -> None:
    """The recorder a one-arm run builds names its one arm alone, so the parked stand-in is never saved as data."""
    document = one_arm_file(tmp_path, side) | {"rollouts": {"enabled": True, "dir": str(tmp_path / "rollouts")}}
    cfg = load(tmp_path, document)
    real = cfg.follower_l if side == "left" else cfg.follower_r

    recorder = run.make_recorder(cfg, "dreamlabs/dream-1-beta", run_number=1)

    assert recorder is not None and recorder._fixed["joints"] == {side: len(real.home)}


def test_a_two_arm_so101_run_records_both_arms(tmp_path: pathlib.Path, so101_embodiment: None) -> None:
    document = test_so101.so101_file(tmp_path) | {"rollouts": {"enabled": True, "dir": str(tmp_path / "rollouts")}}
    recorder = run.make_recorder(load(tmp_path, document), "dreamlabs/dream-1-beta", run_number=1)
    assert recorder is not None and set(recorder._fixed["joints"]) == {"left", "right"}
