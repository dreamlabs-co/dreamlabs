"""No top camera on an SO-101 (`robots.no_top_camera`): a station file whose camera over the table is
`blank: true` loads, opens black frames in that camera's slot (`robots.cameras.BlankSource`), and sends the model the
cameras it always reads; it runs only where the station's platform offers it (PLATFORM_SO101_NO_TOP_CAMERA), and a
blank wrist camera is refused."""

import asyncio
import pathlib
import time
from typing import Any

import conftest
import numpy as np
import pytest
import so101_fakes
import test_single_arm
import test_so101
import yaml

from robots import adapter, bodies, cameras, config, errors, feetech, no_top_camera, run, single_arm

## `no_top_camera.offered` before conftest's autouse fixture replaces it.
ORIGINAL_OFFERED = no_top_camera.offered


def no_top_file(tmp_path: pathlib.Path, side: str | None = None) -> dict[str, Any]:
    """An SO-101 file with real wrist cameras and a blank `scene` camera: two arms, or the one arm `side` names."""
    document = test_single_arm.one_arm_file(tmp_path, side) if side else test_so101.so101_file(tmp_path)
    wrists = ["wrist_l", "wrist_r"] if side is None else [f"wrist_{side[0]}"]
    document["cameras"] = [
        {"name": "scene", "blank": True, "width": 64, "height": 48},
        *({"name": role, "device": i, "width": 64, "height": 48} for i, role in enumerate(wrists)),
    ]
    return document


def load(tmp_path: pathlib.Path, document: dict[str, Any]) -> config.AppConfig:
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(document), encoding="utf-8")
    return config.load(path)


@pytest.fixture
def so101_embodiment(monkeypatch: Any) -> None:
    bodies.so101_body.cache_clear()
    monkeypatch.setattr(bodies, "embodiment_config", lambda name, key: adapter.zero_shot_embodiment(6, True))


@pytest.fixture
def real_offered(monkeypatch: Any) -> list[str]:
    """`no_top_camera.offered` as shipped (conftest stands one in), on a fake urlopen; the URLs it asked."""
    monkeypatch.setattr(no_top_camera, "offered", ORIGINAL_OFFERED)
    asked: list[str] = []
    monkeypatch.setattr(single_arm.urllib.request, "urlopen", lambda url, timeout: asked.append(url) or META[0])
    return asked


## What the fake urlopen of #real_offered answers; a test sets META[0].
META: list[Any] = [None]


# ---------------------------------------------------------------------------------------------- config


def test_a_blank_top_camera_loads_with_no_device(tmp_path: pathlib.Path) -> None:
    cfg = load(tmp_path, no_top_file(tmp_path))
    scene = next(camera for camera in cfg.cameras if camera.name == "scene")
    assert scene.blank and scene.device is None and scene.serial is None and scene.source is None
    assert (scene.width, scene.height) == (64, 48)
    assert not any(camera.blank for camera in cfg.cameras if camera.name != "scene")
    assert no_top_camera.blank_camera(cfg) == "scene"


def test_blank_false_is_a_real_camera(tmp_path: pathlib.Path) -> None:
    document = test_so101.so101_file(tmp_path)
    document["cameras"][0]["blank"] = False
    cfg = load(tmp_path, document)
    assert not cfg.cameras[0].blank and cfg.cameras[0].device == 0
    assert no_top_camera.blank_camera(cfg) is None


@pytest.mark.parametrize(
    "entry,message",
    [
        ({"blank": True, "device": 0}, "are set; a camera names exactly one"),
        ({"blank": "yes"}, "must be a bool"),
    ],
)
def test_a_blank_camera_names_nothing_else(tmp_path: pathlib.Path, entry: dict[str, Any], message: str) -> None:
    document = test_so101.so101_file(tmp_path)
    document["cameras"][0] = {"name": document["cameras"][0]["name"], "width": 64, "height": 48, **entry}
    with pytest.raises(errors.ConfigError, match=message):
        load(tmp_path, document)


def test_only_one_camera_may_be_blank(tmp_path: pathlib.Path) -> None:
    document = test_so101.so101_file(tmp_path)
    document["cameras"] = [{"name": c["name"], "blank": True, "width": 64, "height": 48} for c in document["cameras"]]
    with pytest.raises(errors.ConfigError, match="only the camera over the table may be 'blank: true'"):
        load(tmp_path, document)


def test_a_blank_camera_is_for_the_so101_only(tmp_path: pathlib.Path) -> None:
    example = pathlib.Path(__file__).resolve().parents[1] / "configs" / "yam.example.yaml"
    document = yaml.safe_load(example.read_text(encoding="utf-8"))
    document["cameras"][0] = {"name": document["cameras"][0]["name"], "blank": True, "width": 64, "height": 48}
    with pytest.raises(errors.ConfigError, match="'blank: true' is for 'body: so101' only"):
        load(tmp_path, document)


# ---------------------------------------------------------------------------------------------- the camera


def test_a_blank_source_reads_black_frames_at_its_rate(monkeypatch: Any) -> None:
    now = [10.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(cameras.time, "sleep", sleep)
    source = cameras.BlankSource(64, 48, 20, clock=lambda: now[0])
    frames = [source.read() for _ in range(3)]
    assert all(ok for ok, _ in frames)
    assert all(frame.shape == (48, 64, 3) and frame.dtype == np.uint8 and not frame.any() for _, frame in frames)
    assert slept == pytest.approx([0.05, 0.05]), "the first frame at once, then one per period"
    frames[0][1][0, 0, 0] = 255
    assert not source.read()[1].any(), "a frame the reader keeps is its own"
    source.release()


def test_a_blank_camera_opens_a_blank_source_and_publishes_black_frames() -> None:
    camera = config.CameraConfig(name="scene", width=64, height=48, fps=30, blank=True)
    reader = cameras.CameraReader.from_config(camera, 0.5, obs_fps=5.0, policy_image_size=(64, 48), face_blur=False)
    reader.start()
    try:
        deadline_s = time.monotonic() + 10.0
        while reader.frame is None and reader.is_alive() and time.monotonic() < deadline_s:
            time.sleep(0.01)
        frame = reader.frame
        assert frame is not None, reader.error
        assert frame.data.shape == (48, 64, 3) and not frame.data.any()
        assert frame.jpeg, "the frame carries an encoded picture for the model, as a camera's does"
    finally:
        reader.stop()


# ---------------------------------------------------------------------------------------------- the switch


@pytest.mark.parametrize(
    "body,expected",
    [
        (b'{"so101_no_top_camera": true}', True),
        (b'{"so101_no_top_camera": false}', False),
        (b'{"so101_one_arm": true}', False),
    ],
)
def test_offered_reads_so101_no_top_camera_from_the_platforms_meta(
    real_offered: list[str], body: bytes, expected: bool
) -> None:
    """PLATFORM_SO101_NO_TOP_CAMERA: on only when the platform says so; a platform from before the switch says
    nothing, which is off."""
    META[0] = test_single_arm._Meta(body)
    assert no_top_camera.offered("https://platform.example/") is expected
    assert real_offered == ["https://platform.example/v1/meta"]


def test_a_file_with_every_camera_asks_the_platform_nothing(tmp_path: pathlib.Path, real_offered: list[str]) -> None:
    no_top_camera.check_offered(load(tmp_path, test_so101.so101_file(tmp_path)), "https://platform.example")
    assert real_offered == []


def test_a_blank_camera_is_refused_where_the_platform_does_not_offer_it(
    tmp_path: pathlib.Path, real_offered: list[str]
) -> None:
    META[0] = test_single_arm._Meta(b'{"so101_no_top_camera": false}')
    cfg = load(tmp_path, no_top_file(tmp_path))
    with pytest.raises(errors.ConfigError, match="PLATFORM_SO101_NO_TOP_CAMERA") as caught:
        no_top_camera.check_offered(cfg, "https://platform.example")
    assert "does not offer an SO-101 with no top camera" in str(caught.value)


def test_a_blank_camera_is_refused_when_the_platform_cannot_be_asked(tmp_path: pathlib.Path, monkeypatch: Any) -> None:
    def unreachable(platform_url: str) -> bool:
        raise OSError("no route to host")

    monkeypatch.setattr(no_top_camera, "offered", unreachable)
    with pytest.raises(errors.ConfigError, match="could not be asked whether it offers that"):
        no_top_camera.check_offered(load(tmp_path, no_top_file(tmp_path)), "https://platform.example")


def test_a_run_with_no_top_camera_stops_before_anything_opens_where_it_is_off(
    tmp_path: pathlib.Path, monkeypatch: Any, so101_embodiment: None
) -> None:
    """`dreamcli robot run` asks before anything opens: no camera, client or bus."""
    monkeypatch.setattr(no_top_camera, "offered", lambda platform_url: False)
    opened: list[str] = []
    monkeypatch.setattr(run, "make_cameras", lambda app: opened.append("cameras") or [])
    monkeypatch.setattr(run, "open_client", lambda dream_config: opened.append("client"))
    cfg = load(tmp_path, {**no_top_file(tmp_path), "task": "Pick up the bottle"})
    with pytest.raises(errors.ConfigError, match="does not offer an SO-101 with no top camera"):
        asyncio.run(run.main(cfg, "dreamlabs/dream-1-beta", dry_run=True, home_duration_s=0.0))
    assert opened == []


# ---------------------------------------------------------------------------------------------- the request


@pytest.mark.parametrize("side", [None, "left", "right"])
def test_a_blank_top_camera_is_sent_as_the_camera_over_the_table(
    tmp_path: pathlib.Path, so101_embodiment: None, side: str | None
) -> None:
    """Two arms or one, the model is sent the cameras it reads; the blank one fills the table camera's role."""
    cfg = load(tmp_path, no_top_file(tmp_path, side))
    dream_config = run.policy_config(cfg, "dreamlabs/dream-1-beta")
    wrists = {"wrist_l", "wrist_r"} if side is None else {f"wrist_{side[0]}"}
    assert set(dream_config["embodiment"]["video"]) == {"scene", *wrists}


def test_a_blank_wrist_camera_is_refused(tmp_path: pathlib.Path, so101_embodiment: None) -> None:
    """`run.policy_config` is what the wizard's Save checks a file with, so the page refuses it too."""
    document = no_top_file(tmp_path)
    document["cameras"] = [
        {"name": "scene", "device": 0, "width": 64, "height": 48},
        {"name": "wrist_l", "blank": True, "width": 64, "height": 48},
        {"name": "wrist_r", "device": 1, "width": 64, "height": 48},
    ]
    with pytest.raises(errors.ConfigError, match="'wrist_l' blank: only the camera over the table"):
        run.policy_config(load(tmp_path, document), "dreamlabs/dream-1-beta")


def test_a_dry_run_with_no_top_camera_sends_black_frames_as_the_table_camera(
    tmp_path: pathlib.Path, monkeypatch: Any, so101_embodiment: None
) -> None:
    """`dreamcli robot run --dry-run` on a two-arm SO-101 with no top camera: the blank camera's reader is the one the
    station opens (a black frame every period), and the client is handed all three cameras, as with a real one."""
    pytest.importorskip("dream_ik", reason="dream's IK needs Python 3.11 or newer")
    factory = so101_fakes.FakeFeetechFactory()
    monkeypatch.setattr(feetech, "open_bus", factory)
    cfg = load(tmp_path, {**no_top_file(tmp_path), "task": "Pick up the bottle"})
    client = test_so101.So101Client(horizon=cfg.action_horizon)
    scene = next(camera for camera in cfg.cameras if camera.blank)
    readers = [
        cameras.CameraReader.from_config(
            scene, cfg.stale_after_s, obs_fps=cfg.obs_fps, policy_image_size=(64, 48), face_blur=False
        ),
        *(
            cameras.CameraReader(name, conftest.FakeCaptureSource(), cfg.stale_after_s, face_blur=False)
            for name in ("wrist_l", "wrist_r")
        ),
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
    frames = client.ticks[-1][0]
    assert set(frames) == {"video.scene", "video.wrist_l", "video.wrist_r"}
