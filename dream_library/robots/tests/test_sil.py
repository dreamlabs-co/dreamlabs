"""Unit tests for Dream Bridge SIL hardware shims (PortalArmDriver + ZmqCameraSource)."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from robots.sil import PortalArmDriver, ZmqCameraSource


class _FakePortalClient:
    def __init__(self) -> None:
        self.target = np.zeros(7, dtype=np.float64)
        self.closed = False

    def get_observations(self):
        return {
            "joint_pos": self.target[:6].copy(),
            "joint_vel": np.zeros(6, dtype=np.float64),
            "gripper_pos": np.array([self.target[6]], dtype=np.float64),
        }

    def command_joint_pos(self, vec):
        self.target = np.asarray(vec, dtype=np.float64).copy()

    def close(self) -> None:
        self.closed = True


def test_portal_arm_driver_reads_and_writes():
    fake = _FakePortalClient()
    drv = PortalArmDriver("right", fake)
    assert drv.is_alive()
    drv.write(np.array([0.1, 0.2, 0.3, -0.1, -0.2, 0.0]), 0.75)
    rd = drv.read()
    assert np.allclose(rd.positions_rad, [0.1, 0.2, 0.3, -0.1, -0.2, 0.0])
    assert rd.gripper == 0.75
    drv.torque_off()
    assert not drv.is_alive() and fake.closed


def test_zmq_camera_source_receives_role_frames():
    zmq = pytest.importorskip("zmq")
    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    src = ZmqCameraSource(f"tcp://127.0.0.1:{port}", role="top")
    try:
        time.sleep(0.15)
        img = np.full((8, 10, 3), 42, dtype=np.uint8)
        hdr = json.dumps({"h": 8, "w": 10, "t": time.time()}).encode("utf-8")
        for _ in range(5):
            pub.send_multipart([b"top", hdr, img.tobytes()])
            time.sleep(0.02)
        ok, frame = src.read()
        assert ok and frame is not None and frame.shape == (8, 10, 3)
        assert int(frame[0, 0, 0]) == 42
    finally:
        src.release()
        pub.close(linger=0)
