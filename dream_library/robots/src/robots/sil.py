"""Software-in-the-Loop (SIL) arm driver and camera source for Dream Bridge / dream_library.

Connects the unmodified `StationController` control loop to a continuous realtime
simulation hardware server (`portal` followers on ports 11333/11334 and ZMQ PUB
camera stream on port 11335).
"""

from __future__ import annotations

import json
import threading
from typing import Any

import numpy as np
import numpy.typing as npt

from robots import followers


class PortalArmDriver(followers.Driver):
    """Arm driver talking to a simulated follower over `portal` (or any compatible client)."""

    def __init__(self, name: str, client: Any) -> None:
        """Wraps an open follower RPC client.

        @param name Arm label (`"left"` or `"right"`).
        @param client RPC client exposing `get_observations`, `command_joint_pos`, and optional `close`.
        """
        self.name = name
        self._client = client
        self._alive = True

    @classmethod
    def connect(cls, name: str, address: str) -> PortalArmDriver:
        """Opens a `portal.Client` to `address` and wraps it as a driver.

        @param name Arm label (`"left"` or `"right"`).
        @param address Host and port string (e.g. `"127.0.0.1:11333"`).
        @return Connected `PortalArmDriver`.
        """
        import portal  # type: ignore[import-not-found]

        return cls(name=name, client=portal.Client(address))

    def read(self) -> followers.Reading:
        """Reads the latest joint positions, velocities, and gripper opening.

        @return Current arm `Reading`.
        """
        obs = self._client.get_observations()
        if hasattr(obs, "result"):
            obs = obs.result()
        q = np.asarray(obs["joint_pos"], dtype=np.float64).reshape(6)
        v = np.asarray(obs.get("joint_vel", np.zeros(6)), dtype=np.float64).reshape(6)
        g = float(np.asarray(obs["gripper_pos"], dtype=np.float64).reshape(-1)[0])
        return followers.Reading(positions_rad=q, velocities_rad_s=v, gripper=g)

    def write(self, positions_rad: npt.NDArray[np.float64], gripper: float) -> None:
        """Sends a 6-joint + gripper target to the follower.

        @param positions_rad Six joint targets in radians.
        @param gripper Normalized gripper opening in `[0, 1]`.
        """
        vec = np.concatenate([np.asarray(positions_rad, dtype=np.float64).reshape(6), [float(gripper)]])
        fut = self._client.command_joint_pos(vec)
        if hasattr(fut, "result"):
            fut.result()

    def close(self) -> None:
        """Marks the driver closed and closes the underlying RPC client."""
        self._alive = False
        if hasattr(self._client, "close"):
            self._client.close()

    def torque_off(self) -> None:
        """Releases the simulated arm (alias for `close()`)."""
        self.close()

    def is_alive(self) -> bool:
        """Returns whether the driver connection is still active.

        @return True until `close()` or `torque_off()` is called.
        """
        return self._alive


class ZmqCameraSource:
    """OpenCV-like `.read() -> (ok, bgr)` camera source backed by a ZMQ PUB camera feed."""

    def __init__(self, url: str, role: str) -> None:
        """Starts a background ZMQ subscriber for `role` frames from `url`.

        @param url ZMQ PUB endpoint (e.g. `"tcp://127.0.0.1:11335"`).
        @param role Camera role topic (`"top"`, `"left"`, or `"right"`).
        """
        self.url = url
        self.role = role
        self._lock = threading.Lock()
        self._latest: npt.NDArray[np.uint8] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name=f"sil-cam-{role}", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        import zmq  # type: ignore[import-not-found]

        ctx = zmq.Context.instance()
        sock = ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.RCVHWM, 8)
        sock.setsockopt(zmq.RCVTIMEO, 200)
        sock.setsockopt(zmq.SUBSCRIBE, self.role.encode("utf-8"))
        sock.connect(self.url)
        try:
            while not self._stop.is_set():
                try:
                    parts = sock.recv_multipart()
                except zmq.Again:
                    continue
                if len(parts) != 3:
                    continue
                if parts[0].decode("utf-8", errors="ignore") != self.role:
                    continue
                hdr = json.loads(parts[1].decode("utf-8"))
                bgr = np.frombuffer(parts[2], dtype=np.uint8).reshape(int(hdr["h"]), int(hdr["w"]), 3).copy()
                with self._lock:
                    self._latest = bgr
        finally:
            sock.close(linger=0)

    def read(self) -> tuple[bool, npt.NDArray[np.uint8] | None]:
        """Returns the newest received BGR frame for this camera role.

        @return `(True, bgr_array)` once a frame has arrived, else `(False, None)`.
        """
        with self._lock:
            if self._latest is None:
                return False, None
            return True, self._latest.copy()

    def release(self) -> None:
        """Stops the background ZMQ subscriber thread."""
        self._stop.set()
        self._thread.join(timeout=2.0)
