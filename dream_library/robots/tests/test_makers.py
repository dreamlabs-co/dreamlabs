"""Unit tests of the shared bus-arm thread (`robots.motor_arm`) on the Makers table (`robots.makers`) and its chain
(`robots.robstride`), on the ported fake bus.

Most tests step the thread's tick by hand on a fake clock (`makers_fakes.FakeClock`), so rates are exact; the ones
about the thread itself and the station's arm wrapper run it on the wall clock over the same fake motors. The
parity with our stations' Makers driver (a JSON snapshot of it, taken with an internal script) is
`test_makers_parity.py`; the station end to end is
`test_makers_station.py`.
"""

import dataclasses
import json
import logging
import math
import pathlib
import time
import types as pytypes
from collections.abc import Callable
from typing import Any

import can
import makers_fakes
import numpy as np
import pytest
import setup_fakes
from shared.contracts import station

from robots import config, errors, followers, home, makers, makers_hold, motor_arm, robstride, types

CHANNEL = "can_right"

## The source's gripper ends, this package's ArmConfig defaults.
GRIPPER_DEG = (-96.0, -2.5)

## A pose inside every soft limit, near zero so a return to rest is short: degrees by CAN id.
POSE_DEG = {1: 5.0, 2: -12.0, 3: 15.0, 4: -5.0, 5: 4.0, 6: -6.0, 7: -50.0}

## Per-tick steps of the thread, degrees.
SYNC_STEP_DEG = motor_arm.SYNC_SPEED_DEG_S / makers.ARM.tick_hz
MAX_STEP_DEG = motor_arm.MAX_SPEED_DEG_S / makers.ARM.tick_hz

## The gripper's stroke at the default ends.
STROKE = motor_arm.LinearStroke(*GRIPPER_DEG, makers.GRIPPER_MAX_MM)
OPEN_GOAL_MM = makers.GRIPPER_MAX_MM - makers.ARM.grip_margin_mm

## The six joints' names, base to wrist.
JOINT_NAMES = [joint.name for joint in makers.JOINTS]

## One count of a 16-bit MIT position, degrees: what a commanded angle is quantized to.
Q_STEP_DEG = math.degrees(2 * robstride.MOTOR_LIMITS["O0"][0] / 65535)


def wait_for(predicate: Callable[[], bool], what: str, timeout_s: float = 5.0) -> None:
    """Polls `predicate` on the wall clock, failing the test after `timeout_s`."""
    deadline = time.monotonic() + timeout_s
    while not predicate():
        if time.monotonic() > deadline:
            pytest.fail(f"timed out waiting for {what}")
        time.sleep(0.005)


class Rig:
    """One arm on a fake bus: the factory and the arm's thread over its chain, on one clock."""

    def __init__(
        self,
        clock: Any,
        pose_deg: dict[int, float] | None = None,
        hold_torque_nm: float | None = makers_hold.DEFAULT_HOLD_TORQUE_NM,
    ) -> None:
        self.clock = clock
        self.factory = makers_fakes.FakeCanFactory(clock)
        for can_id, deg in (POSE_DEG if pose_deg is None else pose_deg).items():
            self.factory.bus(CHANNEL).motors[can_id].position_deg = deg
        cfg = config.ArmConfig(can_channel=CHANNEL, gripper_hold_torque_nm=hold_torque_nm)
        self.arm = motor_arm.MotorArm(makers.ARM, "right", cfg, opener=self.factory, clock=clock, sleep=clock.sleep)
        self.chain = self.arm.chain

    @property
    def bus(self) -> makers_fakes.FakeCanBus:
        """The live bus."""
        return self.factory.buses[CHANNEL]

    def motor(self, name: str) -> makers_fakes.FakeMotor:
        """The fake motor of a joint."""
        return self.bus.motors[self.chain.bus.motors[name].can_id]

    def open(self) -> "Rig":
        """Opens and energizes the arm."""
        self.chain.open()
        self.chain.enable()
        return self

    def tick(self, n: int = 1, target: list[float] | None = None) -> None:
        """`n` ticks, each with `target` set first when given, timed as the thread's own run times them."""
        for _ in range(n):
            if target is not None:
                self.arm.set_target(np.asarray(target, dtype=np.float64))
            t0 = self.clock()
            self.arm.tick()
            self.clock.sleep(max(0.0, self.arm.period - (self.clock() - t0)))


def fake_rig(**kwargs: Any) -> Rig:
    """An opened arm on a fake clock."""
    return Rig(makers_fakes.FakeClock(), **kwargs).open()


def pose_target(deg: dict[int, float], gripper_mm: float) -> list[float]:
    """`[6 joints rad, gripper mm]` from joint degrees by CAN id."""
    return [math.radians(deg[i]) for i in range(1, 7)] + [gripper_mm]


# The wire


def test_mit_frames_round_trip_through_the_fake_motor() -> None:
    """A position frame decodes back to its angle within one count, and its kp rides in it."""
    data = robstride.encode_mit("O1", 150.0, 4.5, -40.0)
    assert abs(makers_fakes.decode_mit_position(data, "O1") - -40.0) < Q_STEP_DEG
    assert makers_fakes.decode_mit_kp(data) == pytest.approx(150.0, abs=0.13)
    state = robstride.decode_feedback(makers_fakes.encode_feedback(3, "O1", 12.5, torque=1.5), "O1", t=7.0)
    assert (state.motor_id, state.t) == (3, 7.0)
    assert state.position_deg == pytest.approx(12.5, abs=Q_STEP_DEG)
    assert state.torque_nm == pytest.approx(1.5, abs=0.01)
    assert robstride.is_fault_frame(bytes([3]) + (0x10).to_bytes(4, "little") + b"\x00\x00\x00")
    assert not robstride.is_fault_frame(makers_fakes.encode_feedback(3, "O1", 0.0))


## The platform sim's Maker Arm: the vendor URDF's masses in the driver's joint frame. Only this repository has it.
SIM_MAKERS_XML = (
    pathlib.Path(__file__).resolve().parents[3] / "platform" / "sim" / "models" / "robots" / "makers" / "robot.xml"
)


def _sim_makers_xml() -> pathlib.Path:
    """#SIM_MAKERS_XML, or the test is skipped where the checkout has no platform sim."""
    if not SIM_MAKERS_XML.is_file():
        pytest.skip("the platform sim's Maker Arm is not in this checkout")
    return SIM_MAKERS_XML


def mit_torque(data: bytes, model: str) -> float:
    """The feed-forward torque, N.m, out of an MIT command frame (its last 12 bits)."""
    tmax = robstride.MOTOR_LIMITS[model][2]
    return robstride.uint_to_float(((data[6] & 0xF) << 8) | data[7], -tmax, tmax, 12)


@pytest.fixture
def gravity_v2(monkeypatch: pytest.MonkeyPatch) -> None:
    """`DREAM_ARM_GRAVITY_V2` on for the arms the test builds: the Maker Arm's joints carry their gravity torque."""
    monkeypatch.setattr(station, "ARM_GRAVITY_V2", True)


def test_with_the_flag_off_no_frame_carries_a_gravity_torque(monkeypatch: pytest.MonkeyPatch) -> None:
    """`DREAM_ARM_GRAVITY_V2` unset is the arm as before the flag: every MIT frame's feed-forward torque is 0."""
    monkeypatch.setattr(station, "ARM_GRAVITY_V2", False)
    rig = fake_rig(pose_deg={**POSE_DEG, 2: -60.0, 3: 70.0})
    rig.tick(round(2 * motor_arm.GRAVITY_RAMP_S * makers.ARM.tick_hz))
    for joint in makers.JOINTS:
        motor = rig.motor(joint.name)
        frames = [data for can_id, data in rig.bus.frames if can_id == motor.can_id and data[:7] != b"\xff" * 7]
        step = 2 * robstride.MOTOR_LIMITS[motor.model][2] / 4095
        assert frames and all(abs(mit_torque(data, motor.model)) <= step for data in frames if len(data) == 8)


@pytest.mark.usefixtures("gravity_v2")
def test_each_joint_frame_carries_the_gravity_torque_of_the_pose_it_read() -> None:
    """With no gravity torque a joint held the arm up through its kp alone and settled under its target (the
    shoulder and the elbow 1 to 3 degrees, which the setup wizard's hold check read as a joint that does not follow).
    The gripper carries none. Past the ease-in (#motor_arm.GRAVITY_RAMP_S), the frame carries all of it."""
    pose = {**POSE_DEG, 2: -60.0, 3: 70.0}
    rig = fake_rig(pose_deg=pose)
    rig.tick(round(1.5 * motor_arm.GRAVITY_RAMP_S * makers.ARM.tick_hz))
    want = makers.gravity_nm(tuple(rig.chain.read().q_deg[:6]))
    assert abs(want[1]) > 1.0 and abs(want[2]) > 1.0
    for joint, torque in zip((*makers.JOINTS, None), (*want, 0.0), strict=True):
        name = "gripper" if joint is None else joint.name
        motor = rig.motor(name)
        frames = [data for can_id, data in rig.bus.frames if can_id == motor.can_id and data[:7] != b"\xff" * 7]
        step = 2 * robstride.MOTOR_LIMITS[motor.model][2] / 4095
        assert mit_torque(frames[-1], motor.model) == pytest.approx(torque, abs=step), name


def _shoulder_torques(rig: Rig) -> list[float]:
    """The feed-forward torque of every shoulder-lift MIT frame sent so far, N.m."""
    motor = rig.motor("shoulder_lift")
    frames = [data for can_id, data in rig.bus.frames if can_id == motor.can_id and data[:7] != b"\xff" * 7]
    return [mit_torque(data, motor.model) for data in frames if len(data) == 8]


@pytest.mark.usefixtures("gravity_v2")
def test_the_gravity_torque_eases_in_after_torque_on_and_a_pause_does_not_skip_it() -> None:
    """Energized, the first frame carries none and the torque climbs to full over #motor_arm.GRAVITY_RAMP_S, never
    falling; a 5 s stall in the loop moves it on by one #motor_arm.GRAVITY_RAMP_STEP_S, not to full."""
    rig = fake_rig(pose_deg={**POSE_DEG, 2: -60.0, 3: 70.0})
    rig.tick(6)
    early = _shoulder_torques(rig)
    full = makers.gravity_nm(tuple(rig.chain.read().q_deg[:6]))[1]
    assert abs(early[0]) < 0.05
    assert abs(early[-1]) < 0.5 * abs(full)
    rig.clock.sleep(5.0)
    rig.tick(1)
    after_stall = _shoulder_torques(rig)[-1]
    assert abs(after_stall) < 0.5 * abs(full)
    rig.tick(round(2 * motor_arm.GRAVITY_RAMP_S * makers.ARM.tick_hz))
    torques = _shoulder_torques(rig)
    step = 2 * robstride.MOTOR_LIMITS["O1"][2] / 4095
    assert all(abs(b) >= abs(a) - step for a, b in zip(torques, torques[1:], strict=False))
    assert torques[-1] == pytest.approx(full, abs=step)
    rig.chain.relax()
    rig.chain.enable()
    sent = len(_shoulder_torques(rig))
    rig.tick(2)
    after = _shoulder_torques(rig)[sent:]
    assert after and abs(after[-1]) < 0.5 * abs(full), "a second torque-on eases in again"


@pytest.mark.usefixtures("gravity_v2")
def test_the_gravity_torque_is_the_goals_once_a_joint_reply_is_stale() -> None:
    """While every joint replied within #robstride.GRAVITY_STALE_S the torque is at the pose read; once one has not,
    it is at the goal, not at a pose that may no longer be the arm's."""
    rig = fake_rig(pose_deg={**POSE_DEG, 2: -60.0, 3: 70.0})
    rig.tick(round(2 * motor_arm.GRAVITY_RAMP_S * makers.ARM.tick_hz))
    goal = [0.0, -120.0, 100.0, 10.0, 0.0, 0.0, -50.0]
    read = makers.gravity_nm(tuple(rig.chain.read().q_deg[:6]))
    assert rig.chain._gravity_torques(list(goal)) == pytest.approx(read)
    elbow = rig.chain.bus.motors["elbow_flex"]
    assert elbow.state is not None
    elbow.state = dataclasses.replace(elbow.state, t=rig.clock() - 2 * robstride.GRAVITY_STALE_S)
    assert rig.chain._gravity_torques(list(goal)) == pytest.approx(makers.gravity_nm(tuple(goal[:6])))


@pytest.mark.parametrize(
    "q_deg",
    [
        [0.0, -60.0, 60.0, 0.0, 0.0, 0.0],
        [20.0, -80.0, 50.0, 30.0, -20.0, 40.0],
        [-45.0, -30.0, 120.0, -40.0, 60.0, -90.0],
        [90.0, -150.0, 200.0, 90.0, -80.0, 120.0],
    ],
)
def test_the_gravity_torque_is_mujocos_on_the_sims_maker_arm(q_deg: list[float]) -> None:
    """The gravity routine against MuJoCo's own (`qfrc_bias` at rest) on the platform sim's Maker Arm, built from the
    v1 URDF in the driver's joint frame (#makers.SIM_LINKS; its ranges are the driver's soft limits, its wrist yaw
    flipped): a sign or frame slip shows here. The tolerance is tight enough to catch an unflipped wrist yaw (about
    0.015 N.m at these poses)."""
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(_sim_makers_xml()))
    model.body_gravcomp[:] = 0.0
    data = mujoco.MjData(model)
    joints = [model.joint(f"joint{i}") for i in range(1, 7)]
    for joint, deg in zip(joints, q_deg, strict=True):
        data.qpos[joint.qposadr[0]] = math.radians(deg)
    mujoco.mj_forward(model, data)
    want = [float(data.qfrc_bias[joint.dofadr[0]]) for joint in joints]
    assert makers.sim_gravity_nm(tuple(q_deg)) == pytest.approx(want, abs=0.002)


def test_each_joints_gravity_torque_is_capped_and_a_bad_pose_carries_none(monkeypatch: pytest.MonkeyPatch) -> None:
    """The model stays under each #makers.GRAVITY_LIMITS_NM everywhere, so the caps only bind on a model gone wrong:
    a table ten times too heavy is held to them. A reading that is not a number sends 0 rather than a NaN frame."""
    rng = np.random.default_rng(0)
    poses = [tuple(rng.uniform(-180.0, 180.0, 6)) for _ in range(500)]
    for q in poses:
        assert all(abs(t) < cap for t, cap in zip(makers.gravity_nm(q), makers.GRAVITY_LIMITS_NM, strict=True))
    heavy = tuple((xyz, rpy, axis, 10 * mass, com) for xyz, rpy, axis, mass, com in makers.LINKS)
    monkeypatch.setattr(makers, "LINKS", heavy)
    capped = makers.gravity_nm((0.0, -90.0, 90.0, 0.0, 0.0, 0.0))
    assert abs(capped[1]) == makers.GRAVITY_LIMITS_NM[1] and abs(capped[2]) == makers.GRAVITY_LIMITS_NM[2]
    assert makers.gravity_nm((0.0, math.nan, 60.0, 0.0, 0.0, 0.0)) == (0.0,) * 6


## What a real Maker Arm held at 16 low poses (2026-11-24), each approached 2 deg from both sides so static friction
## cancels: MakerMods' measurements, which their fitted URDF (and so #makers.LINKS) was fitted to.
VENDOR_MEASURED = json.loads((pathlib.Path(__file__).parent / "data" / "makers_gravity_measured.json").read_text())


def test_the_gravity_torque_is_what_the_vendors_arm_held_at_low_poses() -> None:
    """Near rest the shoulder carries under a newton-metre, where the v1 URDF's lever (or any constant factor on it)
    gets the sign wrong and pushes the arm the wrong way. RMS per joint, N.m: shoulder lift, elbow, wrist flex."""
    residual = np.array(
        [
            np.array(case["tau_nm"][1:4]) - np.array(makers.gravity_nm(tuple(case["q_deg"][:6]))[1:4])
            for case in VENDOR_MEASURED["cases"]
        ]
    )
    rms = np.sqrt(np.mean(np.square(residual), axis=0))
    assert rms[0] < 0.2 and rms[1] < 0.25 and rms[2] < 0.2, rms


## What each motor of a real Maker Arm reported holding a pose with no feed-forward (the spring `kp` x sag carried
## the whole load), on one station's two arms on 2026-10-22, by debug_scripts/makers_gravity_check.py: the pose it
## settled at, degrees, and the torque, N.m, base to wrist roll.
MEASURED_LOADS_NM = (
    ((-1.75, -132.02, 109.31, 19.42, 2.49, -11.90), (0.01, 7.73, 4.89, 1.47, -0.08, 0.0)),
    ((-6.17, -116.50, 84.17, 16.19, -5.11, 0.87), (-0.02, 6.76, 4.40, 1.08, -0.15, 0.0)),
    ((-0.23, -104.90, 65.07, 22.56, -1.15, -2.98), (-0.02, 6.00, 4.46, 1.41, 0.05, -0.02)),
)


@pytest.mark.parametrize(("q_deg", "load_nm"), MEASURED_LOADS_NM, ids=["right_a", "left", "right_b"])
def test_the_gravity_torque_is_what_a_real_arm_held(q_deg: tuple[float, ...], load_nm: tuple[float, ...]) -> None:
    """makers.gravity_nm() against the load real arms reported at three raised poses, within 0.5 N.m (the spread
    between the two arms and the poses; a sign or frame slip is off by several). These poses are not the ones the
    vendor fitted to, so this checks the fit holds across the workspace."""
    assert makers.gravity_nm(q_deg) == pytest.approx(load_nm, abs=0.5)


def _sim_hold_sag_deg(pose_deg: tuple[float, ...], *, gravity: bool) -> list[float]:
    """Holds `pose_deg` for 2 s on the sim's Maker Arm under the motors' MIT law with the driver's gains (MuJoCo's
    actuators and gravity cancelling off, the jaws held shut), the feed-forward at makers.sim_gravity_nm() (what the
    sim's links weigh) refreshed at the 60 Hz tick or at 0, and returns each joint's sag, degrees.
    debug_scripts/makers_gravity_sim.py is the long form."""
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_path(str(_sim_makers_xml()))
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    model.body_gravcomp[:] = 0.0
    data = mujoco.MjData(model)
    joints = [model.joint(f"joint{i}") for i in range(1, 7)]
    jaws = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE]
    target = np.radians(pose_deg)
    for joint, q in zip(joints, target, strict=True):
        data.qpos[joint.qposadr[0]] = q
    every = round(1.0 / (makers.ARM.tick_hz * model.opt.timestep))
    feedforward = np.zeros(6)
    for step in range(round(2.0 / model.opt.timestep)):
        q = np.array([data.qpos[j.qposadr[0]] for j in joints])
        if gravity and step % every == 0:
            feedforward = np.array(makers.sim_gravity_nm(tuple(np.degrees(q))))
        for i, (joint, spec) in enumerate(zip(joints, makers.JOINTS, strict=True)):
            tmax = robstride.MOTOR_LIMITS[spec.model][2]
            torque = spec.kp * (target[i] - q[i]) - spec.kd * data.qvel[joint.dofadr[0]] + feedforward[i]
            data.qfrc_applied[joint.dofadr[0]] = float(np.clip(torque, -tmax, tmax))
        for jaw in jaws:
            dof = model.jnt_dofadr[jaw]
            data.qfrc_applied[dof] = -500.0 * data.qpos[model.jnt_qposadr[jaw]] - 10.0 * data.qvel[dof]
        mujoco.mj_step(model, data)
    return [math.degrees(t - data.qpos[j.qposadr[0]]) for t, j in zip(target, joints, strict=True)]


@pytest.mark.parametrize(
    "pose_deg", [(0.0, -60.0, 60.0, 0.0, 0.0, 0.0), (20.0, -80.0, 50.0, 30.0, -20.0, 40.0)], ids=["out", "reaching"]
)
def test_in_mujoco_the_gravity_torque_takes_the_sag_out_of_a_held_pose(pose_deg: tuple[float, ...]) -> None:
    """On the driver's own gains a held arm sags 1 to 2.5 degrees with no feed-forward, and settles on
    its target with the sim's own gravity torque (the v1 masses; a real arm's are makers.LINKS)."""
    without = _sim_hold_sag_deg(pose_deg, gravity=False)
    with_gravity = _sim_hold_sag_deg(pose_deg, gravity=True)
    assert max(abs(s) for s in without) > 1.0, without
    assert max(abs(s) for s in with_gravity) < 0.1, with_gravity


def test_open_names_a_motor_that_does_not_answer_and_closes_the_adapter() -> None:
    """The handshake is a state query per motor; a silent one fails the open with its name and the arm's, not
    just the adapter's, nothing energized."""
    rig = Rig(makers_fakes.FakeClock())
    del rig.factory.bus(CHANNEL).motors[4]

    with pytest.raises(errors.ArmError, match=r"^arm 'right' did not open: can_right: .*wrist_flex did not answer"):
        rig.chain.open()

    assert rig.bus.closed
    assert not any(motor.enabled for motor in rig.bus.motors.values())


def test_a_canable_opens_directly_unless_an_slcand_holds_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[dict[str, Any]] = []
    fake_can = pytypes.SimpleNamespace(
        interface=pytypes.SimpleNamespace(Bus=lambda **kwargs: opened.append(kwargs) or kwargs)
    )
    monkeypatch.setattr(robstride, "python_can", lambda: fake_can)
    proc, net, dev = tmp_path / "proc", tmp_path / "net", tmp_path / "dev"
    dev.mkdir()
    for name in ("ttyACM0", "ttyACM1", "ttyACM2"):
        (dev / name).write_text("")
    setup_fakes.net_link(net, "can1", up=True, operstate="unknown")
    setup_fakes.slcand(proc, 30, "-o", "-f", "-s8", str(dev / "ttyACM1"), "can1")
    setup_fakes.slcand(proc, 31, "-o", "-s8", str(dev / "ttyACM2"))
    monkeypatch.setattr(robstride, "PROC_DIR", proc)
    monkeypatch.setattr(robstride, "NET_DIR", net)
    monkeypatch.setattr(robstride, "SERIAL_DEVICE_PREFIX", f"{dev}/")

    robstride.open_can_bus(str(dev / "ttyACM0"))
    robstride.open_can_bus(str(dev / "ttyACM1"))
    robstride.open_can_bus("can_follower_l")
    assert opened == [
        {"channel": str(dev / "ttyACM0"), "interface": "slcan", "bitrate": robstride.BITRATE},
        {"channel": "can1", "interface": "socketcan"},
        {"channel": "can_follower_l", "interface": "socketcan"},
    ]
    setup_fakes.net_link(net, "can1", up=False)
    with pytest.raises(errors.ArmError, match=r"as CAN link can1, which is down: run sudo ip link set can1 up"):
        robstride.open_can_bus(str(dev / "ttyACM1"))
    with pytest.raises(errors.ArmError, match=r"under a link it did not name: stop that slcand \(sudo kill 31\)"):
        robstride.open_can_bus(str(dev / "ttyACM2"))


def test_a_canable_without_pyserial_says_to_install_it(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:

    class Missing(Exception):
        pass

    def refuse(**kwargs: Any) -> None:
        raise Missing("The serial module is not installed")

    fake_can = pytypes.SimpleNamespace(
        CanInterfaceNotImplementedError=Missing, interface=pytypes.SimpleNamespace(Bus=refuse)
    )
    monkeypatch.setattr(robstride, "python_can", lambda: fake_can)
    monkeypatch.setattr(robstride, "PROC_DIR", tmp_path / "proc")
    with pytest.raises(errors.ConfigError, match=r"needs pyserial .*pip install pyserial, then start dreamcli setup"):
        robstride.open_can_bus("/dev/serial/by-id/usb-Protofusion_Labs_CANable_AAA-if00")


# Safety checks at open


def test_a_joint_a_whole_turn_off_is_corrected_for_the_session() -> None:
    """A motor that reads 360 degrees off its pose after a power cycle is read and commanded through the offset."""
    rig = fake_rig(pose_deg={**POSE_DEG, 6: 354.0})

    reading = rig.chain.read()
    rig.tick(3)

    assert reading.q_deg[5] == pytest.approx(-6.0, abs=Q_STEP_DEG)
    assert rig.motor("wrist_roll").commands[-1] == pytest.approx(354.0, abs=Q_STEP_DEG)


def test_a_stale_zero_refuses_to_energize_and_to_command() -> None:
    """A joint outside its limits by more than the grace and not by a whole turn: the arm opens but never moves."""
    rig = Rig(makers_fakes.FakeClock(), pose_deg={**POSE_DEG, 2: 60.0})
    rig.chain.open()

    with pytest.raises(robstride.StaleZero, match="shoulder_lift at \\+60.0 deg"):
        rig.chain.enable()
    with pytest.raises(robstride.StaleZero):
        rig.chain.command([0.0, -20.0, 20.0, 0.0, 0.0, 0.0, -50.0])
    assert not any(motor.enabled for motor in rig.bus.motors.values())
    assert rig.motor("shoulder_lift").commands == []


def test_open_arm_refuses_a_stale_zero_and_leaves_the_adapter_closed() -> None:
    """open_arm() closes what it opened when the arm must not move."""
    factory = makers_fakes.FakeCanFactory()
    factory.bus(CHANNEL).motors[3].position_deg = -90.0

    with pytest.raises(robstride.StaleZero):
        motor_arm.open_arm(makers.ARM, config.ArmConfig(can_channel=CHANNEL), "right", opener=factory)

    assert factory.buses[CHANNEL].closed
    assert not any(motor.enabled for motor in factory.buses[CHANNEL].motors.values())


# The tick


def test_the_first_tick_holds_the_measured_pose() -> None:
    """Seeded from the arm's own pose: nothing jumps before a target arrives."""
    rig = fake_rig()
    rig.tick(3)

    for can_id, deg in POSE_DEG.items():
        assert rig.bus.motors[can_id].commands[-1] == pytest.approx(deg, abs=0.05), can_id


def test_a_new_target_eases_in_at_the_ramp_speed_then_tracks_at_the_cap() -> None:
    """30 deg/s (half a degree a tick) until synced, then 120 deg/s (two degrees a tick), never more."""
    rig = fake_rig()
    near = pose_target({**POSE_DEG, 1: POSE_DEG[1] + 6.0}, 40.0)
    rig.tick(4, target=near)
    pan = rig.motor("shoulder_pan").commands
    assert np.diff(pan[-3:]) == pytest.approx([SYNC_STEP_DEG] * 2, abs=2 * Q_STEP_DEG)

    rig.tick(40, target=near)
    assert rig.arm.stepper.synced
    far = pose_target({**POSE_DEG, 1: POSE_DEG[1] + 40.0}, 40.0)
    rig.tick(5, target=far)

    steps = np.diff(rig.motor("shoulder_pan").commands[-5:])
    assert steps == pytest.approx([MAX_STEP_DEG] * 4, abs=2 * Q_STEP_DEG)


def test_targets_are_clamped_to_the_soft_limits() -> None:
    """A target past a joint's limit stops at the limit; the gripper stops its margin short of its open end."""
    rig = fake_rig()
    beyond = pose_target({**POSE_DEG, 2: 30.0, 4: 150.0}, 200.0)
    rig.tick(400, target=beyond)

    assert max(rig.motor("shoulder_lift").commands) == pytest.approx(-3.2, abs=Q_STEP_DEG)
    assert max(rig.motor("wrist_flex").commands) == pytest.approx(104.0, abs=Q_STEP_DEG)
    assert min(rig.motor("gripper").commands) == pytest.approx(STROKE.to_deg(OPEN_GOAL_MM), abs=Q_STEP_DEG)


def test_no_gripper_goal_comes_within_its_margin_of_the_open_end() -> None:
    rig = fake_rig(pose_deg={**POSE_DEG, 7: GRIPPER_DEG[0]})
    sent = len(rig.motor("gripper").commands)
    rig.tick()
    for _ in range(120):
        rig.arm.write(np.zeros(6), home.HOME_GRIPPER)
        rig.tick()
    rig.arm.request_rest()
    while not rig.arm.rested.is_set():
        rig.tick()

    open_goal_deg = STROKE.to_deg(OPEN_GOAL_MM)
    assert open_goal_deg > GRIPPER_DEG[0] + 2.0
    assert min(rig.motor("gripper").commands[sent:]) == pytest.approx(open_goal_deg, abs=Q_STEP_DEG)
    assert rig.arm.rest_result == (True, "at rest")


def test_a_target_that_goes_stale_rearms_the_ramp() -> None:
    """No target for #TARGET_STALE_S: the arm holds, and the next target eases in at the ramp speed again."""
    rig = fake_rig()
    rig.tick(60, target=pose_target(POSE_DEG, 40.0))
    assert rig.arm.stepper.synced

    rig.tick(int(motor_arm.TARGET_STALE_S * makers.ARM.tick_hz) + 5)
    held = rig.motor("shoulder_pan").commands[-1]
    assert not rig.arm.stepper.synced
    rig.tick(3, target=pose_target({**POSE_DEG, 1: 40.0}, 40.0))

    pan = rig.motor("shoulder_pan").commands
    assert pan[-3] == pytest.approx(held + SYNC_STEP_DEG, abs=2 * Q_STEP_DEG)
    assert np.diff(pan[-3:]) == pytest.approx([SYNC_STEP_DEG] * 2, abs=2 * Q_STEP_DEG)


def test_published_gripper_is_the_stroke_and_the_loop_shape_is_its_fraction() -> None:
    """The thread publishes the stroke in mm (80 open); its driver side hands the loop that over 80."""
    rig = fake_rig()
    rig.tick(2)
    q, velocity = rig.arm.latest()
    expected_mm = STROKE.to_mm(POSE_DEG[7])

    assert q.dtype == np.float32 and velocity.shape == (6,)
    assert float(q[6]) == pytest.approx(expected_mm, abs=0.05)
    reading = rig.arm.read()
    assert reading.gripper == pytest.approx(expected_mm / makers.GRIPPER_MAX_MM, abs=1e-3)
    np.testing.assert_allclose(reading.positions_rad, np.radians([POSE_DEG[i] for i in range(1, 7)]), atol=1e-3)
    assert STROKE.to_deg(makers.GRIPPER_MAX_MM) == GRIPPER_DEG[0]
    assert STROKE.to_deg(0.0) == GRIPPER_DEG[1]


# The gripper's hold


@pytest.mark.parametrize("hold_torque_nm", [makers_hold.DEFAULT_HOLD_TORQUE_NM, None])
def test_closing_on_an_object_is_held_at_the_hold_torque(hold_torque_nm: float | None) -> None:
    """With the hold the gripper squeezes an object at about its torque; without it, at the full position gain."""
    rig = fake_rig(hold_torque_nm=hold_torque_nm)
    rig.motor("gripper").obstacle_deg = -30.0
    closed = pose_target(POSE_DEG, 0.0)

    rig.tick(240, target=closed)

    squeeze = rig.motor("gripper").torque_nm
    if hold_torque_nm is None:
        assert squeeze == pytest.approx(20.0 * math.radians(27.5), rel=0.02)
    else:
        assert rig.chain._hold is not None and rig.chain._hold.holding
        assert squeeze == pytest.approx(hold_torque_nm, abs=0.05)
        rig.tick(120, target=pose_target(POSE_DEG, makers.GRIPPER_MAX_MM))
        assert not rig.chain._hold.holding
        assert rig.motor("gripper").commands[-1] == pytest.approx(STROKE.to_deg(OPEN_GOAL_MM), abs=Q_STEP_DEG)


# Silence and faults


def test_an_arm_that_stops_answering_is_latched_down() -> None:
    """Every reply missed for #ARM_SILENT_S: the thread latches a fault and publishes nothing more."""
    rig = fake_rig()
    rig.tick(3)
    published = rig.arm.latest()[0].copy()
    rig.bus.drop_every = 1

    rig.tick(40)

    assert "no motor has answered" in rig.arm.fault
    np.testing.assert_array_equal(rig.arm.latest()[0], published)


def test_one_silent_motor_is_named_and_raises_the_arms_alarm_without_latching_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rig = fake_rig()
    rig.tick(2)
    motor = rig.bus.motors[rig.chain.bus.motors["wrist_yaw"].can_id]

    with caplog.at_level(logging.WARNING, logger="robots.robstride"):
        del rig.bus.motors[motor.can_id]
        rig.tick(int(robstride.JOINT_SILENT_S * makers.ARM.tick_hz) + 10)

    assert not rig.arm.fault
    assert any("wrist_yaw has not answered" in record.getMessage() for record in caplog.records)
    alarm = rig.arm.alarm()
    assert alarm is not None and alarm.startswith("wrist_yaw has not answered for 1.")
    assert alarm.endswith(
        "so the run stops and the arm parks, which cannot drive that motor: support the arm at the wrist_yaw joint "
        "while it parks, then check that motor before the next run"
    ), alarm
    rig.bus.motors[motor.can_id] = motor
    rig.tick(2)
    assert rig.arm.alarm() is None


def test_a_motor_fault_holds_the_arm_and_the_thread_keeps_ticking(caplog: pytest.LogCaptureFixture) -> None:
    """A fault word from one motor is logged once and the tick goes on; a cleared fault resumes the arm."""
    rig = Rig(makers_fakes.RealClock()).open()
    rig.arm.start()
    try:
        wait_for(rig.arm.first_pose.is_set, "the first pose")
        with caplog.at_level(logging.INFO, logger="robots.motor_arm"):
            rig.motor("gripper").fault_word = 0x08
            wait_for(lambda: "motor fault, holding" in caplog.text, "the fault line")
            time.sleep(0.1)
            assert rig.arm.is_alive()
            rig.motor("gripper").fault_word = 0
            wait_for(lambda: "ticking again" in caplog.text, "the recovery line")
        assert caplog.text.count("motor fault, holding") == 1
        assert rig.arm.is_alive()
    finally:
        rig.arm.stop()


def test_a_fault_that_does_not_clear_leaves_no_fresh_pose_and_a_read_is_refused() -> None:
    rig = Rig(makers_fakes.RealClock()).open()
    rig.arm.start()

    def fresh() -> bool:
        try:
            rig.arm.latest()
        except errors.ArmError:
            return False
        return True

    try:
        wait_for(rig.arm.first_pose.is_set, "the first pose")
        rig.motor("gripper").fault_word = 0x08
        time.sleep(motor_arm.POSE_STALE_S + 0.3)
        with pytest.raises(errors.ArmError, match=r"arm 'right' has published no fresh pose for 1\.\d s \(.*fault"):
            rig.arm.latest()
        assert rig.arm.is_alive()
        rig.motor("gripper").fault_word = 0
        wait_for(fresh, "a fresh pose")
    finally:
        rig.arm.stop()


# The station's arm


def open_follower(clock: Any, pose_deg: dict[int, float] | None = None) -> tuple[followers.FollowerArm, Rig]:
    """A FollowerArm over a Makers Arm whose thread runs on `clock`."""
    rig = Rig(clock, pose_deg=pose_deg).open()
    rig.arm.start()
    wait_for(rig.arm.first_pose.is_set, "the first pose")
    return followers.FollowerArm("right", rig.arm, home_rad=np.zeros(6)), rig


def test_the_follower_arm_reads_and_writes_a_makers_arm() -> None:
    """The loop's wrapper drives the Makers Arm unchanged: radians and a `[0, 1]` gripper both ways."""
    arm, rig = open_follower(makers_fakes.RealClock())
    try:
        state = arm.read()
        assert state.gripper == pytest.approx(STROKE.to_mm(-50.0) / 80.0, abs=1e-3)
        target = np.radians([POSE_DEG[i] for i in range(1, 7)]) + np.array([0.05, 0.0, 0.0, 0.0, 0.0, -0.05])
        arm.write(types.ArmCommand(positions_rad=target, gripper=0.75))

        def there() -> bool:
            reading = arm.read()
            return bool(np.allclose(reading.positions_rad, target, atol=1e-3)) and abs(reading.gripper - 0.75) < 1e-3

        wait_for(there, "the arm at the target")
        assert rig.motor("gripper").position_deg == pytest.approx(STROKE.to_deg(60.0), abs=Q_STEP_DEG)
        assert arm.is_alive()
    finally:
        arm.close()
    assert not arm.is_alive()
    assert all(motor.enabled for motor in rig.bus.motors.values()), "close() must leave the motors holding"


def test_torque_off_returns_to_rest_then_switches_every_motor_off() -> None:
    """The arm has no brakes: torque off parks it at rest (joints at zero, gripper open) first, then disables."""
    arm, rig = open_follower(makers_fakes.FakeClock())

    arm.torque_off()

    assert rig.arm.rest_result == (True, "at rest")
    assert not rig.arm.is_alive()
    assert not any(motor.enabled for motor in rig.bus.motors.values())
    assert rig.bus.closed
    for name in JOINT_NAMES:
        assert abs(rig.motor(name).position_deg) <= math.degrees(motor_arm.REST_TOL_RAD), name
    gripper_mm = STROKE.to_mm(rig.motor("gripper").position_deg)
    assert gripper_mm >= OPEN_GOAL_MM - motor_arm.REST_TOL_MM
    assert not arm.is_alive()


def test_torque_off_on_a_latched_arm_leaves_it_holding_and_says_so() -> None:
    arm, rig = open_follower(makers_fakes.FakeClock())
    rig.arm.fault = "test: latched"
    assert not arm.is_alive()
    names = [*JOINT_NAMES, "gripper"]
    rig.arm.stop()
    before = {name: rig.motor(name).position_deg for name in names}

    with pytest.raises(
        errors.ArmError,
        match=r"^arm 'right' stopped answering while it held \(test: latched\); it still holds under power so it does "
        r"not drop: support it, then switch its power off$",
    ):
        arm.torque_off()

    assert rig.arm.rest_result is None
    assert {name: rig.motor(name).position_deg for name in names} == before
    assert all(motor.enabled for motor in rig.bus.motors.values())
    assert rig.bus.closed


def test_a_command_that_is_not_six_joints_is_refused() -> None:
    """The arm takes six joints and a gripper only."""
    rig = fake_rig()
    arm = followers.FollowerArm("right", rig.arm, home_rad=np.zeros(6))
    with pytest.raises(errors.ArmError, match="expected \\(6,\\)"):
        arm.write(types.ArmCommand(positions_rad=np.zeros(7), gripper=0.5))


@pytest.mark.parametrize("fault", ["open", "send"])
def test_an_adapter_that_fails_at_open_names_the_arms_adapter_and_what_to_do(
    fault: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    rig = Rig(makers_fakes.FakeClock())
    if fault == "open":
        rig.factory.fail_opens.add(CHANNEL)
        error = "CanInitializationError: could not open can_right"
    else:

        def dead(self: Any, message: Any, timeout: float | None = None) -> None:
            raise can.CanOperationError("Could not write to serial device")

        monkeypatch.setattr(makers_fakes.FakeCanBus, "send", dead)
        error = "CanOperationError: Could not write to serial device"
    with pytest.raises(errors.ArmError) as failed:
        rig.chain.open()
    assert str(failed.value) == (
        f"the right arm's CAN adapter can_right failed ({error}): unplug the adapter and plug it back in, or switch "
        "the arm's power off and on, then try again (on a station, press Reset)"
    )
    assert not rig.chain.bus.is_open
