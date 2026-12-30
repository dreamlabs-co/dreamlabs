"""Robot arm models by name: each arm's URDF chain and the joints its values drive, for forward kinematics.

A body registered without a URDF (a joints-only fine-tune) still has an arm a manufacturer publishes the kinematics
of. A name here gives `kinematics.chain()` what a body's URDF would: the arm's URDF text, the joint each of its
values drives in the order a robot's joint wire sends them, and the link a grasp point is given on, the
manufacturer's tool flange. The grasp point itself (the tool's offset from that flange) and the gripper's range are
the body's, not the arm's, and are given where the arm is used.

grasp_point() is the arm's forward kinematics to a grasp point in plain Python, for a process that carries no numpy
(the gateway, decision D-15): the same chain `shared.datasets.kinematics` reads out of the same URDF (from the parent
of the highest joint the arm names down to the grasp link), whose numpy version its tests hold it to.

Each URDF is kinematics only (no meshes, inertias or limits beyond what the chain reads) and is cut from the
manufacturer's description, so the frame `kinematics.grasp_poses()` answers in is the one the robot's own controller
reports poses in: for a Universal Robots arm, its `base` frame, which is `base_link` turned half a turn about z.

Standard library only.
"""

import dataclasses
import functools
import math
import xml.etree.ElementTree as ET
from collections.abc import Sequence

## A 3x3 rotation and a translation: a rigid transform.
_Pose = tuple[tuple[tuple[float, float, float], ...], tuple[float, float, float]]


@dataclasses.dataclass(frozen=True)
class Robot:
    """One arm model.

    Attributes:
    - urdf: The URDF text, from the arm's base down to its flange link.
    - joints: The URDF joint each of the arm's values drives, in the order its joint wire sends them.
    - flange: The link a grasp point is given on: the tool flange, whose frame the manufacturer's tool offset is in.
    """

    urdf: str
    joints: tuple[str, ...]
    flange: str


## Universal Robots UR5e, from Universal Robots' `ur_description` (the UR5e's published kinematics): `base_link`, the
## chain's base `base_link_inertia` (half a turn about z, the controller's `base` frame), six revolute joints in the
## controller's order, and `tool0`, the flange frame the controller's TCP offset is given in (z out of the flange).
_UR5E_URDF = """<?xml version="1.0"?>
<robot name="ur5e">
  <link name="base_link"/>
  <link name="base_link_inertia"/>
  <link name="shoulder_link"/>
  <link name="upper_arm_link"/>
  <link name="forearm_link"/>
  <link name="wrist_1_link"/>
  <link name="wrist_2_link"/>
  <link name="wrist_3_link"/>
  <link name="flange"/>
  <link name="tool0"/>
  <joint name="base_link-base_link_inertia" type="fixed">
    <parent link="base_link"/>
    <child link="base_link_inertia"/>
    <origin xyz="0 0 0" rpy="0 0 3.141592653589793"/>
  </joint>
  <joint name="shoulder_pan_joint" type="revolute">
    <parent link="base_link_inertia"/>
    <child link="shoulder_link"/>
    <origin xyz="0 0 0.1625" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="shoulder_lift_joint" type="revolute">
    <parent link="shoulder_link"/>
    <child link="upper_arm_link"/>
    <origin xyz="0 0 0" rpy="1.570796327 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="elbow_joint" type="revolute">
    <parent link="upper_arm_link"/>
    <child link="forearm_link"/>
    <origin xyz="-0.425 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="wrist_1_joint" type="revolute">
    <parent link="forearm_link"/>
    <child link="wrist_1_link"/>
    <origin xyz="-0.3922 0 0.1333" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="wrist_2_joint" type="revolute">
    <parent link="wrist_1_link"/>
    <child link="wrist_2_link"/>
    <origin xyz="0 -0.0997 -2.044881182297852e-11" rpy="1.570796327 0 0"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="wrist_3_joint" type="revolute">
    <parent link="wrist_2_link"/>
    <child link="wrist_3_link"/>
    <origin xyz="0 0.0996 -2.042830148012698e-11" rpy="1.570796326589793 3.141592653589793 3.141592653589793"/>
    <axis xyz="0 0 1"/>
  </joint>
  <joint name="wrist_3-flange" type="fixed">
    <parent link="wrist_3_link"/>
    <child link="flange"/>
    <origin xyz="0 0 0" rpy="0 -1.5707963267948966 -1.5707963267948966"/>
  </joint>
  <joint name="flange-tool0" type="fixed">
    <parent link="flange"/>
    <child link="tool0"/>
    <origin xyz="0 0 0" rpy="1.5707963267948966 0 1.5707963267948966"/>
  </joint>
</robot>
"""

## Every arm model by the name a setting gives it (`DREAMAPI_STEERING_RELEASE_BODY`).
ROBOTS: dict[str, Robot] = {
    "ur5e": Robot(
        urdf=_UR5E_URDF,
        joints=(
            "shoulder_pan_joint",
            "shoulder_lift_joint",
            "elbow_joint",
            "wrist_1_joint",
            "wrist_2_joint",
            "wrist_3_joint",
        ),
        flange="tool0",
    ),
}


def _rotation(rpy: Sequence[float]) -> tuple[tuple[float, float, float], ...]:
    """The rotation of a URDF `rpy`: about x by roll, then y by pitch, then z by yaw, in the parent's frame."""
    (cr, sr), (cp, sp), (cy, sy) = ((math.cos(a), math.sin(a)) for a in rpy)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def _about(axis: Sequence[float], angle: float) -> tuple[tuple[float, float, float], ...]:
    """The rotation by `angle` about the unit `axis` (Rodrigues)."""
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    k = 1 - c
    return (
        (c + x * x * k, x * y * k - z * s, x * z * k + y * s),
        (y * x * k + z * s, c + y * y * k, y * z * k - x * s),
        (z * x * k - y * s, z * y * k + x * s, c + z * z * k),
    )


def _then(pose: _Pose, rotation: tuple[tuple[float, float, float], ...], offset: Sequence[float]) -> _Pose:
    """`pose` followed by a move of `offset` and a turn of `rotation`, both in `pose`'s own frame."""
    r, t = pose
    moved = tuple(t[i] + sum(r[i][j] * offset[j] for j in range(3)) for i in range(3))
    turned = tuple(tuple(sum(r[i][k] * rotation[k][j] for k in range(3)) for j in range(3)) for i in range(3))
    return turned, (moved[0], moved[1], moved[2])


def _numbers(text: str | None, default: str) -> tuple[float, float, float]:
    a, b, c = (float(v) for v in (text or default).split())
    return a, b, c


@functools.lru_cache(maxsize=None)
def _steps(
    name: str,
) -> tuple[tuple[tuple[float, float, float], tuple[float, float, float], tuple[float, float, float], int | None], ...]:
    """The arm's chain from its base to its flange, base first: each joint's origin `xyz` and `rpy`, its unit axis,
    and the place of the value that turns it, `None` for a fixed joint."""
    robot = ROBOTS[name]
    by_child = {j.find("child").get("link"): j for j in ET.fromstring(robot.urdf).findall("joint")}  # type: ignore[union-attr]
    path, link = [], robot.flange
    while link in by_child:
        path.append(by_child[link])
        link = by_child[link].find("parent").get("link")  # type: ignore[union-attr]
    top = max(place for place, joint in enumerate(path) if joint.get("name") in robot.joints)
    steps = []
    for joint in reversed(path[: top + 1]):
        origin, axis = joint.find("origin"), joint.find("axis")
        xyz = _numbers(origin.get("xyz") if origin is not None else None, "0 0 0")
        rpy = _numbers(origin.get("rpy") if origin is not None else None, "0 0 0")
        unit = _numbers(axis.get("xyz") if axis is not None else None, "1 0 0")
        norm = math.sqrt(sum(v * v for v in unit))
        moving = joint.get("type") in ("revolute", "continuous")
        place = robot.joints.index(joint.get("name", "")) if moving else None
        steps.append((xyz, rpy, (unit[0] / norm, unit[1] / norm, unit[2] / norm), place))
    return tuple(steps)


def grasp_point(name: str, values: Sequence[float], grasp: Sequence[float]) -> tuple[float, float, float]:
    """The grasp point of the arm model `name` at its joint `values`, in metres in the arm's base frame.

    The base frame is the parent of the arm's highest joint; the point is forward kinematics through its URDF to its
    flange, then `grasp`, metres in the flange's frame.

    @param name A key of #ROBOTS.
    @param values The arm's joint values in radians, in the order of `ROBOTS[name].joints`.
    @param grasp The grasp point in the flange's frame.
    @return The grasp point.
    """
    identity = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    pose: _Pose = (identity, (0.0, 0.0, 0.0))
    for xyz, rpy, axis, place in _steps(name):
        pose = _then(pose, _rotation(rpy), xyz)
        if place is not None:
            pose = _then(pose, _about(axis, values[place]), (0.0, 0.0, 0.0))
    point = _then(pose, identity, grasp)[1]
    return point
