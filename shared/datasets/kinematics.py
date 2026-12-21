"""Forward kinematics from a body's URDF: each arm's grasp pose, computed from its joint values.

A body whose config names its URDF (`embodiments.Urdf`) says which URDF joint each arm value drives, which values turn
their joint the other way, and where each arm's grasp point sits on a link of the file. chain() reads one arm's chain
out of the file: from the arm's base (the parent link of the highest joint its values drive, in whatever order the
values come) down to the link its grasp point is on, every joint between them either driven by one of the arm's values
or `fixed`. grasp_poses() runs it over rows of joint values and answers the grasp pose in the arm's own base frame as
the end-effector contract has it
(`embodiments.EEF_PARTS`): the position in metres, and the orientation of the tool frame (the grasp link's frame
turned by the grasp point's `rpy`) as the first two columns of its rotation matrix, `[R00, R10, R20, R01, R11, R21]`.
body_chains() reads every arm of a body at once, and derived_slots() fills a plan's derived slots
(`embodiments.Slot.derived`) from the rows of the arms' parts, which `conversion.to_trained()` then takes.

URDF's conventions, as the spec has them: a joint's `origin` places its child in its parent's frame, `rpy` as
R = Rz(yaw) Ry(pitch) Rx(roll); a `revolute` or `continuous` joint then turns about its `axis` (in the child's frame,
default `1 0 0`) by its value in radians, a `prismatic` one slides along it by its value in metres. A value listed as
reversed is negated before it drives its joint. The arm's values must be in the URDF's units, which the New robot page
checks by eye when it replays an episode on the model. A `mimic` joint, a `floating` or `planar` joint, or a movable
joint between the base and the grasp link that no value drives names a chain this module cannot compute, and is
refused with a line naming it.

Standard library and numpy only: processing converts every episode with it, in an image that carries neither dream
nor dream's IK.
"""

import dataclasses
import xml.etree.ElementTree as ET
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

from shared.datasets import embodiments

## Every array here: float64 rows.
Floats = npt.NDArray[np.float64]

## The joint types that move by a value: turned about their axis, or slid along it.
TURNING: tuple[str, ...] = ("revolute", "continuous")
SLIDING: tuple[str, ...] = ("prismatic",)


class ChainError(ValueError):
    """A URDF and a mapping whose arm chain cannot be computed; `str(error)` is the one line naming why."""


@dataclasses.dataclass(frozen=True)
class Step:
    """One joint of an arm's chain, base to tip.

    Attributes:
    - joint: The URDF joint's name.
    - origin: `(4, 4)` the joint's `origin`, its child's frame in its parent's at a value of 0.
    - kind: `fixed`, or one of #TURNING and #SLIDING.
    - axis: `(3,)` the unit axis it turns about or slides along, in the child's frame; zeros for `fixed`.
    - value: Which of the arm's values drives it (its place in the part, counted from 0); None for `fixed`.
    - sign: -1.0 when that value is reversed (`embodiments.Urdf.reversed`), else 1.0.
    """

    joint: str
    origin: Floats
    kind: str
    axis: Floats
    value: int | None
    sign: float


@dataclasses.dataclass(frozen=True)
class Chain:
    """One arm's chain from its base link to its tool frame.

    Attributes:
    - base: The base link, whose frame the poses are in.
    - steps: Every joint between the base and the grasp link, base to tip.
    - tool: `(4, 4)` the tool frame in the grasp link's frame: the grasp point's `xyz` and `rpy`.
    - width: How many values the arm's part holds.
    """

    base: str
    steps: tuple[Step, ...]
    tool: Floats
    width: int


def chain(urdf: str, joints: Sequence[str], reversed_values: Sequence[int], grasp: embodiments.Grasp) -> Chain:
    """One arm's #Chain, read out of its URDF.

    @param urdf The URDF file's text.
    @param joints The URDF joint each of the arm's values drives, in value order (`embodiments.Urdf.joints`).
    @param reversed_values Which of those values turn their joint the other way, counted from 0.
    @param grasp The arm's grasp point (`embodiments.Urdf.grasp`).
    @return The chain.
    @throws ChainError When the file is not XML with a `<robot>` root; a joint the arm names or one on the chain is
        missing a parent, a child or a well-formed `origin` or `axis`; the grasp link is below no joint the arm
        names; a joint the arm names is not between the arm's base (the parent of the highest of them) and the grasp
        link; or a joint between them moves and no value drives it, mimics
        another, or is `floating` or `planar`.
    """
    try:
        root = ET.fromstring(urdf)
    except ET.ParseError as error:
        raise ChainError(f"the URDF is not XML: {error}") from None
    if root.tag != "robot":
        raise ChainError("the URDF's root element is not <robot>")
    by_child: dict[str, ET.Element] = {}
    by_name: dict[str, ET.Element] = {}
    for element in root.findall("joint"):
        by_name[element.get("name", "")] = element
        by_child[_link(element, "child")] = element
    if not joints:
        raise ChainError("the arm names no joint")
    for name in joints:
        if name not in by_name:
            raise ChainError(f"the URDF has no joint {name!r}")
    # Every joint from the grasp link up to the file's root, nearest first. The arm's base is the parent of the
    # highest joint it names, whatever order its values come in (a ROS /joint_states order is alphabetical).
    path: list[ET.Element] = []
    link = grasp.link
    while link in by_child:
        path.append(by_child[link])
        link = _link(by_child[link], "parent")
        if len(path) > len(by_child):
            raise ChainError("the URDF's joints form a loop")
    named = set(joints)
    top = max((place for place, element in enumerate(path) if element.get("name", "") in named), default=None)
    if top is None:
        raise ChainError(f"the grasp link {grasp.link!r} is not below any joint the arm names")
    base = _link(path[top], "parent")
    walk = path[: top + 1]
    places = {name: place for place, name in enumerate(joints)}
    steps = tuple(_step(element, places, set(reversed_values)) for element in reversed(walk))
    on_chain = {step.joint for step in steps}
    for name in joints:
        if name not in on_chain:
            raise ChainError(
                f"joint {name!r} is not between the arm's base {base!r} and its grasp link {grasp.link!r}"
            )
    return Chain(base=base, steps=steps, tool=_transform(grasp.xyz, grasp.rpy), width=len(joints))


def grasp_poses(arm: Chain, values: Floats) -> tuple[Floats, Floats]:
    """The arm's grasp pose at every row of its joint values, in its base frame.

    @param arm The arm's #Chain.
    @param values `(rows, arm width)` the arm's joint values, as recorded.
    @return `(rows, 3)` the grasp point in metres, and `(rows, 6)` the tool frame's rotation as the first two columns
        of its matrix, `[R00, R10, R20, R01, R11, R21]`.
    """
    values = np.asarray(values, dtype=np.float64)
    assert values.ndim == 2 and values.shape[1] == arm.width  # the plan reads the arm's part at its width
    pose = np.broadcast_to(np.eye(4), (len(values), 4, 4)).copy()  # (rows, 4, 4)
    for step in arm.steps:
        pose = pose @ step.origin
        if step.value is None:
            continue
        amount = step.sign * values[:, step.value]  # (rows,)
        move = np.broadcast_to(np.eye(4), (len(values), 4, 4)).copy()
        if step.kind in TURNING:
            move[:, :3, :3] = _turn(step.axis, amount)
        else:
            move[:, :3, 3] = amount[:, None] * step.axis
        pose = pose @ move
    pose = pose @ arm.tool
    rotation = pose[:, :3, :3]
    return pose[:, :3, 3].copy(), np.concatenate([rotation[:, :, 0], rotation[:, :, 1]], axis=1)


def body_chains(body: embodiments.Embodiment, urdf: str) -> dict[str, Chain]:
    """Each arm of a body to its #Chain, by side, read out of the body's URDF.

    @param body The parsed embodiment; it must have `parts` and `urdf`.
    @param urdf The URDF file's text, whose SHA-256 the config names (the data service checked it at registration).
    @return `left` and `right` (or `single`) to the chain of that arm's state part.
    @throws ChainError When an arm's chain cannot be computed (chain()), with the arm's part named.
    """
    assert body.parts is not None and body.urdf is not None  # only a body with a URDF has derived slots
    out: dict[str, Chain] = {}
    for part, answer in body.parts["state"].items():
        if answer.kind != "arm" or answer.side is None:
            continue
        try:
            out[answer.side] = chain(
                urdf, body.urdf.joints[part], body.urdf.reversed.get(part, ()), body.urdf.grasp[answer.side]
            )
        except ChainError as error:
            raise ChainError(f"state part {part!r}: {error}") from None
    return out


def derived_slots(
    body: embodiments.Embodiment, vector: str, chains: dict[str, Chain], parts: dict[str, Floats]
) -> dict[str, Floats]:
    """Each derived slot of one vector of a body's plan to its rows: the grasp pose of the arm whose part it reads.

    @param body The parsed embodiment; it must have a plan.
    @param vector `state` or `action`.
    @param chains Each side to its arm's chain (body_chains()).
    @param parts Each arm part of `vector` to its rows, `(rows, arm width)`, as targets in an action.
    @return Each derived slot's name to its rows: `(rows, 3)` for `<side>_eef_xyz`, `(rows, 6)` for `<side>_eef_rot6`.
    """
    assert body.plan is not None and body.parts is not None
    out: dict[str, Floats] = {}
    for slot in body.plan.state if vector == "state" else body.plan.action:
        if not slot.derived:
            continue
        side = body.parts[vector][slot.part].side
        assert side is not None  # a derived slot follows an arm part, which has a side
        xyz, rot6 = grasp_poses(chains[side], parts[slot.part])
        out[slot.name] = xyz if slot.width == 3 else rot6
    return out


def _step(element: ET.Element, places: dict[str, int], flipped: set[int]) -> Step:
    """One joint on the chain as a #Step, or the line saying why the chain cannot be computed through it."""
    name = element.get("name", "")
    kind = element.get("type", "")
    origin = element.find("origin")
    xyz = _numbers(origin, "xyz", name) if origin is not None else (0.0, 0.0, 0.0)
    rpy = _numbers(origin, "rpy", name) if origin is not None else (0.0, 0.0, 0.0)
    transform = _transform(xyz, rpy)
    if element.find("mimic") is not None:
        raise ChainError(f"joint {name!r} mimics another joint, which the poses are not computed through yet")
    if kind == "fixed":
        if name in places:
            raise ChainError(f"joint {name!r} is fixed, so no value can drive it")
        return Step(joint=name, origin=transform, kind=kind, axis=np.zeros(3), value=None, sign=1.0)
    if kind not in TURNING + SLIDING:
        raise ChainError(f"joint {name!r} is {kind or 'of no type'}, which the poses are not computed through")
    if name not in places:
        raise ChainError(f"joint {name!r} moves between the arm's base and its grasp link, and no value drives it")
    found = element.find("axis")
    axis = np.array(_numbers(found, "xyz", name) if found is not None else (1.0, 0.0, 0.0))
    norm = float(np.linalg.norm(axis))
    if not norm > 1e-9:
        raise ChainError(f"joint {name!r} has an axis of length zero")
    place = places[name]
    return Step(
        joint=name,
        origin=transform,
        kind=kind,
        axis=axis / norm,
        value=place,
        sign=-1.0 if place in flipped else 1.0,
    )


def _link(element: ET.Element, end: str) -> str:
    """The link a joint's `parent` or `child` names, or the line saying it names none."""
    found = element.find(end)
    if found is None or not found.get("link"):
        raise ChainError(f"joint {element.get('name', '')!r} names no {end} link")
    return found.get("link", "")


def _numbers(element: ET.Element, key: str, joint: str) -> tuple[float, float, float]:
    """Three numbers of an attribute (`origin`'s `xyz` or `rpy`, `axis`'s `xyz`); zeros when it is absent."""
    text = element.get(key)
    if text is None:
        return (0.0, 0.0, 0.0)
    try:
        x, y, z = (float(word) for word in text.split())
    except ValueError:
        raise ChainError(f"joint {joint!r}: {key}={text!r} is not three numbers") from None
    return (x, y, z)


def _transform(xyz: Sequence[float], rpy: Sequence[float]) -> Floats:
    """`(4, 4)` a URDF `origin`: R = Rz(yaw) Ry(pitch) Rx(roll), then the translation."""
    roll, pitch, yaw = rpy
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    out = np.eye(4)
    out[:3, :3] = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    out[:3, 3] = xyz
    return out


def _turn(axis: Floats, angle: Floats) -> Floats:
    """`(rows, 3, 3)` the turn by each angle about one unit axis (Rodrigues)."""
    x, y, z = axis
    k = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])  # (3, 3) the cross-product matrix of the axis
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]  # (rows, 1, 1)
    turns: Floats = np.eye(3) + s * k + (1.0 - c) * (k @ k)
    return turns
