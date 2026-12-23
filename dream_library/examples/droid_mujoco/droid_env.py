"""Self-contained Franka Panda (7-DoF) + Robotiq 2F-85 Droid tabletop MuJoCo scene.

Kinematic chain matches `assets/franka_droid.urdf` + `assets/franka_droid.json` (`0.0 mm` / `0.0 deg` FK delta):
- Base `panda_link0` at tabletop `(0, 0, 0)` (`+x` forward, `+y` left, `+z` up; table top at `z = 0.0`).
- Flange `panda_hand` rotated `180 deg` about `+z` from `panda_link8`: DROID's Robotiq mount (jaw line along the
  flange y, wrist camera on the flange -x side), as Dream-1's DROID training data has it.
- Closed Robotiq 2F-85 fingertip midpoint (`tcp_site`) at `[0.0, 0.0, 0.165]` m in `panda_hand`.
- Droid driver convention: `droid_gripper_0_1 = 0.0` fully open (`85 mm`), `1.0` fully closed (`0 mm`),
  with optional Droid `0.5` binary snap to verify `[0.22, 0.32]` pre-grasp hysteresis.
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
YAM_ASSETS = Path(__file__).resolve().parents[1] / "yam_mujoco" / "assets"
MESHES = ASSETS / "meshes"  # Menagerie Panda + Robotiq 2F-85 visuals (meshes/LICENSE); physics stays on the primitives
PANDA_COLOURS = {
    "white": "1 1 1 1",
    "off_white": ".90 .92 .93 1",
    "black": ".25 .25 .25 1",
    "green": "0 1 0 1",
    "light_blue": ".04 .54 .78 1",
}
ROBOTIQ_BASE_Z = 0.0117  # 2F-85 `base` frame in panda_hand: its closed pads land on tcp_site (z = 0.165)
ROBOTIQ_LINKS = ("driver", "coupler", "spring_link", "follower", "pad", "silicone_pad")
# DROID's reset pose (droid/robot_env.py): every DROID episode starts here
FRANKA_REST_RAD = np.array([0.0, -math.pi / 5, 0.0, -4 * math.pi / 5, 0.0, 3 * math.pi / 5, 0.0], dtype=np.float64)
JOINT_LIMITS = np.array(
    [
        [-2.8973, 2.8973],
        [-1.7628, 1.7628],
        [-2.8973, 2.8973],
        [-3.0718, -0.0698],
        [-2.8973, 2.8973],
        [-0.0175, 3.7525],
        [-2.8973, 2.8973],
    ],
    dtype=np.float64,
)
MAX_FINGER_SLIDE_M = 0.0425  # 42.5 mm per side -> 85 mm Robotiq 2F-85 opening
SQUEEZE_OVERTRAVEL_M = 0.005  # 5 mm per side (-10 mm total opening) squeeze over-travel on close
SQUEEZE_RAMP_START = 0.85  # apply squeeze over-travel only above 85% closure so mid-range openings stay unbiased


def gripper_slide_target(droid_gripper_0_1: float, *, binary_snap: bool = False) -> float:
    """Map normalized Droid closure (`0` open, `1` closed) to per-finger slide target (m).

    Proportional openings stay unbiased through #SQUEEZE_RAMP_START, then ramp #SQUEEZE_OVERTRAVEL_M linearly
    from `0` at #SQUEEZE_RAMP_START to full squeeze at `1.0`.

    @param droid_gripper_0_1 Desired Droid gripper closure in `[0, 1]` (`0` open, `1` closed).
    @param binary_snap Whether to snap commands at `0.5` to emulate a binary Droid driver.
    @return Per-finger slide actuator target in `[-SQUEEZE_OVERTRAVEL_M, MAX_FINGER_SLIDE_M]`.
    """
    g_cmd = float(np.clip(droid_gripper_0_1, 0.0, 1.0))
    if binary_snap:
        g_cmd = 1.0 if g_cmd > 0.5 else 0.0
    overtravel = SQUEEZE_OVERTRAVEL_M * float(
        np.clip((g_cmd - SQUEEZE_RAMP_START) / (1.0 - SQUEEZE_RAMP_START), 0.0, 1.0)
    )
    return (1.0 - g_cmd) * MAX_FINGER_SLIDE_M - overtravel


def _nums(vals) -> str:
    return " ".join(f"{float(v):.8g}" for v in vals)


def _rpy_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    """URDF fixed-axis RPY (R_z(yaw) @ R_y(pitch) @ R_x(roll)) -> MuJoCo wxyz quaternion."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy
    return (w, x, y, z)


def _look_at(pos, target) -> str:
    """MuJoCo `xyaxes` of a level camera at `pos` looking at `target` (+z up)."""
    z = np.asarray(pos, dtype=float) - np.asarray(target, dtype=float)
    z /= np.linalg.norm(z)
    x = np.cross((0.0, 0.0, 1.0), z)
    x /= np.linalg.norm(x)
    return _nums(np.r_[x, np.cross(z, x)])


def _add_room(asset: ET.Element, world: ET.Element) -> None:
    """A plain room around the table, as DROID's scenes are rooms: wood floor, painted walls, a skirting board."""
    ET.SubElement(
        asset,
        "material",
        name="floor",
        texture="oak",
        texrepeat="6 6",
        texuniform="true",
        specular=".02",
        rgba=".72 .62 .52 1",
    )
    ET.SubElement(asset, "material", name="wall", rgba=".86 .84 .79 1", specular="0")
    ET.SubElement(asset, "material", name="skirting", rgba=".95 .95 .93 1", specular=".02")
    ET.SubElement(world, "geom", type="plane", pos="0.3 0.1 -0.75", size="2.4 2.4 .05", material="floor")
    for pos, size in (
        ((2.1, 0.1, 0.55), (0.02, 2.4, 1.3)),
        ((-1.2, 0.1, 0.55), (0.02, 2.4, 1.3)),
        ((0.45, 2.1, 0.55), (1.7, 0.02, 1.3)),
        ((0.45, -1.9, 0.55), (1.7, 0.02, 1.3)),
    ):
        ET.SubElement(
            world, "geom", type="box", pos=_nums(pos), size=_nums(size), material="wall", contype="0", conaffinity="0"
        )
        sk = (
            pos[0] - np.sign(pos[0] - 0.45) * 0.01 if size[0] < 0.1 else pos[0],
            pos[1] - np.sign(pos[1] - 0.1) * 0.01 if size[1] < 0.1 else pos[1],
            -0.70,
        )
        ET.SubElement(
            world,
            "geom",
            type="box",
            pos=_nums(sk),
            size=_nums((size[0], size[1], 0.05)),
            material="skirting",
            contype="0",
            conaffinity="0",
        )
    # Table legs under the oak top
    for x, y in ((-0.2, -0.34), (-0.2, 0.66), (0.84, -0.34), (0.84, 0.66)):
        ET.SubElement(
            world,
            "geom",
            type="box",
            pos=f"{x} {y} -0.39",
            size="0.025 0.025 0.36",
            rgba=".30 .24 .19 1",
            contype="0",
            conaffinity="0",
        )


def _add_bowl(asset: ET.Element, world: ET.Element, pos: tuple[float, float, float]) -> None:
    """Hollow ceramic bowl with compound annular contact wedges (from yam_mujoco)."""
    profile = [
        (0.0, 0.003),
        (0.029, 0.003),
        (0.036, 0.006),
        (0.045, 0.011),
        (0.055, 0.018),
        (0.065, 0.027),
        (0.074, 0.038),
        (0.081, 0.050),
        (0.083, 0.054),
        (0.082, 0.057),
        (0.079, 0.058),
        (0.076, 0.055),
        (0.073, 0.047),
        (0.067, 0.037),
        (0.058, 0.027),
        (0.048, 0.019),
        (0.036, 0.012),
        (0.025, 0.010),
        (0.0, 0.010),
    ]
    count = 48
    vertices = [
        [r * math.cos(2.0 * math.pi * i / count), r * math.sin(2.0 * math.pi * i / count), z]
        for r, z in profile
        for i in range(count)
    ]
    faces = []
    for j in range(len(profile) - 1):
        for i in range(count):
            a, b = j * count + i, j * count + (i + 1) % count
            faces.extend([[a, b, b + count], [a, b + count, a + count]])
    ET.SubElement(
        asset,
        "mesh",
        name="ceramic_bowl",
        vertex=_nums(np.ravel(vertices)),
        face=" ".join(map(str, np.ravel(faces))),
        smoothnormal="true",
    )
    body = ET.SubElement(world, "body", name="bowl", pos=_nums(pos))
    ET.SubElement(
        body,
        "geom",
        type="mesh",
        mesh="ceramic_bowl",
        material="brown_glaze",
        rgba=".55 .36 .24 1",
        contype="0",
        conaffinity="0",
    )
    outer = np.array(profile[:9])
    inner = np.array(list(reversed(profile[10:])))
    levels = sorted(set(outer[:, 1]) | set(inner[:, 1]) | {0.054, 0.057, 0.058})
    for band, (z0, z1) in enumerate(zip(levels, levels[1:], strict=False)):
        rings = []
        for z in (z0, z1):
            ro = float(np.interp(z, [*outer[:, 1], 0.057, 0.058], [*outer[:, 0], 0.082, 0.079]))
            ri = 0.0 if z < 0.010 else float(np.interp(z, inner[:, 1], inner[:, 0]))
            rings.append((ri, ro, z))
        for i in range(24):
            pts = [
                [r * math.cos(a), r * math.sin(a), z]
                for ri, ro, z in rings
                for r in (ri, ro)
                for a in (2.0 * math.pi * i / 24, 2.0 * math.pi * (i + 1) / 24)
            ]
            mname = f"bowl_wedge_{band}_{i}"
            ET.SubElement(asset, "mesh", name=mname, vertex=_nums(np.ravel(pts)))
            ET.SubElement(body, "geom", type="mesh", mesh=mname, rgba="0 0 0 0")


def build_xml() -> str:
    """Build MJCF scene XML for the Franka Panda 7-DoF + Robotiq 2F-85 Droid tabletop setup.

    @return Serialized MJCF XML string.
    """
    root = ET.Element("mujoco", model="Dream Franka Droid Sim")
    ET.SubElement(root, "compiler", angle="radian", meshdir=str(YAM_ASSETS))
    ET.SubElement(
        root,
        "option",
        timestep="0.00166667",
        integrator="implicitfast",
        jacobian="sparse",
        cone="elliptic",
        iterations="80",
        noslip_iterations="3",
    )
    ET.SubElement(root, "size", memory="64M")

    contacts = ET.SubElement(root, "contact")
    chain_names = [f"panda_link{i}" for i in range(9)] + ["panda_hand", "robotiq_left_finger", "robotiq_right_finger"]
    for idx_a, body_a in enumerate(chain_names):
        for body_b in chain_names[idx_a + 1 :]:
            ET.SubElement(contacts, "exclude", body1=body_a, body2=body_b)

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="640", offheight="480")
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4")
    # Indoor look of DROID footage: bright, soft shadows (a strong ambient term), warm room light
    ET.SubElement(visual, "headlight", ambient=".30 .29 .28", diffuse=".14 .14 .14", specular="0 0 0")

    defaults = ET.SubElement(root, "default")
    ET.SubElement(defaults, "geom", friction="1.6 0.01 0.001", solref="0.015 1", solimp="0.9 0.95 0.001")
    ET.SubElement(defaults, "joint", damping="1.5", armature="0.04")

    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        type="skybox",
        builtin="gradient",
        rgb1=".80 .86 .91",
        rgb2=".94 .95 .93",
        width="256",
        height="1536",
    )
    for name in ("oak", "brown_glaze", "blue_glaze"):
        ET.SubElement(asset, "texture", name=name, type="2d", file=str(YAM_ASSETS / f"{name}.png"))
        ET.SubElement(
            asset,
            "material",
            name=name,
            texture=name,
            texrepeat="2 2" if name == "oak" else "1 1",
            specular=".04" if name == "oak" else ".10",
            shininess=".12",
        )
    ET.SubElement(asset, "texture", name="apple_tex", type="2d", file=str(YAM_ASSETS / "fruits/apple/texture_map.png"))
    ET.SubElement(asset, "material", name="apple_mat", texture="apple_tex", specular=".15", shininess=".12")
    ET.SubElement(asset, "mesh", name="apple_scan", file="fruits/apple/visual.obj")

    world = ET.SubElement(root, "worldbody")
    # Ceiling key light (soft, warm, the one that casts shadows) and two fills from the room
    ET.SubElement(
        world,
        "light",
        pos="0.3 0.2 2.2",
        dir="0 0 -1",
        diffuse=".42 .40 .36",
        specular=".05 .05 .05",
        cutoff="70",
        exponent="1",
    )
    ET.SubElement(
        world,
        "light",
        pos="1.6 0.9 1.2",
        dir="-1 -0.5 -0.6",
        diffuse=".18 .18 .19",
        specular="0 0 0",
        castshadow="false",
    )
    ET.SubElement(
        world,
        "light",
        pos="-0.6 -1.2 1.2",
        dir="0.6 1 -0.6",
        diffuse=".14 .14 .15",
        specular="0 0 0",
        castshadow="false",
    )
    _add_room(asset, world)
    # Pin the scene size to the table's (as before the room): MuJoCo scales the near clip and the shadow map by it,
    # and the room's 8.8 m clipped everything within 8.8 cm of the wrist camera (the jaws) and blurred shadows.
    ET.SubElement(root, "statistic", extent="1.92", center="0.32 0.16 0.15")
    ET.SubElement(
        world, "geom", name="table", type="box", pos="0.32 0.16 -0.03", size="0.56 0.54 0.03", material="oak"
    )

    # DROID's two exterior ZED 2 cameras on tripods beside the robot, at the median calibrated pose of 2,802
    # DROID 1.0.1 episodes (camera_extrinsics, robot base frame): each turned about 45 deg in toward the workspace,
    # 24 deg down, level.
    # exterior_1_left (left of the robot in 61% of episodes) is what Dream-1 trained on as its overhead view.
    for name, pos, yaw, down in (
        ("exterior", (0.233, 0.524, 0.441), -47.9, 23.7),
        ("exterior_2", (0.138, -0.459, 0.438), 44.3, 24.3),
    ):
        a, d = np.radians(yaw), np.radians(down)
        fwd = np.array([np.cos(d) * np.cos(a), np.cos(d) * np.sin(a), -np.sin(d)])
        xyaxes = _look_at(pos, np.asarray(pos) + fwd)
        ET.SubElement(world, "camera", name=name, pos=_nums(pos), xyaxes=xyaxes, fovy="74", resolution="640 480")
    # Wide third-person overview camera for human rollout inspection MP4
    ET.SubElement(
        world,
        "camera",
        name="overview",
        pos="0.88 -0.58 0.62",
        xyaxes="0.58 0.814 0 -0.37 0.26 0.89",
        fovy="50",
    )

    white = ".93 .94 .95 1"
    charcoal = ".16 .17 .19 1"
    black_metal = ".10 .11 .13 1"
    pad_grey = ".28 .30 .33 1"

    # Build exact Franka Panda 7-DoF kinematic chain matching franka_droid.urdf
    b0 = ET.SubElement(world, "body", name="panda_link0", pos="0 0 0", gravcomp="1")
    ET.SubElement(b0, "geom", type="cylinder", pos="0 0 0.07", size="0.065 0.07", rgba=white)
    ET.SubElement(b0, "geom", type="cylinder", pos="0 0 0.15", size="0.060 0.012", rgba=charcoal)
    ET.SubElement(b0, "geom", type="capsule", fromto="0 0 0.15 0 0 0.31", size="0.054", rgba=white)

    b1 = ET.SubElement(b0, "body", name="panda_link1", pos="0 0 0.333", gravcomp="1")
    ET.SubElement(b1, "joint", name="panda_joint1", type="hinge", axis="0 0 1", range="-2.8973 2.8973")
    ET.SubElement(b1, "inertial", pos="0 -0.018 -0.039", mass="2.93", diaginertia="0.024 0.022 0.006")
    ET.SubElement(b1, "geom", type="cylinder", pos="0 0 -0.02", size="0.056 0.035", rgba=white)
    ET.SubElement(
        b1,
        "geom",
        type="cylinder",
        pos="0 0 0",
        quat=_nums(_rpy_to_quat(math.pi / 2, 0, 0)),
        size="0.055 0.056",
        rgba=charcoal,
    )

    b2 = ET.SubElement(
        b1, "body", name="panda_link2", pos="0 0 0", quat=_nums(_rpy_to_quat(-math.pi / 2, 0, 0)), gravcomp="1"
    )
    ET.SubElement(b2, "joint", name="panda_joint2", type="hinge", axis="0 0 1", range="-1.7628 1.7628")
    ET.SubElement(b2, "inertial", pos="0.003 -0.074 0.009", mass="2.94", diaginertia="0.042 0.025 0.062")
    ET.SubElement(b2, "geom", type="capsule", fromto="0 0 0 0 -0.29 0", size="0.050", rgba=white)

    b3 = ET.SubElement(
        b2, "body", name="panda_link3", pos="0 -0.316 0", quat=_nums(_rpy_to_quat(math.pi / 2, 0, 0)), gravcomp="1"
    )
    ET.SubElement(b3, "joint", name="panda_joint3", type="hinge", axis="0 0 1", range="-2.8973 2.8973")
    ET.SubElement(b3, "inertial", pos="0.041 -0.005 -0.029", mass="2.24", diaginertia="0.024 0.020 0.019")
    ET.SubElement(b3, "geom", type="cylinder", pos="0 0 -0.02", size="0.050 0.025", rgba=charcoal)
    ET.SubElement(b3, "geom", type="capsule", fromto="0 0 0 0.0825 0 0", size="0.046", rgba=white)

    b4 = ET.SubElement(
        b3, "body", name="panda_link4", pos="0.0825 0 0", quat=_nums(_rpy_to_quat(math.pi / 2, 0, 0)), gravcomp="1"
    )
    ET.SubElement(b4, "joint", name="panda_joint4", type="hinge", axis="0 0 1", range="-3.0718 -0.0698")
    ET.SubElement(b4, "inertial", pos="-0.046 0.063 -0.009", mass="2.62", diaginertia="0.035 0.029 0.041")
    ET.SubElement(b4, "geom", type="cylinder", pos="0 0 0", size="0.048 0.045", rgba=charcoal)
    ET.SubElement(b4, "geom", type="capsule", fromto="0 0 0 -0.0825 0.22 0", size="0.044", rgba=white)

    b5 = ET.SubElement(
        b4,
        "body",
        name="panda_link5",
        pos="-0.0825 0.384 0",
        quat=_nums(_rpy_to_quat(-math.pi / 2, 0, 0)),
        gravcomp="1",
    )
    ET.SubElement(b5, "joint", name="panda_joint5", type="hinge", axis="0 0 1", range="-2.8973 2.8973")
    ET.SubElement(b5, "inertial", pos="-0.002 0.029 -0.097", mass="2.33", diaginertia="0.052 0.048 0.016")
    ET.SubElement(b5, "geom", type="capsule", fromto="0 0 -0.16 0 0 0", size="0.040", rgba=white)
    ET.SubElement(
        b5,
        "geom",
        type="cylinder",
        pos="0 0 0",
        quat=_nums(_rpy_to_quat(math.pi / 2, 0, 0)),
        size="0.042 0.040",
        rgba=charcoal,
    )

    b6 = ET.SubElement(
        b5, "body", name="panda_link6", pos="0 0 0", quat=_nums(_rpy_to_quat(math.pi / 2, 0, 0)), gravcomp="1"
    )
    ET.SubElement(b6, "joint", name="panda_joint6", type="hinge", axis="0 0 1", range="-0.0175 3.7525")
    ET.SubElement(b6, "inertial", pos="0.060 -0.041 -0.010", mass="1.82", diaginertia="0.006 0.014 0.016")
    ET.SubElement(b6, "geom", type="capsule", fromto="0 0 0 0.088 0 0", size="0.038", rgba=white)

    b7 = ET.SubElement(
        b6, "body", name="panda_link7", pos="0.088 0 0", quat=_nums(_rpy_to_quat(math.pi / 2, 0, 0)), gravcomp="1"
    )
    ET.SubElement(b7, "joint", name="panda_joint7", type="hinge", axis="0 0 1", range="-2.8973 2.8973")
    ET.SubElement(b7, "inertial", pos="0.005 0.009 -0.016", mass="0.63", diaginertia="0.002 0.002 0.001")
    ET.SubElement(b7, "geom", type="cylinder", pos="0 0 0.05", size="0.038 0.05", rgba=white)
    ET.SubElement(b7, "geom", type="cylinder", pos="0 0 0.102", size="0.040 0.006", rgba=charcoal)

    b8 = ET.SubElement(b7, "body", name="panda_link8", pos="0 0 0.107", gravcomp="1")
    hand = ET.SubElement(
        b8,
        "body",
        name="panda_hand",
        pos="0 0 0",
        quat=_nums(_rpy_to_quat(0.0, 0.0, math.pi)),
        gravcomp="1",
    )
    ET.SubElement(hand, "inertial", pos="0 0 0.054", mass="0.92", diaginertia="0.0022 0.0020 0.0015")
    ET.SubElement(hand, "site", name="flange_site", pos="0 0 0", size="0.005", rgba="0 0.6 1 0")
    ET.SubElement(hand, "site", name="tcp_site", pos="0 0 0.165", size="0.006", rgba="0.1 0.85 0.3 0")

    # Droid Robotiq 2F-85 coupler + chassis + ZED-Mini wrist camera mount (unobstructed view of both jaws + TCP)
    ET.SubElement(hand, "geom", type="cylinder", pos="0 0 0.008", size="0.039 0.008", rgba=charcoal)
    ET.SubElement(hand, "geom", type="box", pos="0 0 0.044", size="0.022 0.038 0.028", rgba=black_metal)
    ET.SubElement(
        hand,
        "geom",
        type="box",
        pos="0.046 0 0.044",
        size="0.012 0.030 0.010",
        rgba=".22 .24 .27 1",
        contype="0",
        conaffinity="0",
    )
    # Wrist camera on +x side of panda_hand aimed at closed fingertip TCP [0, 0, 0.165] with both jaws symmetric
    ET.SubElement(
        hand,
        "camera",
        name="wrist",
        # DROID's calibrated ZED Mini mount (camera_extrinsics.wrist_left in the end-effector frame, median of 2,802
        # episodes): 7.7 cm off the jaw axis, 3.3 cm to its left, tilted 19.5 deg toward the jaws, no roll.
        pos="0.0768 -0.0325 0.0149",  # height along the jaws and the 81 deg field of view fitted to wrist frames
        xyaxes="-0.001 1 -0.008 0.943 0.003 0.334",
        resolution="640 480",
        sensorsize=".0064 .0048",
        focalpixel="374.9 374.9",
        principalpixel="0 0",
    )

    # Left (-y_hand) and Right (+y_hand) Robotiq 2F-85 parallel jaws meeting at tcp = [0, 0, 0.165] when slide = 0
    for side_name, sgn in (("left", -1.0), ("right", 1.0)):
        fbody = ET.SubElement(hand, "body", name=f"robotiq_{side_name}_finger", pos="0 0 0", gravcomp="1")
        ET.SubElement(fbody, "inertial", pos=f"0 {0.015 * sgn:.4f} 0.145", mass="0.055", diaginertia="1e-4 1e-4 1e-4")
        ET.SubElement(
            fbody,
            "joint",
            name=f"robotiq_{side_name}_joint",
            type="slide",
            axis=f"0 {sgn:.1f} 0",
            range=f"0 {MAX_FINGER_SLIDE_M}",
            damping="8.0",
        )
        # Outer knuckle bar
        ET.SubElement(
            fbody,
            "geom",
            type="capsule",
            fromto=f"0 {0.022 * sgn:.4f} 0.090 0 {0.011 * sgn:.4f} 0.146",
            size="0.007",
            rgba=black_metal,
        )
        # High-friction compliant Robotiq 2F-85 silicone fingertip pad (inner face at y=0 when slide=0, z=0.165)
        ET.SubElement(
            fbody,
            "geom",
            name=f"robotiq_{side_name}_pad",
            type="box",
            pos=f"0 {0.0055 * sgn:.4f} 0.165",
            size="0.015 0.0055 0.020",
            rgba=pad_grey,
            friction="6.0 0.12 0.015",
            condim="6",
            solref="0.020 1",
            solimp="0.90 0.96 0.002",
        )

    # Actuators: 7 Panda position servos + 2 coupled Robotiq finger servos
    actuators = ET.SubElement(root, "actuator")
    for idx in range(7):
        lo, hi = JOINT_LIMITS[idx]
        kp = "2000" if idx < 4 else "900"
        kv = "90" if idx < 4 else "30"
        fr = "120" if idx < 4 else "45"
        ET.SubElement(
            actuators,
            "position",
            name=f"act_joint{idx + 1}",
            joint=f"panda_joint{idx + 1}",
            kp=kp,
            kv=kv,
            ctrlrange=f"{lo} {hi}",
            forcerange=f"-{fr} {fr}",
        )
    for side_name in ("left", "right"):
        ET.SubElement(
            actuators,
            "position",
            name=f"act_finger_{side_name}",
            joint=f"robotiq_{side_name}_joint",
            kp="800",
            kv="30",
            ctrlrange=f"{-SQUEEZE_OVERTRAVEL_M} {MAX_FINGER_SLIDE_M}",
            forcerange="-24 24",
        )

    # Tabletop manipulation objects in Franka right-arm high-manipulability zone (+x forward, +y left, zero overlap)
    apple = ET.SubElement(world, "body", name="apple", pos="0.38 0.08 0.032")
    ET.SubElement(apple, "freejoint", name="apple_free")
    ET.SubElement(
        apple, "geom", type="mesh", mesh="apple_scan", material="apple_mat", contype="0", conaffinity="0", mass="0"
    )
    ET.SubElement(
        apple,
        "geom",
        type="mesh",
        mesh="apple_scan",
        mass="0.11",
        rgba="0 0 0 0",
        friction="2.8 0.06 0.006",
        condim="4",
    )

    block = ET.SubElement(world, "body", name="red_block", pos="0.34 -0.08 0.020")
    ET.SubElement(block, "freejoint", name="block_free")
    ET.SubElement(
        block,
        "geom",
        type="box",
        size="0.020 0.020 0.020",
        mass="0.065",
        rgba=".86 .22 .18 1",
        friction="2.8 0.06 0.006",
        condim="4",
    )

    banana = ET.SubElement(world, "body", name="banana", pos="0.52 -0.02 0.018", quat="0.7071068 0 0 0.7071068")
    ET.SubElement(banana, "freejoint", name="banana_free")
    banana_dir = YAM_ASSETS / "fruits/banana"
    ET.SubElement(asset, "texture", name="banana_tex", type="2d", file=str(banana_dir / "texture_map.png"))
    ET.SubElement(asset, "material", name="banana_mat", texture="banana_tex", specular=".15", shininess=".12")
    ET.SubElement(asset, "mesh", name="banana_scan", file="fruits/banana/visual.obj")
    ET.SubElement(
        banana, "geom", type="mesh", mesh="banana_scan", material="banana_mat", contype="0", conaffinity="0", mass="0"
    )
    obj = (banana_dir / "visual.obj").read_text().splitlines()
    verts = np.array([[float(v) for v in ln.split()[1:4]] for ln in obj if ln.startswith("v ")])
    edges = np.linspace(verts[:, 1].min(), verts[:, 1].max(), 17)
    for i, (lo, hi) in enumerate(zip(edges, edges[1:], strict=False)):
        pts = verts[(verts[:, 1] >= lo - 0.00025) & (verts[:, 1] <= hi + 0.00025)]
        ET.SubElement(asset, "mesh", name=f"banana_collision_{i}", vertex=_nums(pts.ravel()))
        ET.SubElement(
            banana,
            "geom",
            type="mesh",
            mesh=f"banana_collision_{i}",
            mass=".0075",
            rgba="0 0 0 0",
            friction="2.8 0.06 0.006",
            condim="4",
        )

    _add_bowl(asset, world, pos=(0.40, 0.24, 0.000))

    plate = ET.SubElement(world, "body", name="plate", pos="0.26 0.34 0.004")
    ET.SubElement(plate, "geom", type="cylinder", size="0.069 0.004", material="blue_glaze", rgba=".36 .54 .72 1")

    _add_visuals(root, asset, world, hand)
    return ET.tostring(root, encoding="unicode")


def _add_visuals(root: ET.Element, asset: ET.Element, world: ET.Element, hand: ET.Element) -> None:
    """Dress the robot in its real meshes: Panda links, Robotiq 2F-85, ZED Mini wrist and ZED 2 exterior cameras.

    The primitive geoms keep the physics but move to hidden group 3; every mesh is visual only (group 2).
    """
    robot = {f"panda_link{i}" for i in range(9)} | {"panda_hand", "robotiq_left_finger", "robotiq_right_finger"}
    bodies = {b.get("name"): b for b in root.iter("body")}
    for name in robot:
        for g in bodies[name].findall("geom"):
            g.set("group", "3")
    vis = {"contype": "0", "conaffinity": "0", "group": "2", "mass": "0"}
    for name, rgba in PANDA_COLOURS.items():
        ET.SubElement(asset, "material", name=f"panda_{name}", rgba=rgba, specular=".5", shininess=".25")
    ET.SubElement(asset, "material", name="robotiq_black", rgba=".12 .12 .13 1", specular=".3", shininess=".2")
    ET.SubElement(asset, "material", name="robotiq_grey", rgba=".55 .56 .58 1", specular=".4", shininess=".3")
    for f in sorted([*MESHES.glob("*.stl"), *MESHES.glob("*.obj")]):
        ET.SubElement(asset, "mesh", name=f.stem, file=str(f))
        if f.stem.startswith("panda_"):
            link, colour = f.stem[6:11], f.stem[12:]
            ET.SubElement(bodies[f"panda_{link}"], "geom", type="mesh", mesh=f.stem, material=f"panda_{colour}", **vis)
    # Robotiq: mount and body fixed on the flange (ISO adapter below it); linkage geoms posed each step from the
    # opening (DroidEnv._pose_gripper), as the real 4-bar linkage moves
    ET.SubElement(hand, "geom", type="cylinder", pos="0 0 0.004", size="0.0375 0.004", material="robotiq_black", **vis)
    ET.SubElement(
        hand,
        "geom",
        type="mesh",
        mesh="robotiq_base_mount",
        material="robotiq_black",
        pos=f"0 0 {ROBOTIQ_BASE_Z - 0.0038:.4f}",
        quat="0.7071068 0 0 0.7071068",
        **vis,
    )
    ET.SubElement(
        hand,
        "geom",
        type="mesh",
        mesh="robotiq_base",
        material="robotiq_black",
        pos=f"0 0 {ROBOTIQ_BASE_Z:.4f}",
        **vis,
    )
    for side in ("left", "right"):
        for link in ROBOTIQ_LINKS:
            mat = "robotiq_grey" if link in ("driver", "pad") else "robotiq_black"
            ET.SubElement(
                hand, "geom", name=f"vis_{side}_{link}", type="mesh", mesh=f"robotiq_{link}", material=mat, **vis
            )
    # ZED Mini on the wrist, lenses at the wrist camera (DROID's wrist mount), and the two ZED 2 exterior cameras
    ET.SubElement(asset, "material", name="zed", rgba=".16 .16 .17 1", specular=".3", shininess=".3")
    ET.SubElement(asset, "material", name="lens", rgba=".02 .02 .03 1", specular=".9", shininess=".9")
    zed2 = (0.0875, 0.0150, 0.0165)
    cams = ((hand, "wrist", (0.0623, 0.0153, 0.0133)), (world, "exterior", zed2), (world, "exterior_2", zed2))
    for parent, cam, half in cams:
        c = next(e for e in parent.iter("camera") if e.get("name") == cam)
        body = ET.SubElement(parent, "body", name=f"{cam}_zed", pos=c.get("pos"), xyaxes=c.get("xyaxes"))
        ET.SubElement(
            body, "geom", type="box", pos=f"0 0 {half[2] + 0.001:.4f}", size=_nums(half), material="zed", **vis
        )
        for x in (-0.6, 0.6):  # lenses at +-60% of the half baseline
            ET.SubElement(
                body,
                "geom",
                type="cylinder",
                pos=f"{x * half[0]:.4f} 0 0.0005",
                size=".0075 .0006",
                material="lens",
                **vis,
            )
    for ext in (e for e in world.iter("camera") if e.get("name", "").startswith("exterior")):  # tripod legs
        x, y, z = (float(v) for v in ext.get("pos").split())
        ET.SubElement(
            world,
            "geom",
            type="cylinder",
            fromto=f"{x:.3f} {y:.3f} -0.75 {x:.3f} {y:.3f} {z - 0.03:.3f}",
            size="0.012",
            material="zed",
            **vis,
        )


class DroidEnv:
    """Franka Panda 7-DoF + Robotiq 2F-85 Droid tabletop MuJoCo environment (30 Hz control, 600 Hz physics)."""

    SUBSTEPS = 20  # 20 * (1/600 s) = 1/30 s (30.0 Hz)

    def __init__(self, *, binary_gripper_snap: bool = False, control_hz: int = 30) -> None:
        """Create and reset the Franka Droid tabletop simulation environment.

        @param binary_gripper_snap Whether to quantize gripper commands around 0.5 like a binary driver.
        @param control_hz Control loop tick rate in Hz.
        """
        self.control_hz = int(control_hz)
        self.substeps = max(1, round(600.0 / self.control_hz))
        self._max_delta_rad = 2.2 / self.control_hz
        self._cart_alpha = 1.0 - (1.0 - 0.45) ** (20.0 / self.control_hz)
        self.model = mujoco.MjModel.from_xml_string(build_xml())
        self.data = mujoco.MjData(self.model)
        self._ik_data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self.binary_gripper_snap = binary_gripper_snap
        self._joint_qpos_ids = np.array(
            [self.model.jnt_qposadr[self.model.joint(f"panda_joint{i}").id] for i in range(1, 8)],
            dtype=np.int32,
        )
        self._joint_dof_ids = np.array(
            [self.model.jnt_dofadr[self.model.joint(f"panda_joint{i}").id] for i in range(1, 8)],
            dtype=np.int32,
        )
        self._lf_qpos = int(self.model.jnt_qposadr[self.model.joint("robotiq_left_joint").id])
        self._rf_qpos = int(self.model.jnt_qposadr[self.model.joint("robotiq_right_joint").id])
        self._flange_site = int(self.model.site("flange_site").id)
        self._tcp_site = int(self.model.site("tcp_site").id)
        self._q_cmd = FRANKA_REST_RAD.copy()
        self._filt_xyz: np.ndarray | None = None
        self._filt_rot: np.ndarray | None = None
        self._cam_cache: dict[str, np.ndarray] = {}
        rows = sorted(json.loads((MESHES / "robotiq_2f85_linkage.json").read_text()), key=lambda r: r["gap"])
        self._gaps = np.array([r["gap"] for r in rows])
        self._link_poses = {k: np.array([r["poses"][k] for r in rows]) for k in rows[0]["poses"]}
        self._finger_q = [self.model.joint(f"robotiq_{s}_joint").qposadr[0] for s in ("left", "right")]
        # MuJoCo recentres each mesh: its compiled pose at a zero geom pose is the offset to compose with
        self._vis = {
            k: (
                self.model.geom(f"vis_{k}").id,
                self.model.geom(f"vis_{k}").pos.copy(),
                self.model.geom(f"vis_{k}").quat.copy(),
            )
            for k in self._link_poses
        }
        self.reset()

    def reset(self) -> None:
        """Reset the arm, gripper, and tabletop objects to their initial rest state."""
        mujoco.mj_resetData(self.model, self.data)
        self._cam_cache.clear()
        self._q_cmd = FRANKA_REST_RAD.copy()
        self.data.qpos[self._joint_qpos_ids] = FRANKA_REST_RAD
        self.data.qpos[self._lf_qpos] = MAX_FINGER_SLIDE_M
        self.data.qpos[self._rf_qpos] = MAX_FINGER_SLIDE_M
        self.data.ctrl[:7] = FRANKA_REST_RAD
        self.data.ctrl[7:9] = MAX_FINGER_SLIDE_M
        for _ in range(40):
            mujoco.mj_step(self.model, self.data)
        self._filt_xyz = None
        self._filt_rot = None

    def joints_rad(self) -> np.ndarray:
        """Read the 7 Franka arm joint angles in radians.

        @return Copy of the 7-element joint position vector in radians.
        """
        return self.data.qpos[self._joint_qpos_ids].copy()

    def droid_gripper_0_1(self) -> float:
        """Read normalized Droid gripper closure in `[0, 1]` (`0` open, `1` closed).

        @return Normalized Droid gripper position in `[0, 1]`.
        """
        mean_slide = 0.5 * float(self.data.qpos[self._lf_qpos] + self.data.qpos[self._rf_qpos])
        open_frac = np.clip(mean_slide / MAX_FINGER_SLIDE_M, 0.0, 1.0)
        return float(1.0 - open_frac)

    def tcp_xyz(self) -> np.ndarray:
        """Read the closed-fingertip TCP position in the base frame.

        @return 3-element `(x, y, z)` position in meters.
        """
        return self.data.site_xpos[self._tcp_site].copy()

    def object_xyz(self, body_name: str = "apple") -> np.ndarray:
        """Read a tabletop object's world position in meters.

        @param body_name MuJoCo body name of the object.
        @return 3-element `(x, y, z)` position in meters.
        """
        return self.data.body(body_name).xpos.copy()

    def flange_pose_in_base(self) -> tuple[np.ndarray, np.ndarray]:
        """Read the `panda_hand` flange position and rotation matrix in `panda_link0`.

        @return Tuple `(xyz, rot)` of 3-element position in meters and 3x3 rotation matrix.
        """
        xyz = self.data.site_xpos[self._flange_site].copy()
        rot = self.data.site_xmat[self._flange_site].reshape(3, 3).copy()
        return xyz, rot

    def camera_rgb(self, name: str) -> np.ndarray:
        """Render a 640x480 uint8 RGB image from a named scene camera.

        @param name Camera name (`exterior`, `exterior_2`, `wrist`, or `overview`).
        @return Rendered `(480, 640, 3)` uint8 RGB array.
        """
        cached = self._cam_cache.get(name)
        if cached is None:
            self._pose_gripper()
            self.renderer.update_scene(self.data, camera=name)
            cached = self.renderer.render().copy()
            self._cam_cache[name] = cached
        return cached

    def step_idle(self) -> None:
        """Advance physics by one control tick while holding current actuator targets."""
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        self._cam_cache.clear()
        self._pose_gripper()

    def step_joint_position(self, joints_rad_7: np.ndarray, droid_gripper_0_1: float) -> None:
        """Step one control tick toward 7-DoF joint targets and a Droid gripper target.

        @param joints_rad_7 Desired 7-element joint angles in radians.
        @param droid_gripper_0_1 Desired Droid gripper closure in `[0, 1]` (`0` open, `1` closed).
        """
        q_target = np.clip(np.asarray(joints_rad_7, dtype=np.float64), JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        # Slew commanded reference at <= 2.2 rad/s without PD steady-state droop
        delta = np.clip(q_target - self._q_cmd, -self._max_delta_rad, self._max_delta_rad)
        self._q_cmd = np.clip(self._q_cmd + delta, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        self.data.ctrl[:7] = self._q_cmd

        slide = gripper_slide_target(droid_gripper_0_1, binary_snap=self.binary_gripper_snap)
        self.data.ctrl[7:9] = slide
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        self._cam_cache.clear()
        self._pose_gripper()

    def step_cartesian_flange(self, flange_xyz: np.ndarray, R_droid: np.ndarray, droid_gripper_0_1: float) -> None:
        """Smooth Cartesian flange pose targets and step damped-least-squares 7-DoF Jacobian IK.

        @param flange_xyz Desired 3-element `panda_hand` position in `panda_link0` meters.
        @param R_droid Desired 3x3 `panda_hand` rotation matrix in `panda_link0`.
        @param droid_gripper_0_1 Desired Droid gripper closure in `[0, 1]`.
        """
        alpha = self._cart_alpha
        if self._filt_xyz is None or self._filt_rot is None:
            self._filt_xyz = np.asarray(flange_xyz, dtype=np.float64).copy()
            self._filt_rot = np.asarray(R_droid, dtype=np.float64).copy()
        else:
            self._filt_xyz = (1.0 - alpha) * self._filt_xyz + alpha * np.asarray(flange_xyz, dtype=np.float64)
            u, _, vt = np.linalg.svd((1.0 - alpha) * self._filt_rot + alpha * np.asarray(R_droid, dtype=np.float64))
            r_blend = u @ vt
            if np.linalg.det(r_blend) < 0:
                u[:, -1] *= -1.0
                r_blend = u @ vt
            self._filt_rot = r_blend

        q_ik = self._q_cmd.copy()
        jacp = np.zeros((3, self.model.nv), dtype=np.float64)
        jacr = np.zeros((3, self.model.nv), dtype=np.float64)
        for _ in range(6):
            self._ik_data.qpos[self._joint_qpos_ids] = q_ik
            mujoco.mj_forward(self.model, self._ik_data)
            cur_xyz = self._ik_data.site_xpos[self._flange_site]
            cur_rot = self._ik_data.site_xmat[self._flange_site].reshape(3, 3)
            pos_err = self._filt_xyz - cur_xyz
            r_err = self._filt_rot @ cur_rot.T
            rot_err = 0.5 * np.array([r_err[2, 1] - r_err[1, 2], r_err[0, 2] - r_err[2, 0], r_err[1, 0] - r_err[0, 1]])
            if np.linalg.norm(pos_err) < 1e-4 and np.linalg.norm(rot_err) < 1e-3:
                break
            err6 = np.concatenate([np.clip(pos_err, -0.06, 0.06), 0.8 * rot_err])
            jacp.fill(0.0)
            jacr.fill(0.0)
            mujoco.mj_jacSite(self.model, self._ik_data, jacp, jacr, self._flange_site)
            j_arm = np.vstack([jacp[:, self._joint_dof_ids], jacr[:, self._joint_dof_ids]])
            jjt = j_arm @ j_arm.T + (0.015**2) * np.eye(6)
            j_pinv = j_arm.T @ np.linalg.solve(jjt, np.eye(6))
            null_pull = (np.eye(7) - j_pinv @ j_arm) @ (0.03 * (FRANKA_REST_RAD - q_ik))
            q_ik = np.clip(q_ik + 0.7 * (j_pinv @ err6) + null_pull, JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1])
        self.step_joint_position(q_ik, droid_gripper_0_1)

    def _pose_gripper(self) -> None:
        """Pose the Robotiq linkage visuals for the current finger opening (sampled Menagerie 2F-85 linkage)."""
        gap = float(np.clip(sum(self.data.qpos[i] for i in self._finger_q), self._gaps[0], self._gaps[-1]))
        j = int(np.clip(np.searchsorted(self._gaps, gap), 1, len(self._gaps) - 1))
        t = (gap - self._gaps[j - 1]) / max(self._gaps[j] - self._gaps[j - 1], 1e-9)
        for key, poses in self._link_poses.items():
            a, b = poses[j - 1], poses[j]
            q = (1 - t) * a[3:] + t * (b[3:] if np.dot(a[3:], b[3:]) >= 0 else -b[3:])
            q /= np.linalg.norm(q)
            gid, p_off, q_off = self._vis[key]
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, q)
            pos = (1 - t) * a[:3] + t * b[:3] + (0.0, 0.0, ROBOTIQ_BASE_Z)
            self.model.geom_pos[gid] = pos + rot.reshape(3, 3) @ p_off
            mujoco.mju_mulQuat(self.model.geom_quat[gid], q, q_off)

    def close(self) -> None:
        """Release the offscreen MuJoCo renderer resources."""
        self.renderer.close()
