"""Self-contained single-arm 5-DoF SO-101 tabletop MuJoCo scene.

Kinematic chains and visual meshes match `so101_faas_right.urdf` and `view.json`
(`TheRobotStudio/SO-ARM100`, Apache-2.0):
- `So101Env` (1-arm): physical arm base (`arm_root`) at tabletop `(0, 0, 0)` (`+x` forward, `+y` left, `+z` up),
  cameras `scene` + `wrist_r` (`640x480` 4:3 cropped to `16:9` `640x360`).
- Exposes LeRobot's `SO101FollowerConfig(use_degrees=True)` interface (`degrees` + `0..100` gripper).
"""

from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
MESHES = ASSETS / "meshes"  # TheRobotStudio SO-101 parts (meshes/LICENSE): printed parts and STS3215 servos apart
# Each link's parts as so101_new_calib.urdf places them (view.json's source: its link frames are ours), and the
# wrist camera mount of so101_new_calib_camera.urdf, whose camera pose ours already is (the module itself would
# fill the wrist view, so it is left out).
# (link, mesh, xyz, rpy or None, quat or None, material)
SO101_PARTS = [
    (
        "arm_root",
        "base_motor_holder_so101_v1",
        (-0.00636471, -9.94414e-05, -0.0024),
        (1.5708, 0, 1.5708),
        None,
        "printed",
    ),
    ("arm_root", "base_so101_v2", (-0.00636471, 0, -0.0024), (1.5708, 0, 1.5708), None, "printed"),
    ("arm_root", "sts3215_03a_v1", (0.0263353, 0, 0.0437), (0, 0, 0), None, "servo"),
    (
        "arm_root",
        "waveshare_mounting_plate_so101_v2",
        (-0.0309827, -0.000199441, 0.0474),
        (1.5708, 0, 1.5708),
        None,
        "printed",
    ),
    ("shoulder_link", "sts3215_03a_v1", (-0.0303992, 0.000422241, -0.0417), (1.5708, 1.5708, 0), None, "servo"),
    (
        "shoulder_link",
        "motor_holder_so101_base_v1",
        (-0.0675992, -0.000177759, 0.0158499),
        (1.5708, -1.5708, 0),
        None,
        "printed",
    ),
    ("shoulder_link", "rotation_pitch_so101_v1", (0.0122008, 2.22413e-05, 0.0464), (-1.5708, 0, 0), None, "printed"),
    ("upper_arm_link", "sts3215_03a_v1", (-0.11257, -0.0155, 0.0187), (-3.14159, 0, -1.5708), None, "servo"),
    ("upper_arm_link", "upper_arm_so101_v1", (-0.065085, 0.012, 0.0182), (3.14159, 0, 0), None, "printed"),
    ("lower_arm_link", "under_arm_so101_v1", (-0.0648499, -0.032, 0.0182), (3.14159, 0, 0), None, "printed"),
    ("lower_arm_link", "motor_holder_so101_wrist_v1", (-0.0648499, -0.032, 0.018), (-3.14159, 0, 0), None, "printed"),
    ("lower_arm_link", "sts3215_03a_v1", (-0.1224, 0.0052, 0.0187), (-3.14159, 0, -3.14159), None, "servo"),
    ("wrist_link", "sts3215_03a_no_horn_v1", (0, -0.0424, 0.0306), (1.5708, 1.5708, 0), None, "servo"),
    ("wrist_link", "wrist_roll_pitch_so101_v2", (0, -0.028, 0.0181), (-1.5708, -1.5708, 0), None, "printed"),
    ("finger_lf", "sts3215_03a_v1", (0.0077, 0.0001, -0.0234), (-1.5708, 0, 0), None, "servo"),
    ("finger_lf", "wrist_roll_follower_so101_v1", (0, -0.000218214, 0.000949706), (-3.14159, 0, 0), None, "printed"),
    (
        "finger_lf",
        "wrist_camera_mount_so101_v1",
        (-0.015, 0.024, -0.0315),
        None,
        (0.499798, -0.5002, 0.499802, -0.5002),
        "printed",
    ),
]
SO101_HOME_RIGHT_RAD = np.array([-0.106, -0.838, 0.740, 1.145, -1.410], dtype=np.float64)
JAW_CLOSED_RAD = -0.20  # closed contact angle in TheRobotStudio/SO-ARM100 URDF
JAW_OPEN_RAD = 1.74533  # 100 deg open in LeRobot (matches view.json CAD travel)
JAW_SPAN_RAD = JAW_OPEN_RAD - JAW_CLOSED_RAD


def _nums(vals) -> str:
    return " ".join(f"{float(v):.8g}" for v in vals)


def _rpy_to_quat(roll: float, pitch: float, yaw: float) -> tuple[float, float, float, float]:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return (
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    )


def _add_room(asset, world, centre, half, top_z, floor_z, nums) -> None:
    """A plain room around the table: wood floor, painted walls with a skirting board, and table legs.

    @param asset MJCF asset section (needs the `oak` texture).
    @param world MJCF worldbody.
    @param centre Table centre (x, y).
    @param half Table half extents (x, y).
    @param top_z Table top height.
    @param floor_z Floor height.
    @param nums Formatter of number lists for MJCF attributes.
    """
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
    cx, cy = centre
    ET.SubElement(world, "geom", type="plane", pos=nums((cx, cy, floor_z)), size="2.4 2.4 .05", material="floor")
    h = 1.3
    for dx, dy in ((1.8, 0), (-1.5, 0), (0, 1.9), (0, -1.9)):
        size = (0.02, 2.0, h) if dx else (1.7, 0.02, h)
        pos = (cx + dx, cy + dy, floor_z + h) if dx else (cx + 0.15, cy + dy, floor_z + h)
        free = {"contype": "0", "conaffinity": "0"}
        ET.SubElement(world, "geom", type="box", pos=nums(pos), size=nums(size), material="wall", **free)
        sk = (pos[0] - 0.01 * np.sign(dx), pos[1] - 0.01 * np.sign(dy), floor_z + 0.05)
        ET.SubElement(
            world, "geom", type="box", pos=nums(sk), size=nums((size[0], size[1], 0.05)), material="skirting", **free
        )
    leg = (top_z - floor_z) / 2
    for sx in (-1, 1):
        for sy in (-1, 1):
            pos = (cx + sx * (half[0] - 0.05), cy + sy * (half[1] - 0.05), floor_z + leg - 0.03)
            ET.SubElement(
                world,
                "geom",
                type="box",
                pos=nums(pos),
                size=nums((0.025, 0.025, leg - 0.03)),
                rgba=".30 .24 .19 1",
                contype="0",
                conaffinity="0",
            )


def _camera_xyaxes(forward: tuple[float, float, float], up: tuple[float, float, float]) -> str:
    f = np.asarray(forward, dtype=np.float64)
    f /= np.linalg.norm(f)
    u = np.asarray(up, dtype=np.float64)
    x = np.cross(f, u)
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    y /= np.linalg.norm(y)
    return _nums(np.r_[x, y])


def _so101_mesh_dir() -> Path:
    if (ASSETS / "view.json").is_file():
        return ASSETS
    import robots

    return Path(robots.__file__).resolve().parent / "setup_view" / "so101"


def _add_part_visuals(root: ET.Element, asset: ET.Element) -> None:
    """Dress every arm in its real parts: printed parts and black STS3215 servos, plus the wrist camera and mount.

    The merged per-link meshes keep the collisions but move to hidden group 3; the parts are visual only (group 2).
    """
    ET.SubElement(asset, "material", name="so101_printed", rgba="1.0 0.42 0.06 1", specular=".15", shininess=".3")
    ET.SubElement(asset, "material", name="so101_servo", rgba=".1 .1 .1 1", specular=".35", shininess=".5")
    for name in sorted({part[1] for part in SO101_PARTS}):
        ET.SubElement(asset, "mesh", name=f"part_{name}", file=str(MESHES / f"{name}.stl"))
    links = {part[0] for part in SO101_PARTS}
    for body in root.iter("body"):
        link = next((lk for lk in links if body.get("name", "").endswith(lk)), None)
        if link is None:
            continue
        for g in body.findall("geom"):
            if g.get("type") == "mesh":
                g.set("group", "3")
        for lk, mesh, xyz, rpy, quat, mat in SO101_PARTS:
            if lk == link:
                ET.SubElement(
                    body,
                    "geom",
                    type="mesh",
                    mesh=f"part_{mesh}",
                    pos=_nums(xyz),
                    quat=_nums(quat or _rpy_to_quat(*rpy)),
                    material=f"so101_{mat}",
                    contype="0",
                    conaffinity="0",
                    group="2",
                    mass="0",
                )


def _yam_assets_dir() -> Path:
    if (ASSETS / "oak.png").is_file():
        return ASSETS
    return Path(__file__).resolve().parents[1] / "yam_mujoco" / "assets"


def _build_arm_subtree(
    world: ET.Element,
    actuators: ET.Element,
    contacts: ET.Element,
    urdf_path: Path,
    parts_by_link: dict[str, dict],
    jaw_spec: dict,
    prefix: str,
    base_pos: tuple[float, float, float],
    wrist_cam_name: str,
) -> np.ndarray:
    urdf = ET.parse(urdf_path).getroot()
    urdf_links = {lnk.get("name"): lnk for lnk in urdf.findall("link")}
    child_by_parent = {j.find("parent").get("link"): j for j in urdf.findall("joint")}
    yellow = "1.0 .42 .06 1"  # orange PLA, the most common SO-101 print in the community data
    servo_dark = ".12 .13 .15 1"

    def attach_visual_and_inertial(body_el: ET.Element, link_name: str) -> None:
        lnk = urdf_links[link_name]
        inert = lnk.find("inertial")
        if inert is not None:
            orig = inert.find("origin")
            pos_str = orig.get("xyz", "0 0 0") if orig is not None else "0 0 0"
            mass_str = inert.find("mass").get("value")
            imat = inert.find("inertia")
            ET.SubElement(
                body_el,
                "inertial",
                pos=pos_str,
                mass=mass_str,
                fullinertia=" ".join(imat.get(k) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")),
            )
        if link_name in parts_by_link:
            part = parts_by_link[link_name]
            pose = part["pose"]
            # Disable single-hull collision on arm_root and concave gripper_link (finger_lf) so jaw throat stays open
            no_hull = link_name in ("arm_root", "finger_lf")
            ET.SubElement(
                body_el,
                "geom",
                type="mesh",
                mesh=part["mesh"],
                pos=_nums(pose[4:7]),
                quat=_nums(pose[0:4]),
                rgba=servo_dark if link_name == "wrist_link" else yellow,
                contype="0" if no_hull else "1",
                conaffinity="0" if no_hull else "1",
                mass="0",
            )

    base_body = ET.SubElement(world, "body", name=f"{prefix}arm_root", pos=_nums(base_pos), gravcomp="1")
    attach_visual_and_inertial(base_body, "arm_root")
    cur_parent_el = base_body
    cur_link = "arm_root"
    limits_list: list[list[float]] = []
    chain_bodies = [f"{prefix}arm_root"]

    for idx in range(1, 6):
        j_el = child_by_parent[cur_link]
        next_link = j_el.find("child").get("link")
        orig = j_el.find("origin")
        xyz = [float(x) for x in orig.get("xyz", "0 0 0").split()]
        rpy = [float(x) for x in orig.get("rpy", "0 0 0").split()]
        lim = j_el.find("limit")
        lo, hi = float(lim.get("lower")), float(lim.get("upper"))
        limits_list.append([lo, hi])

        bname = f"{prefix}{next_link}"
        jname = f"{prefix}joint{idx}"
        child_el = ET.SubElement(
            cur_parent_el,
            "body",
            name=bname,
            pos=_nums(xyz),
            quat=_nums(_rpy_to_quat(*rpy)),
            gravcomp="1",
        )
        ET.SubElement(
            child_el,
            "joint",
            name=jname,
            type="hinge",
            axis=j_el.find("axis").get("xyz", "0 0 1"),
            range=f"{lo} {hi}",
        )
        attach_visual_and_inertial(child_el, next_link)
        chain_bodies.append(bname)
        cur_parent_el = child_el
        cur_link = next_link

    ET.SubElement(
        cur_parent_el,
        "site",
        name=f"{prefix}tcp_site",
        pos="-0.0097 -0.0002 -0.09653" if prefix else "0.0161 0.0 -0.09653",
        size="0.005",
        rgba="0.1 0.85 0.3 0",
    )
    ET.SubElement(
        cur_parent_el,
        "camera",
        name=wrist_cam_name,
        pos="0.0025 0.0734 0.0066",
        xyaxes=_camera_xyaxes((0.0, -0.4238, -0.9058), (0.0, 0.9058, -0.4238)),
        resolution="640 480",
        sensorsize=".0064 .0048",
        focalpixel="390.666 390.162",
        principalpixel="2.474 3.854",
    )
    # Convex palm guard above throat (leaves z < -0.052 jaw mouth completely unobstructed)
    ET.SubElement(
        cur_parent_el,
        "geom",
        name=f"{prefix}gripper_palm_box",
        type="box",
        pos="0.0 0.0 -0.026",
        size="0.018 0.022 0.022",
        rgba="0 0 0 0",
    )
    ET.SubElement(
        cur_parent_el,
        "geom",
        name=f"{prefix}fixed_jaw_pad",
        type="box",
        pos="-0.0155 0.0 -0.089",
        size="0.0076 0.008 0.016",
        rgba="0 0 0 0",
        friction="6.0 0.08 0.008",
        condim="6",
        solref="0.012 1",
        solimp="0.95 0.99 0.001",
    )

    pivot = jaw_spec["pivot"]
    jpose = jaw_spec["pose"]
    jaw_bname = f"{prefix}moving_jaw"
    jaw_jname = f"{prefix}gripper_joint"
    jaw_body = ET.SubElement(cur_parent_el, "body", name=jaw_bname, pos=_nums(pivot), gravcomp="1")
    ET.SubElement(jaw_body, "inertial", pos="0 0 -0.03", mass="0.032", diaginertia="1e-5 1e-5 1e-5")
    ET.SubElement(
        jaw_body,
        "joint",
        name=jaw_jname,
        type="hinge",
        axis=_nums(jaw_spec["axis"]),
        range=f"{JAW_CLOSED_RAD} {JAW_OPEN_RAD}",
        damping="0.25",
    )
    rel_pos = np.asarray(jpose[4:7], dtype=np.float64) - np.asarray(pivot, dtype=np.float64)
    ET.SubElement(
        jaw_body,
        "geom",
        type="mesh",
        mesh=jaw_spec["mesh"],
        pos=_nums(rel_pos),
        quat=_nums(jpose[0:4]),
        rgba=yellow,
        contype="0",
        conaffinity="0",
        mass="0",
    )
    ET.SubElement(
        jaw_body,
        "geom",
        name=f"{prefix}moving_jaw_pad",
        type="box",
        pos="-0.0062 -0.0188 -0.074",
        quat=_nums(_rpy_to_quat(0.0, 0.20, 0.0)),
        size="0.0035 0.008 0.0155",
        rgba="0 0 0 0",
        friction="6.0 0.08 0.008",
        condim="6",
        solref="0.012 1",
        solimp="0.95 0.99 0.001",
    )
    chain_bodies.append(jaw_bname)

    for idx_a, body_a in enumerate(chain_bodies):
        for body_b in chain_bodies[idx_a + 1 :]:
            ET.SubElement(contacts, "exclude", body1=body_a, body2=body_b)

    for idx, (lo, hi) in enumerate(limits_list, start=1):
        ET.SubElement(
            actuators,
            "position",
            name=f"{prefix}act_joint{idx}",
            joint=f"{prefix}joint{idx}",
            kp="55",
            kv="5.0",
            ctrlrange=f"{lo} {hi}",
            forcerange="-10 10",
        )
    ET.SubElement(
        actuators,
        "position",
        name=f"{prefix}act_gripper",
        joint=jaw_jname,
        kp="40",
        kv="3.5",
        ctrlrange=f"{JAW_CLOSED_RAD} {JAW_OPEN_RAD}",
        forcerange="-8 8",
    )
    return np.asarray(limits_list, dtype=np.float64)


def build_xml() -> tuple[str, dict[str, np.ndarray]]:
    """Build MJCF scene XML and joint limit table for the single-arm SO-101 at `(0, 0, 0)`.

    @return Tuple `(xml_string, limits_by_side)` of MJCF XML and `(5, 2)` radian joint limits.
    """
    mesh_dir = _so101_mesh_dir()
    yam_assets = _yam_assets_dir()
    view = json.loads((mesh_dir / "view.json").read_text(encoding="utf-8"))

    root = ET.Element("mujoco", model="Dream One-Arm SO-101 Sim")
    ET.SubElement(root, "compiler", angle="radian", meshdir=str(mesh_dir))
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

    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "global", offwidth="640", offheight="480")
    ET.SubElement(visual, "quality", shadowsize="4096", offsamples="4")
    # Indoor look: bright, soft shadows (a strong ambient term), warm room light
    ET.SubElement(visual, "headlight", ambient=".30 .29 .28", diffuse=".14 .14 .14", specular="0 0 0")

    defaults = ET.SubElement(root, "default")
    ET.SubElement(defaults, "geom", friction="1.6 0.01 0.001", solref="0.015 1", solimp="0.9 0.95 0.001")
    ET.SubElement(defaults, "joint", damping="0.35", armature="0.008")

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
        ET.SubElement(asset, "texture", name=name, type="2d", file=str(yam_assets / f"{name}.png"))
        ET.SubElement(
            asset,
            "material",
            name=name,
            texture=name,
            texrepeat="2 2" if name == "oak" else "1 1",
            specular=".04" if name == "oak" else ".10",
            shininess=".12",
        )
    ET.SubElement(asset, "texture", name="apple_tex", type="2d", file=str(yam_assets / "fruits/apple/texture_map.png"))
    ET.SubElement(asset, "material", name="apple_mat", texture="apple_tex", specular=".15", shininess=".12")
    ET.SubElement(
        asset, "mesh", name="apple_scan", file=str(yam_assets / "fruits/apple/visual.obj"), scale="0.78 0.78 0.78"
    )

    parts_by_link: dict[str, dict] = {}
    for p in view["parts"]:
        mfile = p["mesh"]
        ET.SubElement(asset, "mesh", name=mfile, file=mfile, smoothnormal="true")
        parts_by_link[p["link"]] = p
    jaw_spec = view["jaws"][0]
    ET.SubElement(asset, "mesh", name=jaw_spec["mesh"], file=jaw_spec["mesh"], smoothnormal="true")

    world = ET.SubElement(root, "worldbody")
    # Ceiling key light (soft, warm, the one that casts shadows) and two fills from the room
    ET.SubElement(
        world,
        "light",
        pos="0.2 0.1 2.0",
        dir="0 0 -1",
        diffuse=".42 .40 .36",
        specular=".05 .05 .05",
        cutoff="70",
        exponent="1",
    )
    ET.SubElement(
        world,
        "light",
        pos="1.4 0.9 1.0",
        dir="-1 -0.5 -0.6",
        diffuse=".18 .18 .19",
        specular="0 0 0",
        castshadow="false",
    )
    ET.SubElement(
        world,
        "light",
        pos="-0.8 -1.2 1.0",
        dir="0.6 1 -0.6",
        diffuse=".14 .14 .15",
        specular="0 0 0",
        castshadow="false",
    )
    _add_room(asset, world, (0.18, 0.18), (0.42, 0.42), 0.0, -0.75, _nums)
    # Pin the scene size to the table's (as before the room): MuJoCo scales the near clip and the shadow map by it,
    # and the room's 8.8 m clipped everything within 8.8 cm of the wrist camera (the jaws) and blurred shadows.
    ET.SubElement(root, "statistic", extent="1.33", center="0.18 0.18 -0.1")
    ET.SubElement(
        world,
        "geom",
        name="table",
        type="box",
        pos="0.18 0.18 -0.025",
        size="0.42 0.42 0.025",
        material="oak",
    )

    # `scene` camera 0.18 m left of arm_root, 0.62 m up. Moving it closer (0.44 m up) dropped dream-1-beta
    # from 6/6 to 2/6 (2026-12-22).
    ET.SubElement(
        world,
        "camera",
        name="scene",
        pos="-0.16 0.18 0.62",
        xyaxes=_camera_xyaxes((0.5, 0.0, -0.8660254), (0.8660254, 0.0, 0.5)),
        resolution="640 480",
        sensorsize=".0064 .0048",
        focalpixel="392.1956 391.7224",
        principalpixel="1.6106 -2.1237",
    )
    ET.SubElement(
        world,
        "camera",
        name="overview",
        pos="0.54 -0.32 0.40",
        xyaxes="0.60 0.80 0 -0.39 0.29 0.87",
        fovy="48",
    )

    contacts = ET.SubElement(root, "contact")
    actuators = ET.SubElement(root, "actuator")
    limits_by_side: dict[str, np.ndarray] = {}

    limits_by_side["right"] = _build_arm_subtree(
        world,
        actuators,
        contacts,
        ASSETS / "so101_faas_right.urdf",
        parts_by_link,
        jaw_spec,
        prefix="",
        base_pos=(0.0, 0.0, 0.0),
        wrist_cam_name="wrist_r",
    )
    block_pos = "0.175 0.065 0.017"
    apple_pos = "0.26 0.34 0.025"
    plate_pos = "0.24 0.24 0.003"

    block = ET.SubElement(world, "body", name="red_block", pos=block_pos)
    ET.SubElement(block, "freejoint", name="block_free")
    ET.SubElement(
        block,
        "geom",
        type="box",
        size="0.017 0.017 0.017",
        mass="0.035",
        rgba=".88 .22 .18 1",
        friction="2.5 0.05 0.005",
    )

    apple = ET.SubElement(world, "body", name="apple", pos=apple_pos)
    ET.SubElement(apple, "freejoint", name="apple_free")
    ET.SubElement(
        apple,
        "geom",
        type="mesh",
        mesh="apple_scan",
        material="apple_mat",
        contype="0",
        conaffinity="0",
        mass="0",
    )
    ET.SubElement(
        apple,
        "geom",
        type="sphere",
        pos="0 0 0.001",
        size="0.024",
        mass="0.055",
        rgba="0 0 0 0",
        friction="2.5 0.05 0.005",
    )

    coaster = ET.SubElement(world, "body", name="plate", pos=plate_pos)
    ET.SubElement(coaster, "geom", type="cylinder", size="0.052 0.003", material="blue_glaze", rgba=".36 .54 .72 1")

    _add_part_visuals(root, asset)
    return ET.tostring(root, encoding="unicode"), limits_by_side


class So101Env:
    """Single-arm 5-DoF SO-101 tabletop MuJoCo environment (30 Hz control, 600 Hz physics, LeRobot degree/0..100)."""

    SUBSTEPS = 20  # 20 * (1/600 s) = 1/30 s (30.0 Hz)

    def __init__(self, *, control_hz: int = 30) -> None:
        """Create and reset the single-arm 5-DoF SO-101 tabletop simulation environment.

        @param control_hz Control loop tick rate in Hz.
        """
        self.control_hz = int(control_hz)
        self.substeps = max(1, round(600.0 / self.control_hz))
        self._max_delta_rad = 3.0 / self.control_hz
        xml_str, limits_map = build_xml()
        self.joint_limits = limits_map["right"]
        self.model = mujoco.MjModel.from_xml_string(xml_str)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=480, width=640)
        self._joint_qpos_ids = np.array(
            [self.model.jnt_qposadr[self.model.joint(f"joint{i}").id] for i in range(1, 6)],
            dtype=np.int32,
        )
        self._grip_qpos = int(self.model.jnt_qposadr[self.model.joint("gripper_joint").id])
        self._tcp_site = int(self.model.site("tcp_site").id)
        self._q_cmd = SO101_HOME_RIGHT_RAD.copy()
        self._cam_cache: dict[str, np.ndarray] = {}
        self.reset()

    def reset(self) -> None:
        """Reset the SO-101 arm, jaw, and tabletop objects to their initial rest state."""
        mujoco.mj_resetData(self.model, self.data)
        self._cam_cache.clear()
        self._q_cmd = SO101_HOME_RIGHT_RAD.copy()
        self.data.qpos[self._joint_qpos_ids] = SO101_HOME_RIGHT_RAD
        self.data.qpos[self._grip_qpos] = JAW_OPEN_RAD
        self.data.ctrl[:5] = SO101_HOME_RIGHT_RAD
        self.data.ctrl[5] = JAW_OPEN_RAD
        for _ in range(40):
            mujoco.mj_step(self.model, self.data)

    def joints_rad(self) -> np.ndarray:
        """Read the 5 SO-101 arm joint angles in radians.

        @return Copy of the 5-element joint angle vector in radians.
        """
        return self.data.qpos[self._joint_qpos_ids].copy()

    def grip_0_1(self) -> float:
        """Read normalized jaw opening fraction in `[0, 1]` (`0` closed, `1` open).

        @return Jaw opening fraction in `[0, 1]`.
        """
        return float(np.clip((self.data.qpos[self._grip_qpos] - JAW_CLOSED_RAD) / JAW_SPAN_RAD, 0.0, 1.0))

    def read_lerobot_deg(self) -> tuple[np.ndarray, float]:
        """Read arm joints in degrees and jaw opening in `[0, 100]` (`use_degrees=True` convention).

        @return Tuple `(joints_deg_5, grip_0_100)`.
        """
        return np.rad2deg(self.joints_rad()), self.grip_0_1() * 100.0

    def write_lerobot_deg(self, joints_deg_5: np.ndarray, grip_0_100: float) -> None:
        """Step one control tick toward degree joint targets and a `0..100` jaw command.

        @param joints_deg_5 Desired 5-element joint angles in degrees.
        @param grip_0_100 Desired jaw opening percentage in `[0, 100]`.
        """
        q_target = np.clip(
            np.deg2rad(np.asarray(joints_deg_5, dtype=np.float64)),
            self.joint_limits[:, 0],
            self.joint_limits[:, 1],
        )
        delta = np.clip(q_target - self._q_cmd, -self._max_delta_rad, self._max_delta_rad)
        self._q_cmd = np.clip(self._q_cmd + delta, self.joint_limits[:, 0], self.joint_limits[:, 1])
        self.data.ctrl[:5] = self._q_cmd
        self.data.ctrl[5] = JAW_CLOSED_RAD + float(np.clip(grip_0_100 / 100.0, 0.0, 1.0)) * JAW_SPAN_RAD
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        self._cam_cache.clear()

    def tcp_xyz(self) -> np.ndarray:
        """Read the open-mouth jaw-pad TCP position in world meters.

        @return 3-element `(x, y, z)` TCP position in meters.
        """
        return self.data.site_xpos[self._tcp_site].copy()

    def object_xyz(self, body_name: str = "red_block") -> np.ndarray:
        """Read a tabletop object's world position in meters.

        @param body_name MuJoCo body name of the object.
        @return 3-element `(x, y, z)` position in meters.
        """
        return self.data.body(body_name).xpos.copy()

    def camera_rgb(self, name: str) -> np.ndarray:
        """Render a 640x480 uint8 RGB image from a named scene camera.

        @param name Camera name (`scene`, `wrist_r`, or `overview`).
        @return Rendered `(480, 640, 3)` uint8 RGB array.
        """
        cached = self._cam_cache.get(name)
        if cached is None:
            self.renderer.update_scene(self.data, camera=name)
            cached = self.renderer.render().copy()
            self._cam_cache[name] = cached
        return cached

    def step_idle(self) -> None:
        """Advance physics by one control tick while holding current actuator targets."""
        mujoco.mj_step(self.model, self.data, nstep=self.substeps)
        self._cam_cache.clear()

    def close(self) -> None:
        """Release the offscreen MuJoCo renderer resources."""
        self.renderer.close()
