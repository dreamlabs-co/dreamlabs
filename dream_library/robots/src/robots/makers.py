"""A MakerMods Makers Arm, as a table for #robots.motor_arm; the only module that knows the Makers Arm.

The Makers Arm is the vendor's brakeless arm on seven RobStride motors (six joints and the gripper), one CAN adapter
per arm. Its driver is the shared bus-arm thread (#robots.motor_arm.MotorArm) over a #robots.robstride.RobstrideChain:
together they are a port of the Makers Arm's reference driver (its follower, station and command stepper
at `a7da8d99`, the commit `tests/data/makers_parity.json` records), with every safety check it has;
`tests/test_makers_parity.py` holds them to its frames byte for byte.

Not ported: teleoperation and the Star leaders, calibration (setting the motors' zero), the adapter reopen after an
I/O failure (here an adapter that fails latches the arm down, and the station's Reset reopens it), and the raw-USB
candleLight transport (#robots.robstride says why).

One departure, decided 2026-10-17: each joint's MIT frame carries the arm's gravity torque at the pose it
read (#gravity_nm), as the Metal arm's does. The source sends none, so a joint held the arm up through its `kp` alone
and settled under its target by the torque over it: the shoulder and the elbow sat 1 to 3 degrees low, which the
setup wizard's hold check read as a joint that does not follow. `tests/test_makers_parity.py` compares with gravity
off. The masses are the vendor's fitted URDF (#LINKS), which predicts what real arms held at low and at raised poses;
the v1 URDF's came out about a fifth light. #robots.robstride.RobstrideChain eases the torque in after torque-on.

Units: joints are the turn-corrected motor angles in radians with no sign flip, the frame the Makers datasets were
recorded in and dream's IK model reads (`dream_ik`'s `maker_arm_ik.urdf`). The gripper's stroke runs from 0 closed to
#GRIPPER_MAX_MM open, linear in the motor angle between the config's `gripper_closed_deg` and `gripper_open_deg`.

@see ARM, JOINTS
"""

import math
from collections.abc import Callable
from typing import Any

from shared.contracts import station

from robots import config, motor_arm, robstride

## The six joints, base to wrist, the same on both arms: name, CAN id, motor model (RS02 `"O1"` on the shoulder lift
## and the elbow, RS00 `"O0"` elsewhere), the vendor's bench MIT `kp` and `kd`, and soft limits in degrees from the
## folded calibration pose (the vendor's mechanical-stop capture).
JOINTS = (
    motor_arm.Joint("shoulder_pan", 1, "O0", 60.0, 4.0, (-158.2, 156.1)),
    motor_arm.Joint("shoulder_lift", 2, "O1", 150.0, 4.5, (-175.3, -3.2)),
    motor_arm.Joint("elbow_flex", 3, "O1", 90.0, 3.0, (2.8, 236.1)),
    motor_arm.Joint("wrist_flex", 4, "O0", 30.0, 2.0, (-65.2, 104.0)),
    motor_arm.Joint("wrist_yaw", 5, "O0", 30.0, 2.0, (-97.6, 78.0)),
    motor_arm.Joint("wrist_roll", 6, "O0", 30.0, 2.0, (-153.2, 152.0)),
)
## The gripper's stroke, mm: the Makers datasets record the gripper in it, and the loop's 0..1 is its
## fraction.
GRIPPER_MAX_MM = 80.0
## The arm's links for #gravity_nm, from MakerMods' fitted Maker Arm URDF (`maker-arm-sdk` `f254370`,
## `maker_arm/urdf/robot.urdf`): per joint, base to wrist, its origin, its axis, and the link it turns
## (#robots.motor_arm.GravityLink). The vendor fitted these masses to holding torques measured on an arm (16 poses,
## each approached from both sides so static friction cancels; `tests/data/makers_gravity_measured.json`): the
## forearm is 0.90 kg where v1 said 0.6, and the upper arm's centre of mass sits 48 mm from the shoulder where v1 said
## 134. The wrist roll's link carries the two jaws, closed: 0.466 kg together. The wrist yaw's axis is flipped from
## the vendor's, as in dream's `maker_arm_ik.urdf` and the platform sim: the arm reports that joint opposite to it.
LINKS: tuple[motor_arm.GravityLink, ...] = (
    (
        (0.0, 0.030799999, 0.0),
        (-1.5707963, 0.0, 0.0),
        (0.0, 0.0, -1.0),
        0.55,
        (0.00013418072, 0.00023828401, 0.046440916),
    ),
    ((0.0, 0.0, 0.0583), (1.5707963, 0.0, 0.0), (0.0, 0.0, -1.0), 0.7, (0.0483, -0.00029654773, 0.00022721862)),
    ((0.19, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 0.9018, (-0.11644464, 0.04526336, 0.0010285217)),
    ((-0.174, 0.076315136, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 0.466, (-0.064496017, 0.039703674, 0.00044218785)),
    (
        (-0.084967787, 0.032692166, 0.0),
        (1.5707963, 0.0, 0.17453293),
        (0.0, 0.0, -1.0),
        0.40775,
        (0.000825995, 0.00002791615, 0.04138047),
    ),
    (
        (-0.00025000013, 0.0, 0.04695),
        (0.0, 1.5707963, 0.0),
        (0.0, 0.0, 1.0),
        0.465999999,
        (0.0024154705, -0.0000121241, -0.0906711511),
    ),
)
## The platform sim's Maker Arm, built from the vendor's v1 URDF (`maker-arm-sdk` `b30d05a2`) before the fit: what
## its links weigh, for checking #robots.motor_arm.gravity_nm() against MuJoCo. Not what the motors carry (#LINKS).
SIM_LINKS: tuple[motor_arm.GravityLink, ...] = (
    LINKS[0],
    ((0.0, 0.0, 0.0583), (1.5707963, 0.0, 0.0), (0.0, 0.0, -1.0), 0.7, (0.13427204, -0.00029655, 0.00022722)),
    ((0.19, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 0.6, (-0.09644464, 0.06526336, -0.00027148)),
    ((-0.174, 0.076315136, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, -1.0), 0.4, (-0.06449602, 0.03970367, 0.00044219)),
    (
        (-0.084967787, 0.032692166, 0.0),
        (1.5707963, 0.0, 0.17453293),
        (0.0, 0.0, -1.0),
        0.35,
        (0.000826, 0.0000279, 0.04138047),
    ),
    ((-0.00025000013, 0.0, 0.04695), (0.0, 1.5707963, 0.0), (0.0, 0.0, 1.0), 0.4, (0.002415, -0.000012, -0.090671)),
)
## The URDF's base frame is the CAD's, Y up; its `world_to_base` joint turns it Z up.
BASE_RPY = (1.5707963, 0.0, 0.0)
## Per joint, base to wrist, the most gravity torque a frame carries, N.m (the vendor SDK's `gravity_limit_nm`): above
## the model's largest inside the soft limits, below each motor's range, so a bad pose reading cannot ask for more.
GRAVITY_LIMITS_NM = (0.5, 15.0, 7.5, 2.0, 0.5, 0.5)


def sim_gravity_nm(q_deg: tuple[float, ...]) -> tuple[float, ...]:
    """The torque each joint holds the platform sim's Maker Arm against gravity with.

    #robots.motor_arm.gravity_nm() on #SIM_LINKS, the v1 masses the sim is built from.

    @param q_deg The arm's joints, degrees, base to wrist.
    @return Per joint, base to wrist, its gravity torque, N.m.
    """
    return motor_arm.gravity_nm(SIM_LINKS, q_deg, base_rpy=BASE_RPY)


def gravity_nm(q_deg: tuple[float, ...]) -> tuple[float, ...]:
    """The torque each joint's MIT frame carries against gravity.

    #robots.motor_arm.gravity_nm() on #LINKS, each joint capped at its #GRAVITY_LIMITS_NM; a pose that is not a number
    carries none.

    @param q_deg The arm's joints, degrees, base to wrist.
    @return Per joint, base to wrist, its gravity torque, N.m.
    """
    if not all(math.isfinite(q) for q in q_deg[: len(LINKS)]):
        return (0.0,) * len(LINKS)
    return motor_arm.capped_gravity_nm(motor_arm.gravity_nm(LINKS, q_deg, base_rpy=BASE_RPY), GRAVITY_LIMITS_NM)


def _gripper(cfg: config.ArmConfig) -> motor_arm.Joint:
    """The gripper's motor: CAN id 7, its `kp` low so grip force stays compliant, its soft limits the stroke's ends."""
    return motor_arm.Joint("gripper", 7, "O0", 20.0, 0.5, (cfg.gripper_open_deg, cfg.gripper_closed_deg))


def _chain(
    side: str,
    cfg: config.ArmConfig,
    *,
    opener: Callable[[str], Any],
    clock: Callable[[], float],
    sleep: Callable[[float], Any],
) -> robstride.RobstrideChain:
    """The arm's RobStride motors, the gripper through its hold (`gripper_hold_torque_nm`), every joint carrying its
    gravity torque (#gravity_nm) when `DREAM_ARM_GRAVITY_V2` is on (`shared.contracts.station.ARM_GRAVITY_V2`), none
    when it is off, as before."""
    joints = (*JOINTS, _gripper(cfg))
    return robstride.RobstrideChain(
        side,
        cfg.can_channel,
        joints,
        cfg.gripper_hold_torque_nm,
        gravity=gravity_nm if station.ARM_GRAVITY_V2 else None,
        opener=opener,
        clock=clock,
        sleep=sleep,
    )


## The Makers Arm: a 60 Hz policy tick, parked before torque-off at its folded calibration pose
## (every joint at zero) at 30 deg/s (the vendor's MAKER_RETURN_SPEED_DEG_S), the gripper open.
ARM = motor_arm.ArmSpec(
    name="makers",
    ik="makers",
    tick_hz=60.0,
    rest_speed_deg_s=30.0,
    rest_rad=(0.0,) * 6,
    grip_scale_mm=GRIPPER_MAX_MM,
    grip_margin_mm=2.0,
    temp_warn_c=55.0,
    temp_stop_c=65.0,
    chain=_chain,
)
