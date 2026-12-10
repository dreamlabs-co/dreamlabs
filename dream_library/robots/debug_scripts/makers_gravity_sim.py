"""What gravity compensation does to a Maker Arm holding still, in MuJoCo, before it runs on a real arm.

Loads the Maker Arm's MuJoCo model (`MODEL`, from the monorepo's browser sim: the vendor URDF's masses, in the
driver's joint frame), switches off its own actuators and its per-body gravity cancelling, and holds each pose the
way the motors do: per joint the MIT law `kp x error - kd x velocity + feed-forward`, clamped to the motor's torque,
with the driver's own kp and kd (`robots.makers.JOINTS`) and the feed-forward refreshed at the driver's 60 Hz tick.
It prints how far each joint settles under its target with the feed-forward at 0 (no gravity torque) and at
`robots.makers.sim_gravity_nm` (the v1 URDF's gravity torque, what the sim's links weigh). `--mass-scale` makes every
link heavier than the v1 URDF says while the feed-forward keeps its masses, to show what a model that is light does:
a real arm weighs what the vendor's fitted URDF says (`robots.makers.LINKS`, which the driver's `gravity_nm` uses
and this sim does not). No hardware.

    .venv/bin/python debug_scripts/makers_gravity_sim.py
    .venv/bin/python debug_scripts/makers_gravity_sim.py --mass-scale 1.5
"""

import argparse
import math
import pathlib

import mujoco
import numpy as np

from robots import makers, robstride

## The sim's Maker Arm, from this file: dream_library/robots/debug_scripts -> the repository root.
MODEL = pathlib.Path(__file__).resolve().parents[3] / "platform" / "sim" / "models" / "robots" / "makers" / "robot.xml"

## Poses to hold, degrees, base to wrist: inside every soft limit, the shoulder and the elbow carrying the arm.
POSES = {
    "arm out": (0.0, -60.0, 60.0, 0.0, 0.0, 0.0),
    "reaching": (20.0, -80.0, 50.0, 30.0, -20.0, 40.0),
    "raised": (-45.0, -30.0, 120.0, -40.0, 60.0, -90.0),
    "stretched": (90.0, -150.0, 200.0, 90.0, -80.0, 120.0),
}

## The driver's command rate, Hz: the feed-forward is the gravity torque at the pose the last tick read.
TICK_HZ = makers.ARM.tick_hz

## The gripper's jaws are held shut with this stiffness, N/m, and damping, N s/m: they only add their weight.
JAW_KP, JAW_KD = 500.0, 10.0


def hold(model: mujoco.MjModel, pose_deg: tuple[float, ...], *, gravity: bool, seconds: float) -> dict[str, float]:
    """Holds `pose_deg` for `seconds` on the MIT law and returns how it settled.

    @param model The arm, its actuators and gravity cancelling off.
    @param pose_deg The target, degrees, base to wrist.
    @param gravity Whether the feed-forward is makers.sim_gravity_nm() at the last tick's pose, or 0.
    @param seconds How long to hold.
    @return Per joint its sag, degrees (target minus where it settled, averaged over the last 0.5 s), then `speed`,
        the largest joint speed at the end, deg/s, and `peak`, the largest torque over the motor's limit.
    """
    data = mujoco.MjData(model)
    joints = [model.joint(f"joint{i}") for i in range(1, 7)]
    jaws = [j for j in range(model.njnt) if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE]
    target = np.radians(pose_deg)
    for joint, q in zip(joints, target, strict=True):
        data.qpos[joint.qposadr[0]] = q
    mujoco.mj_forward(model, data)
    tmax = [robstride.MOTOR_LIMITS[j.model][2] for j in makers.JOINTS]
    every = max(1, round(1.0 / (TICK_HZ * model.opt.timestep)))
    steps = round(seconds / model.opt.timestep)
    tail = round(0.5 / model.opt.timestep)
    feedforward = np.zeros(6)
    settled = np.zeros(6)
    peak = 0.0
    for step in range(steps):
        q = np.array([data.qpos[j.qposadr[0]] for j in joints])
        qd = np.array([data.qvel[j.dofadr[0]] for j in joints])
        if step % every == 0 and gravity:
            feedforward = np.array(makers.sim_gravity_nm(tuple(np.degrees(q))))
        for i, (joint, spec) in enumerate(zip(joints, makers.JOINTS, strict=True)):
            torque = spec.kp * (target[i] - q[i]) - spec.kd * qd[i] + feedforward[i]
            peak = max(peak, abs(torque) / tmax[i])
            data.qfrc_applied[joint.dofadr[0]] = float(np.clip(torque, -tmax[i], tmax[i]))
        for jaw in jaws:
            dof = model.jnt_dofadr[jaw]
            data.qfrc_applied[dof] = -JAW_KP * data.qpos[model.jnt_qposadr[jaw]] - JAW_KD * data.qvel[dof]
        mujoco.mj_step(model, data)
        if step >= steps - tail:
            settled += q
    settled /= tail
    result = {spec.name: math.degrees(t - s) for spec, t, s in zip(makers.JOINTS, target, settled, strict=True)}
    result["speed"] = math.degrees(max(abs(data.qvel[j.dofadr[0]]) for j in joints))
    result["peak"] = peak
    return result


def load(mass_scale: float) -> mujoco.MjModel:
    """The sim's Maker Arm with its actuators and gravity cancelling off, every link `mass_scale` times heavier.

    @param mass_scale How much heavier every link is than the URDF says.
    @return The model.
    """
    model = mujoco.MjModel.from_xml_path(str(MODEL))
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_ACTUATION
    model.body_gravcomp[:] = 0.0
    model.body_mass[1:] *= mass_scale
    return model


def main() -> None:
    """Holds every pose with the feed-forward off, then on, and prints each joint's sag."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--mass-scale", type=float, default=1.0, help="links this much heavier than the URDF says")
    parser.add_argument("--seconds", type=float, default=3.0, help="how long each pose is held")
    args = parser.parse_args()
    model = load(args.mass_scale)
    names = [joint.name for joint in makers.JOINTS]
    print(f"Maker Arm in MuJoCo, links x{args.mass_scale:g} the URDF's mass; sag = target - settled, degrees")
    print(f"{'pose':10} {'gravity':8} " + " ".join(f"{n[:11]:>11}" for n in names) + "   end deg/s  peak/limit")
    for label, pose in POSES.items():
        for gravity in (False, True):
            r = hold(model, pose, gravity=gravity, seconds=args.seconds)
            sags = " ".join(f"{r[n]:+11.2f}" for n in names)
            print(f"{label:10} {'on' if gravity else 'off':8} {sags}   {r['speed']:9.3f}  {r['peak']:10.2f}")


if __name__ == "__main__":
    main()
