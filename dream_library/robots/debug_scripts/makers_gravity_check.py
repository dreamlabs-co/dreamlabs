"""One real Maker Arm holds a pose with its gravity torque off, then on: what each joint settles at, what torque it
reads, and what `robots.makers.gravity_nm` would send, so a wrong sign, a light URDF or a zero that does not match
shows in numbers. The real-arm check to run before turning `DREAM_ARM_GRAVITY_V2` on for a Maker Arm.

    .venv/bin/python debug_scripts/makers_gravity_check.py --side right
    .venv/bin/python debug_scripts/makers_gravity_check.py --side left --hold 4

Someone stays at the arm the whole time. The motors are off while the operator puts the arm in a pose by hand and
holds it there; Enter energizes the motors at that pose and the arm holds itself for `--hold` seconds with the
feed-forward at 0, then again with the feed-forward at the model's torque, then prints a table per phase. Torque
goes off at the end, after a second Enter, so the operator is holding the arm up when it goes limp. Any joint more
than #ABORT_DEG from its target, or a Ctrl-C, switches every motor off at once: stand ready to catch the arm.

Reading the table: with the feed-forward off, the torque each motor reports is the arm's real gravity load at that
pose (the spring, `kp` x sag, is all that carries it), so `read` against `model` says whether the model has the
sign and the size right; the ratio `read / model` per joint is what `robots.makers.LINKS` still misses (on
2026-10-22, with the v1 URDF, it was 1.1 to 1.25; the fitted URDF should bring it to about 1). Switched on, the
feed-forward eases in over `robots.robstride.GRAVITY_RAMP_S`. With it on, the sag should
shrink toward 0, and `read` should stay about the same (the load did not change): a sag that grows, or flips sign,
means the feed-forward pushes the wrong way. The first phase runs right after the operator's hand let go, so its
numbers run low when the hand lingered; the last phase is the one to read.

Refuses while another program holds the arms (the station, `dreamcli setup`, a run), through their lock.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import os
import pathlib
import sys
import time

from robots import arms_lock, config, errors, makers, motor_arm, robstride

## A joint this far from its target, degrees, switches the arm off: the pose is wrong or the feed-forward fights it.
ABORT_DEG = 15.0
## The tick, as the driver's.
TICK_S = 1.0 / makers.ARM.tick_hz
## How the lock names this script to whoever is refused by it.
HOLDER = "makers_gravity_check"


def settle(chain: robstride.RobstrideChain, goal: list[float], seconds: float) -> motor_arm.MotorReading:
    """Sends the goal every tick for `seconds` and returns the last reading; off and out at #ABORT_DEG.

    @param chain The arm, energized.
    @param goal The target per motor, degrees, base to gripper.
    @param seconds How long to hold.
    @return The reading after the last frame.
    @throws ArmError A joint is #ABORT_DEG from its target; the motors are off.
    """
    end = time.monotonic() + seconds
    reading = chain.command(list(goal))
    while time.monotonic() < end:
        time.sleep(TICK_S)
        reading = chain.command(list(goal))
        for name, q, target in zip(chain.names[:-1], reading.q_deg, goal, strict=False):
            if abs(q - target) > ABORT_DEG:
                chain.relax()
                raise errors.ArmError(f"{name} is {q - target:+.1f} deg from its target: motors off")
    return reading


def table(phase: str, chain: robstride.RobstrideChain, goal: list[float], reading: motor_arm.MotorReading) -> None:
    """Prints one phase's numbers per joint, the gripper left out.

    @param phase The phase's name, the table's heading.
    @param chain The arm, for its joints' names and gains.
    @param goal The target per motor, degrees.
    @param reading The reading the phase ended on.
    """
    model = makers.gravity_nm(tuple(reading.q_deg[:-1]))
    print(f"\n{phase}")
    print(f"{'joint':<14}{'target':>9}{'settled':>9}{'sag':>8}{'kp*sag':>9}{'read':>8}{'model':>8}{'read/model':>12}")
    for i, name in enumerate(chain.names[:-1]):
        sag = goal[i] - reading.q_deg[i]
        kp = makers.JOINTS[i].kp
        spring = kp * math.radians(sag)
        read, want = reading.torque_nm[i], model[i]
        ratio = f"{read / want:12.2f}" if abs(want) > 0.2 else f"{'-':>12}"
        print(f"{name:<14}{goal[i]:9.2f}{reading.q_deg[i]:9.2f}{sag:8.2f}{spring:9.2f}{read:8.2f}{want:8.2f}{ratio}")
    temps = ", ".join(
        f"{n} {t['driver']:.0f}C" for n, t in zip(chain.names, reading.temperatures_c or (), strict=False)
    )
    print(f"velocity deg/s: {' '.join(f'{v:+.1f}' for v in reading.velocity_deg_s[:-1])};  {temps}")


def main() -> int:
    """Runs the three holds on the arm the flags name and prints a table per phase.

    @return The exit code: 0, or 2 for a config that is not a Maker Arm's.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--config", default="~/.dreamlabs/station.yaml")
    parser.add_argument("--side", choices=("left", "right"), required=True)
    parser.add_argument("--hold", type=float, default=3.0, help="seconds per phase (default 3)")
    args = parser.parse_args()
    app = config.load(os.path.expanduser(args.config))
    cfg = app.follower_l if args.side == "left" else app.follower_r
    if app.body != "makers":
        print(f"the config's body is {app.body!r}, not a Maker Arm", file=sys.stderr)
        return 2
    lock = pathlib.Path(os.path.expanduser(args.config)).parent / arms_lock.LOCK_NAME
    chain = makers._chain(args.side, cfg, opener=robstride.open_can_bus, clock=time.monotonic, sleep=time.sleep)
    with arms_lock.holding(lock, HOLDER):
        chain.open()
        try:
            first = chain.read()
            print(f"{args.side} arm open, motors off; reads {' '.join(f'{q:.1f}' for q in first.q_deg[:-1])} deg")
            while True:
                input("Put the arm in the pose to test by hand, hold it there, and press Enter to energize it... ")
                start = chain._read()
                goal = list(start.q_deg)
                print(f"reads {' '.join(f'{q:.1f}' for q in goal[:-1])} deg")
                outside = [
                    f"{name} {q:.1f} is outside ({lo:.1f}, {hi:.1f})"
                    for name, q in zip(chain.names[:-1], goal, strict=False)
                    for lo, hi in (chain.limits_deg[name],)
                    if not lo <= q <= hi
                ]
                if not outside:
                    break
                # A target past a soft limit is clamped, and the clamp looks like a sag.
                print("move the arm back inside its limits first: " + "; ".join(outside))
            lo, hi = chain.limits_deg[chain.names[-1]]
            goal[-1] = min(max(goal[-1], min(lo, hi)), max(lo, hi))
            chain.enable()
            print(f"energized; holding {args.hold:g} s with the feed-forward OFF")
            chain._gravity = None  # the chain's switch; makers._chain() wires gravity_nm on
            table("feed-forward OFF", chain, goal, settle(chain, goal, args.hold))
            print(f"holding {args.hold:g} s with the feed-forward ON (robots.makers.gravity_nm)")
            chain._gravity = makers.gravity_nm
            table("feed-forward ON", chain, goal, settle(chain, goal, args.hold))
            print(f"holding {args.hold:g} s with it OFF again")
            chain._gravity = None
            table("feed-forward OFF again", chain, goal, settle(chain, goal, args.hold))
            input("\nHold the arm up, then press Enter to switch the motors off... ")
        finally:
            with contextlib.suppress(Exception):
                chain.close(disable_torque=True)
            print("motors off")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted: motors off", file=sys.stderr)
        sys.exit(130)
