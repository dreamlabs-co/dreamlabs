"""Success checks for the example's put tasks, read from the simulation state.

A task of the form "put <object> into/on <container>" names one of the scene's objects (apple, orange, banana, water
bottle) and one of its two containers (bowl, plate). judge() says whether the object is there now: its centre over
the container, at the container's height (sitting in the bowl or on the plate, not held above it), still, and not
touching a fingertip. The whole task must be that one put: any other task, one with a second step or a negation
included, has no automatic check, and judge() says so rather than guess.
"""

import re

import numpy as np

## The scene's objects a task may name: the word in the task -> the body in the scene.
OBJECTS = {"apple": "apple", "orange": "orange", "banana": "banana", "bottle": "water_bottle"}

## Each container's body, how far from its centre an object may sit, and the band above its base (metres) an
## object's centre lies in when it rests in or on it. The bowl's inner rim is about 76 mm from its centre and its
## floor 10 mm above its base; the plate is 69 mm across its radius and 4 mm thick, and an upright water bottle on it
## has its centre 79 mm above the plate's base.
CONTAINERS = {
    "bowl": ("bowl", 0.070, (0.0, 0.09)),
    "plate": ("plate", 0.070, (0.0, 0.10)),
}

## An object moving faster than this (metres per second) is not settled: falling, rolling, or carried.
STILL_SPEED = 0.05

## A put task, the whole of it: an optional "please", one object, one container, an optional full stop. Matching
## only part of the task judged "put the apple in the bowl and the banana on the plate" on the apple alone, so a trial
## that did half the task was logged a success; "don't put the apple in the bowl" was judged as a put.
_TASK = re.compile(
    r"(?:please\s+)?(?:put|place|move|drop|set)\s+(?:the\s+|an?\s+)?(apple|orange|banana|(?:water\s+)?bottle)\s+"
    r"(?:in|into|inside|on|onto|on\s+top\s+of)\s+(?:the\s+)?(bowl|plate)[.!]?"
)


def parse_task(task):
    """The object and the container a put task names.

    @param task The task as typed, such as "put apple into the bowl".
    @return `(object body, container word)`, such as `("apple", "bowl")`, or `None` for a task with no check.
    """
    match = _TASK.fullmatch(task.strip().lower())
    if match is None:
        return None
    word = match.group(1).split()[-1]
    return OBJECTS[word], match.group(2)


def _touching(env, body, others):
    """Whether any contact joins `body` to one of the bodies `others` (body ids).

    @param env The environment.
    @param body The object's body name.
    @param others Body ids, such as the fingertips', or `{0}` for the world (the table).
    @return True when one of them touches it.
    """
    model, data = env.model, env.data
    target = model.body(body).id
    for contact in data.contact[: data.ncon]:
        bodies = {model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]}
        if target in bodies and bodies & others:
            return True
    return False


def _touching_fingers(env, body):
    """Whether any contact joins `body` to a fingertip of either arm.

    @param env The environment.
    @param body The object's body name.
    @return True when a fingertip touches it.
    """
    model = env.model
    tips = {model.body(f"{side}_tip_{tip}").id for side in ("left", "right") for tip in ("left", "right")}
    return _touching(env, body, tips)


def judge(env, task):
    """Whether the task's object is where the task puts it, now.

    @param env A YamEnv, after a step (its contacts and positions current).
    @param task The task as typed.
    @return `{"result": "success" | "failure", "reason": ...}`, or `{"result": None, "reason": ...}` for a task with
        no automatic check.
    """
    parsed = parse_task(task)
    if parsed is None:
        return {"result": None, "reason": "no automatic check for this task"}
    body, word = parsed
    container, radius, (low, high) = CONTAINERS[word]
    position = env.data.body(body).xpos
    base = env.data.body(container).xpos
    name = body.replace("_", " ")
    away = float(np.linalg.norm(position[:2] - base[:2]))
    height = float(position[2] - base[2])
    speed = float(np.linalg.norm(env.data.joint(f"{'bottle' if body == 'water_bottle' else body}_free").qvel[:3]))
    if away > radius:
        return {"result": "failure", "reason": f"{name} is {away * 100:.0f} cm from the {word}'s centre"}
    if not low <= height <= high:
        return {"result": "failure", "reason": f"{name} is over the {word} but not resting in it"}
    if speed > STILL_SPEED:
        return {"result": "failure", "reason": f"{name} is still moving"}
    if _touching_fingers(env, body):
        return {"result": "failure", "reason": f"{name} is still in a gripper"}
    where = "in" if word == "bowl" else "on"
    # The table is a geom of the world body: an object touching it is beside its container, however near its centre.
    if _touching(env, body, {0}):
        return {"result": "failure", "reason": f"{name} is touching the table, not resting {where} the {word}"}
    return {"result": "success", "reason": f"{name} is {where} the {word}"}
