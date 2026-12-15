"""Seeded scenes and task checks. Run with python -m unittest -v; no API calls."""

import argparse
import importlib.metadata
import json
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
from dream_control import record_trial
from tasks import judge, parse_task
from yam_env import (
    ARM_KEEP_OUT,
    CONTAINER_AREA,
    CONTAINER_BODIES,
    HOME,
    ITEM_AREA,
    ITEMS,
    YamEnv,
    scene_layout,
    seed_arg,
)

## The fixed scene's spots, which a reset with no seed must give back exactly.
FIXED = {"apple": (0.15, 0.105), "banana": (-0.115, 0.085), "orange": (0.0, 0.13), "water_bottle": (0.22, -0.11)}


def settle(env, steps=40):
    """Hold the arms at home for `steps` control steps (two seconds by default) so loose objects come to rest."""
    for _ in range(steps):
        env.step(HOME, HOME)


def put(env, body, container, lift=0.05):
    """Drop `body` from `lift` metres over the centre of `container`, then let it settle."""
    joint = ITEMS[body][0]
    target = env.data.body(container).xpos.copy()
    env.data.joint(joint).qpos[:3] = target + [0, 0, lift]
    env.data.joint(joint).qvel[:] = 0
    mujoco.mj_forward(env.model, env.data)
    settle(env)


class SeededSceneTests(unittest.TestCase):
    def setUp(self):
        self.env = YamEnv()
        self.addCleanup(self.env.close)

    def test_no_seed_is_the_fixed_scene(self):
        self.assertIsNone(self.env.seed)
        for body, xy in FIXED.items():
            np.testing.assert_allclose(self.env.data.body(body).xpos[:2], xy, atol=1e-9)
        np.testing.assert_allclose(self.env.data.body("bowl").xpos[:2], (0, -0.04), atol=1e-9)

    def test_a_seed_gives_the_same_scene_every_time_and_another_seed_another(self):
        self.assertEqual(scene_layout(7), scene_layout(7))
        self.assertNotEqual(scene_layout(7), scene_layout(8))
        self.env.reset(seed=7)
        first = {body: self.env.data.body(body).xpos.copy() for body in [*ITEMS, *CONTAINER_BODIES]}
        self.env.reset(seed=3)
        self.env.reset(seed=7)
        for body, position in first.items():
            np.testing.assert_allclose(self.env.data.body(body).xpos, position, atol=1e-9)
        self.assertEqual(self.env.seed, 7)

    def test_every_layout_keeps_things_apart_and_inside_their_areas(self):
        for seed in range(200):
            layout = scene_layout(seed)
            spots = [((x, y), CONTAINER_BODIES[body]) for body, (x, y) in layout["containers"].items()]
            spots += [((x, y), ITEMS[body][1]) for body, (x, y, _) in layout["items"].items()]
            for (x, y), _ in spots[:2]:
                self.assertTrue(
                    CONTAINER_AREA[0] <= x <= CONTAINER_AREA[1] and CONTAINER_AREA[2] <= y <= CONTAINER_AREA[3]
                )
            for (x, y), _ in spots[2:]:
                self.assertTrue(ITEM_AREA[0] <= x <= ITEM_AREA[1] and ITEM_AREA[2] <= y <= ITEM_AREA[3])
            for (x, y), r in spots:
                under = abs(x) + r > ARM_KEEP_OUT[0] and y + r > ARM_KEEP_OUT[1]
                self.assertFalse(under, f"seed {seed}: something at ({x:.2f}, {y:.2f}) is under a resting arm")
            for i, (a, ra) in enumerate(spots):
                for b, rb in spots[i + 1 :]:
                    self.assertGreaterEqual(np.hypot(a[0] - b[0], a[1] - b[1]), ra + rb, f"seed {seed}")

    def test_a_seeded_scene_settles_on_the_table_and_a_reset_without_one_puts_everything_back(self):
        for seed in range(30):  # seed 7 put the bottle where a resting arm knocked it over, before the keep-out
            self.env.reset(seed=seed)
            placed = {body: self.env.data.body(body).xpos[:2].copy() for body in ITEMS}
            settle(self.env)
            for body in ITEMS:
                self.assertGreater(self.env.data.body(body).xpos[2], 0.75, f"{body} fell off, seed {seed}")
                moved = np.linalg.norm(self.env.data.body(body).xpos[:2] - placed[body])
                self.assertLess(moved, 0.02, f"{body} slid {moved:.3f} m, seed {seed}")
            upright = self.env.data.body("water_bottle").xmat.reshape(3, 3)[2, 2]
            self.assertGreater(upright, 0.98, f"the bottle tipped over, seed {seed}")
        self.env.reset()
        self.assertIsNone(self.env.seed)
        for body, xy in FIXED.items():
            np.testing.assert_allclose(self.env.data.body(body).xpos[:2], xy, atol=1e-9)
        np.testing.assert_allclose(self.env.data.body("plate").xpos[:2], (-0.22, -0.045), atol=1e-9)
        np.testing.assert_allclose(self.env.model.light_diffuse[0], (0.55, 0.53, 0.5), atol=1e-6)

    def test_the_cameras_never_move(self):
        before = self.env.model.cam_pos.copy(), self.env.model.cam_quat.copy()
        self.env.reset(seed=11)
        np.testing.assert_array_equal(self.env.model.cam_pos, before[0])
        np.testing.assert_array_equal(self.env.model.cam_quat, before[1])


class TaskCheckTests(unittest.TestCase):
    def setUp(self):
        self.env = YamEnv()
        self.addCleanup(self.env.close)

    def test_the_put_tasks_name_an_object_and_a_container(self):
        self.assertEqual(parse_task("put apple into the bowl"), ("apple", "bowl"))
        self.assertEqual(parse_task("Put the orange in the bowl"), ("orange", "bowl"))
        self.assertEqual(parse_task("put banana on the plate"), ("banana", "plate"))
        self.assertEqual(parse_task("place the water bottle onto the plate"), ("water_bottle", "plate"))
        self.assertIsNone(parse_task("wave hello"))
        self.assertIsNone(parse_task("put the apple next to the bowl"))
        self.assertEqual(parse_task("  Please put the apple into the bowl. "), ("apple", "bowl"))

    def test_a_task_with_more_than_the_one_put_has_no_check(self):
        """A verdict on the first clause alone logged a trial that did half the task as a success."""
        put(self.env, "apple", "bowl")
        for task in (
            "put the apple in the bowl and the banana on the plate",
            "put the apple in the bowl, then put the orange in the bowl",
            "don't put the apple in the bowl",
            "pick up the apple and put it in the bowl",
        ):
            self.assertIsNone(parse_task(task), task)
            self.assertEqual(judge(self.env, task)["result"], None, task)
        self.assertEqual(judge(self.env, "put the apple in the bowl")["result"], "success")

    def test_the_fixed_scene_fails_every_put_task(self):
        settle(self.env)
        for task in ("put apple into the bowl", "put orange into the bowl", "put banana on the plate"):
            self.assertEqual(judge(self.env, task)["result"], "failure", task)

    def test_an_object_resting_in_its_container_succeeds(self):
        put(self.env, "apple", "bowl")
        self.assertEqual(
            judge(self.env, "put apple into the bowl"), {"result": "success", "reason": "apple is in the bowl"}
        )
        self.assertEqual(judge(self.env, "put apple on the plate")["result"], "failure")
        put(self.env, "banana", "plate")
        self.assertEqual(judge(self.env, "put banana on the plate")["result"], "success")

    def test_on_a_seeded_scene_the_check_follows_the_container(self):
        self.env.reset(seed=5)
        put(self.env, "orange", "bowl")
        self.assertEqual(judge(self.env, "put orange into the bowl")["result"], "success")

    def test_an_object_held_over_its_container_or_still_falling_fails(self):
        joint = ITEMS["apple"][0]
        self.env.data.joint(joint).qpos[:3] = self.env.data.body("bowl").xpos + [0, 0, 0.2]
        mujoco.mj_forward(self.env.model, self.env.data)
        self.assertEqual(judge(self.env, "put apple into the bowl")["result"], "failure")
        self.env.data.joint(joint).qpos[:3] = self.env.data.body("bowl").xpos + [0, 0, 0.04]
        self.env.data.joint(joint).qvel[:3] = (0, 0, -0.5)
        mujoco.mj_forward(self.env.model, self.env.data)
        self.assertEqual(judge(self.env, "put apple into the bowl")["reason"], "apple is still moving")

    def test_a_banana_lying_half_on_the_table_beside_the_plate_fails(self):
        joint = ITEMS["banana"][0]
        self.env.data.joint(joint).qpos[:3] = self.env.data.body("plate").xpos + [0.065, 0, 0.03]
        self.env.data.joint(joint).qpos[3:7] = (0, 0, 0, 1)
        mujoco.mj_forward(self.env.model, self.env.data)
        settle(self.env)
        self.assertEqual(
            judge(self.env, "put banana on the plate"),
            {"result": "failure", "reason": "banana is touching the table, not resting on the plate"},
        )

    def test_an_upright_water_bottle_on_the_plate_succeeds(self):
        put(self.env, "water_bottle", "plate", lift=0.11)
        self.assertEqual(
            judge(self.env, "put the water bottle on the plate"),
            {"result": "success", "reason": "water bottle is on the plate"},
        )

    def test_a_task_with_no_check_says_so(self):
        self.assertEqual(judge(self.env, "wave hello")["result"], None)

    def test_each_trial_is_printed_and_logged_with_its_seed(self):
        self.env.reset(seed=9)
        put(self.env, "apple", "bowl")
        args = types.SimpleNamespace(task="put apple into the bowl", model="dreamlabs/dream-1-beta")
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "trials.jsonl"
            record_trial(self.env, args, "time", 120.04, 12, 400, True, log=log)
            record_trial(self.env, types.SimpleNamespace(task="wave", model="m"), "stopped", 3, 1, 10, False, log=log)
            lines = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual(
            {k: lines[0][k] for k in ("task", "seed", "fresh", "result", "ended", "seconds", "requests", "actions")},
            {
                "task": "put apple into the bowl",
                "seed": 9,
                "fresh": True,
                "result": "success",
                "ended": "time",
                "seconds": 120.0,
                "requests": 12,
                "actions": 400,
            },
        )
        self.assertIsNone(lines[1]["result"])
        self.assertFalse(lines[1]["fresh"])

    def test_each_trial_names_the_library_version_its_seed_belongs_to(self):
        """A release may change how a seed places the scene, so a logged seed means one scene only with its version."""
        args = types.SimpleNamespace(task="wave", model="m")
        missing = importlib.metadata.PackageNotFoundError("dreamlabs")
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "trials.jsonl"
            record_trial(self.env, args, "time", 1, 1, 1, True, log=log)
            with patch("importlib.metadata.version", side_effect=missing):
                record_trial(self.env, args, "time", 1, 1, 1, True, log=log)
            lines = [json.loads(line) for line in log.read_text().splitlines()]
        self.assertEqual([line["dreamlabs"] for line in lines], [importlib.metadata.version("dreamlabs"), None])

    def test_a_seed_is_a_whole_number_0_or_more_and_a_bad_one_gets_usage_not_a_traceback(self):
        """Sri's review of #2426: a negative --seed ended the example in numpy's ValueError, and `/reset ²` passed
        str.isdigit() and then crashed int(). Every parser now takes seed_arg, and scene_layout() says what is
        wrong."""
        self.assertEqual(seed_arg("7"), 7)
        self.assertEqual(seed_arg("0"), 0)
        for bad in ("-1", "²", "abc", "1.5", ""):
            with self.assertRaises(argparse.ArgumentTypeError, msg=bad):
                seed_arg(bad)
        with self.assertRaisesRegex(ValueError, "0 or more"):
            scene_layout(-1)


if __name__ == "__main__":
    unittest.main()
