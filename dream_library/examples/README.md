# Examples

- [Dream YAM Sim](yam_mujoco/README.md) (`yam-mujoco`): interactive dual-arm MuJoCo simulator with three cameras, natural-language Dream tasks, and local physics tests.
- [Dream Franka Droid Sim](droid_mujoco/README.md) (`droid-mujoco`): single-arm 7-DoF Franka Panda + Robotiq 2F-85 tabletop MuJoCo simulator with client-side URDF/TCP IK and custom Cartesian EEF IK modes.
- [Dream Single-Arm SO-101 Sim](so101_mujoco/README.md) (`so101-mujoco`): single-arm 5-DoF SO-101 tabletop MuJoCo simulator at base `(0, 0, 0)` with LeRobot degree/radian conversion and 16:9 camera framing.

The library's wheel carries each example's scripts and assets (`dream_examples/<name>/`), and `dreamcli example <name>` runs it: `dreamcli example yam-mujoco`, `dreamcli example droid-mujoco`, or `dreamcli example so101-mujoco`. `dreamcli example` alone lists them. From a source checkout, run an example's script in its directory instead, after installing its own requirements. An example's tests and asset tools stay in the repository.
