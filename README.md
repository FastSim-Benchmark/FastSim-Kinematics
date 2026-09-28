# FastSim Kinematics

[English](README.md) | [简体中文](README.zh-CN.md)

Simulator-independent URDF FK and bounded damped-least-squares IK. The URDF
topology is parsed once. `apply_locks()` replaces the explicit independent
locked-joint values without reconstructing the model. Mimic coordinates follow
their declared URDF equations. Active coordinates remain inside URDF bounds.

This library does not perform collision checking or time parameterization.

For a fixed manipulation model, construct with `fixed_coordinates=True` and the
complete ordered coordinate set. `set_held_positions({joint: captured_position})`
replaces motion holds without removing coordinates; `{}` releases them. FK still
reports the supplied measured state. IK enforces the holds, and Cartesian paths
reject a start that conflicts with them. Invalid updates preserve the old holds.

`set_motion_constraints(held_positions=..., position_bounds=...)` atomically
replaces holds and per-motion position intervals. Bounds intersect the URDF
construction bounds; empty bounds restore them. IK and Cartesian paths use the
same effective intervals, exposed as a detached `effective_bounds` snapshot.
Unknown coordinates, invalid intervals, empty intersections and out-of-range
holds are rejected without changing either constraint set. Cartesian starts
outside the effective intervals are rejected, never clipped. FK still describes
the supplied state. `set_held_positions()` retains current motion bounds, while
`configure()` resets both motion constraint sets.

`compute_multi_frame_inverse_kinematics(targets={frame: (position, quaternion)},
warm_start=q)` solves all named frames together using one stacked residual and
Jacobian. Quaternions use wxyz order. Unnamed frames are free. The return value is
the full ordered coordinate vector and a success flag. Every named frame must
converge; solving the hands independently is not equivalent when they share a base.

`multi_frame_cartesian_path(start=q, start_poses=..., goal_poses=...)` interpolates
the same nonempty set of frames with one common path progress and joint IK at
each waypoint. Pose maps use the same `(position, quaternion)` values. Holds
remain constant, and exceeding `max_waypoints` or encountering an unreachable
waypoint returns `None`. The parsed tree and coordinate order remain unchanged.

`configure(active=..., locks=..., weights=...)` switches the active/held partition
on the same parsed model and clears incompatible IK seeds. Every independent
joint must belong to exactly one side. Positive weights penalize squared joint
displacement in SI coordinates; higher weights prefer less motion and are
independent of speed limits. Invalid updates leave the previous configuration
intact. `weights=None` selects unit weights.
At a position bound, the damped least-squares step is re-solved without joints
whose proposed step points outside the feasible interval. Available redundant
joints can then compensate; clipping an unconstrained step alone can stall even
on reachable targets. Each iteration makes at most one additional solve per
coordinate, and every line-search candidate remains within the effective bounds.
Mission can use its Cartesian IK samples with Lula's resident c-space trajectory
generator. Unreachable targets return failure; iteration and line-search counts
are bounded. A successful IK result is a kinematic result, not a collision or
physical stability certificate.

```python
import numpy as np
from fastsim_kinematics import CapturedKinematics

model = CapturedKinematics("robot.urdf", ("elbow",), {"shoulder": 0.2}, np)
model.apply_locks({"shoulder": 0.4})
position, rotation = model.compute_forward_kinematics("tool", np.array([0.1]))
```

Use the workspace `isaac6` environment:

```sh
conda run -n isaac6 python -m pip install -e .
conda run -n isaac6 python -m pytest -q
```
