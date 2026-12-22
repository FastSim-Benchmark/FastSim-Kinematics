# FastSim Kinematics

[English](README.md) | [简体中文](README.zh-CN.md)

Licensed under the MIT License. See LICENSE.

Simulator-independent URDF FK and bounded damped-least-squares IK. The URDF
topology is parsed once. `apply_locks()` replaces the explicit independent
locked-joint values without reconstructing the model. Mimic coordinates follow
their declared URDF equations. Active coordinates remain inside URDF bounds.

This library does not perform collision checking or time parameterization.

`PointClosureProjector` (0.1.3) solves nonlinear mechanisms described by
`PointClosure(name, frame_a, frame_b, anchor_a_m, anchor_b_m)`. Each closure
requires two link-local points to coincide, with no relative orientation goal.
Supply a dedicated `CapturedKinematics` with the complete independent coordinate
set and the names of the passive coordinates to solve:

```python
from fastsim_kinematics import CapturedKinematics, PointClosure, PointClosureProjector

kinematics = CapturedKinematics("robot.urdf", coordinate_names, {}, fixed_coordinates=True)
projector = PointClosureProjector(kinematics, closures, passive_joints)
result = projector.project(measured_positions, {"actuator": candidate_position})
if not result.success:
    raise RuntimeError(result.status)
candidate_positions = result.positions
```

`measured_positions` must contain every independent coordinate exactly once;
targets may only prescribe non-passive coordinates. Other independent values
remain measured, while all passive coordinates are solved together. The result
contains the full independent coordinate mapping, iteration count, maximum
anchor residual in metres and minimum passive Jacobian singular value. Reuse
the previous successful full mapping as the next measured seed for small
candidate increments; this follows the nearby measured branch without alternate
IK seeds. Mimic coordinates continue to follow the URDF equations, including
multi-level follower chains. Inputs, passive names and returned coordinates use
independent axes only; mimic followers cannot be targets or passive variables.
The caller selects closure components and their independent passive coordinates.

The projector pins the complete coordinate names and order at construction.
Changing the active partition or coordinate order afterward raises `ValueError`;
motion bounds and holds are rechecked on every request. A dedicated model with
`fixed_coordinates=True` prevents layout changes through `configure()`.

Defaults are `position_tolerance_m=1e-6`, `seed_tolerance_m=1e-4`,
`max_iterations=80`, `max_passive_displacement=0.1` and
`singular_value_tolerance=1e-8`. Displacement is bounded per passive coordinate,
in radians or metres according to its URDF type, relative to the supplied seed.
Each iteration uses at most twelve line-search candidates. Unknown or missing
coordinates, malformed closures, nonfinite input and passive targets raise
`ValueError`. Inconsistent seeds, joint limits, singularities, branch bounds and
nonconvergence return `success=False`, an explicit `status` and `positions=None`;
diagnostics not yet computed are `None`. Candidates are never clipped or accepted
partially. Model holds remain enforced and unchanged; passive coordinates cannot
also be held. Effective motion bounds constrain the solved passive coordinates
and explicit targets. Other fixed coordinates preserve the supplied measured FK
state even outside their motion bounds; their motion admission belongs to the
caller. No measured value is clipped to make the closure request pass.

A measured seed can have a small physical closure residual. Projection corrects
that residual explicitly; a collision consumer must bound the resulting geometry
change instead of silently replacing the physical state. Solving sampled
candidate configurations does not establish continuous swept clearance, actuator
tracking or contact stability. The caller owns subdivision, conservative geometry
and state-error bounds, collision checks and fresh physical recapture.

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
