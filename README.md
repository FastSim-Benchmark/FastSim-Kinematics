# FastSim Kinematics

[English](README.md) | [简体中文](README.zh-CN.md)

Simulator-independent URDF FK and bounded damped-least-squares IK. The URDF
topology is parsed once. `apply_locks()` replaces the explicit independent
locked-joint values without reconstructing the model. Mimic coordinates follow
their declared URDF equations. Active coordinates remain inside URDF bounds.

This library does not perform collision checking or time parameterization.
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
