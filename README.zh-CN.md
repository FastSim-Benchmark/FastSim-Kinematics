# FastSim Kinematics

[English](README.md) | [简体中文](README.zh-CN.md)

独立于仿真器的 URDF 正运动学与有界阻尼最小二乘逆运动学库。拓扑只解析一次，
`apply_locks()` 使用明确的关节名替换锁定关节值，不重建模型。mimic 坐标按 URDF
公式计算，活动坐标始终受 URDF 位置边界约束。用法和安装命令见英文文档。

本库不负责碰撞检查或时间参数化。Mission 可将其笛卡尔路径 IK 样本交给常驻的
Lula 关节轨迹生成器。不可达目标明确返回失败，迭代和线搜索次数都有上限。
IK 成功只表示运动学收敛，不表示碰撞或物理稳定性验收通过。

```python
import numpy as np
from fastsim_kinematics import CapturedKinematics

model = CapturedKinematics("robot.urdf", ("elbow",), {"shoulder": 0.2})
model.apply_locks({"shoulder": 0.4})
position, rotation = model.compute_forward_kinematics("tool", np.array([0.1]))
```

```sh
conda run -n isaac6 python -m pip install -e .
conda run -n isaac6 python -m pytest -q
```
