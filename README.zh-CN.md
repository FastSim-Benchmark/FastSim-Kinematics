# FastSim Kinematics

[English](README.md) | [简体中文](README.zh-CN.md)

独立于仿真器的 URDF 正运动学与有界阻尼最小二乘逆运动学库。拓扑只解析一次，
`apply_locks()` 使用明确的关节名替换锁定关节值，不重建模型。mimic 坐标按 URDF
公式计算，活动坐标始终受 URDF 位置边界约束。用法和安装命令见英文文档。

`configure(active=..., locks=..., weights=...)` 在同一个已解析模型上切换活动/锁定关节，
并清除不再适用的 IK 种子。所有独立关节必须恰好属于一侧。正权重惩罚 SI 坐标下的关节
位移平方，权重大表示更少使用该关节，且不依赖速度限制。非法更新保留先前配置；
`weights=None` 表示所有权重为 1。

本库不负责碰撞检查或时间参数化。Mission 可将其笛卡尔路径 IK 样本交给常驻的
Lula 关节轨迹生成器。不可达目标明确返回失败，迭代和线搜索次数都有上限。
IK 成功只表示运动学收敛，不表示碰撞或物理稳定性验收通过。

固定操作模型使用 `fixed_coordinates=True` 和完整、有序的求解坐标构造。
`set_held_positions({joint: captured_position})` 替换运动锁定，`{}` 释放锁定，均不会
移除关节坐标。FK 始终反映输入的测量状态，IK 遵守锁定值；笛卡尔路径拒绝与锁定值
冲突的起点。非法更新保留旧锁定配置。

`compute_multi_frame_inverse_kinematics(targets={frame: (position, quaternion)},
warm_start=q)` 将全部具名末端的残差与雅可比堆叠后联合求解。四元数顺序为 wxyz，
未指定末端保持自由。返回完整有序关节向量和成功标记，所有目标均收敛才算成功。
双手共享底盘时，分别求解两只手并不等价。

`multi_frame_cartesian_path(start=q, start_poses=..., goal_poses=...)` 对同一组非空末端
使用共同进度插值，并在每个路点联合求解 IK。位姿映射同样使用
`(position, quaternion)`。锁定值保持不变，超出 `max_waypoints` 或任一路点不可达时
返回 `None`。整个过程保持同一已解析运动学树和固定关节顺序。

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
