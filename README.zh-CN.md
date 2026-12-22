# FastSim Kinematics

Licensed under the MIT License. See LICENSE.

`set_motion_constraints(held_positions=..., position_bounds=...)` 原子替换本次
运动的保持值和位置区间。位置区间与 URDF 构造限位取交集；空区间映射恢复构造限位。
IK 与笛卡尔路径使用相同的有效范围，`effective_bounds` 返回独立快照。
未知关节、非法区间、空交集及范围外保持值会被拒绝，两个约束集都保持原状。
范围外笛卡尔起点会被拒绝而非裁剪，FK 仍反映传入的实测状态。
`set_held_positions()` 保留当前运动限位，`configure()` 重置两个运动约束集。

位置限位处的阻尼最小二乘步会排除向可行区间外运动的关节，并重新求解，让其他可动
冗余关节补偿。仅截断无约束步可能使本来可达的目标停滞。每次迭代最多额外求解
关节数量次，所有线搜索候选仍处于有效限位内。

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

`PointClosureProjector`（0.1.3）求解由
`PointClosure(name, frame_a, frame_b, anchor_a_m, anchor_b_m)` 描述的非线性机构。
每个约束要求两个连杆局部锚点重合，不附加相对姿态目标。提供一个保留全部独立坐标
的专用 `CapturedKinematics`，以及需要求解的被动关节名：

```python
from fastsim_kinematics import CapturedKinematics, PointClosure, PointClosureProjector

kinematics = CapturedKinematics("robot.urdf", coordinate_names, {}, fixed_coordinates=True)
projector = PointClosureProjector(kinematics, closures, passive_joints)
result = projector.project(measured_positions, {"actuator": candidate_position})
if not result.success:
    raise RuntimeError(result.status)
candidate_positions = result.positions
```

`measured_positions` 必须完整包含每个独立坐标且不含其他坐标；目标仅能指定非被动轴。
其余独立坐标保留实测值，全部被动坐标联合求解。结果包含完整独立坐标映射、迭代数、
以米为单位的最大锚点残差和被动雅可比的最小奇异值。候选小步之间将上次成功的完整
映射作为下一次测量种子，沿附近的实测分支继续求解，不切换到其他 IK 种子。
mimic 坐标仍按 URDF 公式计算，包括多级 follower 链。输入、被动关节名和返回坐标
仅使用独立轴；mimic follower 不能作为目标或被动变量。调用方选择闭环连通分量
及其独立被动坐标。

投影器在构造时固定完整坐标的名称和顺序。之后改变活动坐标分区或坐标顺序将抛出
`ValueError`；每次请求仍会重新检查运动限位和保持值。使用专用且设置
`fixed_coordinates=True` 的模型可阻止通过 `configure()` 改变布局。

默认参数为 `position_tolerance_m=1e-6`、`seed_tolerance_m=1e-4`、
`max_iterations=80`、`max_passive_displacement=0.1`、
`singular_value_tolerance=1e-8`。每个被动坐标相对输入种子的位移均受约束；单位依其
URDF 类型为弧度或米。每次迭代最多尝试十二个线搜索候选。未知或缺失坐标、非法闭环、
非有限输入和被动轴目标抛出 `ValueError`。种子不一致、关节限位、奇异、分支位移超界
和未收敛返回 `success=False`、明确的 `status` 及 `positions=None`；尚未计算的
诊断为 `None`。不裁剪候选，不接受部分结果。模型保持值及有效运动限位始终有效且不被
修改；被动关节不能同时锁定。有效运动限位约束被求解的被动坐标及显式目标。
其他固定坐标保留输入的实测 FK 状态，即使实测值处于其运动限位之外；其运动放行由
调用方负责。不裁剪任何测量值来使闭环请求通过。

实测种子可能有少量物理闭环残差。投影会明确修正该残差，碰撞调用方必须对这次修正
引起的几何变化设置误差界，不能静默替换真实物理状态。采样候选配置求解成功不证明
连续扫掠净空、执行器跟踪或接触稳定性。细分、保守几何及状态误差界、碰撞检查和
重新读取物理状态由调用方负责。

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
