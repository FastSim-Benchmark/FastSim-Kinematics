"""URDF kinematics with captured fixed coordinates and bounded numerical IK.

The model topology is parsed once. Only independent coordinate values change;
mimic coordinates always follow their URDF equation. Lula still owns native
c-space time parameterization, whose limits do not depend on fixed transforms.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET

import numpy as numpy_module


class CapturedKinematics:
    def __init__(
        self,
        urdf: str | Path,
        active: tuple[str, ...],
        locks: dict[str, float],
        np: Any = numpy_module,
        *,
        weights: dict[str, float] | None = None,
        fixed_coordinates: bool = False,
    ) -> None:
        self.np = np
        root = ET.parse(urdf).getroot()
        self.active = active
        self.locks = dict(locks)
        if type(fixed_coordinates) is not bool:
            raise TypeError("fixed_coordinates must be a bool")
        self.fixed_coordinates = fixed_coordinates
        self.held_positions: dict[str, float] = {}
        self.position_bounds: dict[str, tuple[float, float]] = {}
        if not active or len(set(active)) != len(active):
            raise ValueError("active joint names must be nonempty and unique")
        self.links = tuple(link.attrib["name"] for link in root.findall("link"))
        if not self.links or len(set(self.links)) != len(self.links):
            raise ValueError("URDF requires unique link names")
        self.edges: dict[str, Any] = {}
        self.rules: dict[str, tuple[str, float, float]] = {}
        self.bounds: dict[str, tuple[float, float]] = {}
        names = set()
        for joint in root.findall("joint"):
            name, kind = joint.attrib["name"], joint.attrib["type"]
            if name in names or kind not in {"fixed", "revolute", "continuous", "prismatic"}:
                raise ValueError("URDF requires unique joints of supported scalar types")
            names.add(name)
            parent, child = joint.find("parent"), joint.find("child")
            if parent is None or child is None:
                raise ValueError("URDF joint requires parent and child")
            if parent.attrib["link"] not in self.links or child.attrib["link"] not in self.links:
                raise ValueError("URDF joint references an unknown link")
            if child.attrib["link"] in self.edges:
                raise ValueError("URDF child link has multiple parents")
            origin = joint.find("origin")
            xyz = np.asarray([float(x) for x in ("0 0 0" if origin is None else origin.get("xyz", "0 0 0")).split()])
            rpy = [float(x) for x in ("0 0 0" if origin is None else origin.get("rpy", "0 0 0")).split()]
            if xyz.shape != (3,) or len(rpy) != 3 or not np.all(np.isfinite([xyz, rpy])):
                raise ValueError("URDF origin requires finite xyz and rpy three-vectors")
            rotation = (
                self.rotation(np.asarray([0.0, 0.0, 1.0]), rpy[2])
                @ self.rotation(np.asarray([0.0, 1.0, 0.0]), rpy[1])
                @ self.rotation(np.asarray([1.0, 0.0, 0.0]), rpy[0])
            )
            axis_node = joint.find("axis")
            axis = np.asarray(
                [float(x) for x in ("1 0 0" if axis_node is None else axis_node.get("xyz", "1 0 0")).split()]
            )
            if kind != "fixed":
                if axis.shape != (3,) or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) == 0:
                    raise ValueError(f"invalid joint axis: {name}")
                axis /= np.linalg.norm(axis)
            self.edges[child.attrib["link"]] = (parent.attrib["link"], name, kind, xyz, rotation, axis)
            mimic = joint.find("mimic")
            if mimic is not None:
                self.rules[name] = (
                    mimic.attrib["joint"],
                    float(mimic.get("multiplier", "1")),
                    float(mimic.get("offset", "0")),
                )
                if not np.all(np.isfinite(self.rules[name][1:])):
                    raise ValueError("mimic coefficients must be finite")
            elif kind != "fixed":
                limit = joint.find("limit")
                if limit is None:
                    raise ValueError(f"joint {name} has no limits")
                self.bounds[name] = (
                    (-np.inf, np.inf)
                    if kind == "continuous"
                    else (float(limit.attrib["lower"]), float(limit.attrib["upper"]))
                )
                lower, upper = self.bounds[name]
                if lower > upper or np.isnan(lower) or np.isnan(upper):
                    raise ValueError("invalid joint position bounds")
        if len(set(self.links) - self.edges.keys()) != 1:
            raise ValueError("URDF must be a single rooted tree")
        if set(active) & set(locks) or set(active) | set(locks) != set(self.bounds):
            raise ValueError("active and captured locks must cover the independent URDF joints")
        self.paths: dict[str, Any] = {}
        for link in self.links:
            path = []
            cursor = link
            while cursor in self.edges:
                edge = self.edges[cursor]
                path.append(edge)
                cursor = edge[0]
                if len(path) > len(self.edges):
                    raise ValueError("cyclic URDF topology")
            self.paths[link] = tuple(reversed(path))
        self.base_p, self.base_r = np.zeros(3), np.eye(3)
        self.seeds: list[Any] = []
        for name in self.rules:
            seen = set()
            cursor = name
            while cursor in self.rules:
                if cursor in seen:
                    raise ValueError("cyclic mimic rules")
                seen.add(cursor)
                cursor = self.rules[cursor][0]
            if cursor not in self.bounds:
                raise ValueError("mimic leader must resolve to an independent joint")
        self.apply_locks(locks)
        self.configure(active=active, locks=locks, weights=weights)

    def configure(
        self, *, active: tuple[str, ...], locks: dict[str, float], weights: dict[str, float] | None = None,
    ) -> None:
        """Switch coordinates and motion preferences using the already parsed URDF.

        The active/locked partition must cover every independent joint. Weights
        penalize squared joint displacement in SI coordinates; larger weights
        prefer less motion. They do not depend on a speed limit.
        """
        active = tuple(active)
        if self.fixed_coordinates and active != self.active:
            raise ValueError("fixed coordinate names and order cannot change")
        if not active or len(set(active)) != len(active):
            raise ValueError("active joint names must be nonempty and unique")
        if set(active) & set(locks) or set(active) | set(locks) != set(self.bounds):
            raise ValueError("active and captured locks must cover the independent URDF joints")
        for name, value in locks.items():
            if (isinstance(value, bool) or not self.np.isfinite(value)
                    or not self.bounds[name][0] <= value <= self.bounds[name][1]):
                raise ValueError(f"invalid locked coordinate: {name}")
        weights = {name: 1.0 for name in active} if weights is None else dict(weights)
        if set(weights) != set(active) or any(
            isinstance(value, bool) or not self.np.isfinite(value) or value <= 0 for value in weights.values()
        ):
            raise ValueError("weights must supply a finite positive value for every active joint")
        self.active, self.locks = active, dict(locks)
        self.weights = weights
        self.held_positions = {}
        self.position_bounds = {}
        self.seeds = []

    def set_held_positions(self, positions: Mapping[str, float]) -> None:
        """Replace motion holds without removing coordinates or changing FK.

        Values are captured by the caller once at the motion boundary. An empty
        mapping releases all motion holds. Invalid updates preserve prior state.
        """
        self.set_motion_constraints(held_positions=positions, position_bounds=self.position_bounds)

    @property
    def effective_bounds(self) -> dict[str, tuple[float, float]]:
        """Return a snapshot of construction bounds narrowed for this motion."""
        return {**self.bounds, **self.position_bounds}

    def set_motion_constraints(
        self, *, held_positions: Mapping[str, float],
        position_bounds: Mapping[str, tuple[float, float]],
    ) -> None:
        """Atomically replace motion holds and narrower position intervals.

        Empty bounds restore the URDF intervals. Empty holds release the joints.
        FK continues to describe measured coordinates without projecting them.
        Invalid updates retain both previous mappings and the existing seeds.
        """
        positions = dict(held_positions)
        supplied = dict(position_bounds)
        if set(supplied) - set(self.active):
            raise ValueError("position bounds must name model coordinates")
        narrowed = {}
        for name, interval in supplied.items():
            if (not isinstance(interval, (tuple, list)) or len(interval) != 2
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not self.np.isfinite(v) for v in interval)
                    or interval[0] > interval[1]):
                raise ValueError(f"invalid position bounds: {name}")
            lower = max(float(interval[0]), self.bounds[name][0])
            upper = min(float(interval[1]), self.bounds[name][1])
            if lower > upper:
                raise ValueError(f"empty position bounds intersection: {name}")
            narrowed[name] = (lower, upper)
        effective = {**self.bounds, **narrowed}
        if set(positions) - set(self.active):
            raise ValueError("held positions must name model coordinates")
        for name, value in positions.items():
            if (isinstance(value, bool) or not self.np.isfinite(value)
                    or not effective[name][0] <= value <= effective[name][1]):
                raise ValueError(f"invalid held coordinate: {name}")
        self.held_positions = positions
        self.position_bounds = narrowed
        self.seeds = []

    def rotation(self, axis: Any, angle: float) -> Any:
        np = self.np
        x, y, z = axis
        skew = np.asarray([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        return np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)

    def quaternion_rotation(self, quaternion: Any) -> Any:
        np = self.np
        if (
            np.asarray(quaternion).shape != (4,)
            or not np.all(np.isfinite(quaternion))
            or np.linalg.norm(quaternion) == 0
        ):
            raise ValueError("quaternion must be a finite nonzero wxyz vector")
        w, x, y, z = np.asarray(quaternion) / np.linalg.norm(quaternion)
        return np.asarray(
            [
                [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
            ]
        )

    def rotation_error(self, rotation: Any) -> Any:
        np = self.np
        angle = float(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
        skew = np.asarray(
            [rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1]]
        )
        if angle < 1.0e-7:
            return skew / 2
        if np.pi - angle < 1.0e-5:
            _, vectors = np.linalg.eigh((rotation + rotation.T) / 2)
            axis = vectors[:, -1]
            if axis @ skew < 0:
                axis = -axis
            return axis * angle
        return skew * (angle / (2 * np.sin(angle)))

    def apply_locks(self, positions: dict[str, float]) -> bool:
        if set(positions) != set(self.locks):
            raise ValueError("captured lock names differ from model")
        for name, value in positions.items():
            # Measured coordinates may exceed a virtual-base planning window.
            # Active optimization coordinates still obey their URDF bounds.
            if not self.np.isfinite(value):
                raise ValueError(f"captured lock {name} must be finite")
        updates = {name: value for name, value in positions.items() if value != self.locks[name]}
        if not updates:
            return False
        self.locks.update(updates)
        return True

    def get_joint_names(self) -> list[str]:
        return list(self.active)

    def get_all_frame_names(self) -> list[str]:
        return list(self.links)

    def set_robot_base_pose(self, position: Any, quaternion: Any) -> None:
        position = self.np.asarray(position, dtype=float)
        rotation = self.quaternion_rotation(quaternion)
        if position.shape != (3,) or not self.np.all(self.np.isfinite(position)):
            raise ValueError("base position must be a finite three-vector")
        self.base_p, self.base_r = position.copy(), rotation

    def set_default_cspace_seeds(self, seeds: Any) -> None:
        self.seeds = list(seeds)

    def _fk(self, frame: str, q: Any) -> tuple[Any, Any, Any]:
        np = self.np
        if frame not in self.paths or np.asarray(q).shape != (len(self.active),) or not np.all(np.isfinite(q)):
            raise ValueError("FK requires a known frame and finite ordered active coordinates")
        values = {**self.locks, **dict(zip(self.active, q, strict=True))}

        def coordinate(name: str) -> tuple[float, str, float]:
            if name in self.rules:
                leader, multiplier, offset = self.rules[name]
                value, source, derivative = coordinate(leader)
                return multiplier * value + offset, source, multiplier * derivative
            return values[name], name, 1.0

        p, r = self.base_p.copy(), self.base_r.copy()
        axes = []
        for _, name, kind, xyz, origin, axis in self.paths[frame]:
            p, r = p + r @ xyz, r @ origin
            if kind == "fixed":
                continue
            value, source, derivative = coordinate(name)
            direction = r @ axis
            if source in self.active:
                axes.append((self.active.index(source), kind, p.copy(), direction * derivative))
            if kind == "prismatic":
                p = p + direction * value
            else:
                r = r @ self.rotation(axis, value)
        jac = np.zeros((6, len(self.active)))
        for index, kind, pivot, axis in axes:
            if kind == "prismatic":
                jac[:3, index] += axis
            else:
                jac[:3, index] += np.cross(axis, p - pivot)
                jac[3:, index] += axis
        return p, r, jac

    def compute_forward_kinematics(self, frame: str, q: Any) -> tuple[Any, Any]:
        p, r, _ = self._fk(frame, q)
        return p, r

    def compute_inverse_kinematics(
        self,
        *,
        frame_name: str,
        target_position: Any,
        target_orientation: Any,
        warm_start: Any,
        position_tolerance: float | None,
        orientation_tolerance: float | None,
    ) -> tuple[Any, bool]:
        return self.compute_multi_frame_inverse_kinematics(
            targets={frame_name: (target_position, target_orientation)}, warm_start=warm_start,
            position_tolerance=position_tolerance, orientation_tolerance=orientation_tolerance,
        )

    def compute_multi_frame_inverse_kinematics(
        self, *, targets: Mapping[str, tuple[Any, Any]], warm_start: Any,
        position_tolerance: float | None = None, orientation_tolerance: float | None = None,
    ) -> tuple[Any, bool]:
        """Solve simultaneous named frame poses in one fixed coordinate space.

        Each value contains a position and wxyz quaternion in the configured
        base's world frame. Omitted frames are unconstrained, not held in place.
        All returned coordinates obey position bounds and captured motion holds.
        """
        np = self.np
        if not targets or set(targets) - set(self.paths):
            raise ValueError("IK requires nonempty targets on known frames")
        prepared = []
        for frame, (position, orientation) in targets.items():
            position = np.asarray(position, dtype=float)
            if position.shape != (3,) or not np.all(np.isfinite(position)):
                raise ValueError("IK target position must be a finite three-vector")
            prepared.append((frame, position, self.quaternion_rotation(orientation)))
        for tolerance in (position_tolerance, orientation_tolerance):
            if tolerance is not None and (not np.isfinite(tolerance) or tolerance <= 0):
                raise ValueError("IK tolerances must be finite and positive")
        effective = self.effective_bounds
        lower = np.asarray([effective[n][0] for n in self.active])
        upper = np.asarray([effective[n][1] for n in self.active])
        inverse_weights = np.asarray([1.0 / self.weights[name] for name in self.active])
        for name, value in self.held_positions.items():
            index = self.active.index(name)
            lower[index] = upper[index] = value
            inverse_weights[index] = 0.0
        ptol = min(position_tolerance or 1.0e-3, 1.0e-5)
        rtol = min(orientation_tolerance or 1.0e-2, 1.0e-4)
        warm_start = np.asarray(warm_start, dtype=float)
        if warm_start.shape != (len(self.active),) or not np.all(np.isfinite(warm_start)):
            raise ValueError("IK warm start must contain finite ordered model coordinates")
        best, best_cost = np.clip(warm_start, lower, upper), np.inf

        def residual(q: Any) -> tuple[Any, Any, bool]:
            errors, jacobians, accepted = [], [], True
            for frame, position, rotation in prepared:
                p, r, jac = self._fk(frame, q)
                error = np.concatenate((position - p, self.rotation_error(rotation @ r.T)))
                accepted = accepted and np.linalg.norm(error[:3]) <= ptol and np.linalg.norm(error[3:]) <= rtol
                errors.append(error)
                jacobians.append(jac)
            return np.concatenate(errors), np.vstack(jacobians), bool(accepted)

        for seed in [warm_start, *self.seeds[:3]]:
            q = np.clip(np.asarray(seed, dtype=float), lower, upper)
            for _ in range(160):
                error, jac, accepted = residual(q)
                cost = float(error @ error)
                if cost < best_cost:
                    best, best_cost = q.copy(), cost
                if accepted:
                    return q, True
                # Re-solve on the feasible tangent space. Simply clipping an
                # unconstrained step lets saturated, cheap coordinates absorb
                # the residual while available redundant coordinates barely move.
                step_weights = inverse_weights.copy()
                for _bound_pass in range(len(self.active) + 1):
                    weighted_transpose = step_weights[:, None] * jac.T
                    delta = weighted_transpose @ np.linalg.solve(
                        jac @ weighted_transpose + 1.0e-5 * np.eye(len(error)), error,
                    )
                    outward = (((q <= lower) & (delta < 0)) | ((q >= upper) & (delta > 0))) & (step_weights > 0)
                    if not np.any(outward):
                        break
                    step_weights[outward] = 0.0
                delta *= min(1.0, 0.2 / max(float(np.max(np.abs(delta))), 1.0e-12))
                improved = False
                for factor in (1.0, 0.5, 0.25, 0.125, 0.0625):
                    candidate = np.clip(q + factor * delta, lower, upper)
                    ce, _, _ = residual(candidate)
                    if ce @ ce < cost:
                        q, improved = candidate, True
                        break
                if not improved:
                    break
        return best, False

    def cartesian_path(
        self,
        *,
        frame_name: str,
        start: Any,
        start_position: Any,
        start_orientation: Any,
        goal_position: Any,
        goal_orientation: Any,
        max_waypoints: int = 4096,
    ) -> Any:
        """Sample a straight Cartesian path with quaternion slerp and warm IK.

        Return None if any waypoint is unreachable or the bounded sample budget
        is exceeded. This geometric path has no timing or collision guarantee.
        """
        return self.multi_frame_cartesian_path(
            start=start, start_poses={frame_name: (start_position, start_orientation)},
            goal_poses={frame_name: (goal_position, goal_orientation)}, max_waypoints=max_waypoints,
        )

    def multi_frame_cartesian_path(
        self, *, start: Any, start_poses: Mapping[str, tuple[Any, Any]],
        goal_poses: Mapping[str, tuple[Any, Any]], max_waypoints: int = 4096,
    ) -> Any:
        """Interpolate all named frame poses together and solve each waypoint jointly.

        Every frame uses the same path progress. Joint holds remain constant;
        this geometric path has no timing or collision guarantee.
        """
        np = self.np
        if not goal_poses or set(start_poses) != set(goal_poses) or set(goal_poses) - set(self.paths):
            raise ValueError("Cartesian endpoints must name the same nonempty set of known frames")
        if type(max_waypoints) is not int or max_waypoints < 2:
            raise ValueError("max_waypoints must be an integer at least two")
        start = np.asarray(start, dtype=float)
        if start.shape != (len(self.active),) or not np.all(np.isfinite(start)):
            raise ValueError("Cartesian start must contain finite ordered model coordinates")
        if any(start[self.active.index(name)] != value for name, value in self.held_positions.items()):
            raise ValueError("Cartesian start violates captured joint holds")
        if any(not self.effective_bounds[name][0] <= value <= self.effective_bounds[name][1]
               for name, value in zip(self.active, start, strict=True)):
            raise ValueError("Cartesian start violates effective position bounds")
        prepared, count = {}, 2
        for frame, (goal_position, goal_orientation) in goal_poses.items():
            start_position, start_orientation = start_poses[frame]
            qa, qb = np.asarray(start_orientation, dtype=float), np.asarray(goal_orientation, dtype=float)
            self.quaternion_rotation(qa)
            self.quaternion_rotation(qb)
            qa, qb = qa / np.linalg.norm(qa), qb / np.linalg.norm(qb)
            dot = float(qa @ qb)
            if dot < 0:
                qb, dot = -qb, -dot
            angle = float(np.arccos(min(1.0, dot)))
            a, b = np.asarray(start_position, dtype=float), np.asarray(goal_position, dtype=float)
            if a.shape != (3,) or b.shape != (3,) or not np.all(np.isfinite([a, b])):
                raise ValueError("Cartesian endpoints must be finite three-vectors")
            count = max(count, int(np.ceil(np.linalg.norm(b - a) / 0.005)), int(np.ceil(2 * angle / 0.025)))
            prepared[frame] = (a, b, qa, qb, angle)
        if count + 1 > max_waypoints:
            return None
        waypoints = [start.copy()]
        for index in range(1, count + 1):
            alpha = index / count
            targets = {}
            for frame, (a, b, qa, qb, angle) in prepared.items():
                quaternion = (
                    ((1 - alpha) * qa + alpha * qb)
                    if angle < 1.0e-7
                    else (np.sin((1 - alpha) * angle) * qa + np.sin(alpha * angle) * qb) / np.sin(angle)
                )
                targets[frame] = ((1 - alpha) * a + alpha * b, quaternion)
            solution, success = self.compute_multi_frame_inverse_kinematics(
                targets=targets,
                warm_start=waypoints[-1],
                position_tolerance=1.0e-5,
                orientation_tolerance=1.0e-4,
            )
            if not success:
                return None
            waypoints.append(solution)
        return np.asarray(waypoints)
