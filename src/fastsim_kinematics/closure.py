"""Bounded point-closure projection on a measured nonlinear mechanism branch."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from numbers import Real

import numpy as np

from .model import CapturedKinematics


def _number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value):
        raise ValueError(f"{label} must be a finite real number")
    return float(value)


@dataclass(frozen=True)
class PointClosure:
    """Coincidence of two link-local points, without an orientation constraint."""

    name: str
    frame_a: str
    frame_b: str
    anchor_a_m: tuple[float, float, float]
    anchor_b_m: tuple[float, float, float]

    def __post_init__(self) -> None:
        for field in ("name", "frame_a", "frame_b"):
            if not isinstance(getattr(self, field), str) or not getattr(self, field):
                raise ValueError(f"{field} must be a nonempty string")
        for field in ("anchor_a_m", "anchor_b_m"):
            value = getattr(self, field)
            if not isinstance(value, (tuple, list, np.ndarray)) or np.shape(value) != (3,):
                raise ValueError(f"{field} must contain three finite metres")
            object.__setattr__(self, field, tuple(_number(x, field) for x in value))


@dataclass(frozen=True)
class PointClosureProjection:
    """A detached full coordinate mapping, or an explicit numerical rejection."""

    success: bool
    status: str
    positions: dict[str, float] | None
    iterations: int
    max_residual_m: float | None
    minimum_singular_value: float | None


class PointClosureProjector:
    """Solve passive coordinates near a complete measured configuration.

    The supplied dedicated kinematics model must retain every independent URDF
    coordinate. Other coordinates remain at the measured values except explicit
    non-passive targets. Reuse each accepted full mapping as the next measured
    seed to follow a branch in bounded increments. No model configuration, base
    pose or IK seed is mutated. This does not certify collision or dynamics.
    """

    def __init__(
        self,
        kinematics: CapturedKinematics,
        closures: Sequence[PointClosure],
        passive_joints: Sequence[str],
        *,
        position_tolerance_m: float = 1e-6,
        seed_tolerance_m: float = 1e-4,
        max_iterations: int = 80,
        max_passive_displacement: float = 0.1,
        singular_value_tolerance: float = 1e-8,
    ) -> None:
        if not isinstance(kinematics, CapturedKinematics):
            raise TypeError("kinematics must be CapturedKinematics")
        self.kinematics = kinematics
        self.coordinate_names = tuple(kinematics.get_joint_names())
        if set(self.coordinate_names) != set(kinematics.effective_bounds):
            raise ValueError("point closure requires all independent model coordinates")
        self.closures = tuple(closures)
        if not self.closures or any(not isinstance(c, PointClosure) for c in self.closures):
            raise ValueError("closures must contain PointClosure values")
        if len({c.name for c in self.closures}) != len(self.closures):
            raise ValueError("closure names must be unique")
        frames = set(kinematics.get_all_frame_names())
        if any(c.frame_a not in frames or c.frame_b not in frames for c in self.closures):
            raise ValueError("closure references an unknown frame")
        self.passive_joints = tuple(passive_joints)
        if (not self.passive_joints or len(set(self.passive_joints)) != len(self.passive_joints)
                or any(n not in self.coordinate_names for n in self.passive_joints)):
            raise ValueError("passive_joints must name unique independent coordinates")
        self._indices = np.array([self.coordinate_names.index(n) for n in self.passive_joints])
        self.position_tolerance_m = _number(position_tolerance_m, "position_tolerance_m")
        self.seed_tolerance_m = _number(seed_tolerance_m, "seed_tolerance_m")
        self.max_passive_displacement = _number(max_passive_displacement, "max_passive_displacement")
        self.singular_value_tolerance = _number(singular_value_tolerance, "singular_value_tolerance")
        if (self.position_tolerance_m <= 0 or self.seed_tolerance_m < self.position_tolerance_m
                or self.max_passive_displacement <= 0 or self.singular_value_tolerance <= 0):
            raise ValueError("closure tolerances and displacement bound must be positive and consistent")
        if type(max_iterations) is not int or not 1 <= max_iterations <= 1000:
            raise ValueError("max_iterations must be an integer in 1..1000")
        self.max_iterations = max_iterations

    def _residual(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        errors, jacobians = [], []
        for closure in self.closures:
            pa, ra, ja = self.kinematics._fk(closure.frame_a, q)
            pb, rb, jb = self.kinematics._fk(closure.frame_b, q)
            a, b = ra @ closure.anchor_a_m, rb @ closure.anchor_b_m
            errors.append(pa + a - pb - b)
            point_a = ja[:3] + np.cross(ja[3:].T, a).T
            point_b = jb[:3] + np.cross(jb[3:].T, b).T
            jacobians.append((point_a - point_b)[:, self._indices])
        residual = np.concatenate(errors)
        return residual, np.vstack(jacobians), float(np.max(np.linalg.norm(errors, axis=1)))

    def project(
        self, measured_positions: Mapping[str, float], targets: Mapping[str, float],
    ) -> PointClosureProjection:
        """Return full coordinates on the nearby regular branch, or no positions.

        Invalid names, incomplete/nonfinite measurements or a passive target
        raise ValueError. Numerical rejection returns success=False. Bounds apply
        to solved passive coordinates and prescribed targets. Other coordinates
        describe the measured FK state, even outside their motion bounds. Branch
        displacement applies to all candidate iterates; there is no clipping,
        alternate seed, held-passive approximation or partial accepted result.
        Displacement is in each coordinate's SI unit (radians or metres).
        """
        names = tuple(self.kinematics.get_joint_names())
        bounds = self.kinematics.effective_bounds
        if names != self.coordinate_names or set(names) != set(bounds):
            raise ValueError("point closure requires an unchanged complete independent coordinate layout")
        measured, prescribed = dict(measured_positions), dict(targets)
        if set(measured) != set(self.coordinate_names):
            raise ValueError("measured_positions must contain every independent coordinate exactly once")
        if set(prescribed) - set(self.coordinate_names):
            raise ValueError("targets contain an unknown coordinate")
        if set(prescribed) & set(self.passive_joints):
            raise ValueError("targets cannot independently command passive closure coordinates")
        seed = np.array([_number(measured[n], n) for n in self.coordinate_names])
        prescribed = {n: _number(v, n) for n, v in prescribed.items()}
        lower = np.array([bounds[n][0] for n in self.coordinate_names])
        upper = np.array([bounds[n][1] for n in self.coordinate_names])
        holds = self.kinematics.held_positions
        if set(holds) & set(self.passive_joints):
            raise ValueError("passive closure coordinates cannot also be held")
        if any(measured[n] != v or prescribed.get(n, v) != v for n, v in holds.items()):
            raise ValueError("measured positions and targets must preserve model holds")

        def result(status: str, iterations: int, error: float | None = None,
                   singular: float | None = None, positions: np.ndarray | None = None) -> PointClosureProjection:
            return PointClosureProjection(
                positions is not None, status,
                None if positions is None else dict(zip(self.coordinate_names, map(float, positions), strict=True)),
                iterations, error, singular,
            )

        if np.any(seed[self._indices] < lower[self._indices]) or np.any(seed[self._indices] > upper[self._indices]):
            return result("seed_out_of_bounds", 0)
        _, _, seed_error = self._residual(seed)
        if seed_error > self.seed_tolerance_m:
            return result("inconsistent_seed", 0, seed_error)
        q = seed.copy()
        for name, value in prescribed.items():
            q[self.coordinate_names.index(name)] = value
        if any(not bounds[name][0] <= value <= bounds[name][1] for name, value in prescribed.items()):
            return result("target_out_of_bounds", 0, seed_error)
        last_singular = None
        for iteration in range(self.max_iterations):
            error, jacobian, maximum = self._residual(q)
            singular_values = np.linalg.svd(jacobian, compute_uv=False)
            last_singular = float(singular_values[-1]) if len(singular_values) else 0.0
            if len(singular_values) < len(self.passive_joints) or last_singular <= self.singular_value_tolerance:
                return result("singular", iteration, maximum, last_singular)
            if maximum <= self.position_tolerance_m:
                return result("solved", iteration, maximum, last_singular, q)
            delta = np.linalg.lstsq(jacobian, -error, rcond=None)[0]
            if not np.all(np.isfinite(delta)):
                return result("nonfinite_step", iteration, maximum, last_singular)
            cost = float(error @ error)
            blocked = "no_convergence"
            for exponent in range(12):
                candidate = q.copy()
                candidate[self._indices] += delta * 2.0**-exponent
                if (np.any(candidate[self._indices] < lower[self._indices])
                        or np.any(candidate[self._indices] > upper[self._indices])):
                    blocked = "joint_limit"
                    continue
                if np.any(np.abs(candidate[self._indices] - seed[self._indices]) > self.max_passive_displacement):
                    blocked = "branch_limit"
                    continue
                next_error, _, _ = self._residual(candidate)
                if float(next_error @ next_error) < cost:
                    q = candidate
                    break
            else:
                return result(blocked, iteration + 1, maximum, last_singular)
        _, _, maximum = self._residual(q)
        return result("iteration_limit", self.max_iterations, maximum, last_singular)
