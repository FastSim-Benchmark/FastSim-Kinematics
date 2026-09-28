import numpy as np
import pytest

from fastsim_kinematics import CapturedKinematics


@pytest.fixture
def dual(tmp_path):
    path = tmp_path / "dual.urdf"
    path.write_text('''<robot name="dual">
      <link name="root"/><link name="base"/><link name="left"/><link name="right"/>
      <joint name="base" type="prismatic"><parent link="root"/><child link="base"/>
        <axis xyz="1 0 0"/><limit lower="-1" upper="1"/></joint>
      <joint name="left" type="prismatic"><parent link="base"/><child link="left"/>
        <origin xyz="0 1 0"/><axis xyz="1 0 0"/><limit lower="-1" upper="1"/></joint>
      <joint name="right" type="prismatic"><parent link="base"/><child link="right"/>
        <origin xyz="0 -1 0"/><axis xyz="1 0 0"/><limit lower="-1" upper="1"/></joint>
      </robot>''')
    return CapturedKinematics(path, ("base", "left", "right"), {}, fixed_coordinates=True)


def pose(x, y):
    return ([x, y, 0], [1, 0, 0, 0])


@pytest.mark.parametrize("direction", [-1., 1.])
def test_bound_coordinate_cannot_absorb_step_from_feasible_redundant_joint(tmp_path, direction):
    path = tmp_path / "redundant.urdf"
    lower, upper = (-1., 0.) if direction > 0 else (0., 1.)
    path.write_text(f'''<robot name="redundant"><link name="root"/><link name="middle"/><link name="tool"/>
      <joint name="at_bound" type="prismatic"><parent link="root"/><child link="middle"/>
        <axis xyz="1 0 0"/><limit lower="{lower}" upper="{upper}"/></joint>
      <joint name="available" type="prismatic"><parent link="middle"/><child link="tool"/>
        <axis xyz="1 0 0"/><limit lower="-1" upper="1"/></joint></robot>''')
    kin = CapturedKinematics(path, ("at_bound", "available"), {}, fixed_coordinates=True,
                             weights={"at_bound": 1., "available": 100.})
    q, success = kin.compute_multi_frame_inverse_kinematics(
        targets={"tool": pose(direction * .1, 0)}, warm_start=np.zeros(2))
    assert success
    assert lower <= q[0] <= upper
    assert -1 <= q[1] <= 1
    np.testing.assert_allclose(kin.compute_forward_kinematics("tool", q)[0], [direction * .1, 0, 0], atol=1e-5)


def test_motion_bounds_constrain_ik_and_restore_without_rebuilding(dual):
    tree = dual.edges
    dual.set_motion_constraints(held_positions={"base": 0, "left": 0},
                                position_bounds={"right": (-.2, .2)})
    q, success = dual.compute_multi_frame_inverse_kinematics(
        targets={"right": pose(.4, -1)}, warm_start=np.zeros(3))
    assert not success and -.2 <= q[2] <= .2
    dual.set_held_positions({"base": 0, "left": 0})
    assert dual.effective_bounds["right"] == (-.2, .2)
    with pytest.raises(ValueError, match="effective position bounds"):
        dual.multi_frame_cartesian_path(start=[0, 0, .3],
            start_poses={"right": pose(.3, -1)}, goal_poses={"right": pose(.1, -1)})
    # FK describes measured state even when it is outside the planning interval.
    assert dual.compute_forward_kinematics("right", [0, 0, .3])[0][0] == pytest.approx(.3)
    dual.set_motion_constraints(held_positions={"base": 0, "left": 0}, position_bounds={})
    q, success = dual.compute_multi_frame_inverse_kinematics(
        targets={"right": pose(.4, -1)}, warm_start=np.zeros(3))
    assert success and q[2] == pytest.approx(.4, abs=1e-5)
    assert dual.edges is tree


@pytest.mark.parametrize("bounds,holds", [
    ({"missing": (0, 1)}, {}), ({"right": (.3, .2)}, {}),
    ({"right": (2, 3)}, {}), ({"right": (0, float("nan"))}, {}),
    ({"right": (False, 1)}, {}), ({"right": (0, .2)}, {"right": .3}),
])
def test_invalid_motion_bounds_update_is_atomic(dual, bounds, holds):
    dual.set_motion_constraints(held_positions={"base": .1}, position_bounds={"right": (-.2, .2)})
    before = dual.held_positions.copy(), dual.effective_bounds
    with pytest.raises(ValueError):
        dual.set_motion_constraints(held_positions=holds, position_bounds=bounds)
    assert (dual.held_positions, dual.effective_bounds) == before


def test_motion_bounds_intersect_construction_and_snapshot_is_not_mutable(dual):
    dual.set_motion_constraints(held_positions={}, position_bounds={"right": (-2, .2)})
    assert dual.effective_bounds["right"] == (-1, .2)
    snapshot = dual.effective_bounds
    snapshot["right"] = (-100, 100)
    assert dual.effective_bounds["right"] == (-1, .2)


def test_single_and_joint_ee_targets_keep_model_and_full_joint_order(dual):
    paths, edges = dual.paths, dual.edges
    for targets, holds in (
        ({"right": pose(0.2, -1)}, {"base": 0.1, "left": 0.3}),
        ({"left": pose(-0.2, 1)}, {"right": 0.1}),
        ({"left": pose(-0.2, 1), "right": pose(0.3, -1)}, {"base": 0.1}),
    ):
        dual.set_held_positions(holds)
        q, success = dual.compute_multi_frame_inverse_kinematics(targets=targets, warm_start=np.zeros(3))
        assert success
        assert dual.get_joint_names() == ["base", "left", "right"]
        for frame, (position, _) in targets.items():
            np.testing.assert_allclose(dual.compute_forward_kinematics(frame, q)[0], position, atol=1e-5)
        for name, value in holds.items():
            assert q[dual.active.index(name)] == value
        assert dual.paths is paths and dual.edges is edges


def test_untargeted_ee_is_free_and_world_hold_is_a_separate_target(dual):
    free, success = dual.compute_multi_frame_inverse_kinematics(
        targets={"right": pose(0.2, -1)}, warm_start=np.zeros(3),
    )
    assert success and free[0] > 0.05
    assert dual.compute_forward_kinematics("left", free)[0][0] > 0.05
    held, success = dual.compute_multi_frame_inverse_kinematics(
        targets={"right": pose(0.2, -1), "left": pose(0, 1)}, warm_start=np.zeros(3),
    )
    assert success
    assert dual.compute_forward_kinematics("left", held)[0][0] == pytest.approx(0, abs=1e-5)


def test_all_held_infeasible_and_release(dual):
    dual.set_held_positions({"base": 0.1, "left": 0.2, "right": 0.3})
    q, success = dual.compute_multi_frame_inverse_kinematics(targets={"left": pose(0.5, 1)}, warm_start=np.zeros(3))
    assert not success
    np.testing.assert_array_equal(q, [0.1, 0.2, 0.3])
    dual.set_held_positions({})
    _, success = dual.compute_multi_frame_inverse_kinematics(targets={"left": pose(0.5, 1)}, warm_start=q)
    assert success


@pytest.mark.parametrize("holds", [{"missing": 0.0}, {"base": 2.0}, {"base": float("nan")}, {"base": True}])
def test_invalid_update_preserves_holds_and_fixed_coordinates(dual, holds):
    dual.set_held_positions({"base": 0.2})
    with pytest.raises(ValueError):
        dual.set_held_positions(holds)
    assert dual.held_positions == {"base": 0.2}
    with pytest.raises(ValueError, match="fixed coordinate"):
        dual.configure(active=("left", "right"), locks={"base": 0.2})
    assert dual.held_positions == {"base": 0.2}
    # FK describes the supplied measured state even if it differs from the hold.
    assert dual.compute_forward_kinematics("left", [0.4, 0, 0])[0][0] == pytest.approx(0.4)


def test_joint_cartesian_path_preserves_holds_and_both_targets(dual):
    dual.set_held_positions({"base": 0.1})
    args = dict(start=[0.1, 0, 0], start_poses={"left": pose(0.1, 1), "right": pose(0.1, -1)},
                goal_poses={"left": pose(0.2, 1), "right": pose(0, -1)})
    path = dual.multi_frame_cartesian_path(**args)
    assert path is not None
    np.testing.assert_array_equal(path[:, 0], 0.1)
    np.testing.assert_allclose(path[-1], [0.1, 0.1, -0.1], atol=1e-5)
    assert dual.multi_frame_cartesian_path(**args, max_waypoints=2) is None
    with pytest.raises(ValueError, match="violates captured"):
        dual.multi_frame_cartesian_path(**{**args, "start": [0, 0, 0]})


@pytest.mark.parametrize("targets", [{}, {"missing": pose(0, 0)}, {"left": ([float("nan"), 1, 0], [1, 0, 0, 0])}])
def test_invalid_ee_targets_are_rejected(dual, targets):
    with pytest.raises(ValueError):
        dual.compute_multi_frame_inverse_kinematics(targets=targets, warm_start=np.zeros(3))
