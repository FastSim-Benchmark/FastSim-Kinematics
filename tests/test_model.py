import numpy as np
import pytest

from fastsim_kinematics import CapturedKinematics


@pytest.fixture
def model(tmp_path):
    path = tmp_path / "robot.urdf"
    path.write_text("""<robot name="test">
      <link name="root"/><link name="shoulder"/><link name="elbow"/><link name="tool"/><link name="finger"/>
      <joint name="shoulder" type="revolute"><parent link="root"/><child link="shoulder"/>
        <axis xyz="0 0 1"/><limit lower="-3" upper="3" velocity="2" effort="10"/></joint>
      <joint name="elbow" type="revolute"><parent link="shoulder"/><child link="elbow"/>
        <origin xyz="1 0 0"/><axis xyz="0 0 1"/><limit lower="-2" upper="2" velocity="2" effort="10"/></joint>
      <joint name="tip" type="fixed"><parent link="elbow"/><child link="tool"/><origin xyz="1 0 0"/></joint>
      <joint name="finger" type="revolute"><parent link="tool"/><child link="finger"/>
        <axis xyz="0 0 1"/><mimic joint="shoulder" multiplier="-1" offset="0.1"/></joint>
    </robot>""")
    return CapturedKinematics(path, ("elbow",), {"shoulder": 0.0}, np)


def test_captured_lock_changes_fk_without_rebuilding(model):
    edges, paths = model.edges, model.paths
    locks = model.locks
    np.testing.assert_allclose(model.compute_forward_kinematics("tool", [0])[0], [2, 0, 0])
    assert model.apply_locks({"shoulder": np.pi / 2})
    np.testing.assert_allclose(model.compute_forward_kinematics("tool", [0])[0], [0, 2, 0], atol=1.0e-12)
    assert model.edges is edges and model.paths is paths
    assert model.locks is locks
    assert not model.apply_locks({"shoulder": np.pi / 2})


def test_mimic_uses_captured_leader_and_jacobian_matches_difference(model):
    model.apply_locks({"shoulder": 0.8})
    _, rotation = model.compute_forward_kinematics("finger", [0.2])
    np.testing.assert_allclose(rotation, model.rotation(np.array([0, 0, 1]), 0.3), atol=1.0e-12)
    p, r, jac = model._fk("tool", [0.2])
    p2, r2 = model.compute_forward_kinematics("tool", [0.200001])
    np.testing.assert_allclose(
        jac[:, 0], np.r_[(p2 - p) / 1.0e-6, model.rotation_error(r2 @ r.T) / 1.0e-6], atol=1.0e-6
    )


def test_ik_tracks_current_lock_and_rejects_unreachable_target(model):
    for shoulder in (0.0, 0.7, -0.8):
        model.apply_locks({"shoulder": shoulder})
        position, _ = model.compute_forward_kinematics("tool", [0.4])
        angle = shoulder + 0.4
        kwargs = dict(
            frame_name="tool",
            target_orientation=np.array([np.cos(angle / 2), 0, 0, np.sin(angle / 2)]),
            warm_start=np.array([0.0]),
            position_tolerance=1.0e-5,
            orientation_tolerance=1.0e-5,
        )
        solution, success = model.compute_inverse_kinematics(target_position=position, **kwargs)
        assert success
        np.testing.assert_allclose(solution, [0.4], atol=1.0e-5)
        solution, success = model.compute_inverse_kinematics(target_position=np.array([100.0, 0, 0]), **kwargs)
        assert not success
        assert -2 <= solution[0] <= 2


@pytest.mark.parametrize("locks", [{}, {"missing": 0.1}, {"shoulder": float("nan")}, {"shoulder": float("inf")}])
def test_invalid_lock_update_is_atomic(model, locks):
    with pytest.raises(ValueError):
        model.apply_locks(locks)
    assert model.locks == {"shoulder": 0.0}


def test_rotation_error_handles_half_turn(model):
    error = model.rotation_error(model.rotation(np.array([1.0, 0.0, 0.0]), np.pi))
    assert np.linalg.norm(error) == pytest.approx(np.pi)
    assert abs(error[0]) == pytest.approx(np.pi)


def test_cartesian_path_reaches_endpoint_and_enforces_budget(tmp_path):
    path = tmp_path / "slider.urdf"
    path.write_text("""<robot name="slider"><link name="root"/><link name="tool"/>
      <joint name="slide" type="prismatic"><parent link="root"/><child link="tool"/>
        <axis xyz="1 0 0"/><limit lower="0" upper="1"/></joint></robot>""")
    model = CapturedKinematics(path, ("slide",), {})
    kwargs = dict(
        frame_name="tool",
        start=[0.1],
        start_position=[0.1, 0, 0],
        start_orientation=[1, 0, 0, 0],
        goal_position=[0.15, 0, 0],
        goal_orientation=[1, 0, 0, 0],
    )
    points = model.cartesian_path(**kwargs)
    assert points is not None
    assert points[-1, 0] == pytest.approx(0.15, abs=1.0e-5)
    assert np.all(np.diff(points[:, 0]) > 0)
    assert model.cartesian_path(**kwargs, max_waypoints=2) is None
    assert model.cartesian_path(**{**kwargs, "goal_position": [0.15, 0.1, 0]}) is None


@pytest.mark.parametrize("position", [[float("nan"), 0, 0], [0, 0], [float("inf"), 0, 0]])
def test_invalid_base_pose_preserves_state(model, position):
    with pytest.raises(ValueError):
        model.set_robot_base_pose(position, [1, 0, 0, 0])
    np.testing.assert_array_equal(model.base_p, np.zeros(3))


@pytest.mark.parametrize(
    "mutation",
    [
        ('type="revolute"', 'type="floating"'),
        ('axis xyz="0 0 1"', 'axis xyz="0 0 0"'),
        ('parent link="root"', 'parent link="missing"'),
        ('lower="-3" upper="3"', 'lower="3" upper="-3"'),
    ],
)
def test_malformed_urdf_is_rejected(model, tmp_path, mutation):
    path = tmp_path / "robot.urdf"
    path.write_text(path.read_text().replace(*mutation, 1))
    with pytest.raises(ValueError):
        CapturedKinematics(path, ("elbow",), {"shoulder": 0.0})
