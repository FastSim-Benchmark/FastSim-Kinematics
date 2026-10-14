"""Asset-free nonlinear point closure, continuation and explicit rejection."""

from dataclasses import replace

import numpy as np
import pytest

from fastsim_kinematics import CapturedKinematics, PointClosure, PointClosureProjector


@pytest.fixture
def mechanism(tmp_path):
    urdf = tmp_path / "triangle.urdf"
    urdf.write_text('''<robot name="triangle">
      <link name="root"/><link name="slider"/><link name="rod"/><link name="rocker"/>
      <joint name="drive" type="prismatic"><parent link="root"/><child link="slider"/>
        <axis xyz="1 0 0"/><limit lower="0.1" upper="2"/></joint>
      <joint name="rod" type="revolute"><parent link="slider"/><child link="rod"/>
        <axis xyz="0 0 1"/><limit lower="-3.2" upper="3.2"/></joint>
      <joint name="rocker" type="revolute"><parent link="root"/><child link="rocker"/>
        <axis xyz="0 0 1"/><limit lower="-1.6" upper="1.6"/></joint>
      </robot>''')
    model = CapturedKinematics(urdf, ("drive", "rod", "rocker"), {}, fixed_coordinates=True)
    closure = PointClosure("triangle", "rod", "rocker", (1., 0., 0.), (1., 0., 0.))
    projector = PointClosureProjector(model, (closure,), ("rod", "rocker"), max_passive_displacement=.4)
    return model, closure, projector


@pytest.fixture
def mimic_mechanism(tmp_path):
    urdf = tmp_path / "mimic_triangle.urdf"
    urdf.write_text('''<robot name="mimic_triangle">
      <link name="root"/><link name="slider"/><link name="rod"/><link name="rocker"/>
      <link name="leader_tip"/><link name="middle_tip"/>
      <joint name="drive" type="prismatic"><parent link="root"/><child link="slider"/>
        <axis xyz="1 0 0"/><limit lower="0.1" upper="2"/></joint>
      <joint name="leader" type="revolute"><parent link="root"/><child link="leader_tip"/>
        <axis xyz="0 0 1"/><limit lower="-1.2" upper="1.2"/></joint>
      <joint name="middle" type="revolute"><parent link="root"/><child link="middle_tip"/>
        <axis xyz="0 0 1"/><mimic joint="leader" multiplier="1.5" offset="0.1"/></joint>
      <joint name="follower" type="revolute"><parent link="slider"/><child link="rod"/>
        <axis xyz="0 0 1"/><mimic joint="middle" multiplier="2" offset="0.2"/></joint>
      <joint name="rocker" type="revolute"><parent link="root"/><child link="rocker"/>
        <axis xyz="0 0 1"/><limit lower="-1.6" upper="1.6"/></joint>
      </robot>''')
    model = CapturedKinematics(urdf, ("drive", "leader", "rocker"), {})
    closure = PointClosure("triangle", "rod", "rocker", (1., 0., 0.), (1., 0., 0.))
    projector = PointClosureProjector(model, (closure,), ("leader", "rocker"))
    return model, closure, projector


def seed(sign=1):
    return {"drive": 1., "rod": sign * 2 * np.pi / 3, "rocker": sign * np.pi / 3}


@pytest.mark.parametrize("sign", [-1, 1])
def test_continuation_keeps_measured_branch_and_changes_both_passive_joints(mechanism, sign):
    model, _, projector = mechanism
    measured = seed(sign)
    original = measured.copy()
    for drive in np.linspace(1., 1.5, 11):
        result = projector.project(measured, {"drive": drive})
        assert result.success and result.status == "solved"
        assert result.positions["drive"] == drive
        assert result.positions["rocker"] == pytest.approx(sign * np.arccos(drive / 2), abs=2e-6)
        assert result.positions["rod"] == pytest.approx(sign * (np.pi - np.arccos(drive / 2)), abs=2e-6)
        assert result.max_residual_m <= 1e-6 and result.minimum_singular_value > 0
        measured = result.positions
    assert seed(sign) == original
    assert model.held_positions == {} and model.seeds == []
    assert model.get_joint_names() == ["drive", "rod", "rocker"]


def test_small_measured_residual_is_reported_and_solved_not_frozen(mechanism):
    _, _, projector = mechanism
    measured = seed()
    measured["rod"] += 2e-5
    result = projector.project(measured, {})
    assert result.success and result.positions["rod"] != measured["rod"]
    assert result.positions["drive"] == measured["drive"]
    assert result.max_residual_m < 1e-6


@pytest.mark.parametrize("sign", [-1, 1])
def test_multilevel_mimic_closure_solves_independent_leader_on_measured_branch(mimic_mechanism, sign):
    model, _, projector = mimic_mechanism
    measured = {"drive": 1., "leader": (sign * 2 * np.pi / 3 - .4) / 3,
                "rocker": sign * np.pi / 3}
    for drive in np.linspace(1., 1.1, 11):
        result = projector.project(measured, {"drive": drive})
        assert result.success and result.max_residual_m <= 1e-6
        assert set(result.positions) == {"drive", "leader", "rocker"}
        assert all(isinstance(value, float) for value in result.positions.values())
        rocker = sign * np.arccos(drive / 2)
        follower = sign * (np.pi - np.arccos(drive / 2))
        assert result.positions["rocker"] == pytest.approx(rocker, abs=2e-6)
        assert result.positions["leader"] == pytest.approx((follower - .4) / 3, abs=2e-6)
        ordered = np.array([result.positions[name] for name in model.get_joint_names()])
        pa, ra = model.compute_forward_kinematics("rod", ordered)
        pb, rb = model.compute_forward_kinematics("rocker", ordered)
        assert np.linalg.norm(pa + ra @ np.array([1., 0., 0.]) - pb - rb @ np.array([1., 0., 0.])) <= 1e-6
        _, middle_rotation = model.compute_forward_kinematics("middle_tip", ordered)
        assert np.arctan2(middle_rotation[1, 0], middle_rotation[0, 0]) == pytest.approx(
            1.5 * result.positions["leader"] + .1, abs=2e-6)
        assert np.arctan2(ra[1, 0], ra[0, 0]) == pytest.approx(follower, abs=2e-6)
        measured = result.positions


@pytest.mark.parametrize("coordinate", ["middle", "follower"])
def test_mimic_followers_are_not_independent_targets_or_passive_variables(mimic_mechanism, coordinate):
    model, closure, projector = mimic_mechanism
    measured = {"drive": 1., "leader": (2 * np.pi / 3 - .4) / 3, "rocker": np.pi / 3}
    with pytest.raises(ValueError, match="unknown coordinate"):
        projector.project(measured, {coordinate: .1})
    with pytest.raises(ValueError, match="unique independent coordinates"):
        PointClosureProjector(model, (closure,), (coordinate, "rocker"))


@pytest.mark.parametrize("active,locks", [
    (("drive", "rocker", "leader"), {}),
    (("drive", "leader"), {"rocker": 1.0471975511965976}),
])
def test_projector_rejects_changed_model_layout_before_solving(mimic_mechanism, active, locks):
    model, _, projector = mimic_mechanism
    # Equal passive seed values keep the old wrong layout numerically closed;
    # the reordered model could otherwise report success with swapped names.
    angle = (np.pi - .4) / 4
    measured = {"drive": float(2 * np.cos(angle)), "leader": angle, "rocker": angle}
    model.configure(active=active, locks=locks)
    with pytest.raises(ValueError, match="unchanged complete independent coordinate layout"):
        projector.project(measured, {"drive": measured["drive"] + .0005})


def test_inconsistent_measurement_is_rejected_without_alternate_seed(mechanism):
    model, _, projector = mechanism
    measured = seed()
    measured["rod"] += .05
    model.set_default_cspace_seeds([[1., 2 * np.pi / 3, np.pi / 3]])
    result = projector.project(measured, {"drive": 1.1})
    assert not result.success and result.status == "inconsistent_seed" and result.positions is None
    assert result.iterations == 0 and result.max_residual_m > .001


def test_exact_closure_at_toggle_is_singular_not_certified(mechanism):
    _, _, projector = mechanism
    result = projector.project({"drive": 2., "rod": np.pi, "rocker": 0.}, {})
    assert not result.success and result.status == "singular" and result.positions is None


def test_branch_displacement_limit_never_returns_a_partial_configuration(mechanism):
    model, closure, _ = mechanism
    projector = PointClosureProjector(model, (closure,), ("rod", "rocker"), max_passive_displacement=.005)
    result = projector.project(seed(), {"drive": 1.2})
    assert not result.success and result.positions is None
    assert result.status in {"branch_limit", "iteration_limit"}


def test_passive_joint_limits_reject_an_unreachable_branch(mechanism):
    model, _, projector = mechanism
    model.set_motion_constraints(held_positions={}, position_bounds={"rod": (-3.2, 2.1)})
    result = projector.project(seed(), {"drive": 1.4})
    assert not result.success and result.positions is None
    assert result.status in {"joint_limit", "iteration_limit"}


@pytest.mark.parametrize("positions,target,status", [
    ({**seed(), "rod": 4.}, {}, "seed_out_of_bounds"),
    (seed(), {"drive": 2.1}, "target_out_of_bounds"),
])
def test_measurement_and_target_bounds_are_never_clipped(mechanism, positions, target, status):
    result = mechanism[2].project(positions, target)
    assert not result.success and result.status == status and result.positions is None


def test_fixed_measured_coordinate_is_not_clipped_to_motion_bounds(mechanism):
    model, _, projector = mechanism
    model.set_motion_constraints(held_positions={}, position_bounds={"drive": (.1, .9)})
    result = projector.project(seed(), {})
    assert result.success and result.positions["drive"] == 1.
    rejected = projector.project(seed(), {"drive": 1.})
    assert not rejected.success and rejected.status == "target_out_of_bounds"


def test_bounded_iteration_budget_and_model_constraints_are_preserved(mechanism):
    model, closure, _ = mechanism
    model.set_held_positions({"drive": 1.})
    projector = PointClosureProjector(model, (closure,), ("rod", "rocker"), max_iterations=1)
    with pytest.raises(ValueError, match="preserve model holds"):
        projector.project(seed(), {"drive": 1.2})
    model.set_held_positions({})
    result = projector.project(seed(), {"drive": 1.2})
    assert not result.success and result.status == "iteration_limit" and result.iterations == 1
    assert model.held_positions == {}


@pytest.mark.parametrize("positions,target", [
    ({"drive": 1., "rod": 2.}, {}), ({**seed(), "foreign": 0.}, {}),
    (seed(), {"foreign": 0.}), (seed(), {"rod": 2.}),
    ({**seed(), "rod": float("nan")}, {}), (seed(), {"drive": True}),
])
def test_invalid_request_has_no_partial_result(mechanism, positions, target):
    with pytest.raises(ValueError):
        mechanism[2].project(positions, target)


@pytest.mark.parametrize("arguments", [
    {"max_iterations": 0}, {"max_iterations": True}, {"max_iterations": 1001},
    {"position_tolerance_m": 0.}, {"seed_tolerance_m": 1e-8},
    {"max_passive_displacement": 0.}, {"singular_value_tolerance": float("inf")},
])
def test_invalid_options_are_rejected(mechanism, arguments):
    model, closure, _ = mechanism
    with pytest.raises(ValueError):
        PointClosureProjector(model, (closure,), ("rod", "rocker"), **arguments)


def test_invalid_closure_model_and_held_passive_coordinates_are_rejected(mechanism):
    model, closure, _ = mechanism
    for closures, passive in (
        ((), ("rod",)), ((closure, closure), ("rod",)),
        ((replace(closure, frame_a="missing"),), ("rod",)),
        ((closure,), ()), ((closure,), ("rod", "rod")), ((closure,), ("missing",)),
    ):
        with pytest.raises(ValueError):
            PointClosureProjector(model, closures, passive)
    model.set_held_positions({"rod": seed()["rod"]})
    with pytest.raises(ValueError, match="cannot also be held"):
        mechanism[2].project(seed(), {})


@pytest.mark.parametrize("anchor", [(0., 0.), (0., False, 0.), (0., float("nan"), 0.), "000", np.array(0.)])
def test_anchor_validation(anchor):
    with pytest.raises(ValueError):
        PointClosure("bad", "a", "b", anchor, (0., 0., 0.))


def test_anchor_is_a_detached_immutable_copy():
    anchor = [1., 0., 0.]
    closure = PointClosure("loop", "a", "b", anchor, anchor)
    anchor[0] = 9.
    assert closure.anchor_a_m == (1., 0., 0.)
