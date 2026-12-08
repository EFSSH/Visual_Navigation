import numpy as np
import pytest

from sci1.collect import collect, reverify
from sci1.conformal import calibration_table, lower_bounds, METHODS, weighted_quantiles
from sci1.geometry import line_of_sight, segment_hits_box
from sci1.planners import select_action, worst_case_bounds
from sci1.policies import epsilon_propensities, sample_actions, VerificationPolicy
from sci1.predictors import ConstantVelocityPhantom, predicted_clearance
from sci1.records import DecisionLog
from sci1.diagnostics import detection_diagnostics
from sci1.sim2d import (clearance, detection_prob, episode_seeds, GO, meeting_scenario,
                        occlusion_scenario, PERCEPTION, perceive, sample_episodes, simulate,
                        simulate_branches, trajectory_type, wall_hug_scenario, YIELD)

NEAR_MISS = PERCEPTION['near_range_miss']

BOX = ((-30.0, -1.0), (1.0, 30.0))


def test_segment_box_intersection():
    p = np.array([[-5.0, 0.0], [-5.0, 0.0], [-0.5, 0.0]])
    q = np.array([[0.0, 5.0], [0.0, 0.5], [0.0, 5.0]])
    assert segment_hits_box(p, q, BOX).tolist() == [True, False, False]
    # A segment entirely inside, and an axis-parallel one outside.
    assert segment_hits_box([-5.0, 5.0], [-4.0, 6.0], BOX)
    assert not segment_hits_box([0.0, 0.0], [0.0, 9.0], BOX)
    assert not line_of_sight([0.0, 0.0], [0.0, 20.0], [], 12.0)


def test_weighted_quantile_reduces_to_split_conformal():
    scores = np.arange(1.0, 20.0)  # n = 19
    q = weighted_quantiles(scores, np.ones(19), np.ones(3), alpha=0.1)
    # ceil((n + 1)(1 - alpha)) = 18th smallest.
    assert np.all(q == 18.0)
    assert np.isinf(weighted_quantiles(scores[:5], np.ones(5), [1.0], 0.1)[0])
    assert np.isinf(weighted_quantiles([], [], [1.0], 0.1)[0])


def test_weighted_conformal_covers_under_known_covariate_shift():
    # Calibration x ~ U(0, 1); test x ~ Beta(3, 1) (density 3x^2); y | x ~ N(0, (0.2 + x)^2).
    rng = np.random.default_rng(0)
    alpha, trials, n = 0.1, 400, 200
    hits_w, hits_u = [], []
    for _ in range(trials):
        x = rng.random(n)
        s = np.abs(rng.normal(0, 0.2 + x))
        xt = rng.beta(3, 1)
        st = abs(rng.normal(0, 0.2 + xt))
        q_w = weighted_quantiles(s, 3 * x ** 2, [3 * xt ** 2], alpha)[0]
        q_u = weighted_quantiles(s, np.ones(n), [1.0], alpha)[0]
        hits_w.append(st <= q_w)
        hits_u.append(st <= q_u)
    assert np.mean(hits_w) >= 1 - alpha - 0.03
    assert np.mean(hits_u) < np.mean(hits_w)


def test_propensities_and_sampling():
    mask = np.ones((4, 3), dtype=bool)
    mask[3, 1] = False
    mu = epsilon_propensities(np.array([0, 1, 2, 0]), mask, 0.15)
    assert np.allclose(mu.sum(-1), 1.0)
    assert mu[0, 0] == pytest.approx(0.7) and mu[3, 1] == 0.0 and mu[3, 0] == pytest.approx(0.85)
    rng = np.random.default_rng(1)
    draws = sample_actions(np.tile([0.2, 0.3, 0.5], (20000, 1)), rng)
    assert np.allclose(np.bincount(draws, minlength=3) / 20000, [0.2, 0.3, 0.5], atol=0.015)


def test_verification_budget():
    policy = VerificationPolicy.from_budget(0.2, hidden_share=0.6, allocation='hidden_focus')
    assert policy.expected_rate(0.6) == pytest.approx(0.2)
    assert policy.rho_hidden > policy.rho_visible
    assert VerificationPolicy.from_budget(0.2, 0.6).rho_hidden == 0.2


@pytest.mark.parametrize('perception', ['ideal', 'near_range_miss'])
def test_branch_replay_is_deterministic(perception):
    scn = occlusion_scenario(**PERCEPTION[perception])
    seeds = episode_seeds(7, 50)
    a = simulate(scn, sample_episodes(scn, seeds), GO)
    b = simulate(scn, sample_episodes(scn, seeds[::-1]), GO)
    for x, y in zip(a, b):
        assert np.array_equal(x, y[::-1])


def test_agent_reacts_only_to_the_robot():
    scn = occlusion_scenario()
    world = sample_episodes(scn, episode_seeds(3, 300))
    _, agents, _ = simulate_branches(scn, world)
    assert not np.allclose(agents[:, 0], agents[:, 2])
    # Without reaction the agent does not depend on the robot's action.
    _, agents, _ = simulate_branches(scn, dict(world, beta=np.zeros_like(world['beta'])))
    assert np.allclose(agents[:, 0], agents[:, 2])


def test_meeting_scenario_has_no_occlusion():
    scn = meeting_scenario(sensor_range=100.0)
    world = sample_episodes(scn, episode_seeds(4, 100))
    _, _, vis = simulate_branches(scn, world)
    assert vis.all()
    assert (trajectory_type(vis) == 0).all()


def test_worst_case_bound_is_valid():
    scn = occlusion_scenario()
    world = sample_episodes(scn, episode_seeds(5, 300))
    state = perceive(scn, world)
    robots, agents, _ = simulate_branches(scn, world)
    bounds = worst_case_bounds(scn, state)
    assert (clearance(robots, agents) >= bounds).all()


def test_selection_prefers_fastest_certified():
    bounds = np.array([[2.0, 2.0, 2.0], [0.1, 2.0, 2.0], [0.1, 0.1, -1.0]])
    assert select_action(bounds, 0.8).tolist() == [GO, 1, YIELD]


@pytest.fixture(scope='module')
def logged():
    scn = occlusion_scenario()
    predictor = ConstantVelocityPhantom(scn)
    rng = np.random.default_rng(0)
    log = collect(scn, episode_seeds(11, 600), predictor, VerificationPolicy(0.3, 0.3), 0.15, rng)
    return scn, predictor, log


def test_decision_log_roundtrip_and_validation(logged, tmp_path):
    _, _, log = logged
    path = tmp_path / 'log.npz'
    log.save(path)
    loaded = DecisionLog.load(path)
    assert len(loaded) == len(log) and loaded.has_oracle
    assert np.array_equal(loaded['seed'], log['seed'])
    real = log.without_oracle()
    assert not real.has_oracle
    broken = dict(real.columns, propensity=real['propensity'] * 2)
    with pytest.raises(ValueError):
        DecisionLog(real.meta, broken)
    # Unobserved decisions carry no full trajectory.
    assert np.isnan(log['agent_traj_full'][~log.observed]).all()


def test_reverify_keeps_world_and_changes_only_verification(logged):
    _, _, log = logged
    u = np.random.default_rng(2).random(len(log))
    low = reverify(log, VerificationPolicy(0.05, 0.05), u)
    high = reverify(log, VerificationPolicy(0.5, 0.5), u)
    assert np.array_equal(low['action'], high['action'])
    assert (low['verified'] <= high['verified']).all()
    assert low['verified'].mean() < high['verified'].mean()


def test_all_methods_produce_bounds(logged):
    scn, predictor, log = logged
    cal = calibration_table(log, scn, predictor)
    assert np.allclose(cal['d_full'][cal['observed']], cal['d_oracle'][cal['observed']])
    assert (cal['d_partial'] >= cal['d_oracle'] - 1e-9).all()
    test = {'d_hat': predicted_clearance(scn, perceive(scn, sample_episodes(
        scn, episode_seeds(12, 50))), predictor)}
    test.update(stratum=np.zeros(50, int), mu=np.full((50, 3), 1 / 3), rho=np.full(50, 0.3))
    for method in METHODS:
        bounds, _ = lower_bounds(method, cal, test, 0.2)
        assert bounds.shape == (50, 3)
        assert np.all(bounds <= test['d_hat'] + 1e2)


def test_ideal_detection_is_line_of_sight():
    scn = occlusion_scenario()
    world = sample_episodes(scn, episode_seeds(6, 300))
    _, _, det, los = simulate_branches(scn, world, with_los=True)
    assert np.array_equal(det, los)
    assert np.array_equal(perceive(scn, world)['hidden0'], ~los[:, GO, 0])


def test_detection_prob_degrades_only_at_close_range():
    scn = occlusion_scenario(**NEAR_MISS)
    p = detection_prob(scn, np.array([0.0, 0.6, 1.3, 2.0, 5.0]))
    assert p[0] == p[1] == pytest.approx(0.2) and p[3] == p[4] == 1.0
    assert 0.2 < p[2] < 1.0
    assert np.all(detection_prob(occlusion_scenario(), np.linspace(0, 10, 11)) == 1.0)


def test_misses_happen_only_in_line_of_sight_at_close_range():
    scn = occlusion_scenario(**NEAR_MISS)
    world = sample_episodes(scn, episode_seeds(8, 500))
    robots, agents, det, los = simulate_branches(scn, world, with_los=True)
    assert not (det & ~los).any()
    missed = los & ~det
    assert missed.any()
    dist = np.linalg.norm(robots - agents, axis=-1)
    assert (dist[missed] < scn.det_near_range).all()
    # Same agent motion as ideal detection: the agent reacts to line of sight.
    _, agents_ideal, _ = simulate_branches(occlusion_scenario(), world)
    assert np.array_equal(agents, agents_ideal)


def test_wall_hug_agents_emerge_close():
    scn = wall_hug_scenario()
    world = sample_episodes(scn, episode_seeds(9, 500))
    robots, agents, det = simulate_branches(scn, world)
    hidden0 = perceive(scn, world)['hidden0']
    diag = detection_diagnostics(scn, robots, agents, det, hidden0, 0.8)
    assert diag['go']['hidden0']['near_misses'] > 0
    assert diag['go']['hidden0']['first_detect_dist_p50'] < 2.0
    assert diag['go']['all']['closest_undetected'] == 0.0


def test_close_range_misses_hide_the_closest_approach():
    scn = wall_hug_scenario(**NEAR_MISS)
    world = sample_episodes(scn, episode_seeds(10, 500))
    robots, agents, det = simulate_branches(scn, world)
    diag = detection_diagnostics(scn, robots, agents, det, perceive(scn, world)['hidden0'], 0.8)
    assert diag['go']['all']['closest_undetected'] > 0.3
    assert diag['go']['all']['recorded_as_safe'] > 0.1


@pytest.mark.parametrize('scn', [wall_hug_scenario(), wall_hug_scenario(**NEAR_MISS),
                                 occlusion_scenario(**NEAR_MISS)])
def test_worst_case_bound_is_valid_with_close_range_misses(scn):
    world = sample_episodes(scn, episode_seeds(13, 300))
    state = perceive(scn, world)
    robots, agents, _ = simulate_branches(scn, world)
    assert (clearance(robots, agents) >= worst_case_bounds(scn, state)).all()


from sci1.sensors import camera_prob, lidar_prob, track_frames  # noqa: E402


def test_camera_field_of_view_and_truncation():
    scn = meeting_scenario(sensor='camera')
    robot = np.zeros(2)
    p = camera_prob(scn, robot, np.array([[3.0, 0.0], [3.0, 3.0], [0.6, 0.0], [-3.0, 0.0],
                                          [8.0, 0.0]]))
    assert p[0] == 1.0          # ahead, whole body in view
    assert p[1] == 0.0          # 45 deg to the side: outside both cameras
    assert p[2] < 0.2           # close: the low camera sees only the legs
    assert p[3] == 1.0          # behind: rear camera
    assert p[4] == 0.0          # beyond the depth limit
    raised = meeting_scenario(sensor='camera', cam_height=1.0)
    assert camera_prob(raised, robot, np.array([0.6, 0.0])) > p[2]


def test_lidar_range_density_and_wall_merge():
    scn = meeting_scenario(sensor='lidar')
    robot = np.zeros(2)
    p = lidar_prob(scn, robot, np.array([[3.0, 0.0], [0.0, 3.0], [15.0, 0.0]]))
    assert p[0] == 1.0 and p[1] == 1.0 and p[2] == 0.0   # 360 deg; sparse far away
    walled = wall_hug_scenario(sensor='lidar')
    hugging = lidar_prob(walled, np.array([-0.7, -3.0]), np.array([-0.75, 2.0]))
    free = lidar_prob(walled, np.array([-0.7, -3.0]), np.array([-0.3, 2.0]))
    assert hugging < free


def test_track_frames_fills_only_between_detected_frames():
    det = np.array([[1, 1, 1, 0, 0, 1, 1]], dtype=bool)
    assert track_frames(det, 2).tolist() == [[True, True, True, False, False, False, True]]
    det = np.array([[1, 0, 1, 1, 1]], dtype=bool)
    assert track_frames(det, 2).tolist() == [[True, True, True, True, True]]
    assert track_frames(det, 1) is det


def test_fusion_detects_at_least_what_the_camera_does():
    seeds = episode_seeds(14, 300)
    cam, fus = wall_hug_scenario(sensor='camera'), wall_hug_scenario(sensor='fusion')
    _, _, det_cam = simulate_branches(cam, sample_episodes(cam, seeds))
    _, _, det_fus = simulate_branches(fus, sample_episodes(fus, seeds))
    assert not (det_cam & ~det_fus).any() and (det_fus & ~det_cam).any()


@pytest.mark.parametrize('make', [occlusion_scenario, wall_hug_scenario])
@pytest.mark.parametrize('sensor', ['camera', 'lidar', 'fusion'])
def test_worst_case_bound_is_valid_for_sensor_models(make, sensor):
    scn = make(sensor=sensor)
    world = sample_episodes(scn, episode_seeds(15, 300))
    state = perceive(scn, world)
    robots, agents, _ = simulate_branches(scn, world)
    assert (clearance(robots, agents) >= worst_case_bounds(scn, state)).all()


from sci1.closed_loop import always_go, closed_loop_metrics, run_closed_loop  # noqa: E402
from sci1.collect import full_trajectory  # noqa: E402
from sci1.sim2d import measurement_noise, mixed_scenario, NOISE, observe  # noqa: E402


def test_observe_without_errors_is_the_detected_truth():
    scn = occlusion_scenario(sensor='camera')
    world = sample_episodes(scn, episode_seeds(16, 200))
    robots, agents, det = simulate_branches(scn, world)
    obs, mask = observe(scn, world, robots, agents, det)
    assert np.array_equal(mask, det)
    assert np.array_equal(obs[det], agents[det]) and np.isnan(obs[~det]).all()


def test_measurement_errors_and_false_detections():
    scn = mixed_scenario(sensor='camera', **NOISE['camera_typical'])
    world = sample_episodes(scn, episode_seeds(17, 400))
    robots, agents, det = simulate_branches(scn, world)
    obs, mask = observe(scn, world, robots, agents, det)
    false = mask & ~det
    assert false.any() and (np.arange(det.shape[-1]) % 2 == 0)[None, None].repeat(
        det.shape[0], 0).repeat(det.shape[1], 1)[false].all()   # only at sensor frames
    err = np.linalg.norm(obs[det] - agents[det], axis=-1)
    dist = np.linalg.norm(robots[det] - agents[det], axis=-1)
    far, near = err[dist > 4].mean(), err[dist < 2].mean()
    assert far > near > 0                                       # grows with range
    z = np.zeros((1, 2)); z[0, 0] = 1.0
    assert np.allclose(np.linalg.norm(measurement_noise(scn, [0, 0], [[3.0, 0.0]], z)),
                       scn.meas_noise_c0 + scn.meas_noise_c2 * 9)


def test_latency_uses_an_older_view():
    fresh = occlusion_scenario()
    late = occlusion_scenario(det_latency=0.5)
    world = sample_episodes(fresh, episode_seeds(18, 2000))
    assert perceive(late, world)['hidden0'].sum() > perceive(fresh, world)['hidden0'].sum()


def test_mixed_scenario_has_both_lanes_and_strata():
    scn = mixed_scenario()
    world = sample_episodes(scn, episode_seeds(19, 1000))
    hug = world['agent_p0'][:, 0] < -0.4
    assert 0.4 < hug.mean() < 0.6
    assert set(np.unique(world['robot_v0'])) == {0.0, 0.5, 1.0}
    hidden = perceive(scn, world)['hidden0']
    assert 0.1 < (~hidden).mean() < 0.4
    robots, agents, _ = simulate_branches(scn, world)
    assert (clearance(robots, agents) >= worst_case_bounds(scn, perceive(scn, world))).all()


def test_full_trajectory_prefers_verified_truth():
    truth = np.ones((3, 4, 2))
    onboard = np.full((3, 4, 2), 2.0)
    full = full_trajectory(np.array([True, False, False]), np.array([True, True, False]),
                           truth, onboard)
    assert (full[0] == 1).all() and (full[1] == 2).all() and np.isnan(full[2]).all()


def test_closed_loop_replay_and_metrics():
    scn = mixed_scenario(closed_loop_steps=30)
    world = sample_episodes(scn, episode_seeds(20, 200))
    a = run_closed_loop(scn, world, always_go)
    b = run_closed_loop(scn, world, always_go)
    assert np.array_equal(a['agent'], b['agent']) and np.array_equal(a['det'], b['det'])
    stop = lambda state: np.full(len(state['hidden0']), YIELD)  # noqa: E731
    m = closed_loop_metrics(scn, run_closed_loop(scn, world, stop), 0.8)
    assert m['yield_share'] == 1.0 and m['time_lost_s'] > 0
    assert closed_loop_metrics(scn, a, 0.8)['time_lost_s'] == pytest.approx(0.0, abs=1e-9)


from sci1.paths import path_length, path_point, path_project, path_tangent  # noqa: E402
from sci1.sim2d import door_scenario, walkway_scenario  # noqa: E402


def test_polyline_path_geometry():
    scn = walkway_scenario(length=8.0)
    assert path_length(scn) == pytest.approx(16.0)
    pts = path_point(scn, np.array([0.0, 8.0, 12.0, 16.0, 18.0]))
    assert np.allclose(pts, [[8, 8], [8, 0], [4, 0], [0, 0], [0, -2]])
    assert np.allclose(path_tangent(scn, np.array([4.0, 12.0, 18.0])), [[0, -1], [-1, 0], [0, -1]])
    assert np.allclose(path_project(scn, pts[:4]), [0, 8, 12, 16])
    # Offset is along the local normal: walking -x, the normal points -y.
    assert np.allclose(path_point(scn, 12.0, 0.1), [4.0, -0.1])


@pytest.mark.parametrize('make', [walkway_scenario, door_scenario])
def test_head_on_nodes(make):
    scn = make()
    world = sample_episodes(scn, episode_seeds(21, 600))
    present = world['agent_s0'] > -100
    assert 0.25 < present.mean() < 0.55
    robots, agents, det = simulate_branches(scn, world)
    d = clearance(robots, agents)
    assert (d[~present] > 5).all()                     # nobody coming: no conflict
    assert (d[:, YIELD] >= 0.8).mean() > 0.95          # waiting at the node is safe
    assert (d[present, GO] < 0.8).mean() > 0.4         # entering meets the oncoming worker
    state = perceive(scn, world)
    assert (d >= worst_case_bounds(scn, state)).all()
    # The agent walks toward the robot until the entrance, then steps aside.
    moved = agents[present, GO, -1] - agents[present, GO, 0]
    assert (moved[:, 0] <= 2 * scn.agent_lateral + 1e-9).all()   # corner offset jump only


def test_head_on_phantom_moves_toward_the_robot():
    scn = walkway_scenario(sensor='camera', cam_hfov_deg=87, cam_vfov_deg=58, cam_height=0.5)
    world = sample_episodes(scn, episode_seeds(22, 50))
    state = perceive(scn, world)
    hidden = state['hidden0']
    assert hidden.any()
    ph = state['phantom_p0'][hidden]
    on_walkway = np.abs(ph[:, 1]) < 1e-9
    assert on_walkway.any()
    # Camera depth limit: the phantom sits about 5 m ahead in the walkway.
    gap = ph[on_walkway, 0] - state['robot_state0'][hidden][on_walkway, 0]
    assert np.all((gap > 4.5) & (gap < 5.5))
    pred = ConstantVelocityPhantom(scn).predict(state)
    assert (pred[hidden][on_walkway, -1, 0] < ph[on_walkway, 0]).all()


def test_corner_pass_logged_events_are_subsets():
    from sci1.corner_pass import CAMERA_CONFIGS, CornerScenario, simulate, summarise
    scn = CornerScenario(cameras=CAMERA_CONFIGS['front_87_h0.5'], steps=120)
    assert abs(scn.passing_gap() - 0.21) < 1e-9
    out = simulate(scn, 'go', 300, seed=3)
    # Missing frames can only remove events from the onboard log.
    for event in ('contact', 'near', 'proxy'):
        assert not (out[event + '_logged'] & ~out[event]).any()
    assert np.all(out['gap_logged'] >= out['gap_true'] - 1e-12)
    # A contact is always a near-contact.
    assert not (out['contact'] & ~out['near']).any()
    row = summarise(out)
    assert 0.0 <= row['miss_contact'] <= 1.0


def test_corner_pass_v7_events_and_perception():
    from sci1.corner_pass import CAMERA_CONFIGS, CornerScenario, simulate
    base = CornerScenario(cameras=CAMERA_CONFIGS['front_87_h0.5'], steps=120)
    out = simulate(base, 'slow', 300, seed=5)
    for event in ('contact_mv', 'near_moving', 'late'):
        assert not (out[event + '_logged'] & ~out[event]).any()
    # A moving contact is a moving close call; a never-recognised encounter is late.
    assert not (out['contact_mv'] & ~out['near_moving']).any()
    assert not (out['never_recognised'] & ~out['late']).any()
    # Perception options left at their defaults must not change the rollout.
    same = simulate(CornerScenario(cameras=base.cameras, steps=120, recog_latency=0.0,
                                   confirm_frames=1, turn_blur=0.0), 'slow', 300, seed=5)
    for key in ('near_moving', 'late', 'never_recognised'):
        assert np.array_equal(out[key], same[key])
    # Stricter recognition can only make people harder to see.
    strict = simulate(CornerScenario(cameras=base.cameras, steps=120, confirm_frames=3,
                                     cam_area_lo=0.4, cam_area_hi=0.8), 'slow', 300, seed=5)
    assert strict['never_recognised'].mean() >= out['never_recognised'].mean()
    lagged = simulate(CornerScenario(cameras=base.cameras, steps=120, recog_latency=0.2,
                                     extrapolate=True), 'slow', 100, seed=5)
    assert not (lagged['near_moving_logged'] & ~lagged['near_moving']).any()


def test_corner_check_certification_power():
    from sci1.corner_check import k_max, n80, power
    from sci1.release_control_prototype import clopper_pearson_upper
    k = k_max(100, 0.10)
    assert clopper_pearson_upper(k, 100, 0.05) <= 0.10 < clopper_pearson_upper(k + 1, 100, 0.05)
    assert power(0.30, 100, 0.10) < 0.01 < 0.9 < power(0.01, 100, 0.10)
    assert n80(0.20, 0.10) is None
    need = n80(0.03, 0.10)
    assert power(0.03, need, 0.10) >= 0.8 > power(0.03, need - 1, 0.10)


def test_certify_rate_upper_and_allocate():
    from sci1.certify import allocate, naive_upper, rate_upper
    from sci1.release_control_prototype import clopper_pearson_upper
    rng = np.random.default_rng(0)
    n = 400
    action = rng.integers(0, 2, n)
    loss = rng.random(n) < np.where(action == 0, 0.2, 0.02)
    onboard = loss & (rng.random(n) < 0.3)
    ones = np.ones(n)
    # Constant mu and rho = 1: the bound is the plain Clopper-Pearson bound on the mode's samples.
    b = rate_upper(action, ones * 0.5, ones, np.ones(n, bool), loss, 1, 0.05, rng)
    sel = action == 1
    assert b.kept == sel.sum()
    assert b.upper == clopper_pearson_upper(int(loss[sel].sum()), int(sel.sum()), 0.05)
    # The onboard log can only see fewer events, so its bound is never higher.
    assert naive_upper(action, onboard, 1, 0.05).upper <= b.upper
    # Coverage of the thinned bound with partial verification and unequal mu.
    mu = np.where(action == 1, 0.25, 0.75)
    misses = 0
    for _ in range(300):
        a = (rng.random(n) < 0.25).astype(int)
        l = rng.random(n) < np.where(a == 0, 0.2, 0.05)
        v = rng.random(n) < 0.5
        misses += rate_upper(a, np.where(a == 1, 0.25, 0.75), ones * 0.5, v, l, 1, 0.1, rng).upper < 0.05
    assert misses / 300 <= 0.1 + 0.05
    # Allocation: busy corner gets the safe mode, quiet corners stay fast.
    plan, risk = allocate([10.0, 0.1, 0.1], {'go': 0.5, 'slow': 0.05}, {'go': 1.0, 'slow': 2.0}, 1.0)
    assert plan == ['slow', 'go', 'go'] and risk <= 1.0
    assert allocate([100.0], {'go': 0.5, 'slow': 0.05}, {'go': 1.0, 'slow': 2.0}, 1.0)[0] is None


def test_certify_baselines():
    from sci1.certify import decomposed_upper, point_estimate, ppi_upper
    from sci1.release_control_prototype import clopper_pearson_upper
    rng = np.random.default_rng(1)
    loss = rng.random(500) < 0.1
    onboard = loss & (rng.random(500) < 0.5)        # onboard log only misses events
    assert point_estimate(loss) == loss.mean()
    # Decomposition = onboard bound + missed-event bound at delta/2 each.
    up = decomposed_upper(onboard, loss, onboard, 0.05)
    missed = int((loss & ~onboard).sum())
    assert abs(up - (clopper_pearson_upper(int(onboard.sum()), 500, 0.025)
                     + clopper_pearson_upper(missed, 500, 0.025))) < 1e-12
    # PPI with a perfect predictor collapses to the onboard mean plus a CLT margin.
    p = ppi_upper(loss, loss, loss, 0.05)
    assert loss.mean() <= p <= loss.mean() + 0.05
    # All-zero labels: PPI has zero variance and claims rate 0, the exact bound does not.
    zeros = np.zeros(50, bool)
    assert ppi_upper(zeros, zeros, zeros, 0.05) == 0.0
    assert decomposed_upper(zeros, zeros, zeros, 0.05) > 0.05


def test_certify_v7c_baselines():
    from sci1.certify import (active_clt_upper, active_probs, betting_upper, ipw_pseudo,
                              ppi_betting_upper, ppi_pp_upper, ppi_upper, rogan_gladen_upper)
    from sci1.release_control_prototype import clopper_pearson_upper
    rng = np.random.default_rng(2)
    n = 600
    loss = rng.random(n) < 0.1
    onboard = loss & (rng.random(n) < 0.5)
    # Betting bound: valid-looking and close to Clopper-Pearson for Bernoulli data.
    b = betting_upper(loss, 1.0, 0.05, rng)
    cp = clopper_pearson_upper(int(loss.sum()), n, 0.05)
    assert loss.mean() < b < cp + 0.03
    assert betting_upper(np.zeros(0), 1.0, 0.05, rng) == 1.0
    # Betting coverage on rare events (finite sample, no normal approximation).
    miss = sum(betting_upper(rng.random(150) < 0.02, 1.0, 0.1, rng) < 0.02 for _ in range(100))
    assert miss <= 10
    # PPI++ with a useless predictor falls back to the verified mean (lambda = 0).
    noise = rng.random(n) < 0.3
    assert ppi_pp_upper(noise, loss, noise[:n], 0.05) <= ppi_upper(noise, loss, noise[:n], 0.05) + 0.02
    # IPW pseudo-outcome is unbiased and equals L under full verification.
    assert np.array_equal(ipw_pseudo(onboard, np.ones(n, bool), loss, 1.0), loss.astype(float))
    pi = active_probs(onboard, rng.random(n) < 0.3, 0.3)
    assert abs(pi.sum() - 0.3 * n) < 1e-6 and (pi[onboard] == 0).all() and pi.max() <= 1.0
    zs = [ipw_pseudo(onboard, rng.random(n) < pi, loss, np.maximum(pi, 1e-12)).mean()
          for _ in range(400)]
    assert abs(np.mean(zs) - loss.mean()) < 0.01
    assert 0 < active_clt_upper(zs, 0.05) < 1
    assert ppi_betting_upper(onboard, rng.random(n) < 0.5, loss, 0.5, 0.05, rng) > loss.mean()
    # Rogan-Gladen: q = P(f) / Se; no verified close call -> vacuous.
    rg = rogan_gladen_upper(onboard, loss, onboard, 0.05)
    assert rg >= onboard.mean() / 0.5 - 0.05
    assert rogan_gladen_upper(onboard, np.zeros(10, bool), np.zeros(10, bool), 0.05) == 1.0


def test_certify_route_joint_and_route_tests():
    import math
    from sci1.certify_route import (allocate_general, beta_prior, joint_upper,
                                    route_chernoff_upper, single_route_threshold)
    from sci1.release_control_prototype import clopper_pearson_upper
    # Known single-group values: Beta(1,1) prior, 126 zeros -> 6.03%; near-point prior 5% -> 7.23%.
    assert abs(joint_upper([1.0], [0], [126], [(0.0, [(1.0, 1.0)])], 0.05)[0] - 0.0603) < 5e-4
    assert abs(joint_upper([1.0], [0], [126], [(0.0, [(5e5, 9.5e6)])], 0.05)[0] - 0.0723) < 5e-4
    # Proposition 2: all groups zero, atom w0 per group -> U <= log(1/(delta w0^G)) max W/n.
    W, n = np.array([10, 25, 115, 134.]), np.array([36, 72, 126, 126])
    U, _ = joint_upper(W, np.zeros(4), n, [(0.2, [(1, 1)])] * 4, 0.05)
    assert U <= math.log(1 / (0.05 * 0.2 ** 4)) * (W / n).max() + 1e-9
    # Joint region beats per-group Bonferroni on the v8 worked example and covers the truth.
    x = np.array([7, 5, 1, 0])
    pr = beta_prior([.207, .062, .007, .0003])
    Uj, q = joint_upper(W, x, n, pr, 0.05)
    cp = sum(W[i] * clopper_pearson_upper(int(x[i]), int(n[i]), 0.0125) for i in range(4))
    assert Uj < cp and np.all(q >= x / n - 1e-12)
    # Weighted Chernoff route bound: zero events -> log(1/delta) max W/n; close to pooled CP.
    assert abs(route_chernoff_upper(W, np.zeros(4), n, 0.05) - math.log(20) * (W / n).max()) < 1e-6
    assert route_chernoff_upper(W, x, np.array([0, 72, 126, 126]), 0.05) == np.inf
    rng = np.random.default_rng(0)
    qt, nn = np.array([.2, .06, .01, .001]), np.array([50, 100, 400, 450])
    miss = sum(route_chernoff_upper(W, rng.binomial(nn, qt), nn, 0.1) < W @ qt for _ in range(400))
    assert miss <= 40
    # Single-route threshold matches the v8 worked example (360 checks, total exposure 284).
    assert single_route_threshold(360, 284.0, 10.0, 0.05) == 6
    # General allocation respects the budget and prefers slowing high-exposure corners.
    risk = np.array([[5.0, 2.0, 0.5], [1.0, 0.4, 0.1]])
    plan, tot = allocate_general(risk, np.array([4.0, 6.0, 8.0]), 3.0)
    assert tot <= 3.0 and plan[0] > 0


def test_sample_size_design_rule():
    from sci1.certify_route import single_route_threshold
    from sci1.sample_size import first_n, pass_prob, threshold
    # Cached threshold agrees with the direct search.
    for N in (120, 360, 777, 1500):
        assert threshold(N, 284.0, 10.0, 0.05) == single_route_threshold(N, 284.0, 10.0, 0.05)
    # Worked example from the plan: 360 checks, risk 5 -> 55.2 %, risk 8 -> 11.8 %.
    assert abs(pass_prob(360, 5.0, 284.0, 10.0, 0.05) - 0.552) < 0.005
    assert abs(pass_prob(360, 8.0, 284.0, 10.0, 0.05) - 0.118) < 0.005
    # First N reaching 80 % for risk 5 is 549; a riskier route needs more checks.
    assert first_n(5.0, 0.8, 284.0, 10.0, 0.05) == 549
    assert first_n(6.0, 0.8, 284.0, 10.0, 0.05) > 549


def test_corner_pass_swing_path_geometry():
    from dataclasses import replace
    from sci1.corner_pass import CornerScenario, robot_path
    scn = CornerScenario()
    p0, _ = robot_path(scn)
    p1, _ = robot_path(replace(scn, swing=0.1))
    u = scn.half_width - scn.robot_radius - scn.robot_inner_margin
    assert np.allclose(p0.points[0, 1], u) and np.allclose(p1.points[0, 1], u - 0.1)
    assert np.allclose(p1.points[-1, 0], -u)          # still ends on the inner line of the side leg
    corner = np.array([-scn.half_width, scn.half_width])
    for p in (p0, p1):
        pts = np.stack([p.point(s) for s in np.linspace(15, 25, 400)])
        assert np.linalg.norm(pts - corner, axis=1).min() >= scn.robot_radius + scn.robot_inner_margin - 1e-6


def test_corner_pass_collide_stops_overlap():
    from dataclasses import replace
    from sci1.corner_pass import CornerScenario, simulate
    scn = replace(CornerScenario(), attentive_share=0.0, react_range_inattentive=(0.1, 0.2))
    free = simulate(scn, 'go', 400, 3)
    hit = simulate(replace(scn, collide=True), 'go', 400, 3)
    assert free['gap_true'].min() < -0.05
    assert hit['gap_true'].min() > -0.12              # at most one step of overlap
    # without collisions a worker can pass through a stopped robot that then restarts
    # inside them; with collisions those spurious close calls disappear, none are added
    assert not (hit['near_moving'] & ~free['near_moving']).any()


def test_corner_pass_negative_lag_and_close_call_position():
    from dataclasses import replace
    from sci1.corner_pass import CornerScenario, simulate
    o = simulate(replace(CornerScenario(), person_lag=(-4.0, 6.0)), 'go', 300, 5)
    arc = o['near_moving_arc']
    assert np.array_equal(np.isfinite(arc), o['near_moving'])


def test_fov_check_runs_and_vertical_fov_raises_detection():
    from sci1.fov_check import CAMS, check
    narrow = check(CAMS['ring4 87 (v58)'], 'go', 600, 11)
    wide = check(CAMS['ring4 87 v90'], 'go', 600, 11)
    assert 0.0 <= narrow['d'] <= 1.0 and wide['d'] > narrow['d']


def test_region_sweep_decide_perfect_log_matches_verified_and_undercount_misleads():
    import numpy as np
    from sci1.corner_patrol import platform
    from sci1.corner_route import STOP_SECONDS
    from sci1.region_sweep import decide
    from sci1.two_stage import F
    E0 = platform(160, 0.006, 0.8, 7)
    ctype = (np.random.default_rng(8).random(160) >= 0.35).astype(int)
    T = np.array([12.0, 8.0])                       # slow-but-safe, fast-but-risky
    c = 16.0 / (6 + T[0])
    Wsum = E0.sum() * c
    h = np.array([[0.3 * F / Wsum, 3 * F / Wsum]] * 2)
    same = decide(h, h, T, E0, ctype, 3000, 160 * STOP_SECONDS)
    assert same['log_action'] == same['verified_action'] == 0 and same['log_false_cert'] == 0.0
    low = decide(h, 0.25 * h, T, E0, ctype, 3000, 160 * STOP_SECONDS)   # log sees a quarter
    assert low['log_action'] == 1 and low['log_risk'] > F and low['log_false_cert'] > 0.5


def test_phantom_reachability_slows_at_apex_and_recovers_in_side_leg():
    import dataclasses
    import numpy as np
    from sci1.corner_pass import CornerScenario, simulate
    s = CornerScenario(phantom_speed=1.0, person_lag=(1e4, 1e4), steps=900, robot_start=(4.5, 4.5))
    o = simulate(s, 'go', 1, 0, trajectories=True)
    arc, sp = o['arc'][0], o['speed'][0]
    v = lambda a: float(np.interp(a, arc, sp))
    assert v(-2.5) > 0.8 and v(0.0) <= s.phantom_min + 0.02 and v(1.2) > 0.6
    t_go = (simulate(dataclasses.replace(s, phantom_speed=0.0), 'go', 1, 0, trajectories=True)['arc'][0] < 1.0).sum()
    assert (arc < 1.0).sum() > 2 * t_go


def test_decision_pipeline_baselines_run_and_undercounting_log_misleads():
    import numpy as np
    from sci1.corner_pass import CornerScenario
    from sci1.decision_uniform import LABS, Sampler, pipeline
    from sci1.two_stage import Eval2, World2, build_actions, free_seconds
    from sci1.two_stage_select import ZONE16
    acts = [x for x in build_actions() if x[4] == 0]
    T = np.array([free_seconds(x, CornerScenario().robot_accel) for x in acts])
    rng = np.random.default_rng(0)
    nT, nA, P = 2, len(acts), 4000
    h = np.linspace(0.004, 0.0004, nA)[None, :, None] * np.ones((nT, 1, 1))   # fast actions riskier
    y = rng.random((nT, nA, P)) < h
    pool = dict(near=y, near_log=y & (rng.random(y.shape) < 0.4), enc=np.ones_like(y),
                lost=np.zeros(y.shape, np.float32))
    w = World2(acts, T, 7, ZONE16['lag'])
    q = y.mean(-1).reshape(-1)
    ev = Eval2(w, q, np.zeros(nT * nA))
    fb_t, _ = ev.fallback()
    smp = Sampler(pool, rng)
    r = pipeline(w, ev, smp, 1000, list(range(nA)), fb_t, rng, 1000, 1.0, d_cal=0.8, ppi_ratio=2)
    assert set(LABS) <= set(r) and all(isinstance(r[k]['approved'], bool) for k in LABS)
    assert r['d_cal'] == 0.8 and 0.2 < r['d_dev'] < 0.7
    # false logs at a rate comparable to the close-call rate inflate the apparent detection rate
    r2 = pipeline(w, ev, Sampler(pool, rng, false_log=0.001), 1000, list(range(nA)), fb_t, rng, 1000, 1.0, 0.8, 2)
    assert r2['d_dev'] > r['d_dev'] + 0.2


def test_corner_pass_tracked_closing_speed_brakes_earlier_for_fast_workers():
    from dataclasses import replace
    from sci1 import v10
    from sci1.corner_pass import simulate
    # time-window encounters (incl. corridor meets, where the worker is seen from far): the
    # mechanism shows there; inside the +-3 m spatial window it makes no difference
    e = {k: v for k, v in v10.B2W_MAIN.items() if k not in ('hazard', 'closing_tracked', 'meet_window')}
    scn = v10.scenario('front_120_h0.5', 'gz+extrap|ireact2', 'A', **e)
    go = dict(v10.actions())['go']
    fixed = simulate(scn, go, 1500, 123)
    tracked = simulate(replace(scn, closing_tracked=True), go, 1500, 123)
    # assuming a 1.0 m/s approach brakes late for fast oncoming workers; the tracked speed
    # brakes earlier, so clearly fewer close calls (same random draws)
    assert tracked['near'].sum() < 0.9 * fixed['near'].sum()
    assert not (tracked['near'] & ~fixed['near']).sum() > 0.2 * tracked['near'].sum()


def test_v11_conflict_threshold_and_exact_size():
    from scipy.stats import binom
    from sci1.abc_compare import exact_upper
    from sci1.v11_conflict import sc_threshold, _seq_pass
    from sci1.v10_main import seq_thresholds
    from sci1.two_stage import F
    Z = 160.0                      # annual conflicts; budget F per year -> p0 = F / Z
    for n in (50, 100, 150, 300):
        c = sc_threshold(n, Z)
        if c >= 0:
            assert Z * exact_upper(c, n) <= F < Z * exact_upper(c + 1, n)
            # exact size: at the boundary rate the approval probability is <= delta
            assert binom.cdf(c, n, F / Z) <= 0.05 + 1e-12
        c1, c2 = seq_thresholds(n, 2 * n, F / Z, 0.05, 0.025)
        assert _seq_pass(c1, c2, n, F / Z) <= 0.05 + 1e-9
        # power increases as the true rate drops below the boundary
        assert _seq_pass(c1, c2, n, 0.5 * F / Z) >= _seq_pass(c1, c2, n, F / Z)


def test_corner_pass_meet_window_places_worker_at_the_drawn_position():
    import numpy as np
    from sci1 import v10
    from sci1.corner_pass import simulate
    e = {k: v for k, v in v10.B2W_MAIN.items() if k != 'hazard'}
    scn = v10.scenario('front_120_h0.5', 'gz+extrap|ireact2', 'B', **e)
    hw = scn.width / 2
    for act in ('go', 'crawl'):
        o = simulate(scn, dict(v10.actions())[act], 300, 9, trajectories=True)
        s = o['meet_s']
        assert np.all((s >= v10.MEET[0]) & (s <= v10.MEET[1]))
        R, P = o['robot'], o['person']
        k = np.argmax(R[:, :, 0] >= -hw, axis=1)
        pw = P[np.arange(len(R)), k]
        real = np.where(pw[:, 1] > hw, pw[:, 1] - hw, np.where(pw[:, 0] < -hw, pw[:, 0] + hw, 0.0))
        # s is nominal: the worker may be held up (reacting to the robot's nose) or the robot may brake
        # before the mouth; passes where neither happens land exactly
        # (s is measured along the worker's path from the side-leg mouth; compare where he is still
        # up the side leg, s > 0)
        up = s > 0
        assert np.min(np.abs(real[up] - s[up])) < 0.01   # undisturbed passes land exactly
    # exposure: 250 per metre of s and year over the platform
    assert v10.exposure_total('front_120_h0.5', 'gz+extrap|ireact2', v10.B2W_MAIN) == 500.0
