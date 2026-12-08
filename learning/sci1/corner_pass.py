"""
SCI-1 v6 corner-pass study: how often does the onboard camera log miss a
contact (or a proxy event) when robot and worker meet at an L-shaped corner
of a narrow corridor?

Setting (all lengths in metres, placeholders until measured):

- L-shaped corridor of width ``width``. The robot drives along the
  horizontal leg (+x), turns left round the inner corner and continues up
  the vertical leg (+y), keeping to the inner side. A worker walks the other
  way: down the vertical leg, round the corner, along the horizontal leg.
- Sidestep: a worker who reacts steps to the outer wall; the gap between a
  sidestepped worker and the robot is then about 0.2 m (``robot_radius``,
  ``person_radius_side``, ``width``). Attentive workers react when they see
  the robot within ``react_range_attentive``; inattentive ones only very
  close (``react_range_inattentive``).
- Robot: holds the decided speed (go 1.0 / slow 0.5 m/s) under a fixed
  vision-only reactive safety layer: when a tracked person ahead is within
  the stopping distance plus a margin, brake to a stop, and resume after the
  track has been lost for ``resume_after`` seconds.
- Cameras: each is (heading relative to the robot, horizontal FOV, vertical
  FOV, mounting height). Detection follows ``sensors.camera_prob``: visible
  body fraction (line of sight x horizontal FOV) times vertical fraction,
  through the same ramp, at ``rate_hz`` with tracker interpolation.

Events per episode (ground truth vs onboard log):

- contact: outline distance <= 0 at some step;
- proxy: the person is in the robot's path ahead within the current
  stopping distance while the robot is moving and not braking;
- onboard versions: the same, evaluated only at steps the camera log
  covers (positions as detected). Missing a step can only remove events.

Run: PYTHONPATH=learning python -m sci1.corner_pass --n 20000
"""

import argparse
import json
from dataclasses import asdict, dataclass, replace
from typing import Tuple

import numpy as np

from .geometry import line_of_sight
from .sensors import body_points, track_frames

Camera = Tuple[float, float, float, float]   # heading (deg), hfov, vfov, height

CAMERA_CONFIGS = {
    'gazebo_60_h0.11': ((0.0, 60.0, 46.8, 0.11), (180.0, 60.0, 46.8, 0.18)),
    'front_87_h0.5': ((0.0, 87.0, 58.0, 0.5),),
    'front_rear_87_h0.5': ((0.0, 87.0, 58.0, 0.5), (180.0, 87.0, 58.0, 0.5)),
    'front_120_h0.5': ((0.0, 120.0, 90.0, 0.5),),
    'ring4_87_h0.5': tuple((h, 87.0, 58.0, 0.5) for h in (0.0, 90.0, 180.0, 270.0)),
    'ring4_87_h1.0': tuple((h, 87.0, 58.0, 1.0) for h in (0.0, 90.0, 180.0, 270.0)),
    # front camera plus two cameras on the front corners looking diagonally out (corner peek)
    'front120_diag87_h0.5': ((0.0, 120.0, 90.0, 0.5), (60.0, 87.0, 58.0, 0.5), (-60.0, 87.0, 58.0, 0.5)),
    'diag2_120_h0.5': ((45.0, 120.0, 90.0, 0.5), (-45.0, 120.0, 90.0, 0.5)),
    'front120_diag120_h0.5': ((0.0, 120.0, 90.0, 0.5), (60.0, 120.0, 90.0, 0.5), (-60.0, 120.0, 90.0, 0.5)),
}

ACTION_SPEEDS = {'go': 1.0, 'medium': 0.7, 'slow': 0.5, 'crawl': 0.3, 'creep': 0.1}


@dataclass(frozen=True)
class CornerScenario:
    dt: float = 0.05
    steps: int = 200                     # 10 s
    width: float = 1.0
    robot_radius: float = 0.22
    robot_inner_margin: float = 0.05     # robot edge to inner wall
    # Rectangular body (robot_length > 0): length x width centred on the path point, replacing
    # the disc of robot_radius in every gap, path and safety-layer computation; cam_forward
    # moves the cameras this far ahead of the centre (front-mounted). 0 keeps the disc model.
    robot_length: float = 0.0
    robot_width: float = 0.0
    cam_forward: float = 0.0
    # Robot path offset from the corridor centreline towards the inner wall (nan: hug the inner
    # wall, robot edge robot_inner_margin from it; 0: drive on the centreline).
    path_offset: float = float('nan')
    # Worker yields (0 = off): a reacting worker with the moving robot ahead within this outline
    # gap stops (at the side) and lets it pass; if the robot has stopped he walks on past it.
    worker_wait_gap: float = 0.0
    turn_radius: float = 0.25
    robot_start: Tuple[float, float] = (2.0, 4.0)    # distance before the turn
    person_start: Tuple[float, float] = (0.5, 5.0)   # distance up the side leg
    person_radius_walk: float = 0.25
    person_radius_side: float = 0.15
    person_height: float = 1.7
    person_speed_median: float = 1.0
    person_speed_sigma: float = 0.3
    person_speed_max: float = 1.8
    person_speed_min: float = 0.3        # 0 with person_speed_median 0: a worker standing still
    person_lateral: float = 0.1          # initial offset spread around the centreline
    person_lag: Tuple[float, float] = (0.0, 0.0)   # extra arrival delay of the worker, s
    # spatial encounter model: if set, the worker's position s (m from the corner mouth along his
    # path, > 0 still up the side leg, < 0 already out in the robot's leg) at the moment the robot's
    # centre would reach the mouth undisturbed is drawn uniform in this window (overrides
    # person_start / person_lag). With Poisson walkers this is action independent.
    meet_window: Tuple[float, float] = (float('nan'), float('nan'))
    # (a negative lower bound lets the worker arrive before the nominal start, so a
    # fixed window independent of the robot's action gives per-pass Poisson arrivals)
    swing: float = 0.0                   # swing-wide turn: approach this far from the inner side, m
    collide: bool = False                # on contact (gap <= 0) robot and worker both stop
    collide_resume: float = 0.0          # > 0: after contact both stay stopped this long, then resume
    # (the worker steps aside and walks on, the robot's safety layer decides when it moves); 0 = stop for good
    init_at_pos: bool = False            # speed schedules: start at the cap of the start position
    # (the robot has already slowed down for the corner before it enters the window)
    # Worst-case visible-distance speed limit (phantom agent, policy-side baseline): when
    # > 0, a hidden worker is assumed at the nearest occluded point of the side leg next to
    # the inner wall, walking towards the robot at this speed; the speed cap is the largest
    # v at which the robot can stop (reaction phantom_react s, brake_decel) before the gap
    # to that phantom falls below near_gap. 0 disables it.
    phantom_speed: float = 0.0
    phantom_react: float = 0.4           # detection (frame + confirmation) and reaction, s
    phantom_min: float = 0.05            # creep floor: without it the cap reaches 0 just before the apex
    attentive_share: float = 0.5
    react_range_attentive: float = 3.0
    react_range_inattentive: Tuple[float, float] = (0.6, 1.2)
    react_delay: float = 0.3
    # per-worker reaction delay ~ U(lo, hi) when set (overrides react_delay); nan = off
    react_delay_range: Tuple[float, float] = (float('nan'), float('nan'))
    # long lower tail: a share f of inattentive workers notice m times later (react_tail = (f, m))
    react_tail: Tuple[float, float] = (0.0, 1.0)
    sidestep_speed: float = 0.6
    react_speed_factor: float = 0.5
    robot_accel: float = 0.5
    brake_decel: float = 1.5
    stop_margin: float = 0.3
    closing_speed: float = 1.0           # assumed walking speed towards the robot
    closing_tracked: bool = False        # use the tracked approach speed (>= closing_speed, <= 3 m/s) instead
    path_margin: float = 0.1             # lateral margin of the swept path check
    near_gap: float = 0.10               # alternative proxy: gap below this
    track_memory: float = 0.5
    resume_after: float = 1.0
    # Resume guard (0 = off): do not resume while the last tracked position was within this gap
    # of the robot outline (the worker may still stand next to the nose, out of view), until
    # resume_guard_timeout s after the last detection.
    resume_guard: float = 0.0
    resume_guard_timeout: float = 3.0
    person_decel: float = 1.5            # worker speed change limit, m/s^2
    rate_hz: float = 5.0
    cameras: Tuple[Camera, ...] = CAMERA_CONFIGS['front_87_h0.5']
    cam_max_range: float = 5.0
    cam_area_lo: float = 0.25
    cam_area_hi: float = 0.55
    # Optional per-camera ramps ((hfov, lo, hi), ...), e.g. measured in Gazebo;
    # cameras whose hfov is not listed use cam_area_lo / cam_area_hi.
    cam_ramps: Tuple[Tuple[float, float, float], ...] = ()
    sensor_range: float = 12.0
    # Perception imperfections (defaults reproduce the ideal detector):
    recog_latency: float = 0.0           # s from image to usable detection
    confirm_frames: int = 1              # consecutive hits before a track is confirmed
    turn_blur: float = 0.0               # detection prob x (1 - turn_blur * min(1, omega / 2))
    extrapolate: bool = False            # safety layer predicts the track forward at its velocity

    @property
    def half_width(self):
        return self.width / 2

    @property
    def robot_half_lat(self):
        """Robot extent to the side of its centre."""
        return self.robot_width / 2 if self.robot_length > 0 else self.robot_radius

    @property
    def robot_front(self):
        """Robot extent ahead of its centre."""
        return self.robot_length / 2 if self.robot_length > 0 else self.robot_radius

    @property
    def occluders(self):
        hw = self.half_width
        return (((-30.0, -hw), (hw, 30.0)),      # inner corner block
                ((-30.0, 30.0), (-30.0, -hw)),   # outer wall of the horizontal leg
                ((hw, 30.0), (-hw, 30.0)))       # outer wall of the vertical leg

    @property
    def side_offset(self):
        """Lateral offset of a sidestepped worker (towards the outer wall)."""
        return self.half_width - self.person_radius_side

    def passing_gap(self):
        """Gap between the robot and a sidestepped worker on a straight leg."""
        robot_u = self.half_width - self.robot_half_lat - self.robot_inner_margin
        return self.side_offset - self.person_radius_side + robot_u - self.robot_half_lat


class Polyline:
    """Arc-length parametrised polyline with tangents and left normals."""

    def __init__(self, points):
        self.points = np.asarray(points, float)
        seg = np.diff(self.points, axis=0)
        self.lengths = np.linalg.norm(seg, axis=1)
        self.dirs = seg / self.lengths[:, None]
        self.cum = np.concatenate([[0.0], np.cumsum(self.lengths)])

    def _idx(self, s):
        return np.clip(np.searchsorted(self.cum, s, side='right') - 1, 0, len(self.dirs) - 1)

    def point(self, s, offset=0.0):
        s = np.asarray(s, float)
        i = self._idx(s)
        tangent = self.dirs[i]
        normal = np.stack([-tangent[..., 1], tangent[..., 0]], -1)
        base = self.points[i] + tangent * (s - self.cum[i])[..., None]
        return base + np.asarray(offset, float)[..., None] * normal

    def tangent(self, s):
        return self.dirs[self._idx(np.asarray(s, float))]


def robot_path(scn, lead=20.0, arc_segments=12):
    """Inner-side path; arc length 0 is the start of the turn.

    With ``swing`` > 0 the robot approaches ``swing`` metres further from the inner
    wall and turns on a wider arc (radius turn_radius + swing) that ends on the same
    inner-side line of the vertical leg, so it sees into the side leg earlier.
    """
    u = scn.half_width - scn.robot_half_lat - scn.robot_inner_margin
    if not np.isnan(scn.path_offset):
        u = float(scn.path_offset)
    s = float(np.clip(scn.swing, 0.0, 2 * u))
    r = scn.turn_radius + s
    centre = np.array([-u - r, u - s + r])
    angles = np.linspace(-np.pi / 2, 0.0, arc_segments + 1)
    arc = centre + r * np.stack([np.cos(angles), np.sin(angles)], -1)
    pts = np.vstack([[arc[0, 0] - lead, u - s], arc, [-u, arc[-1, 1] + lead]])
    return Polyline(pts), lead


def person_path(lead=20.0):
    """Centreline from far up the vertical leg to far down the horizontal leg.

    Positive offset along the left normal points to the outer walls on both legs.
    Arc length ``lead`` is the corner.
    """
    return Polyline([[0.0, lead], [0.0, 0.0], [-lead, 0.0]]), lead


def outline_gap(scn, robot_p, heading, person_p, rad):
    """Gap between the robot outline (disc or rectangle) and a worker disc of radius ``rad``."""
    rel = np.asarray(person_p, float) - np.asarray(robot_p, float)
    if scn.robot_length <= 0:
        return np.linalg.norm(rel, axis=-1) - scn.robot_radius - rad
    c, s = np.cos(heading), np.sin(heading)
    along = rel[..., 0] * c + rel[..., 1] * s
    across = -rel[..., 0] * s + rel[..., 1] * c
    dx = np.maximum(np.abs(along) - scn.robot_length / 2, 0.0)
    dy = np.maximum(np.abs(across) - scn.robot_width / 2, 0.0)
    return np.hypot(dx, dy) - rad


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def cam_mount(scn, cam_heading):
    """Camera position in the body frame (forward, left): on the outline of a rectangular body
    in the camera's direction, else cam_forward ahead of the centre."""
    if scn.robot_length > 0:
        a = np.deg2rad(cam_heading)
        c, s = np.cos(a), np.sin(a)
        if abs(c) > 1e-6 and abs(s) > 1e-6:     # diagonal camera: on the body corner
            return np.array([np.sign(c) * scn.robot_length / 2, np.sign(s) * scn.robot_width / 2])
        return np.array([scn.robot_length / 2 * c, scn.robot_width / 2 * s])
    return np.array([scn.cam_forward, 0.0])


def camera_prob(scn, robot_p, heading, person_p, half_width, omega=None):
    """Per-frame detection probability for the configured camera set (robot_p: body centre)."""
    centre = np.asarray(person_p, float)[:, None, :]
    fwd = np.stack([np.cos(heading), np.sin(heading)], -1)
    left = np.stack([-fwd[:, 1], fwd[:, 0]], -1)
    ramps = {float(h): (lo, hi) for h, lo, hi in scn.cam_ramps}
    prob = np.zeros(len(robot_p))
    for cam_heading, hfov, vfov, height in scn.cameras:
        m = cam_mount(scn, cam_heading)
        cpos = robot_p + m[0] * fwd + m[1] * left if m.any() else robot_p
        pts = body_points(cpos, person_p, 1.0)
        # Scale the unit body span to each episode's current half width.
        pts = centre + (pts - centre) * half_width[:, None, None]
        seen = line_of_sight(cpos[:, None, :], pts, scn.occluders, scn.sensor_range)
        rel = pts - cpos[:, None, :]
        dist_pts = np.linalg.norm(rel, axis=-1)
        bearing = np.arctan2(rel[..., 1], rel[..., 0])
        dist = np.linalg.norm(person_p - cpos, axis=-1)
        in_fov = np.abs(_wrap(bearing - heading[:, None] - np.deg2rad(cam_heading))) \
            <= np.deg2rad(hfov) / 2
        f_h = (seen & in_fov & (dist_pts <= scn.cam_max_range)).mean(-1)
        reach = dist * np.tan(np.deg2rad(vfov) / 2)
        top = np.minimum(scn.person_height, height + reach)
        bottom = np.maximum(0.0, height - reach)
        f_v = np.clip(top - bottom, 0.0, None) / scn.person_height
        lo, hi = ramps.get(float(hfov), (scn.cam_area_lo, scn.cam_area_hi))
        prob = np.maximum(prob, np.clip((f_h * f_v - lo) / (hi - lo), 0.0, 1.0))
    if omega is not None and scn.turn_blur:
        prob = prob * (1.0 - scn.turn_blur * np.minimum(1.0, np.abs(omega) / 2.0))
    return prob


def _phantom_points(scn, step=0.2):
    """Candidate positions of a hidden worker: the corner box and the side leg up to camera range."""
    hw, r = scn.half_width, scn.person_radius_walk
    xs = np.linspace(-hw + r, hw - r, 3)
    ys = np.arange(-hw + r, hw + scn.cam_max_range + 1e-9, step)
    return np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)


class Phantom:
    """Worst-case hidden worker by reachability (policy-side baseline, see phantom_speed).

    A grid over the corner box and the side leg holds, per episode, the set U of points where
    a worker could be without the robot having seen him: points never observed, and points
    reachable from U at phantom_speed since they were last observed. A point is observed when
    it is in front of a camera (horizontal FOV), not blocked by the inner corner and within
    camera range. The far end of the leg (beyond camera range) always feeds U. The speed cap
    is the largest speed at which the robot, after phantom_react s, brakes to a stop before
    the gap to the nearest point of U (closing at phantom_speed) falls below near_gap.
    """

    def __init__(self, scn, n, frame_dt):
        self.scn = scn
        self.q = _phantom_points(scn)
        D = np.linalg.norm(self.q[:, None] - self.q[None], axis=-1)
        reach = max(scn.phantom_speed * frame_dt, 1e-6)
        k = int((D <= reach + 1e-9).sum(1).max())
        self.nbr = np.argsort(D, axis=1)[:, :k]
        self.nbr = np.where(np.take_along_axis(D, self.nbr, 1) <= reach + 1e-9, self.nbr, np.arange(len(self.q))[:, None])
        self.source = self.q[:, 1] >= self.q[:, 1].max() - 1e-9
        self.U = None

    def observed(self, rp, heading):
        scn = self.scn
        rel = self.q[None] - rp[:, None]
        brg = _wrap(np.arctan2(rel[..., 1], rel[..., 0]) - heading[:, None])
        los = line_of_sight(np.broadcast_to(rp[:, None], rel.shape), np.broadcast_to(self.q[None], rel.shape),
                            scn.occluders[:1], scn.cam_max_range)
        seen = np.zeros(los.shape, bool)
        for cam_heading, hfov, _, _ in scn.cameras:
            seen |= los & (np.abs(_wrap(brg - np.radians(cam_heading))) <= np.radians(hfov) / 2)
        return seen, np.linalg.norm(rel, axis=-1)

    def cap(self, rp, heading, cam_p=None):
        scn = self.scn
        seen, _ = self.observed(rp if cam_p is None else cam_p, heading)
        dist = np.linalg.norm(self.q[None] - rp[:, None], axis=-1)
        if self.U is None:
            self.U = ~seen
        else:
            self.U = (self.U[:, self.nbr].any(-1) | self.source[None]) & ~seen
        d = np.where(self.U, dist, np.inf).min(1) - scn.robot_front - scn.person_radius_walk - scn.near_gap
        a, vh, tr = scn.brake_decel, scn.phantom_speed, scn.phantom_react
        b = tr + vh / a
        c = np.maximum(np.minimum(d, 1e3) - vh * tr, 0.0)
        return np.maximum(a * (-b + np.sqrt(b * b + 2 * c / a)), scn.phantom_min)


def in_path_ahead(robot_p, heading, person_p, reach, lateral):
    """Person centre inside the robot's straight swept path within ``reach``."""
    rel = person_p - robot_p
    fwd = np.stack([np.cos(heading), np.sin(heading)], -1)
    along = (rel * fwd).sum(-1)
    across = np.abs(rel[:, 0] * fwd[:, 1] - rel[:, 1] * fwd[:, 0])
    return (along > 0) & (along <= reach) & (across <= lateral)


def mouth_arc(scn, rpath, r_lead):
    """Robot arc length (from the turn start) at which its centre crosses the corner mouth x = -hw."""
    grid = np.linspace(-5.0, 5.0, 4001)
    x = rpath.point(r_lead + grid)[:, 0]
    return float(grid[np.argmax(x >= -scn.half_width)])


def _mouth_time(scn, rpath, r_lead, r_s, cap1, cap2, switch, pause, sched):
    """Time for the undisturbed robot (no braking) to bring its centre to the corner mouth."""
    # (conditional schedules: the primary schedule's time; both agree before the decision point)
    xm = mouth_arc(scn, rpath, r_lead)
    dt = scn.dt
    x = r_s - r_lead
    if sched is not None:
        v = sched[1][np.searchsorted(sched[0], x, side='right')].astype(float) if scn.init_at_pos \
            else np.full(len(x), sched[1][0])
    else:
        v = np.full(len(x), cap1, float)
    t_cross = np.full(len(x), np.inf)
    t_r = np.full(len(x), np.nan)
    for k in range(20000):
        t = k * dt
        t_r = np.where(np.isnan(t_r) & (x >= xm), t, t_r)
        if not np.isnan(t_r).any():
            break
        if sched is not None:
            target = sched[1][np.searchsorted(sched[0], x, side='right')]
        else:
            past = x >= switch
            if pause > 0:
                t_cross = np.where(past & np.isinf(t_cross), t, t_cross)
                target = np.where(past, np.where(t < t_cross + pause, 0.0, cap2), cap1)
            else:
                target = np.where(past, cap2, cap1)
        dv = scn.robot_accel * dt
        v = v + np.clip(target - v, -dv, dv)
        x = x + v * dt
    return t_r


def simulate(scn, action, n, seed, trajectories=False):
    """Roll out ``n`` corner encounters; returns per-episode arrays."""
    rng = np.random.default_rng(seed)
    rpath, r_lead = robot_path(scn)
    ppath, p_lead = person_path()
    dt, steps = scn.dt, scn.steps
    period = max(1, int(round(1.0 / (scn.rate_hz * dt))))
    # action: a mode name (one speed cap for the whole pass), or a two-stage tuple
    # (entry mode, exit mode, switch) where the cap changes once the robot's arc length
    # passes ``switch`` metres relative to the start of the turn.
    # (entry, exit, switch, pause): additionally stop for ``pause`` seconds at the
    # switch point (pause-and-look) before continuing at the exit cap.
    pause = 0.0
    sched = alt = None
    decide_at, rule = np.inf, None
    use_alt = np.zeros(n, bool)
    decided = np.zeros(n, bool)

    def _bp(b):
        b = sorted(b)
        return np.array([x[0] for x in b[1:]]), np.array([float(x[1]) for x in b])
    if isinstance(action, dict):
        # speed schedule: {'sched': ((pos_0, cap_0), (pos_1, cap_1), ...)}; the cap is cap_i once
        # the robot's arc length relative to the turn start passes pos_i (pos_0 = -inf).
        # Optional per-pass choice: {'alt': schedule, 'decide_at': pos, 'rule': ...}: when the robot
        # passes decide_at it keeps 'sched' or switches to 'alt' for the rest of the pass;
        # rule ('det', mem): alt if the worker was detected within the last mem seconds;
        # rule ('rand', p_fast): alt with probability 1 - p_fast (own random stream, so the
        # episode draws are the same as without it). Both schedules must agree before decide_at.
        sched = _bp(action['sched'])
        cap1 = cap2 = sched[1][0]
        switch = np.inf
        if 'alt' in action:
            alt, decide_at, rule = _bp(action['alt']), action['decide_at'], action['rule']
            alt_u = np.random.default_rng(seed + 104729).uniform(size=n)
    elif isinstance(action, str):
        cap1 = cap2 = ACTION_SPEEDS[action]
        switch = np.inf
    else:
        a1, a2, switch = action[:3]
        pause = action[3] if len(action) > 3 else 0.0
        cap1, cap2 = ACTION_SPEEDS[a1], ACTION_SPEEDS[a2]
    target = cap1
    t_cross = np.full(n, np.inf)

    r_s = r_lead - rng.uniform(*scn.robot_start, n)
    p_s = p_lead - rng.uniform(*scn.person_start, n)
    p_pref = np.clip(scn.person_speed_median * np.exp(scn.person_speed_sigma
                                                      * rng.standard_normal(n)),
                     scn.person_speed_min, scn.person_speed_max)
    attentive = rng.uniform(size=n) < scn.attentive_share
    react_range = np.where(attentive, scn.react_range_attentive,
                           rng.uniform(*scn.react_range_inattentive, n))
    if scn.react_tail[0] > 0:                     # extra draws only when enabled (keeps old streams)
        late_w = ~attentive & (rng.uniform(size=n) < scn.react_tail[0])
        react_range = np.where(late_w, react_range * scn.react_tail[1], react_range)
    if not np.isnan(scn.react_delay_range[0]):
        delay_w = rng.uniform(*scn.react_delay_range, n)
    else:
        delay_w = scn.react_delay
    offset = rng.uniform(-scn.person_lateral, scn.person_lateral, n)
    det_u = rng.uniform(size=(n, steps + 1))
    meet_s = np.full(n, np.nan)
    if not np.isnan(scn.meet_window[0]):
        meet_s = rng.uniform(*scn.meet_window, n)
        t_r = _mouth_time(scn, rpath, r_lead, r_s, cap1, cap2, switch, pause, sched)
        p_s = (p_lead - scn.half_width) - meet_s - p_pref * t_r
        lag_s = t_r
    elif scn.person_lag != (0.0, 0.0):
        # Worker arrives later by a random lag (starts further up the side leg), so
        # slower passes also meet workers who appear during the later part of the pass.
        lag_s = rng.uniform(*scn.person_lag, n)
        p_s = p_s - lag_s * p_pref
    else:
        lag_s = np.zeros(n)

    v = np.full(n, target, float)
    if sched is not None and scn.init_at_pos:
        v = sched[1][np.searchsorted(sched[0], r_s - r_lead, side='right')].astype(float)
    p_v = p_pref.copy()
    react_at = np.full(n, np.inf)
    braking = np.zeros(n, bool)
    collided = np.zeros(n, bool)
    coll_t = np.full(n, np.inf)                    # time of first contact (collide_resume)
    last_det = np.full(n, -np.inf)
    track_pos = np.full((n, 2), np.nan)
    track_t = np.full(n, -np.inf)                  # image time of track_pos
    track_vel = np.zeros((n, 2))

    robot = np.zeros((n, steps + 1, 2))
    person = np.zeros((n, steps + 1, 2))
    heading = np.zeros((n, steps + 1))
    p_rad = np.zeros((n, steps + 1))
    speed = np.zeros((n, steps + 1))
    arc_pos = np.zeros((n, steps + 1))             # robot arc length relative to the turn start
    cap = np.zeros((n, steps + 1))                 # commanded speed cap per step
    brake_log = np.zeros((n, steps + 1), bool)
    det_frames = np.zeros((n, steps + 1), bool)    # confirmed images, at image time
    eff_frames = np.zeros((n, steps + 1), bool)    # same, at the time they become usable
    lag = int(round(scn.recog_latency / dt))
    pending = {}                                   # usable step -> (detections, positions)
    streak = np.zeros(n, int)
    confirmed = np.zeros(n, bool)
    last_raw = np.full(n, -np.inf)
    n_arc = len(rpath.dirs) - 2
    phantom = Phantom(scn, n, period * dt) if scn.phantom_speed > 0 else None

    for k in range(steps + 1):
        t = k * dt
        rp = rpath.point(r_s)
        tan = rpath.tangent(r_s)
        hdg = np.arctan2(tan[:, 1], tan[:, 0])
        cp = rp + (scn.robot_front if scn.robot_length > 0 else scn.cam_forward) * tan
        pp = ppath.point(p_s, offset)
        prog = np.clip(offset / scn.side_offset, 0.0, 1.0)
        rad = scn.person_radius_walk + (scn.person_radius_side - scn.person_radius_walk) * prog
        robot[:, k], person[:, k], heading[:, k], p_rad[:, k], speed[:, k] = rp, pp, hdg, rad, v
        arc_pos[:, k] = r_s - r_lead
        if scn.collide:
            touch = outline_gap(scn, rp, hdg, pp, rad) <= 0.0
            if scn.collide_resume > 0:
                coll_t = np.where(touch & np.isinf(coll_t), t, coll_t)
                collided = (t >= coll_t) & (t < coll_t + scn.collide_resume)
                react_at = np.where(t >= coll_t + scn.collide_resume, np.minimum(react_at, t), react_at)
            else:
                collided |= touch

        # Camera frame and track.
        if k % period == 0:
            seg = rpath._idx(r_s)
            omega = np.where((seg >= 1) & (seg <= n_arc), v / scn.turn_radius, 0.0)
            raw = det_u[:, k] < camera_prob(scn, rp, hdg, pp, rad, omega)
            confirmed &= (t - last_raw) <= scn.track_memory
            streak = np.where(raw, streak + 1, 0)
            last_raw = np.where(raw, t, last_raw)
            confirmed |= streak >= scn.confirm_frames
            ok = raw & confirmed
            det_frames[:, k] = ok
            pending[k + lag] = (ok, pp.copy(), t)
        if k in pending:
            ok, pos, img_t = pending.pop(k)
            # Finite-difference velocity from consecutive detections of a live track.
            live = ok & ((t - last_det) <= scn.track_memory) & np.isfinite(track_t)
            vel = (pos - np.nan_to_num(track_pos)) / np.maximum(img_t - track_t, dt)[:, None]
            spd = np.linalg.norm(vel, axis=-1, keepdims=True)
            vel = vel * np.minimum(1.0, 2.0 / np.maximum(spd, 1e-9))
            track_vel = np.where(live[:, None], vel, np.where(ok[:, None], 0.0, track_vel))
            track_t = np.where(ok, img_t, track_t)
            eff_frames[:, k] = ok
            last_det = np.where(ok, t, last_det)
            track_pos = np.where(ok[:, None], pos, track_pos)
        active = (t - last_det) <= scn.track_memory

        # Reactive safety layer (vision only): brake when the tracked person is
        # in the swept path within stopping distance + closing allowance + margin.
        t_stop = v / scn.brake_decel
        closing = scn.closing_speed
        if scn.closing_tracked:
            # radial approach speed of the live track towards the robot, from the tracker velocity
            rel = rp - np.where(np.isnan(track_pos), rp + 1e6, track_pos)
            u = rel / np.maximum(np.linalg.norm(rel, axis=-1, keepdims=True), 1e-9)
            radial = np.where(active, (track_vel * u).sum(-1), 0.0)
            closing = np.clip(radial, scn.closing_speed, 3.0)
        trig_reach = (v ** 2 / (2 * scn.brake_decel) + closing * t_stop
                      + scn.stop_margin + scn.robot_front + scn.person_radius_walk)
        tp = track_pos
        if scn.extrapolate:
            tp = tp + track_vel * np.where(np.isfinite(track_t), np.clip(t - track_t, 0.0, None), 0.0)[:, None]
        tp = np.where(np.isnan(tp), 1e6, tp)
        trigger = active & in_path_ahead(rp, hdg, tp, trig_reach,
                                         scn.robot_half_lat + rad + scn.path_margin)
        braking = braking | trigger
        resume = braking & ~active & ((t - last_det) >= scn.resume_after)
        if scn.resume_guard > 0:
            last_gap = outline_gap(scn, rp, hdg, np.where(np.isnan(track_pos), 1e6, track_pos), rad)
            resume &= ~((last_gap <= scn.resume_guard) & ((t - last_det) < scn.resume_guard_timeout))
        braking = braking & ~resume
        brake_log[:, k] = braking
        if k == steps:
            break
        past = r_s - r_lead >= switch
        if pause > 0:
            t_cross = np.where(past & np.isinf(t_cross), t, t_cross)
            target = np.where(past, np.where(t < t_cross + pause, 0.0, cap2), cap1)
        else:
            target = np.where(past, cap2, cap1)
        if sched is not None:
            x_ = r_s - r_lead
            if alt is not None:
                now = ~decided & (x_ >= decide_at)
                if rule[0] == 'det':
                    pick_alt = (t - last_det) <= rule[1]
                else:
                    pick_alt = alt_u >= rule[1]
                use_alt = np.where(now, pick_alt, use_alt)
                decided |= now
                target = np.where(use_alt, alt[1][np.searchsorted(alt[0], x_, side='right')],
                                  sched[1][np.searchsorted(sched[0], x_, side='right')])
            else:
                target = sched[1][np.searchsorted(sched[0], x_, side='right')]
        if scn.phantom_speed > 0:
            if k % period == 0:                    # re-plan at the camera rate
                ph_cap = phantom.cap(rp, hdg, cp)
            target = np.minimum(target, ph_cap)
        cap[:, k] = target
        dv_up = scn.robot_accel * dt
        v = np.where(braking, np.maximum(v - scn.brake_decel * dt, 0.0),
                     v + np.clip(target - v, -dv_up, dv_up))
        if scn.collide:
            v = np.where(collided, 0.0, v)
        r_s = r_s + v * dt

        # Worker reaction: sees the robot (line of sight, centre to centre) within range.
        dist = np.linalg.norm(pp - rp, axis=-1)
        sees = line_of_sight(pp, rp, scn.occluders, scn.sensor_range) & (dist <= react_range)
        if scn.robot_length > 0:
            # a long body: the nose comes round the corner well before the centre; reaction
            # distance to the nearest point of the outline
            nose = rp + scn.robot_front * tan
            d_out = outline_gap(scn, rp, hdg, pp, 0.0)
            los = line_of_sight(pp, rp, scn.occluders, scn.sensor_range) | \
                line_of_sight(pp, nose, scn.occluders, scn.sensor_range)
            sees = los & (d_out <= react_range)
        react_at = np.where(np.isinf(react_at) & sees, t + delay_w, react_at)
        reacting = t >= react_at
        offset = np.where(reacting, np.minimum(offset + scn.sidestep_speed * dt, scn.side_offset),
                          offset)
        p_goal = np.where(reacting, scn.react_speed_factor * p_pref, p_pref)
        if scn.worker_wait_gap > 0:
            # Yield: a reacting worker with the robot ahead within wait_gap stops, steps aside and
            # walks on only once the robot stands still and his side lane past it leaves more than
            # near_gap (+5 cm); otherwise he waits (a stand-off costs time, not a close call).
            ahead = ((rp - pp) * ppath.tangent(p_s)).sum(-1) > 0
            stop_d = p_v ** 2 / (2 * scn.person_decel)      # yield in time to stop short of wait_gap
            close = reacting & ahead & (outline_gap(scn, rp, hdg, pp, rad) < scn.worker_wait_gap + stop_d)
            lane = np.stack([ppath.point(p_s + dd, np.full(n, scn.side_offset)) for dd in (0.0, 0.4, 0.8, 1.2, 1.6, 2.0)])
            lane_gap = np.min([outline_gap(scn, rp, hdg, q, scn.person_radius_side) for q in lane], axis=0)
            can_pass = (v <= 0.05) & (offset >= scn.side_offset - 0.02) & (lane_gap > scn.near_gap + 0.05)
            p_goal = np.where(close & ~can_pass, 0.0, p_goal)
        p_v = p_v + np.clip(p_goal - p_v, -scn.person_decel * dt, 1.5 * dt)
        if scn.collide:
            p_v = np.where(collided, 0.0, p_v)
        p_s = p_s + p_v * dt

    logged = track_frames(det_frames, period)
    gap = outline_gap(scn, robot, heading, person, p_rad)
    reach = speed ** 2 / (2 * scn.brake_decel) + scn.robot_front
    lateral = scn.robot_half_lat + p_rad
    proxy_step = np.zeros_like(gap, bool)
    for k in range(steps + 1):
        proxy_step[:, k] = in_path_ahead(robot[:, k], heading[:, k], person[:, k],
                                         reach[:, k], lateral[:, k])
    proxy_step &= (speed > 0.1) & ~brake_log

    contact_step = gap <= 0.0
    near_step = gap <= scn.near_gap
    moving = speed > 0.05
    # Late detection: the first logged frame of the person comes after the
    # closest approach, or when the gap is already below what the robot needs
    # to stop at its current speed (braking + closing allowance + margin).
    # Never-logged encounters are late too, but invisible onboard.
    need = (speed ** 2 / (2 * scn.brake_decel) + scn.closing_speed * speed / scn.brake_decel
            + scn.stop_margin)
    first_contact = np.where(contact_step.any(1), contact_step.argmax(1), -1)
    ever_logged = logged.any(1)
    first_logged = np.where(ever_logged, logged.argmax(1), -1)
    closest = gap.argmin(1)
    idx = np.arange(n)
    encounter = gap.min(1) < 1.0
    ever_eff = eff_frames.any(1)
    first_eff = np.where(ever_eff, eff_frames.argmax(1), -1)
    fe = np.maximum(first_eff, 0)
    in_time = ever_eff & (first_eff <= closest) & (gap[idx, fe] > need[idx, fe])
    late = encounter & ~in_time
    moving_at_contact = np.where(first_contact >= 0, speed[idx, np.maximum(first_contact, 0)] > 0.05,
                                 False)
    nm = near_step & moving
    nm_first = np.where(nm.any(1), nm.argmax(1), 0)
    arc_at_near = np.where(nm.any(1), arc_pos[idx, nm_first], np.nan)
    near_first = np.where(near_step.any(1), near_step.argmax(1), 0)
    return {
        'chose_alt': use_alt & decided,     # per-pass choice of a conditional schedule
        'lag': lag_s,                       # worker arrival delay drawn for the pass, s
        'meet_s': meet_s,                   # spatial model: worker position at the robot's mouth time, m
        # relaxed log rule: a true moving close call whose close approach appears in the log at
        # any step (also after the robot has stopped)
        'near_moving_anylog': (near_step & moving).any(1) & (near_step & logged).any(1),
        'near_moving_arc': arc_at_near,     # robot position (m from turn start) at the first close call
        'near_arc': np.where(near_step.any(1), arc_pos[idx, near_first], np.nan),  # same, moving or not
        'contact': contact_step.any(1),
        'contact_logged': (contact_step & logged).any(1),
        'contact_moving': moving_at_contact,
        'near': near_step.any(1),
        'near_logged': (near_step & logged).any(1),
        'contact_mv': (contact_step & moving).any(1),
        'contact_mv_logged': (contact_step & moving & logged).any(1),
        'near_moving': (near_step & moving).any(1),
        'near_moving_logged': (near_step & moving & logged).any(1),
        'late': late,
        'late_logged': late & ever_eff,
        'never_recognised': encounter & ~ever_eff,
        'proxy': proxy_step.any(1),
        'proxy_logged': (proxy_step & logged).any(1),
        'encounter': encounter,
        'ever_logged': ever_logged,
        'closest_logged': logged[idx, closest],
        'gap_true': gap.min(1),
        'gap_moving': np.where(moving, gap, np.inf).min(1),
        'gap_logged_moving': np.where(moving & logged, gap, np.inf).min(1),
        'gap_logged': np.where(logged, gap, np.inf).min(1),
        'warning_s': np.where((first_contact >= 0) & (first_logged >= 0)
                              & (first_logged <= first_contact),
                              (first_contact - first_logged) * dt, np.nan),
        'attentive': attentive,
        **({'robot': robot, 'person': person, 'heading': heading, 'radius': p_rad, 'arc': arc_pos,
            'speed': speed, 'cap': cap, 'logged': logged, 'gap': gap, 'braking': brake_log}
           if trajectories else {}),
    }


def _rate(mask, given=None):
    given = np.ones_like(mask) if given is None else given
    k, m = int((mask & given).sum()), int(given.sum())
    return (k / m if m else float('nan')), m


def summarise(out):
    enc = out['encounter']
    c, p = out['contact'], out['proxy']
    contact_rate, _ = _rate(c)
    proxy_rate, _ = _rate(p)
    miss_c, n_c = _rate(~out['contact_logged'], c)
    miss_p, n_p = _rate(~out['proxy_logged'], p)
    proxy_cover, _ = _rate(p, c)
    near_rate, _ = _rate(out['near'])
    miss_near, _ = _rate(~out['near_logged'], out['near'])
    v1, n_enc = _rate(out['closest_logged'], enc)
    never, _ = _rate(~out['ever_logged'], enc)
    moving, _ = _rate(out['contact_moving'], c)
    late = np.nan_to_num(out['warning_s'], nan=0.0) < 1.0
    late_c, _ = _rate(late, c)
    both = enc & np.isfinite(out['gap_logged'])
    bias = float(np.median(out['gap_logged'][both] - out['gap_true'][both])) if both.any() else None
    return {
        'n': int(len(c)), 'encounters': n_enc,
        'contact_rate': contact_rate, 'contacts': n_c,
        'contact_while_moving': moving,
        'proxy_rate': proxy_rate, 'proxies': n_p,
        'proxy_covers_contact': proxy_cover,
        'miss_contact': miss_c, 'miss_proxy': miss_p,
        'near_rate': near_rate, 'miss_near': miss_near,
        'closest_point_logged': v1, 'person_never_logged': never,
        'contact_warning_lt_1s': late_c,
        'median_gap_bias_m': bias,
    }


def run(n, seed, configs=None, actions=('go', 'slow'), **overrides):
    rows = []
    for name in configs or CAMERA_CONFIGS:
        scn = CornerScenario(cameras=CAMERA_CONFIGS[name], **overrides)
        for j, action in enumerate(actions):
            out = simulate(scn, action, n, seed + 1000 * j)
            rows.append({'camera': name, 'action': action, **summarise(out)})
    return rows


def _fmt(x, pct=True):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return '   -  '
    return f'{100 * x:5.1f}%' if pct else f'{x:6.2f}'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--n', type=int, default=20000)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--attentive-share', type=float, default=None)
    parser.add_argument('--out', default=None, help='write rows as JSON here')
    args = parser.parse_args(argv)
    overrides = {}
    if args.attentive_share is not None:
        overrides['attentive_share'] = args.attentive_share
    rows = run(args.n, args.seed, **overrides)
    print(f"passing gap = {CornerScenario().passing_gap():.2f} m, n = {args.n} per row")
    head = ('camera', 'act', 'contact', 'moving', 'proxy', 'P(px|c)', 'miss_c', 'miss_px',
            'near10', 'miss_nr', 'V=1', 'never', 'warn<1s', 'bias_m')
    print(' '.join(f'{h:>8}' for h in head))
    for r in rows:
        cells = [r['camera'][:18].rjust(18), r['action'].rjust(4), _fmt(r['contact_rate']),
                 _fmt(r['contact_while_moving']), _fmt(r['proxy_rate']),
                 _fmt(r['proxy_covers_contact']), _fmt(r['miss_contact']),
                 _fmt(r['miss_proxy']), _fmt(r['near_rate']), _fmt(r['miss_near']),
                 _fmt(r['closest_point_logged']),
                 _fmt(r['person_never_logged']), _fmt(r['contact_warning_lt_1s']),
                 _fmt(r['median_gap_bias_m'], pct=False)]
        print(' '.join(f'{c:>8}' for c in cells))
    if args.out:
        with open(args.out, 'w') as f:
            json.dump({'scenario': asdict(CornerScenario(**overrides)), 'rows': rows}, f, indent=1)


if __name__ == '__main__':
    main()
