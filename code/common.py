# -*- coding: utf-8 -*-
"""
common.py — 2026 "ShuWei Cup" Problem B: shared geometry & simulation core.

Units: metre, second, degree (azimuth CCW from due east; elevation from horizontal).

Key conventions (mirror of the problem statement, kept in one place):
  * Field: 100 m x 100 m, origin SW corner, x east, y north. Dispatch center O=(50,50).
  * Buildings B1..B5: axis-aligned rectangular prisms (Table 1 of the problem).
  * Vehicles V1..V5: equivalent disks, radius 1.5 m, constant speed 3 m/s.
  * Camera at disk center, 2 m above ground; gimbal elevation in [-10, 80] deg,
    both axes 30 deg/s; slewing time = longer of the two axis rotations.
  * A station is observable for a target iff ALL of: vehicle geometry feasible
    (disk inside field, does not enter buildings), LOS elevation within gimbal
    range, LOS free of building occlusion (tangency/contact counts as occlusion).
"""
import heapq
import sys

import numpy as np

# Keep stdout/stderr UTF-8-safe on any machine: on Windows consoles with the
# GBK (cp936) code page, printing glyphs like ✓ would otherwise raise
# UnicodeEncodeError. Errors are replaced instead of raised.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

# ----------------------------------------------------------------------
# Environment
# ----------------------------------------------------------------------
FIELD = (0.0, 100.0, 0.0, 100.0)      # xmin, xmax, ymin, ymax
DISPATCH = np.array([50.0, 50.0])

# (name, xmin, xmax, ymin, ymax, height)
BUILDINGS = [
    ("B1", 22.0, 34.0, 16.0, 26.0, 20.0),
    ("B2", 63.0, 79.0, 59.0, 71.0, 28.0),
    ("B3", 10.0, 24.0, 65.0, 76.0, 12.0),
    ("B4", 72.0, 86.0, 22.0, 34.0, 24.0),
    ("B5", 41.0, 51.0, 38.0, 46.0, 32.0),
]
# arrays (xmin, ymin, xmax, ymax, height)
B_RECTS = np.array([(b[1], b[3], b[2], b[4], b[5]) for b in BUILDINGS],
                   dtype=float)

VEHICLES = {"V1": (15.0, 14.0), "V2": (88.0, 10.0), "V3": (14.0, 86.0),
            "V4": (88.0, 68.0), "V5": (50.0, 93.0)}
VNAMES = ["V1", "V2", "V3", "V4", "V5"]
VINIT = np.array([VEHICLES[k] for k in VNAMES], dtype=float)

VEH_R = 1.5           # vehicle equivalent-disk radius, m
VEH_SPEED = 3.0       # m/s
CAM_H = 2.0           # camera height above ground, m
ELEV_MIN, ELEV_MAX = -10.0, 80.0   # deg, gimbal elevation range
GIMBAL_OMEGA = 30.0   # deg/s, both pan and tilt axes
OBS_DUR = 5.0         # s, joint observation duration
SIGMA_AZIM = 1.0      # deg, azimuth measurement std (Problem 2)

# ----------------------------------------------------------------------
# Alerts / targets
# ----------------------------------------------------------------------
def alert_pos(theta_deg, R, H):
    """Horizontal target position from an alert (theta, R, H)."""
    t = np.deg2rad(theta_deg)
    return np.array([50.0 + R * np.cos(t), 50.0 + R * np.sin(t), float(H)])

TARGETS = {
    "T1": alert_pos(30.0, 40.0, 45.0),
    "T2": alert_pos(150.0, 45.0, 35.0),
    "T3": alert_pos(285.0, 38.0, 55.0),
}

# ----------------------------------------------------------------------
# Geometry primitives
# ----------------------------------------------------------------------
def _slab_seg_rect_hit(p, q, xmin, ymin, xmax, ymax):
    """Closed segment pq vs closed rectangle: True if they intersect
    (used for LOS occlusion where tangency counts as a hit)."""
    d = q - p
    t0, t1 = 0.0, 1.0
    for i, (lo, hi) in enumerate(((xmin, xmax), (ymin, ymax))):
        if abs(d[i]) < 1e-12:
            if not (lo <= p[i] <= hi):
                return False
        else:
            ta, tb = (lo - p[i]) / d[i], (hi - p[i]) / d[i]
            if ta > tb:
                ta, tb = tb, ta
            t0 = max(t0, ta)
            t1 = min(t1, tb)
            if t0 > t1:
                return False
    return True


def _seg_rect_interior_hit(p, q, xmin, ymin, xmax, ymax):
    """True if segment pq passes through the INTERIOR of the rectangle.
    Touching the boundary (along an edge or at a corner) is allowed and
    returns False. This is the rule for vehicle travel: the vehicle disk may
    be tangent to a building wall but never overlap the building interior."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    d = q - p
    t0, t1 = 0.0, 1.0
    for i, (lo, hi) in enumerate(((xmin, xmax), (ymin, ymax))):
        if abs(d[i]) < 1e-12:
            if not (lo < p[i] < hi):
                return False
        else:
            ta, tb = (lo - p[i]) / d[i], (hi - p[i]) / d[i]
            if ta > tb:
                ta, tb = tb, ta
            t0 = max(t0, ta)
            t1 = min(t1, tb)
            if t0 >= t1:
                return False
    return t0 < t1


def _pt_seg_dist(px, py, a, b):
    ab = b - a
    L2 = ab @ ab
    if L2 < 1e-18:
        return float(np.hypot(px - a[0], py - a[1]))
    t = max(0.0, min(1.0, (np.array([px, py]) - a) @ ab / L2))
    return float(np.hypot(px - (a[0] + t * ab[0]), py - (a[1] + t * ab[1])))


def _pt_rect_dist(px, py, xmin, ymin, xmax, ymax):
    dx = max(xmin - px, 0.0, px - xmax)
    dy = max(ymin - py, 0.0, py - ymax)
    return float(np.hypot(dx, dy))


def seg_rect_dist(p, q, rect):
    """Min distance between closed segment pq and closed rect (0 if intersecting)."""
    xmin, ymin, xmax, ymax = rect
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    if _slab_seg_rect_hit(p, q, xmin, ymin, xmax, ymax):
        return 0.0
    cand = [_pt_rect_dist(p[0], p[1], xmin, ymin, xmax, ymax),
            _pt_rect_dist(q[0], q[1], xmin, ymin, xmax, ymax)]
    for cx, cy in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)):
        cand.append(_pt_seg_dist(cx, cy, p, q))
    return min(cand)


def los_occluded(xc, yc, xt, yt, H, rects=B_RECTS):
    """True if LOS from camera (xc,yc,2) to target (xt,yt,H) hits any building
    prism (closed sets: tangency with an edge/face/vertex counts as occlusion).

    Vectorized over xc, yc (same shape or scalars).
    """
    xc = np.asarray(xc, dtype=float)
    yc = np.asarray(yc, dtype=float)
    shape = np.broadcast(xc, yc).shape
    xc = np.broadcast_to(xc, shape).ravel()
    yc = np.broadcast_to(yc, shape).ravel()
    z0, z1 = CAM_H, float(H)
    occ = np.zeros(xc.size, dtype=bool)
    for xmin, ymin, xmax, ymax, h in rects:
        t_near = np.zeros(xc.size)
        t_far = np.ones(xc.size)
        hit = np.ones(xc.size, dtype=bool)
        for p0, p1, lo, hi in ((xc, xt, xmin, xmax), (yc, yt, ymin, ymax),
                              (np.full(xc.size, z0), z1, 0.0, h)):
            d = np.asarray(p1, dtype=float) - p0
            nz = np.abs(d) > 1e-12
            dd = np.where(nz, d, 1.0)
            # d≈0（LOS 与该轴坐标恒等）：相交区间为整条线，不得裁剪 t_far。
            # 旧版误设为 0.0，会把 t_far 夹成 0 而漏报（"贴地条纹"漏判）。
            t1v = np.where(nz, (lo - p0) / dd, -np.inf)
            t2v = np.where(nz, (hi - p0) / dd, np.inf)
            tmin = np.minimum(t1v, t2v)
            tmax = np.maximum(t1v, t2v)
            t_near = np.maximum(t_near, tmin)
            t_far = np.minimum(t_far, tmax)
            hit &= np.where(nz, True, (p0 >= lo) & (p0 <= hi))
        occ |= hit & (t_near <= t_far) & (t_far >= 0.0) & (t_near <= 1.0)
    return occ.reshape(shape)


def station_feasible(xc, yc, veh_r=VEH_R, field=FIELD, rects=B_RECTS):
    """True if a vehicle disk centered at (xc,yc) stays inside the field and does
    not enter any building interior: the exact disk condition
    dist(center, footprint) >= veh_r (Euclidean distance to the closed rectangle;
    exact tangency is excluded on discrete grids, a measure-zero difference).

    Vectorized over xc, yc.
    """
    xc = np.asarray(xc, dtype=float)
    yc = np.asarray(yc, dtype=float)
    ok = ((xc >= field[0] + veh_r) & (xc <= field[1] - veh_r) &
          (yc >= field[2] + veh_r) & (yc <= field[3] - veh_r))
    for xmin, ymin, xmax, ymax, h in rects:
        dx = np.maximum(np.maximum(xmin - xc, 0.0), xc - xmax)
        dy = np.maximum(np.maximum(ymin - yc, 0.0), yc - ymax)
        ok &= np.hypot(dx, dy) >= veh_r
    return ok


def target_geometry(xc, yc, xt, yt, H):
    """Horizontal range r (m) and LOS elevation (deg) from station to target."""
    r = np.hypot(np.asarray(xt, float) - xc, np.asarray(yt, float) - yc)
    elev = np.rad2deg(np.arctan2(float(H) - CAM_H, r))
    return r, elev


def observable(xc, yc, xt, yt, H, rects=B_RECTS):
    """Full observability of station (xc,yc) for target (xt,yt,H).
    Returns (mask, elev, r); mask True iff observable.  Vectorized."""
    r, elev = target_geometry(xc, yc, xt, yt, H)
    mask = (station_feasible(xc, yc, rects=rects) &
            (elev >= ELEV_MIN) & (elev <= ELEV_MAX) &
            ~los_occluded(xc, yc, xt, yt, H, rects))
    return mask, elev, r


def azimuth(xc, yc, xt, yt):
    """Azimuth (deg) from station to target, CCW from due east, in [0, 360)."""
    return float(np.mod(np.rad2deg(np.arctan2(yt - yc, xt - xc)), 360.0))


def slew_time(az, elev):
    """Time (s) to slew the gimbal from the due-east horizontal attitude to the
    direction with azimuth az and elevation elev. Pan takes the shortest rotation;
    the two axes rotate simultaneously at 30 deg/s."""
    pan = min(az % 360.0, 360.0 - (az % 360.0))
    return max(pan, abs(elev)) / GIMBAL_OMEGA


# ----------------------------------------------------------------------
# Vehicle travel distance (straight, or routed around buildings)
#
# Exact disk model: the vehicle CENTER must keep Euclidean distance >= veh_r
# from every building footprint, so the feasible travel domain is the field
# minus the Minkowski sums rect ⊕ disk(veh_r) (rounded rectangles). The
# visibility graph is built over arc-sampled quarter circles at the true
# building corners (ARC_N samples per corner); the chord between adjacent
# samples dips below veh_r by at most the sagitta veh_r*(1-cos(pi/2/ARC_N)),
# which is <= 0.004 m for ARC_N = 12 -- far below the 0.1 m station grid.
# ----------------------------------------------------------------------
_CORNER_CACHE = {}
ARC_N = 20
PATH_TOL = 0.01   # m, chord sagitta tolerance of the arc discretization


def _corner_graph(rects, veh_r, eps=1e-9):
    """Precomputed visibility graph over arc samples of the disk-offset
    footprints. Returned as (nodes, W) with W the all-pairs weight matrix
    (inf = not directly visible)."""
    key = (veh_r, tuple(map(tuple, rects)))
    if key in _CORNER_CACHE:
        return _CORNER_CACHE[key]
    true = [(xmin, ymin, xmax, ymax) for xmin, ymin, xmax, ymax, h in rects]
    nodes = []
    for xmin, ymin, xmax, ymax in true:
        for cx, cy, a0, a1 in ((xmax, ymax, 0.0, 90.0),      # NE
                               (xmin, ymax, 90.0, 180.0),    # NW
                               (xmin, ymin, 180.0, 270.0),   # SW
                               (xmax, ymin, 270.0, 360.0)):  # SE
            for k in range(ARC_N + 1):
                th = np.deg2rad(a0 + (a1 - a0) * k / ARC_N)
                nodes.append((cx + veh_r * np.cos(th), cy + veh_r * np.sin(th)))
    n = len(nodes)
    W = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i + 1, n):
            if all(seg_rect_dist(nodes[i], nodes[j], r) >= veh_r - PATH_TOL
                   for r in true):
                w = float(np.hypot(nodes[j][0] - nodes[i][0],
                                   nodes[j][1] - nodes[i][1]))
                W[i, j] = W[j, i] = w
    _CORNER_CACHE[key] = (nodes, W)
    return nodes, W


def _visible(p, q, rects=B_RECTS, veh_r=VEH_R):
    """Segment pq is travelable under the disk model: every point of the
    segment keeps Euclidean distance >= veh_r - PATH_TOL from every building
    footprint (the tolerance absorbs the arc chord sagitta)."""
    true = [(xmin, ymin, xmax, ymax) for xmin, ymin, xmax, ymax, h in rects]
    return all(seg_rect_dist(p, q, r) >= veh_r - PATH_TOL for r in true)


def _seg_rect_clearance_many(p, pts, rect):
    """Vectorized minimum clearance between each segment p->pts[j] and the
    closed rectangle rect (0.0 if they intersect)."""
    xmin, ymin, xmax, ymax = rect
    px, py = p[0], p[1]
    dx = pts[:, 0] - px
    dy = pts[:, 1] - py
    n = pts.shape[0]
    t0 = np.zeros(n)
    t1 = np.ones(n)
    for d, lo, hi, o in ((dx, xmin, xmax, px), (dy, ymin, ymax, py)):
        nz = np.abs(d) > 1e-12
        dd = np.where(nz, d, 1.0)
        ta = np.where(nz, (lo - o) / dd, 0.0)
        tb = np.where(nz, (hi - o) / dd, 0.0)
        tmin = np.minimum(ta, tb)
        tmax = np.maximum(ta, tb)
        inside = (o >= lo) & (o <= hi)
        tmin = np.where(nz, tmin, np.where(inside, 0.0, np.inf))
        tmax = np.where(nz, tmax, np.where(inside, 1.0, -np.inf))
        t0 = np.maximum(t0, tmin)
        t1 = np.minimum(t1, tmax)
    inter = (t0 <= t1) & (t1 >= 0.0) & (t0 <= 1.0)
    # endpoint-to-rect distances
    dq = np.hypot(np.maximum(np.maximum(xmin - pts[:, 0], 0.0),
                             pts[:, 0] - xmax),
                  np.maximum(np.maximum(ymin - pts[:, 1], 0.0),
                             pts[:, 1] - ymax))
    dp = float(np.hypot(max(xmin - px, 0.0, px - xmax),
                        max(ymin - py, 0.0, py - ymax)))
    # corner-to-segment distances
    L2 = dx * dx + dy * dy
    L2s = np.where(L2 < 1e-18, 1.0, L2)
    out = np.full(n, np.inf)
    for cx, cy in ((xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)):
        vx, vy = cx - px, cy - py
        t = np.where(L2 < 1e-18, 0.0, (dx * vx + dy * vy) / L2s)
        tclip = np.clip(t, 0.0, 1.0)
        segd = np.hypot(px + tclip * dx - cx, py + tclip * dy - cy)
        out = np.minimum(out, segd)
    return np.where(inter, 0.0, np.minimum(out, np.minimum(dp, dq)))


def _visible_mask(p, pts, rects, veh_r):
    """Vectorized: bool mask of the points in pts (N,2) whose connecting
    segment from p keeps clearance >= veh_r - PATH_TOL from every rect."""
    mask = np.ones(len(pts), dtype=bool)
    for xmin, ymin, xmax, ymax, h in rects:
        mask &= (_seg_rect_clearance_many(p, pts,
                                          (xmin, ymin, xmax, ymax))
                 >= veh_r - PATH_TOL)
    return mask


def path_polyline(p, q, rects=B_RECTS, veh_r=VEH_R, eps=1e-9):
    """Shortest vehicle-center path from p to q as a polyline (list of points)
    under the disk model. Straight segment if it keeps clearance veh_r from
    every footprint; otherwise the shortest path on the arc-sampled
    corner-visibility graph (graph precomputed once per (rects, veh_r))."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if _visible(p, q, rects, veh_r):
        return [p, q]
    corners, W = _corner_graph(rects, veh_r, eps)
    nc = len(corners)
    n = nc + 2
    nodes = [p, q] + corners
    adj = [[] for _ in range(n)]
    carr = np.asarray(corners, dtype=float)
    vp = _visible_mask(p, carr, rects, veh_r)
    vq = _visible_mask(q, carr, rects, veh_r)
    for j in range(2, n):
        if vp[j - 2]:
            w = float(np.hypot(nodes[j][0] - p[0], nodes[j][1] - p[1]))
            adj[0].append((j, w))
            adj[j].append((0, w))
        if vq[j - 2]:
            w = float(np.hypot(nodes[j][0] - q[0], nodes[j][1] - q[1]))
            adj[1].append((j, w))
            adj[j].append((1, w))
    for i in range(nc):
        for j in range(i + 1, nc):
            if W[i, j] < np.inf:
                adj[i + 2].append((j + 2, W[i, j]))
                adj[j + 2].append((i + 2, W[i, j]))
    dist = [float("inf")] * n
    prev = [-1] * n
    dist[0] = 0.0
    hq = [(0.0, 0)]
    while hq:
        du, u = heapq.heappop(hq)
        if du > dist[u]:
            continue
        for v, w in adj[u]:
            if du + w < dist[v] - 1e-12:
                dist[v] = du + w
                prev[v] = u
                heapq.heappush(hq, (dist[v], v))
    if dist[1] == float("inf"):
        return None                      # goal unreachable (inside a building)
    poly = [nodes[1]]
    k = 1
    steps = 0
    while k != 0 and steps < n + 1:
        k = prev[k]
        poly.append(nodes[k])
        steps += 1
    return poly[::-1]


_DIST_CACHE = {}
_DIST_CACHE_MAX = 300000


def path_dist(p, q, rects=B_RECTS, veh_r=VEH_R, eps=1e-9):
    """Travel distance along path_polyline (inf if the goal is unreachable).
    Memoized on the exact endpoint coordinates (same model, faster reruns)."""
    key = (float(p[0]), float(p[1]), float(q[0]), float(q[1]), float(veh_r))
    hit = _DIST_CACHE.get(key)
    if hit is not None:
        return hit
    poly = path_polyline(p, q, rects, veh_r, eps)
    if poly is None:
        d = float("inf")
    else:
        d = float(sum(np.hypot(poly[i + 1][0] - poly[i][0],
                               poly[i + 1][1] - poly[i][1])
                      for i in range(len(poly) - 1)))
    if len(_DIST_CACHE) >= _DIST_CACHE_MAX:
        _DIST_CACHE.pop(next(iter(_DIST_CACHE)))
    _DIST_CACHE[key] = d
    return d


def position_on_path(poly, d):
    """Point at arc-length d along a polyline (clamped to the ends)."""
    poly = [np.asarray(x, float) for x in poly]
    for i in range(len(poly) - 1):
        seg = np.hypot(poly[i + 1][0] - poly[i][0], poly[i + 1][1] - poly[i][1])
        if d <= seg + 1e-12:
            t = max(0.0, min(1.0, d / seg))
            return poly[i] + t * (poly[i + 1] - poly[i])
        d -= seg
    return poly[-1]


# ----------------------------------------------------------------------
# Event-driven timeline simulation (Problems 2(2) and 4)
# ----------------------------------------------------------------------
class Deadlock(Exception):
    pass


def simulate(assign, targets=TARGETS, start_pos=None, start_times=None,
             speed=VEH_SPEED, obs_dur=OBS_DUR, path_fn=None,
             require_all=True):
    """Simulate the full observation timeline.

    assign : dict vname -> list of (alert_key, (sx, sy)) tasks, in service order.
    start_pos : optional array of current vehicle positions (default: initial).
    start_times : optional array, earliest departure time per vehicle (default 0).
    path_fn  : optional distance function (for testing); default common.path_dist.
    require_all : if False, alerts that can never start (missing partner) are
        reported with time inf instead of raising Deadlock.

    Returns (obs_start, events):
      obs_start : dict alert -> observation start time (s; inf = never)
      events    : dict vname -> list of event dicts (type, t, x, y, ...)

    Blocking rule: a vehicle that has finished pointing at a target waits at the
    station until the joint observation starts; if tasks form a circular wait,
    Deadlock is raised (treated as an infeasible schedule).
    """
    if start_pos is None:
        pos = np.array(VINIT, dtype=float)
    else:
        pos = np.array(start_pos, dtype=float)
    if path_fn is None:
        path_fn = path_dist

    nv = len(VNAMES)
    tasks = [list(assign.get(v, [])) for v in VNAMES]
    idx = [0] * nv
    t_free = (np.zeros(nv) if start_times is None
              else np.asarray(start_times, dtype=float).copy())
    state = ["free"] * nv                    # free | pointed
    point_time = {}                          # (alert, vname) -> pointing done
    pending = {}                             # (alert, vname) -> (station, az, elev)
    obs_start = {}
    events = {v: [] for v in VNAMES}

    def _push(vi, v, t, typ, **kw):
        events[v].append({"type": typ, "t": t, "x": pos[vi, 0], "y": pos[vi, 1],
                          **kw})

    all_alerts = sorted(set(a for tv in tasks for a, _ in tv))
    while len(obs_start) < len(all_alerts):
        progressed = False
        # 1) start travel / pointing for free vehicles
        for vi, v in enumerate(VNAMES):
            if state[vi] == "free" and idx[vi] < len(tasks[vi]):
                a, (sx, sy) = tasks[vi][idx[vi]]
                d = path_fn(pos[vi], (sx, sy))
                if not np.isfinite(d):
                    raise Deadlock("unreachable station")
                t_arr = t_free[vi] + d / speed
                az = azimuth(sx, sy, targets[a][0], targets[a][1])
                r, elev = target_geometry(sx, sy, targets[a][0], targets[a][1],
                                          targets[a][2])
                t_point = t_arr + slew_time(az, elev)
                _push(vi, v, t_free[vi], "depart", alert=a, sx=sx, sy=sy)
                pos[vi] = (sx, sy)
                _push(vi, v, t_arr, "arrive", alert=a, sx=sx, sy=sy)
                _push(vi, v, t_point, "pointed", alert=a, sx=sx, sy=sy,
                      az=az, elev=elev)
                state[vi] = "pointed"
                point_time[(a, v)] = t_point
                pending[(a, v)] = ((sx, sy), az, elev)
                t_free[vi] = np.inf
                progressed = True
        # 2) joint observations that can start
        for a in all_alerts:
            if a in obs_start:
                continue
            vs = [v for v in VNAMES if (a, v) in point_time]
            if len(vs) >= 2:                      # both vehicles have pointed
                t0 = max(point_time[(a, v)] for v in vs[:2])
                obs_start[a] = t0
                for v in vs[:2]:
                    vi = VNAMES.index(v)
                    (sx, sy), az, elev = pending.pop((a, v))
                    _push(vi, v, t0, "obs_start", alert=a, sx=sx, sy=sy)
                    _push(vi, v, t0 + obs_dur, "obs_end", alert=a, sx=sx, sy=sy)
                    t_reset = t0 + obs_dur + slew_time(az, elev)
                    _push(vi, v, t_reset, "reset", alert=a, sx=sx, sy=sy)
                    t_free[vi] = t_reset
                    state[vi] = "free"
                    idx[vi] += 1
                progressed = True
        if not progressed:
            if require_all:
                raise Deadlock("circular wait among vehicles")
            for a in all_alerts:
                if a not in obs_start:
                    obs_start[a] = np.inf
            break
    return obs_start, events
