from fractions import Fraction
from itertools import product


def cross(a, b):
    return a[0] * b[1] - a[1] * b[0]


def sub(a, b):
    return a[0] - b[0], a[1] - b[1]


def reflect(point, seg):
    a, b = seg
    x, y = point
    if a[0] == b[0]:
        return 2 * a[0] - x, y
    if a[1] == b[1]:
        return x, 2 * a[1] - y
    s = 1 if (b[0] - a[0]) * (b[1] - a[1]) > 0 else -1
    return a[0] + s * (y - a[1]), a[1] + s * (x - a[0])


def shot(cam, lamp, order, mirrors, stops, gate):
    """从相机到逐次虚像的直线。对整条直线反射，参数 t 在各段保持不变。"""
    ends = [lamp]
    for j in reversed(order):
        ends.append(reflect(ends[-1], mirrors[j]))
    origin = cam[:2]
    v = sub(ends[-1], origin)
    if v[0] * cam[2] + v[1] * cam[3] < 0:
        return
    if gate and not gate[0] ** 2 <= v[0] ** 2 + v[1] ** 2 <= gate[1] ** 2:
        return
    pts, legs = [], []
    prev = 0
    for j in (*order, None):
        v = sub(ends.pop(), origin)
        if j is None:
            t = 1
        else:
            a, b = mirrors[j]
            u, w = sub(a, origin), sub(b, a)
            den = cross(v, w)
            edge = cross(u, v)
            if not (0 < edge < den or den < edge < 0):
                return
            t = Fraction(cross(u, w), den)
            if not prev < t < 1:
                return
            pts.append([origin[k] + t * v[k] for k in (0, 1)])
        legs.append((origin, v, prev, t, j))
        prev = t
        if j is not None:
            origin = reflect(origin, mirrors[j])

    last = None
    for origin, v, lo, hi, j in legs:
        for k, (a, b) in enumerate(mirrors + stops):
            if k == last or k == j:
                continue
            w, u = sub(b, a), sub(a, origin)
            den = cross(v, w)
            edge = cross(u, v)
            if den:
                if (0 <= edge <= den or den <= edge <= 0) and lo <= Fraction(cross(u, w), den) <= hi:
                    return
            elif edge == 0:
                axis = int(not v[0])
                l, r = sorted((Fraction(p[axis] - origin[axis], v[axis]) for p in (a, b)))
                if r >= lo and l <= hi:
                    return
        last = j
    return pts


def _reverse(cam, lamp, order, mirrors, gate):
    """交叉核验：逐次镜像相机，用法向量回溯，从真实光路检查遮挡与光程。"""
    from math import dist
    from shapely.geometry import LineString

    eye = [cam[:2]]
    for j in order:
        a, b = mirrors[j]
        ny, nx = sub(b, a)
        n = (nx, -ny)
        side = sum((eye[-1][k] - a[k]) * n[k] for k in (0, 1))
        eye.append([eye[-1][k] - 2 * n[k] * side / (nx*nx + ny*ny) for k in (0, 1)])
    ps = [lamp]
    eps = 1e-8
    for j in reversed(order):
        a, b = mirrors[j]
        v, w = sub(eye.pop(), ps[-1]), sub(b, a)
        den = w[0] * v[1] - w[1] * v[0]
        if abs(den) < eps:
            return
        u = sub(ps[-1], a)
        r = (u[0] * v[1] - u[1] * v[0]) / den
        t = (u[0] * w[1] - u[1] * w[0]) / den
        if not (eps < r < 1 - eps and eps < t < 1 - eps):
            return
        ps.append([a[k] + r*w[k] for k in (0, 1)])
    ps.append(cam[:2])
    ps.reverse()
    if sum((ps[1][k]-ps[0][k])*cam[k+2] for k in (0, 1)) < -eps:
        return
    if gate and not gate[0]-eps <= LineString(ps).length <= gate[1]+eps:
        return
    if any(dist(p, q) < eps for p, q in zip(ps, ps[1:])):
        return
    return ps


def backward(cam, lamp, order, mirrors, stops, gate):
    from shapely.geometry import LineString
    ps = _reverse(cam, lamp, order, mirrors, gate)
    if not ps:
        return
    for i, (p, q) in enumerate(zip(ps, ps[1:])):
        for k, seg in enumerate(mirrors + stops):
            if k in order[max(0, i-1):i+1]:
                continue
            if LineString([p, q]).distance(LineString(seg)) < 1e-8:
                return
    return ps[1:-1]


def enumerate_paths(scene, checker=shot, *, closed=False):
    layers = scene["layers"]
    mirrors = layers[1]["mirrors"]
    stops = layers[0]["stops"] + layers[2]["stops"]
    if scene["item"] in (15, 16):
        stops = stops + layers[3]["stops"]
    if closed and scene["item"] == 14:
        stops = stops + layers[0]["screens"]
    if scene["item"] == 15 and "ends" in layers[3]:
        if checker == backward:
            return moving_check(scene)[int(closed)]
        from .sweep import motion
        return motion(scene)[int(closed)]
    if checker == shot:
        from .sweep import static
        return static(scene, stops)
    orders = [ids for n in scene["bounces"] for ids in product(range(len(mirrors)), repeat=n)
              if all(i != j for i, j in zip(ids, ids[1:]))]
    out = {}
    for eye, cam in layers[0]["cameras"].items():
        for ids in orders:
            for name, lamp in layers[2]["lights"].items():
                pts = checker(cam, lamp, ids, mirrors, stops, scene["gate"])
                if pts:
                    out.setdefault(name, {})[(eye, ids)] = pts
    return out


def moving_check(s, *, spans=(1, 3), travel=None):
    """反向求轨道各等分点的物理折线，GEOS 检查首尾截面和整段轨迹。"""
    import numpy as np
    import shapely
    from .sweep import TRAVEL
    if travel is None:
        travel = TRAVEL

    first, second, third, last = s["layers"]
    mirrors = second["mirrors"]
    walls = mirrors + first["stops"] + third["stops"] + last["stops"]
    objects = shapely.linestrings(walls)
    available, endpoints = {}, {}
    for c, (x, y, u, v) in first["cameras"].items():
        ex, ey = last["ends"][c]
        frames = [[x+(ex-x)*t/travel, y+(ey-y)*t/travel, u, v] for t in range(travel+1)]
        rows, legs = [], []
        for i, j in product(range(len(mirrors)), repeat=2):
            if i == j:
                continue
            for name, lamp in third["lights"].items():
                for t, cam in enumerate(frames):
                    pts = _reverse(cam, lamp, (i, j), mirrors, [])
                    if pts:
                        rows.append((name, (i, j), t))
                        legs.append(pts)
        if not rows:
            continue
        coords = np.array(legs)
        valid = np.ones(len(rows), dtype=bool)
        for h in range(3):
            lines = shapely.linestrings(coords[:, h:h+2])
            collision = shapely.dwithin(lines[:, None], objects, 1e-8)
            for k in range(max(0, h-1), min(h+1, 2)):
                collision[np.arange(len(rows)), [ids[k] for _, ids, _ in rows]] = False
            valid &= ~collision.any(axis=1)
        poses = {rows[i]: i for i in np.flatnonzero(valid)}
        intervals = [(idx, poses[n, ids, t+span]) for (n, ids, t), idx in poses.items() for span in spans
                     if (n, ids, t+span) in poses]
        if not intervals:
            continue
        begin, end = np.array(intervals).T
        clear = np.ones(len(begin), dtype=bool)
        for h in range(3):
            quad = np.concatenate([coords[begin, h:h+2], coords[end, h:h+2]], axis=1)
            areas = shapely.convex_hull(shapely.multipoints(quad))
            collision = shapely.dwithin(areas[:, None], objects, 1e-8)
            for k in range(max(0, h-1), min(h+1, 2)):
                collision[np.arange(len(begin)), [rows[i][1][k] for i in begin]] = False
            clear &= ~collision.any(axis=1)
        for idx, finish, ok in zip(begin, end, clear):
            n, ids, t = rows[idx]
            key = c, ids, t, rows[finish][2]-t
            endpoints.setdefault(n, {})[key] = legs[idx][1:-1]
            if ok:
                available.setdefault(n, {})[key] = legs[idx][1:-1]
    return available, endpoints
