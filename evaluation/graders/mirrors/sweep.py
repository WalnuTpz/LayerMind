from fractions import Fraction
from itertools import product
import numpy as np


TRAVEL = 18

DURATION = 2


def _cross(x, y, u, v):
    return x*v - y*u


def _reflect(points, a, b):
    """同时对多条水平、竖直或 45° 的镜线做镜像。"""
    dx, dy = (b-a).T
    x, y = (points-a).T
    sign = np.sign(dx*dy)
    return a + np.column_stack((np.where(sign, sign*y, np.where(dx, x, -x)),
                                np.where(sign, sign*x, np.where(dy, y, -y))))


def _side(p, q, xy):
    """每条有向光段左侧为正。xy 是一列待查的整数端点。"""
    x, y = xy.T
    return _cross(p[:, 0:1]-x*p[:, 2:3], p[:, 1:2]-y*p[:, 2:3],
                  q[:, 0:1]-x*q[:, 2:3], q[:, 1:2]-y*q[:, 2:3])


def _touch(p, q, a, b):
    """闭段相交。最后排除共线但相隔的延长线。"""
    x, y = a.T
    dx, dy = (b-a).T
    px, py = p[:, 0:1]-x*p[:, 2:3], p[:, 1:2]-y*p[:, 2:3]
    qx, qy = q[:, 0:1]-x*q[:, 2:3], q[:, 1:2]-y*q[:, 2:3]
    u = np.sign(_cross(dx, dy, px, py))
    v = np.sign(_cross(dx, dy, qx, qy))
    hits = (u*v <= 0) & (np.sign(_side(p, q, a))*np.sign(_side(p, q, b)) <= 0)
    flat = (u == 0) & (v == 0)
    if flat.any():
        l, r = px*dx+py*dy, qx*dx+qy*dy
        norm = dx*dx+dy*dy
        hits &= ~(flat & (((l < 0) & (r < 0)) |
                           ((l > norm*p[:, 2:3]) & (r > norm*q[:, 2:3]))))
    return hits


def _between(p, q, r, z, xy):
    """端点射线都通畅时，检查被光段在运动途中扫过的挡光端点。"""
    sides = [_side(a, b, xy) for a, b in ((p, q), (q, r), (r, z), (z, p))]
    lo, hi = np.minimum.reduce(sides), np.maximum.reduce(sides)
    return ((lo >= 0) & (hi > 0)) | ((hi <= 0) & (lo < 0))


def _geometric(origins, lamps, lines, n, scale, gate):
    """按镜序、灯、机位展开。只在成功折返的行上继续运算。"""
    orders = np.array([o for o in product(range(len(lines)), repeat=n)
                       if all(i != j for i, j in zip(o, o[1:]))], dtype=np.int64).reshape(-1, n)
    order = np.repeat(orders, len(lamps), axis=0)
    ends = [np.tile(lamps*scale, (len(orders), 1))]
    for col in order.T[::-1]:
        ends.append(_reflect(ends[-1], lines[col, 0]*scale, lines[col, 1]*scale))
    x, y, u, v = origins.T
    dx, dy = ends[-1][:, 0:1]-x, ends[-1][:, 1:2]-y
    allowed = dx*u+dy*v >= 0
    if gate:
        d2 = dx*dx+dy*dy
        allowed &= (gate[0]**2 <= d2) & (d2 <= gate[1]**2)
    row, camera = np.nonzero(allowed)
    eye = origins[camera, :2]
    points = [np.column_stack((eye, np.full(len(row), scale)))]
    prev_num, prev_den = 0, 1
    for step in range(n):
        col = order[row, step]
        a, b = lines[col, 0], lines[col, 1]
        dx, dy = (ends.pop()[row]-eye).T
        ux, uy = (a*scale-eye).T
        wx, wy = (b-a).T
        den = _cross(dx, dy, wx, wy)
        sign = np.sign(den)
        den *= sign
        edge = _cross(ux, uy, dx, dy)*sign
        t = _cross(ux, uy, wx, wy)*sign
        ok = (edge > 0) & (edge < den*scale) & (t < den) & (t*prev_den > den*prev_num)
        # 镜上的位置为 a + (b-a) * edge/(scale*den)。
        row, camera = row[ok], camera[ok]
        prev_num, prev_den = t[ok], den[ok]
        d = prev_den*scale
        point = a[ok]*d[:, None]+(b[ok]-a[ok])*edge[ok, None]
        points = [p[ok] for p in points]
        points.append(np.column_stack((point, d)))
        eye = _reflect(eye[ok], a[ok]*scale, b[ok]*scale)
    lamp = row % len(lamps)
    points.append(np.column_stack((lamps[lamp], np.ones(len(lamp), dtype=np.int64))))
    return row, order[row], camera, lamp, points


def _instant(scene, n, scale, stops):
    first, second, third, *_ = scene["layers"]
    mirrors = second["mirrors"]
    origins = []
    for c, (x, y, u, v) in first["cameras"].items():
        if scale == 1:
            origins.append((x, y, u, v))
        else:
            ex, ey = scene["layers"][3]["ends"][c]
            origins.extend((x*(scale-t)+ex*t, y*(scale-t)+ey*t, u, v) for t in range(scale+1))
    row, order, camera, lamp, points = _geometric(
        np.array(origins), np.array(list(third["lights"].values())), np.array(mirrors),
        n, scale, scene["gate"])
    obstacles = np.array(mirrors+stops)
    a, b = obstacles[:, 0], obstacles[:, 1]
    idx = np.arange(len(obstacles))
    passed = np.arange(len(row))
    for j, (p, q) in enumerate(zip(points, points[1:])):
        hits = _touch(p[passed], q[passed], a, b)
        for col in order[passed, max(0, j-1):j+1].T:
            hits &= col[:, None] != idx
        passed = passed[~hits.any(axis=1)]
    return row[passed], order[passed], camera[passed], lamp[passed], [p[passed] for p in points]


def _points(trail):
    return [[Fraction(int(x), int(d)), Fraction(int(y), int(d))] for x, y, d in trail[1:-1]]


def static(scene, stops):
    first, _, third, *_ = scene["layers"]
    cams, names = list(first["cameras"]), list(third["lights"])
    routes = {}
    for n in scene["bounces"]:
        _, orders, camera, lamp, points = _instant(scene, n, 1, stops)
        for i, trail in enumerate(zip(*points)):
            key = cams[camera[i]], tuple(map(int, orders[i]))
            routes.setdefault(names[lamp[i]], {})[key] = _points(trail)
    return routes


def motion(scene, *, spans=(1, 3), travel=TRAVEL):
    """按轨道上的起始位置和前进段数索引。一次求出各位置的截面。"""
    first, second, third, fourth = scene["layers"]
    cams, names = list(first["cameras"]), list(third["lights"])
    stops = first["stops"]+third["stops"]+fourth["stops"]
    row, orders, camera, lamp, points = _instant(scene, 2, travel, stops)
    ids = row*(len(cams)*(travel+1)) + camera
    t = camera % (travel+1)
    objects = np.array(second["mirrors"]+stops)
    indices = np.arange(len(objects))
    a, b = objects[:, 0], objects[:, 1]
    usable, snapshots = {}, {}
    for span in spans:
        i, = np.nonzero((t+span <= travel) & np.isin(ids+span, ids))
        k = np.searchsorted(ids, ids[i]+span)
        blocked = _touch(points[0][i], points[0][k], a, b).any(axis=1)
        for j, (p, q) in enumerate(zip(points, points[1:])):
            # 另两条边沿镜面或轨道。物件彼此分离，余下的遮挡必有端点被扫到。
            hits = _between(p[i], q[i], q[k], p[k], a) | _between(p[i], q[i], q[k], p[k], b)
            for col in orders[i, max(0, j-1):j+1].T:
                hits &= col[:, None] != indices
            blocked |= hits.any(axis=1)
        for j, bad in zip(i, blocked):
            name = names[lamp[j]]
            key = cams[camera[j]//(travel+1)], tuple(map(int, orders[j])), int(t[j]), span
            pts = _points([p[j] for p in points])
            snapshots.setdefault(name, {})[key] = pts
            if not bad:
                usable.setdefault(name, {})[key] = pts
    return usable, snapshots
