from fractions import Fraction
from math import atan2, fsum, gcd, hypot, sqrt


ONE = (0, 0, 1, 1)


def world(side, layer, p):
    # 以半米为世界坐标单位，避免 1.5 m 刻度和奇数宽度引入小数。
    u, v = (2 * t - layer["extent"] for t in p)
    a, b = layer["step"]
    return (int(side + a * u - b * v), int(side + b * u + a * v), 1)


def cross(p, q):
    x, y, w = p[:3]
    u, v, s = q[:3]
    return (y * s - v * w, w * u - s * x, x * v - y * u)


def dot(line, p):
    return line[0] * p[0] + line[1] * p[1] + line[2] * p[2]


def edges(poly):
    return zip(poly[-1:] + poly[:-1], poly)


def clip(poly, line):
    """保留闭半平面；穿过顶点时只收录一次。"""
    if not poly:
        return []
    result = []
    p = poly[-1]
    a = dot(line, p)
    for q in poly:
        b = dot(line, q)
        if a * b < 0:
            x, y, w = (b * p[k] - a * q[k] for k in range(3))
            d = gcd(x, y, w) * (1 if w > 0 else -1)
            result.append((x // d, y // d, w // d))
        if b >= 0:
            result.append(q)
        a, p = b, q
    return result if len(result) >= 3 else []


def intersect(poly, mask):
    for p, q in edges(mask):
        poly = clip(poly, cross(p, q))
        if not poly:
            break
    return poly


def outside(poly, mask):
    # 第一条被违反的半平面唯一；故外部碎片不会相互覆盖。
    for p, q in edges(mask):
        piece = clip(poly, cross(q, p))
        if piece:
            yield piece
        poly = clip(poly, cross(p, q))
        if not poly:
            break


def bounds(poly):
    return tuple(f(p[k] / p[2] for p in poly) for f in (min, max) for k in range(2))


def overlap(a, b):
    return a[0] < b[2] and a[1] < b[3] and a[2] > b[0] and a[3] > b[1]


def convex_parts(poly):
    """沿凹多边形的耳分割，输入为逆时针。"""
    while True:
        turns = [dot(cross(poly[i - 2], poly[i - 1]), v) for i, v in enumerate(poly)]
        if min(turns) >= 0:
            if max(turns) > 0:
                yield poly
            return
        for i, v in enumerate(poly):
            if turns[i] <= 0:
                continue
            tri = [poly[i - 2], poly[i - 1], v]
            if any(all(dot(cross(p, q), r) >= 0 for p, q in edges(tri))
                   for r in poly if r not in tri):
                continue
            yield tri
            poly = [p for p in poly if p != poly[i - 1]]
            break
        else:
            raise ValueError("施工分界无法剖分")


def plane(tri, values):
    # 平面值 (ax+by+c)/d
    cofactors = [cross(tri[k - 2], tri[k - 1]) for k in range(3)]
    d = dot(cofactors[0], tri[0])
    return (*[sum(t[k] * v for t, v in zip(cofactors, values)) for k in range(3)], d)


def subtract(a, b):
    return (*(a[k] * b[3] - b[k] * a[3] for k in range(3)), a[3] * b[3])


def shift(f, t):
    return (f[0], f[1], f[2] - t * f[3], f[3])


def faces(side, layer):
    def pos(p):
        return world(side, layer, p)

    if layer["kind"] == "steps":
        for j, row in enumerate(layer["z"]):
            for i, z in enumerate(row):
                poly = [pos(p) for p in ((i, j), (i+1, j), (i+1, j+1), (i, j+1))]
                yield bounds(poly), poly, (0, 0, z, 1), None
        return
    for j, row in enumerate(layer["diag"]):
        for i, flip in enumerate(row):
            corners = [(j, i), (j, i+1), (j+1, i+1), (j+1, i)]
            corners = corners[flip:] + corners[:flip]
            for k in (1, 2):
                ids = [corners[0], corners[k], corners[k+1]]
                poly = [pos(layer["uv"][y][x]) for y, x in ids]
                def field(name):
                    return plane(poly, [layer[name][y][x] for y, x in ids])
                yield bounds(poly), poly, field("z"), field("soft") if "soft" in layer else None


def integral(poly, f):
    """齐次三角形面积乘以三个顶点的均高。"""
    if not poly:
        return Fraction(0)
    p = poly[0]
    ans = Fraction(0)
    for q, r in zip(poly[1:], poly[2:]):
        det = dot(cross(p, q), r)
        if det:
            w = p[2] * q[2] * r[2]
            moment = (dot(f, p) * q[2] * r[2] + dot(f, q) * p[2] * r[2]
                      + dot(f, r) * p[2] * q[2])
            ans += Fraction(det * moment, 6 * w * w * f[3])
    return ans


def _triangle(area, x, y, u, v, a=0., b=0.):
    """积分 1、x、y、x²、xy、y²，可带符号。"""
    sx, sy = x+u+a, y+v+b
    return (area, area*sx/3, area*sy/3,
            area*(sx*sx+x*x+u*u+a*a)/12,
            area*(sx*sy+x*y+u*v+a*b)/12,
            area*(sy*sy+y*y+v*v+b*b)/12)


def disk_moments(poly, disk):
    """边与真圆的交点分段，用有向扇形或三角形累计到二阶矩。"""
    x, y, r = disk
    points = [(u-w*x, v-w*y, w) for u, v, w in poly]
    parts = []
    for (a0, b0, w), (a1, b1, z) in edges(points):
        # 将边的参数方程乘 wz。判别式符号在齐次整数域中精确求解。
        du, dv = a1*w - a0*z, b1*w - b0*z
        length2 = du*du + dv*dv
        if not length2:
            continue
        u, v = a0/w, b0/w
        dx, dy = du/(w*z), dv/(w*z)
        disc = length2*r*r - (a0*b1 - b0*a1)**2
        cuts = [0.]
        if disc > 0:
            mid = -z * (a0*du + b0*dv)
            start, end = (mid - w*z*sqrt(disc)) / length2, (mid + w*z*sqrt(disc)) / length2
            cuts.extend(h for h in (start, end) if 0 < h < 1)
        cuts.append(1.)
        for lo, hi in zip(cuts, cuts[1:]):
            x1, y1 = u + dx*lo, v + dy*lo
            x2, y2 = u + dx*hi, v + dy*hi
            det = x1*y2 - x2*y1
            if disc > 0 and start < (lo+hi)/2 < end:
                parts.append(_triangle(det/2, x1, y1, x2, y2))
            else:
                angle = atan2(det, x1*x2 + y1*y2)
                l1, l2 = hypot(x1,y1), hypot(x2,y2)
                c1,s1,c2,s2 = x1/l1, y1/l1, x2/l2, y2/l2
                delta = c2*s2-c1*s1
                parts.append((r*r*angle/2, r**3*(s2-s1)/3, r**3*(c1-c2)/3,
                              r**4*(angle+delta)/8, r**4*(s2*s2-s1*s1)/8, r**4*(angle-delta)/8))
    if not parts:
        return (0.,)*6
    area, mx, my, xx, xy, yy = map(fsum, zip(*parts))
    return (area, mx+x*area, my+y*area, xx+2*x*mx+x*x*area,
            xy+x*my+y*mx+x*y*area, yy+2*y*my+y*y*area)


def disk_integral(poly, f, disk):
    area, mx, my, *_ = disk_moments(poly, disk)
    return (f[0]*mx + f[1]*my + f[2]*area)/f[3]


def cells(side, layer):
    largest = {}
    for u, v, r in layer["disks"]:
        center = world(side, layer, (u, v))[:2]
        largest[center] = max(2*r, largest.get(center, 0))
    disks = [(*point, r) for point, r in largest.items()]
    for x, y, r in disks:
        # 最小 |p-c|²-r² 的圆负责该点。这样相交的圆也只扣一次。
        poly = [(x+i*r, y+j*r, 1) for i, j in [(-1,-1), (1,-1), (1,1), (-1,1)]]
        for u, v, s in disks:
            if (x, y) != (u, v):
                poly = clip(poly, (2*(x-u), 2*(y-v), u*u+v*v-s*s-x*x-y*y+r*r))
        if poly:
            yield (x, y, r), [cross(p, q) for p, q in edges(poly)]


def _covered(poly, disks):
    box = bounds(poly)
    for disk, lines in disks:
        x,y,r = disk
        if not overlap(box, (x-r,y-r,x+r,y+r)):
            continue
        piece = poly
        for line in lines:
            piece = clip(piece, line)
            if not piece:
                break
        if piece:
            yield piece, disk


def open_integral(poly, f, disks):
    if not poly:
        return 0.
    return float(integral(poly,f)) - fsum(disk_integral(p,f,d) for p,d in _covered(poly,disks))


def open_moments(poly, disks):
    """扣掉相交圆盘的并集。保留二阶矩供限深平面和挖方重心共同使用。"""
    p = poly[0]
    parts = []
    for q,r in zip(poly[1:], poly[2:]):
        area = dot(cross(p,q),r)/(2*p[2]*q[2]*r[2])
        parts.append(_triangle(area, p[0]/p[2], p[1]/p[2], q[0]/q[2], q[1]/q[2],
                               r[0]/r[2], r[1]/r[2]))
    for piece, disk in _covered(poly, disks):
        parts.append([-v for v in disk_moments(piece, disk)])
    return tuple(map(fsum, zip(*parts)))


def positive(poly, f):
    # 在整片恰等于阈值时，严格大于的面积为零。
    return clip(poly, f) if any(dot(f, p) > 0 for p in poly) else []


def zones(layer):
    for name, path in layer["lots"].items():
        for poly in convex_parts([world(24, layer, p) for p in path]):
            yield name, bounds(poly), poly


def integrate(scene, *, unlimited=False):
    item, layers = scene["item"], scene["layers"]
    if item == 1:
        from ._yards import yard
        return yard(layers, unlimited)
    if item == 2:
        from ._runway import runway
        return runway(layers, unlimited)
    if item == 3:
        from ._corridor import corridor
        return corridor(layers, unlimited, comparisons="substitution" not in scene)
    if item == 4:
        from ._staging import platform
        return platform(layers, unlimited)
    raise ValueError("挖方题号为 1–4")
