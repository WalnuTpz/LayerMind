from fractions import Fraction as F
from functools import lru_cache
from math import gcd, lcm
from .motion import PERIOD, SLOTS


READINGS = ((1, -1), (1, 1), (1, 0))

SINGLE_LIGHT = ("first_light", "second_light", "third_light")

CLEAR = 25  # 行程止于 24

AXES = ((1, 0), (0, 1), (1, 1), (1, -1))


def _hull(points):
    pts = sorted(set(points))
    if len(pts) <= 2:
        return tuple(pts)

    def chain(seq):
        stack = []
        for x, y in seq:
            while len(stack) > 1:
                a, b = stack[-2]
                c, d = stack[-1]
                if (x-a)*(d-b) < (y-b)*(c-a):
                    break
                stack.pop()
            stack.append((x, y))
        return stack[:-1]

    return tuple(chain(pts) + chain(reversed(pts)))


def _rect(poly):
    xs, ys = zip(*poly)
    x, y, u, v = min(xs), min(ys), max(xs), max(ys)
    return _hull([(x, y), (u, y), (u, v), (x, v)])


@lru_cache(512)
def _signals(poly, stage, model):
    """P、Q 放大两倍。三次读灯后的顶点都落在半格点，零读数保留在两侧。"""
    if model == "blind" or model in SINGLE_LIGHT and model != SINGLE_LIGHT[stage]:
        return (poly,)
    a, b = READINGS[stage]
    halves = []
    for sign in (-1, 1):
        out = []
        u, v = poly[-1]
        d = sign*(a*u+b*v)
        for x, y in poly:
            w = sign*(a*x+b*y)
            if d*w < 0:
                i, j, den = x*d-u*w, y*d-v*w, d-w
                assert i % den == j % den == 0
                out.append((i//den, j//den))
            if w >= 0:
                out.append((x, y))
            u, v, d = x, y, w
        if out:
            halves.append(_rect(out) if model == "box" else _hull(out))
    return tuple(halves)


@lru_cache(512)
def _next(poly, command, model):
    steps = [(2, 2*command), (-2, -2*command)]
    if model == "separate":
        steps += [(2, -2*command), (-2, 2*command)]
    return _hull((x+u, y+v) for x, y in poly for u, v in steps)


def _pieces(profile, fill):
    if fill:
        return [_hull(map(tuple, profile))]
    if len(profile) != 6:
        return [profile]
    a, b, c, d, e, f = profile
    joint = (a[0]+c[0]-b[0], c[1])
    return [(a, b, c, joint), (joint, d, e, f)]


def _normals(shape):
    for (x, z), (u, v) in zip(shape, shape[1:]+shape[:1]):
        a, b = v-z, x-u
        k = gcd(a, b) * (1 if a > 0 or (a == 0 and b >= 0) else -1)
        yield a//k, b//k


@lru_cache(8192)
def _bounds(p, q):
    bounds = []
    for a, b in dict.fromkeys((*AXES, *_normals(p), *_normals(q))):
        left = [a*x+b*y for x, y in p]
        right = [a*x+b*y for x, y in q]
        bounds.append((a, b, min(right)-max(left), max(right)-min(left)))
    return tuple(bounds)


def _obstacles(parts, fill):
    for name, ear in parts["front"].items():
        pieces = _pieces(ear["profile"], fill)
        for i, rib in enumerate(parts["liner"], 1):
            q = tuple(map(tuple, rib))
            bounds = tuple(_bounds(tuple(map(tuple, p)), q) for p in pieces)
            x0, z0 = (min(v)-max(u) for u, v in zip(zip(*ear["profile"]), zip(*rib)))
            x1, z1 = (max(v)-min(u) for u, v in zip(zip(*ear["profile"]), zip(*rib)))
            yield (name+str(i), x0-ear["angle"], x1-ear["angle"], z0, z1, ear["angle"], bounds)


@lru_cache(1024)
def _motion(path):
    """每段内用局部线性坐标，同时放大半格、半行程和三段各自的进度。"""
    steps = []
    for a, b in zip(path, path[1:]):
        t, z, x = a[:3]
        w, v, u = b[:3]
        j = t//8
        assert w <= 8*j+8
        scale = 16*lcm(t.denominator, w.denominator, z.denominator, x.denominator,
                       v.denominator, u.denominator)
        def unit(r):
            return r.numerator*(scale//r.denominator)
        f = (unit(t)-8*j*scale)//8
        g = (unit(w)-unit(t))//8
        x, z, u, v = unit(x), unit(z), unit(u), unit(v)
        steps.append((j, t, w, scale, x, z, u-x, v-z, f, g,
                      min(x, u)//scale, -(-max(x, u)//scale),
                      min(z, v)//scale, -(-max(z, v)//scale)))
    return tuple(steps)


@lru_cache(256)
def _stage(feed, drive, lift, ring, stroke, turn, j, last, command, mode):
    """按当前目标重读环形轨道。两种接法在阶段交界时位置相同。"""
    from .coupling import _base, _split, _interp

    # C 沿上次目标到本次目标匀速变化。每次指令的起点和终点都有图示时刻。
    a = 8*j
    raw = []
    for t, d, v, u in _base(feed, drive, lift):
        if a <= t <= a+8:
            c = stroke*(last+(command-last)*(t-a)/8)
            raw.append((t, d, v, u, c, 5*(v if mode == "uncoupled" else v-c)))
    step = PERIOD//(len(ring)-1)
    low, high = min(r[-1] for r in raw), max(r[-1] for r in raw)
    markers = range(int(low//step)*step, int(high)+1, step)

    def lookup(x):
        i, r = divmod(x % PERIOD, step)
        return ring[i] + (ring[i+1]-ring[i])*r/step

    u0 = lift[0][1]
    h0 = lookup(F(5*drive[0][1]))
    nodes = []
    switches = 0
    for t, d, v, u, c, rotor in _split(raw, 5, markers):
        h = lookup(rotor)
        node = (t, d, v+turn+d-c-u-h, u-u0, h-h0)
        gap = u-u0-h+h0
        if nodes and prev*gap < 0 and mode != "chord":
            nodes.append(_interp(nodes[-1], node, prev/(prev-gap)))
            switches += 1
        prev = gap
        nodes.append(node)
    return tuple((t, d-max(u, h)/2, x) for t, d, x, u, h in nodes), switches


def steering(parts, mode="full"):
    feed, drive, lift = (tuple(map(tuple, p)) for p in
                         (parts["feed"], parts["drive"], parts["sleeve"]["lift"]))
    ring = tuple(parts["sleeve"]["ring"])
    if mode == "axial":
        ring = (0,)*len(ring)
    stroke = parts["shaft"]["shift"]
    model = mode if mode in ("uncoupled", "chord") else "full"
    return {(j, last, c): _stage(feed, drive, lift, ring, stroke, parts["turn"], j, last, c, model)
            for j in range(3) for last in ((-1, 1) if j else (0,)) for c in (-1, 1)}


def _candidates(paths, obstacles, key, g, slots):
    """把一个动作在所有可能起始档的候选接触一次分派完。"""
    count = SLOTS[35]
    pitch = PERIOD//count
    stages = {s: {k: [] for k in paths} for s in slots}
    for action, (path, _) in paths.items():
        for j, t, w, scale, x, z, du, dv, f, df, lo, hi, top, bottom in _motion(path):
            err = g+j+1
            left, right = key+lo-err, key+hi+err
            low, high = top-err, bottom+err
            for label, xl, xh, zl, zh, angle, bounds in obstacles:
                if zl > high or zh < low:
                    continue
                for k in range(-((right-xl)//pitch), (xh-left)//pitch+1):
                    dest = stages.get(k % count)
                    if dest is not None:
                        origin = x+(key+angle+k*pitch)*scale
                        dest[action].append((t, w, scale, origin, z, du, dv, f, df, label, bounds))
    return stages


@lru_cache(8192)
def _support(poly, command, bounds, model):
    result = []
    for a, b, low, high in bounds:
        projections = [a*p+b*q for p, q in poly]
        rate = abs(a)+abs(b) if model == "separate" else abs(a+command*b)
        if model == "corners":
            rate = 0
        result.append((a, b, 2*low+min(projections), 2*high+max(projections), rate))
    return tuple(result)


def _window(planes, scale, x, z, du, dv, f, df):
    """T ∈ 凸条−凸块 + 段初偏差多边形 + 当前漂移线段。上下界分开裁剪。"""
    ln, ld, rn, rd = 0, 1, 1, 1
    for a, b, low, high, drift in planes:
        y, dy = a*x+b*z, a*du+b*dv
        for gap, step in ((low*scale//2-y-drift*f, dy+drift*df),
                          (y-high*scale//2-drift*f, drift*df-dy)):
            if step > 0:
                if gap*ld > ln*step:
                    ln, ld = gap, step
            elif step < 0:
                if -gap*rd < -step*rn:
                    rn, rd = -gap, -step
            elif gap > 0:
                return None
            if ln*rd > rn*ld:
                return None
    return ln, ld, rn, rd


def _hit(steps, poly, command, mode, early):
    best, pairs = CLEAR, set()
    model = "separate" if mode == "separate" else "full"
    for t, w, scale, x, z, du, dv, f, df, label, shapes in steps:
        if t > best:
            break
        for bounds in shapes:
            if mode == "corners":
                windows = (_window(_support((pt,), command, bounds, "corners"), scale,
                                   x-k*f, z-k*command*f, du-k*df, dv-k*command*df, f, df)
                           for pt in poly for k in (-1, 1))
                window = min((v for v in windows if v is not None),
                             key=lambda v: F(v[0], v[1]), default=None)
            else:
                planes = _support(poly, command, bounds, model)
                window = _window(planes, scale, x, z, du, dv, f, df)
            if window is None:
                continue
            if early and mode not in ("ticks", "knots", "tenths"):
                return t, pairs
            ln, ld, rn, rd = window
            at = t+(w-t)*F(ln, ld)
            if mode in ("ticks", "tenths", "knots"):
                if mode == "knots":
                    at = t if not ln else w
                else:
                    n = 1 if mode == "ticks" else 10
                    at = F(-(-n*at//1), n)
                if at > t+(w-t)*F(rn, rd):
                    continue
            if early:
                return at, pairs
            if at < best:
                best, pairs = at, set()
            if at == best:
                pairs.add(label)
    return best, pairs


def _slot_table(parts, slot):
    from .motion import phase

    key = phase(parts["shaft"])
    shapes = tuple(_obstacles(parts, False))
    return _candidates(steering(parts), shapes, key, parts["shaft"]["stop"], [slot])[slot]


def replay(parts, slot, commands):
    """对一份提交沿所有可能的灯色史执行。切开整个闭偏移区，不能漏掉零读数。"""
    if (type(slot) is not int or not 0 <= slot < SLOTS[35]
            or not isinstance(commands, list) or len(commands) != 14
            or not all(type(c) is int and c in (-1, 1) for c in commands)):
        return False
    table = _slot_table(parts, slot)

    def walk(stage, first, last, region):
        for j, poly in enumerate(_signals(region, stage, "full")):
            node = first+j
            command = commands[node]
            t, _ = _hit(table[stage, last, command], poly, command, "full", True)
            if t != CLEAR:
                return False
            if stage < 2 and not walk(stage+1, 2*(node+1), command, _next(poly, command, "full")):
                return False
        return True

    h = 2*parts["shaft"]["stop"]
    return walk(0, 0, 0, ((-h, -h), (h, -h), (h, h), (-h, h)))
