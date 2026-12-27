from fractions import Fraction
from functools import lru_cache
from itertools import count
from math import lcm
from ._integral import ONE, bounds, clip, dot, integral, intersect, overlap, shift, world
from ._plans import ZONES
from ._yards import _surfaces


BANDS = 12


def _translate(poly, dx):
    return [(x + dx * w, y, w) for x, y, w in poly]


def _gang(layers):
    # 把三条宽 8 米的路幅平移到同一片局部坐标域。每片同时持有三个高度差。
    lanes = [[], [], []]
    for p, (a, b, c, d) in _surfaces(layers, 24):
        for i, dest in enumerate(lanes):
            part = clip(clip(p, (1, 0, -16 * i)), (-1, 0, 16 * (i + 1)))
            if part:
                local = _translate(part, -16 * i)
                dest.append((bounds(local), local, (a, b, c + 16 * i * a, d)))
    for box, first, f in lanes[0]:
        for region, second, g in lanes[1]:
            if not overlap(box, region):
                continue
            common = intersect(first, second)
            if common:
                for other, third, h in lanes[2]:
                    if overlap(box, other) and overlap(region, other):
                        part = intersect(common, third)
                        if part and integral(part, ONE):
                            yield part, (f, g, h)


def _pieces(polygon, fields, stats, passes=()):
    """各片内部，三处各自达标的最少次数固定。"""
    if not fields:
        yield polygon, passes
        return
    f = fields[0]
    for n in count():
        cut = shift(f, 5 * n)
        values = [dot(cut, p) for p in polygon]
        if max(values) <= 0:
            yield from _pieces(polygon, fields[1:], stats, passes + (n,))
            return
        if min(values) < 0:
            stats["extra_contours" if n else "cut_fill_splits"] += 1
            left = clip(polygon, tuple(-t for t in cut[:3]))
            yield from _pieces(left, fields[1:], stats, passes + (n,))
            polygon = clip(polygon, cut)


def _groups(passes):
    """联动时同组各刀头的次数下限，取自身需求和邻头传来的要求中的最大值。"""
    x, y, z = passes
    return (
        (max(x, y - 1, z - 2), max(y, x - 1, z - 1), max(z, y - 1, x - 2)),
        (x, max(y, z - 1), max(z, y - 1)),
        (max(x, y - 1), max(y, x - 1), z),
        passes,
    )


def _table(layers):
    cells = []
    for z, name in enumerate(ZONES):
        poly = [world(24, layers[2], p) for p in layers[2]["lots"][name]]
        for j in range(3):
            region = _translate(poly, -16 * j)
            for band in range(BANDS):
                tile = clip(clip(region, (0, 1, -4 * band)), (0, -1, 4 * (band + 1)))
                if tile and overlap(bounds(tile), (0, 0, 16, 48)):
                    cells.append((band, z, j, bounds(tile), tile))
    zero = Fraction(0)
    tab = [[[zero] * 4 for _ in range(4)] for _ in range(BANDS)]
    stats = dict(fragments=0, cut_fill_splits=0, extra_contours=0)
    for poly, fields in _gang(layers):
        box = bounds(poly)
        candidates = [(b, z, j, bb, t) for b, z, j, bb, t in cells if overlap(box, bb)]
        for piece, p in _pieces(poly, fields, stats):
            if not any(p):
                continue
            rect = bounds(piece)
            groups = _groups(p)
            for b, z, j, r, t in candidates:
                if not overlap(r, rect):
                    continue
                area = integral(intersect(piece, t), ONE)
                if not area:
                    continue
                stats["fragments"] += 1
                for m, counts in enumerate(groups):
                    if counts[j]:
                        tab[b][m][z] += counts[j] * area / 80
    return tab, stats


def _next(code):
    yield 0
    if not code or not code[-1]:
        yield 1
        yield 2
    elif len(code) < 2 or not code[-2]:
        yield code[-1]


def legal_modes(s):
    if not isinstance(s, str) or len(s) != BANDS or set(s) - set("012"):
        return False
    return not any(token in s for token in ("12", "21", "111", "222"))


def _volumes(table, seq):
    return {k: float(sum(t[m][i] for t, m in zip(table, seq, strict=True))) for i, k in enumerate(ZONES)}


def _program(table):
    loads = tuple(tuple(sum(m) for m in band[:3]) for band in table)
    best, local, light, summary = _search(loads)
    return best, dict(
        summary,
        local_m3=_volumes(table, local),
        min_volume_m3=_volumes(table, light),
        loads_m3=[[float(x) for x in row] for row in loads],
    )


@lru_cache(maxsize=12)
def _search(loads):
    # 统一以 1/(D*6^12) m³ 为单位。第 i 段结束后，即使每次都除以 2 或 3，
    # 仍为 6^(12-i) 的倍数。在精确比较完成前不转换为浮点数。
    den = lcm(*(amount.denominator for row in loads for amount in row))
    unit = den * 6**BANDS
    demand = [[int(v * unit) for v in row] for row in loads]

    def step(c, m):
        p, total, code, rest = c
        volume = demand[len(code)][m]
        filled = (rest // 2 if not m else (rest // 3) * 2) + volume
        return max(p, filled), total + volume, code + (m,), filled

    def search(state):
        if len(state[2]) == BANDS:
            yield state
        else:
            for m in _next(state[2]):
                yield from search(step(state, m))

    start = (0, 0, (), 0)
    local = start
    for _ in loads:
        local = min(step(local, m) for m in _next(local[2]))
    options = list(search(start))
    peak, total, best, _ = min(options)
    light = min(options, key=lambda a: a[1:3])
    gap = min(
        ((p - peak if p != peak else v - total) for p, v, _, _ in options if (p, v) != (peak, total)),
        default=None,
    )

    def text(seq):
        return "".join(map(str, seq))

    return (
        best,
        local[2],
        light[2],
        dict(
            modes=text(best),
            peak=peak / unit,
            candidates=len(options),
            peak_ties=sum(p == peak for p, *_ in options),
            volume_ties=sum((p, v) == (peak, total) for p, v, *_ in options),
            margin_m3=None if gap is None else gap / unit,
            local_modes=text(local[2]),
            local_peak=local[0] / unit,
            min_volume_modes=text(light[2]),
            min_volume_peak=light[0] / unit,
        ),
    )


def peak_for(costs, modes):
    peak = stored = 0
    for row, m in zip(costs, modes, strict=True):
        stored = stored * (0.5 if m == "0" else 2 / 3) + row[int(m)]
        peak = max(peak, stored)
    return peak


def runway(layers, unlimited):
    table, stats = _table(layers)
    best, results = _program(table)
    amounts = _volumes(table, best)
    solo = _volumes(table, [3] * BANDS)
    stats["challenge"] = dict(
        independent_heads_m3=solo,
        linked_m3=_volumes(table, [0] * BANDS),
        extra_m3={z: amounts[z] - solo[z] for z in ZONES},
        **results,
    )
    return (solo if unlimited else amounts), stats
