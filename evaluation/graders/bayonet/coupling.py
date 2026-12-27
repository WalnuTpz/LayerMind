from fractions import Fraction as F
from functools import lru_cache


def _interp(a, b, f):
    return tuple(l + (r-l)*f for l, r in zip(a, b))


def _profile(chart, x):
    for (u, y), (v, z) in zip(chart, chart[1:]):
        if x <= v:
            return y + F(x-u, v-u)*(z-y)
    raise ValueError(x)


def _split(path, col, grid):
    for a, b in zip(path, path[1:]):
        yield a
        l, r = a[col], b[col]
        lo, hi = sorted((l, r))
        for x in (grid if r >= l else reversed(grid)):
            if lo < x < hi:
                yield _interp(a, b, (x-l)/(r-l))
    yield path[-1]


@lru_cache(128)
def _base(feed, drive, lift):
    times = sorted({F(t) for t, y in feed + drive})
    points = [(t, _profile(feed, t), _profile(drive, t)) for t in times]
    return tuple((t, z, a, _profile(lift, z))
                 for t, z, a in _split(points, 1, [x for x, _ in lift]))
