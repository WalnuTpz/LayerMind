from functools import lru_cache
from itertools import combinations, permutations, product
import numpy as np
from shapely.geometry import LineString, box


@lru_cache(1)
def _all():
    # 逐条保留指令，逐个漏拍重放，不合并计划或事故。
    programs = []
    for sets in combinations(range(18), 9):
        w = "".join("X" if j in sets else "Y" for j in range(18))
        if all(len(set(w[j : j + 4])) > 1 for j in range(15)):
            programs.append(w)
    matrix = np.array([list(w) for w in programs])
    toggles = (matrix[:, 1:] != matrix[:, :-1]).sum(axis=1)
    # 每条指令维护 19 条独立轨迹。每个方向累计实际执行的指令数。
    steps = np.zeros((19, len(programs), 19, 2), dtype=np.int8)
    for i in range(18):
        steps[i + 1] = steps[i]
        for axis, c in enumerate("XY"):
            steps[i + 1, :, :, axis] += (matrix[:, i] == c)[:, None] & (np.arange(19) != i + 1)

    def code(t):
        # x,y 分别用起点位移 0..9 和本次曝光内位移 0..3 编号。
        x, y = steps[t].transpose(2, 0, 1)
        u, v = (steps[t + 3] - steps[t]).transpose(2, 0, 1)
        return (x.astype(np.int16) * 4 + u) * 40 + y * 4 + v

    return programs, toggles, [None] + [code(t) for t in range(1, 16)]


def _barriers(s):
    for axis in range(2):
        group = [seg for seg in s["layers"][0]["screens"] if seg[0][axis] == seg[1][axis]]
        for begin, span in product(range(10), range(4)):
            if begin + span > 9:
                continue
            for a, b in group:
                sign = 1 if a[axis] < 13 else -1
                p, q = a.copy(), b.copy()
                p[axis] += sign * begin
                q[axis] += sign * (begin + span)
                yield axis, begin * 4 + span, box(*p, *q) if span else LineString([p, q])


def _trace(s, paths, initial):
    cameras = s["layers"][0]["cameras"]
    barriers = list(_barriers(s))
    for n, options in paths.items():
        location = s["layers"][2]["lights"][n]
        for k, mid in options.items():
            if any(pair[0] == k[0] for pair in initial.get(n, {})):
                continue
            line = LineString([cameras[k[0]][:2], *mid, location])
            usable = np.ones((2, 40), bool)
            for axis, h, shape in barriers:
                if line.distance(shape) <= 1e-8:
                    usable[axis, h] = False
            yield n, k, np.logical_and.outer(*usable).ravel()


def verify(s, paths, initial):
    codes, toggles, traces = _all()
    lamps = sorted(paths)
    covers = {cam: np.zeros(1600, np.uint64) for cam in "PQR"}
    possible = list(_trace(s, paths, initial))
    for n, k, good in possible:
        covers[k[0]][good] |= 1 << lamps.index(n)

    counts = []
    either = 0
    best = None
    for perm in permutations("PQR"):
        a, b, c = perm
        maximum = 0
        for t in range(1, 6):
            lit = covers[a][traces[t]] | covers[b][traces[t + 5]] | covers[c][traces[t + 10]]
            sure = np.bitwise_and.reduce(lit, axis=1)
            either |= int(np.bitwise_or.reduce(sure))
            values = np.bitwise_count(sure)
            top = int(values.max())
            maximum = max(maximum, top)
            ids = np.flatnonzero(values == top)
            # codes 来自 X 的位置的字典序，先出现 X 的排在前面。
            i = int(ids[np.argmin(toggles[ids])])
            proposal = (-top, int(toggles[i]), t, "".join(perm), codes[i], i, int(sure[i]))
            if best is None or proposal < best:
                best = proposal
        counts.append(maximum)

    _, changes, start, order, moves, i, winners = best
    by_lamp = {n: [] for j, n in enumerate(lamps) if winners >> j & 1}
    for n, k, good in possible:
        if n in by_lamp:
            success = good[traces[start + 5 * order.index(k[0])][i]]
            if success.any():
                by_lamp[n].append((k, set(np.flatnonzero(success))))
    valid = {}
    for n, paths_here in by_lamp.items():
        # 穷举获胜灯的光路子集。每条光路至少有一次独自负责。
        result = []
        for size in range(1, len(paths_here) + 1):
            for option in combinations(paths_here, size):
                hits = [marks for k, marks in option]
                if len(set.union(*hits)) == 19 and all(
                    row - set().union(*hits[:j], *hits[j + 1 :]) for j, row in enumerate(hits)
                ):
                    result.append(tuple(sorted(k for k, _ in option)))
        valid[n] = sorted(result, key=lambda q: (len(q), q))
    return valid, dict(
        moves=moves,
        order=order,
        start=start,
        changes=changes,
        counts=counts,
        schedules=len(codes) * 30,
        local_union=either.bit_count(),
        multi=sum(len(opts[0]) > 1 for opts in valid.values()),
    )
