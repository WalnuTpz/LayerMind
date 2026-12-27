from collections import defaultdict
from functools import lru_cache
from itertools import accumulate
from math import atan2, pi
from operator import or_
from .optics import _reverse
from .receiver import DenseLayout
from .sweep import TRAVEL


def _pairs(s, paths):
    loc = s["layers"][2]["lights"]
    rows = []
    for n, pool in paths.items():
        for x in pool:
            if x[3] != 1:
                continue
            for y in pool:
                if y[3] != 3 or y[0] == x[0] or len(set(x[1]+y[1])) != 4:
                    continue
                for t in range(max(0, x[2]-1, y[2]-1), min(TRAVEL-3, x[2], y[2])+1):
                    rows.append((t, n, x, y))
    return sorted(rows, key=lambda r: (r[0], loc[r[1]], r[2:]))


def _angles(s, n, k):
    """由反向折线的第一段直接量取方向，按机身前方半圆计角。"""
    first, second, third, last = s["layers"]
    c, ids, p, span = k
    x, y, u, v = first["cameras"][c]
    ex, ey = last["ends"][c]

    def measure(j):
        cam = [x+(ex-x)*j/TRAVEL, y+(ey-y)*j/TRAVEL, u, v]
        a, b = _reverse(cam, third["lights"][n], ids, second["mirrors"], [])[1]
        dx, dy = a-cam[0], b-cam[1]
        return atan2(u*dy-v*dx, u*dx+v*dy)

    return measure(p), measure(p+span)


def verify(s, paths, *, limit=None):
    bids = _pairs(s, paths)
    loc = s["layers"][2]["lights"]
    cams = sorted(s["layers"][0]["cameras"])
    # 各相机独立建表。给定后续第一次开拍，列出能直接接在它前面的所有交接。
    shots = defaultdict(list)
    times = [0]*(TRAVEL-2)
    angles = {}
    for i, (t, n, x, y) in enumerate(bids):
        times[t] |= 1 << i
        for start, k in ((t, x), (t+1, y)):
            c, _, pos, span = k
            if (n, k) not in angles:
                angles[n, k] = _angles(s, n, k)
            # 拍摄结束位置减去结束时刻。此后至下次开拍每拍走一段。
            shots[c, pos+span-start-2].append((i, start+2, angles[n, k][1]))

    @lru_cache(None)
    def previous(c, start, pos, angle):
        mask = 0
        for i, end, direction in shots[c, pos-start]:
            if end < start and (start-end > 1 or abs(angle-direction) <= pi/2+1e-10):
                mask |= 1 << i
        return mask

    # 每个状态含各机尚可作为最后一次拍摄的行，以及哪些相机必须再拍才能接回起点。
    root = tuple(sum(1 << i for i, _, _ in shots[c, 0]) for c in cams)
    earlier = list(accumulate(times, or_, initial=0))
    uses = [sum(1 << i for (name, _), group in shots.items() if name == c for i, _, _ in group)
            for c in cams]
    update, turns = [], []
    for t, n, x, y in bids:
        changes = []
        for start, k in ((t, x), (t+1, y)):
            a = cams.index(k[0])
            changes.append((a, k[2] != start, previous(k[0], start, k[2], angles[n, k][0])))
        update.append(changes)
        turns.append((angles[n, x], angles[n, y]))

    @lru_cache(None)
    def upper(t, need, masks):
        if t < 0:
            return (-1 if need else 0), ()
        # 暂时允许灯号重复，所得最多交接数给倒序枚举提供上界。
        legal = times[t]
        for active, involved in zip(masks, uses):
            legal &= active | ~involved
        keep = tuple(m & earlier[t] for m in masks)
        possible = []
        value = upper(t-1, need, keep)[0]
        if value >= 0:
            possible.append((value, None, need, keep))
        while legal:
            bit = legal & -legal
            legal ^= bit
            i = bit.bit_length()-1
            todo, pred = need, list(keep)
            for a, required, group in update[i]:
                pred[a] = group
                todo = todo | (1 << a) if required else todo & ~(1 << a)
            prior = tuple(pred)
            value = upper(t-1, todo, prior)[0]
            if value >= 0:
                possible.append((value+1, i, todo, prior))
        possible.sort(key=lambda v: -v[0])
        return (possible[0][0] if possible else -1), possible

    best = None
    plans, suffix, taken, positions = [], [], set(), {}
    traces = {c: [] for c in cams}
    calls = count = 0

    def walk(t, need, masks):
        nonlocal best, calls, count
        calls += 1
        if limit and calls > limit:
            raise DenseLayout("逆向拼接超出生成复核预算")
        if t < 0:
            roster = tuple(sorted(tuple(loc[n]) for n in taken))
            costs = []
            for trace in traces.values():
                signs = [v > u for u, v in zip(trace, trace[1:]) if abs(u-v) > 1e-10]
                costs.append(sum(a != b for a, b in zip(signs, signs[1:])))
            value = -len(roster), max(costs), sum(costs), roster
            if best is None or value[0] < best[0]:
                positions.clear()
                count = 0
            positions[roster] = min(positions.get(roster, max(costs)), max(costs))
            count += 1
            if best is None or value < best:
                best = value
                plans.clear()
            if value == best:
                plans.append(suffix[::-1])
            return
        for size, i, todo, prior in upper(t, need, masks)[1]:
            if best and len(suffix)+size < -best[0]:
                break
            if i is None:
                walk(t-1, todo, prior)
                continue
            _, n, x, y = bids[i]
            if n in taken:
                continue
            taken.add(n)
            suffix.append(i)
            for k, angles_pair in zip((x, y), turns[i]):
                traces[k[0]].extend(reversed(angles_pair))
            walk(t-1, todo, prior)
            for k in (x, y):
                del traces[k[0]][-2:]
            suffix.pop()
            taken.remove(n)

    try:
        walk(len(times)-1, 0, root)
    finally:
        upper.cache_clear()
        previous.cache_clear()
    return bids, dict(plans=sorted(plans), peak=best[1], total=best[2], schedules=count,
                      rosters=len(positions), balanced=sum(p == best[1] for p in positions.values()),
                      coordinate_only=list(map(list, min(positions))))
