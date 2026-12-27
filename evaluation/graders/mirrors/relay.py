from collections import defaultdict
from functools import lru_cache
from . import optics
from .receiver import DenseLayout
from .sweep import TRAVEL, DURATION


SLOTS = TRAVEL-DURATION


def offers(s, paths):
    """同一位置可在不同拍经过。先拍前只能准时或领先，接拍前只能准时或落后。"""
    bids = []
    loc = s["layers"][2]["lights"]
    for n, rays in paths.items():
        first, second = defaultdict(list), defaultdict(list)
        for k in rays:
            _, _, p, span = k
            table = first if span == 1 else second
            for t in (p-1, p):
                if 0 <= t < SLOTS:
                    table[t].append(k)
        for t, options in first.items():
            for x in options:
                for y in second[t]:
                    if x[0] != y[0] and not set(x[1]).intersection(y[1]):
                        bids.append((t, n, x, y))
    return sorted(bids, key=lambda row: (row[0], loc[row[1]], row[2:]))


def bearings(s, n, key):
    """以机身朝向为横轴。返回指向虚灯的两个整数向量，分别对应曝光首尾。"""
    first, second, third, last = s["layers"]
    c, ids, p, span = key
    x, y, u, v = first["cameras"][c]
    ex, ey = last["ends"][c]
    a, b = third["lights"][n]
    for i in reversed(ids):
        a, b = optics.reflect((a, b), second["mirrors"][i])

    def direction(pos):
        dx = TRAVEL*(a-x) - pos*(ex-x)
        dy = TRAVEL*(b-y) - pos*(ey-y)
        return u*dx+v*dy, u*dy-v*dx

    return direction(p), direction(p+span)


def rotation(a, b):
    """角度限在闭半圆内，两端相差 180°，叉积为零时仍须区分。"""
    cross = a[0]*b[1] - a[1]*b[0]
    if not a[0] and not b[0]:
        cross = b[1]-a[1] if a[1]*b[1] < 0 else 0
    return (cross > 0) - (cross < 0)


def follow(last, t, angles):
    """接上一次曝光，空档和跟拍中的静止都保留上一次非零转向。"""
    a, b = angles
    turn = rotation(a, b)
    if last is None:
        return t, b, turn, 0
    u, end, prev, changes = last
    gap = t-u-DURATION
    if gap < 1 or (gap == 1 and end[0]*a[0]+end[1]*a[1] < 0):
        return None
    shift = rotation(end, a)
    changes += (prev*shift < 0) + ((shift or prev)*turn < 0)
    return t, b, turn or shift or prev, changes


@lru_cache(None)
def _steps(state):
    """每机记已安排的进度差、距离下次可拍还差几拍。只与相机分工有关。"""
    rest = tuple((p, max(0, w-1)) for p, w in state)
    moves = []
    for a, (x, w) in enumerate(state):
        if w or x < 0:
            continue
        for b, (y, v) in enumerate(state):
            if a == b or v > 1 or y > 0:
                continue
            after = list(rest)
            after[a] = x-1, 2
            after[b] = y+1, 3
            moves.append(((a, b, x, y), tuple(after)))
    return rest, moves


def optimize(s, bids, *, limit=None, reset=False):
    """先放宽灯号和转向求后缀上界，再逐拍选灯和镜序。遍历全部最大拍摄方案。"""
    loc = s["layers"][2]["lights"]
    cams = sorted(s["layers"][0]["cameras"])
    names = sorted(loc, key=loc.get, reverse=True)
    bits = {n: 1 << i for i, n in enumerate(names)}
    groups = [defaultdict(list) for _ in range(SLOTS)]
    for i, (t, n, x, y) in enumerate(bids):
        a, b = cams.index(x[0]), cams.index(y[0])
        row = i, bits[n], bearings(s, n, x), bearings(s, n, y)
        if reset:
            # 对照只改变光路与镜头角度的计算位置，仍须完成交接并按时到达。
            for dx in (0, 1):
                for dy in (-1, 0):
                    groups[t][a, b, dx, dy].append(row)
        else:
            groups[t][a, b, x[2]-t, y[2]-t-1].append(row)

    @lru_cache(None)
    def bound(t, state):
        if t == SLOTS:
            return (-1 if any(p for p, w in state) else 0), ()
        idle, moves = _steps(state)
        choices = []
        for key, after in moves:
            rows = groups[t].get(key)
            if rows:
                size, _ = bound(t+1, after)
                if size >= 0:
                    choices.append((size+1, after, key[0], key[1], rows))
        size, _ = bound(t+1, idle)
        if size >= 0:
            choices.append((size, idle, None, None, None))
        choices.sort(key=lambda r: -r[0])
        return (choices[0][0] if choices else -1), choices

    head = [None]*len(cams)
    chain, plans = [], []
    best = (-1,)
    rosters, balanced = set(), set()
    count = calls = 0

    def visit(t, state, mask, peak, total):
        nonlocal best, count, calls
        calls += 1
        if limit and calls > limit:
            raise DenseLayout("整幅接力场景超出生成复核预算")
        size = len(chain)
        if t == SLOTS:
            if size > best[0]:
                count = 0
                rosters.clear()
            count += 1
            rosters.add(mask)
            if (size, -peak) > best[:2]:
                balanced.clear()
            if (size, -peak) >= best[:2]:
                balanced.add(mask)
            # 同灯数时，高位为 1 表示在第一个不同的坐标处选中了较小的灯。
            score = size, -peak, -total, mask
            if score > best:
                best = score
                plans.clear()
            if score == best:
                plans.append(chain.copy())
            return
        for remaining, after, a, b, rows in bound(t, state)[1]:
            if size+remaining < best[0]:
                break
            if not rows:
                visit(t+1, after, mask, peak, total)
                continue
            left, right = head[a], head[b]
            base = total - (left[3] if left else 0) - (right[3] if right else 0)
            for i, bit, x, y in rows:
                if mask & bit:
                    continue
                h = follow(left, t, x)
                if h is None:
                    continue
                k = follow(right, t+1, y)
                if k is None:
                    continue
                head[a], head[b] = h, k
                chain.append(i)
                visit(t+1, after, mask | bit, max(peak, h[3], k[3]), base+h[3]+k[3])
                chain.pop()
                head[a], head[b] = left, right

    try:
        visit(0, ((0, 0),)*len(cams), 0, 0, 0)
    finally:
        bound.cache_clear()

    def positions(mask):
        return sorted(loc[n] for n in names if bits[n] & mask)

    return dict(plans=sorted(plans), peak=-best[1], total=-best[2], schedules=count,
                rosters=len(rosters), balanced=len(balanced), coordinate_only=positions(max(rosters)))


def options(s, paths, independent=False, limit=None):
    if independent:
        from .relay_check import verify
        bids, setup = verify(s, paths, limit=limit)
        if bids != offers(s, paths):
            raise ValueError("两种程序得到的可选交接不同")
    else:
        bids = offers(s, paths)
        if limit and len(bids) > 2150:
            raise DenseLayout("整幅接力场景的交接组合过多")
        setup = optimize(s, bids, limit=limit)
    selected = defaultdict(set)
    for plan in setup["plans"]:
        for i in plan:
            t, n, x, y = bids[i]
            selected[n].add((x, y))
    loc = s["layers"][2]["lights"]
    setup.update(agenda=[[bids[i][0], *loc[bids[i][1]]] for i in setup["plans"][0]],
                 pairings=len(bids), local_union=len({n for _, n, _, _ in bids}))
    return {n: sorted(pairs) for n, pairs in selected.items()}, setup
