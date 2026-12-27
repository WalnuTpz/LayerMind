from collections import defaultdict
from functools import lru_cache


OUTER = ((1, 2), (3, 4), (5, 6), (7, 8), (9, 10))

SPLIT = ((1, 3), (2, 4), (5, 7), (6, 8))

STATIONS = (
    OUTER,
    SPLIT,
    ((1, 5), (2, 6), (3, 4), (7, 8)),
    ((1, 9), (2, 10), (3, 7), (4, 8)),
    ((1, 5), (2, 6), (3, 8), (4, 7)),
    SPLIT,
    OUTER,
)


def lengths(copper):
    table = {}
    for name, edges in copper.items():
        row = [0] * 7
        for z, *_ in edges:
            row[z] += 1
        table[name] = row
    return table


def adjacent(copper):
    """每层每个小格分别比较上下、左右两条铜边。"""
    owner = {edge: name for name, row in copper.items() for edge in row}
    conflicts = set()
    for (z, x, y, vertical), a in owner.items():
        b = owner.get((z, x + vertical, y + 1 - vertical, vertical))
        if b and b != a:
            conflicts.add((*sorted((a, b)), z))
    return tuple(sorted(conflicts))


@lru_cache(32)
def equipment(length_items, contacts):
    table = dict(length_items)
    near = defaultdict(int)
    for a, b, z in contacts:
        near[a, b] |= 1 << z
        near[b, a] |= 1 << z
    # 第 i 个 P 槽插入第 j 个 Q 插头时，两段铜线一起检查。
    names = [(f"P{i}", f"Q{j}") for i in range(1, 11) for j in range(1, 11)]
    loads = [tuple(x + y for x, y in zip(table[p], table[q])) for p, q in names]
    collision = []
    for p, q in names:
        row = []
        for a, b in names:
            flags = near[p, a] | near[p, b] | near[q, a] | near[q, b]
            row.append(tuple(z for z in range(7) if flags >> z & 1))
        collision.append(row)
    # 每层十条任务恰好分配该层全部铜边，任一颜色作业总时长不超过这层的总长度。
    span = max(map(sum, zip(*table.values())))
    return loads, collision, span


def _station(jobs, red, equipment):
    """按红升蓝降排出每个探头的时段。用一位表示一个不可用的整数时差。"""
    loads, collision, span = equipment

    def bank(order):
        ranges = []
        times = (0,) * 7
        for job in order:
            end = tuple(x + y for x, y in zip(times, loads[job]))
            ranges.append((job, times, end))
            times = end
        return ranges, max(times)

    first, r = bank(j for j in jobs if red[j % 10])
    second, b = bank(j for j in reversed(jobs) if not red[j % 10])
    forbidden = 0
    for i, u, v in first:
        for j, s, t in second:
            for z in collision[i][j]:
                # [u,v) 与 [s+d,t+d) 相交恰在 u-t < d < v-s。端点单独接触可行。
                lo = span + u[z] - t[z] + 1
                hi = span + v[z] - s[z]
                forbidden |= (1 << hi) - (1 << lo)
    return r, b, forbidden


def _cost(peaks, lag):
    return sum(max(r + max(0, -lag), b + max(0, lag)) for r, b in peaks)


def _jobs(p):
    return tuple(k * 10 + v - 1 for k, v in enumerate(p))


def _red(goal, slots):
    fixed = {goal[i - 1] for i in slots}
    return tuple(i in fixed for i in range(1, 11))


def play(start, swaps, goals, red_slots, equipment, lag):
    """重放交来的七站动作、给定启动时差与终态，不替作答者调整时差。"""
    if type(lag) is not int or type(swaps) is not list or len(swaps) != len(STATIONS):
        return None
    p, touched, batches = list(start), set(), []
    for station, group in zip(STATIONS, swaps):
        if type(group) is not list or len(group) > len(station):
            return None
        seen = set()
        for pair in group:
            if type(pair) is not list or len(pair) != 2 or any(type(k) is not int for k in pair):
                return None
            slots = i, j = tuple(sorted(pair))
            if slots not in station or slots in seen:
                return None
            seen.add(slots)
            touched.update(slots)
            p[i - 1], p[j - 1] = p[j - 1], p[i - 1]
        batches.append(_jobs(p))
    if tuple(p) not in goals or len(touched) != 10:
        return None
    red = _red(p, red_slots)
    span = equipment[2]
    peaks = []
    for batch in batches:
        r, b, forbidden = _station(batch, red, equipment)
        if -span < lag < span and forbidden >> (lag + span) & 1:
            return None
        peaks.append((r, b))
    return tuple(p), _cost(peaks, lag)
