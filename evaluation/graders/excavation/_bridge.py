from functools import lru_cache
from math import lcm
import numpy as np


N = 12

CELLS = np.arange(N * N)

DIAG = CELLS % N + CELLS // N

LIMIT = 4

CLOSED = 7  # 坑底最高 4+2 分米。7 单独表示施工后不挖的轨道格。

UNIT = 1 << 40

SLACK = len(CELLS)


def legal_route(route):
    if (
        not isinstance(route, list)
        or len(route) != 2
        or any(type(r) is not str or len(r) != 22 or r.count("E") != 11 or r.count("N") != 11 for r in route)
    ):
        return False
    previous, width = False, 0
    for k, (a, b) in enumerate(zip(*route, strict=True), 1):
        if previous and a != b:
            return False
        previous = a != b
        width += (a == "E") - (b == "E")
        if k < 22 and not 1 <= width <= LIMIT:
            return False
    return True


def stations(route):
    if not legal_route(route):
        raise ValueError("轨道未满足起终点、步序、伸缩或间隔要求")
    positions = [[0, *np.cumsum([1 if k == "E" else N for k in path])] for path in route]
    return np.array(positions, dtype=np.int16).T


def directions(cells):
    return ["".join("E" if d == 1 else "N" for d in steps) for steps in np.diff(cells.T)]


@lru_cache(1)
def halves():
    """每站记录先向东、先向北的两条轨道的格号。沿同一条斜线找接头。"""
    paths = np.zeros((1, 1, 2), dtype=np.int16)
    lock = np.zeros(1, bool)
    for _ in range(N - 1):
        ways, locks = [], []
        for i, j in ((1, 1), (1, N), (N, 1), (N, N)):
            end = paths[:, -1] + [i, j]
            width = end[:, 0] % N - end[:, 1] % N
            ok = (width > 0) & (width <= LIMIT)
            if i != j:
                ok &= ~lock
            ways.append(np.concatenate([paths[ok], end[ok, None]], axis=1))
            locks.append(np.full(ok.sum(), i != j))
        paths = np.vstack(ways).astype(np.int16)
        lock = np.hstack(locks)
    # 旋转 180° 后交换两轨，得到从相遇点到终点的半程。若两半紧邻接头
    # 的一步都要伸缩，连接后会连续伸缩，不能配对。
    reverse = N * N - 1 - paths[:, ::-1, ::-1]
    ends = paths[:, -1, 0] * (N * N) + paths[:, -1, 1]
    _, n = np.unique(ends, return_counts=True)
    groups = np.split(np.argsort(ends, kind="stable"), n.cumsum()[:-1])
    back = {tuple(reverse[idx[0], 0]): idx for idx in groups}
    pairs = [(idx, back[tuple(paths[idx[0], -1])]) for idx in groups]
    count = sum(len(i) * len(j) - int(lock[i].sum() * lock[j].sum()) for i, j in pairs)
    return paths, reverse, lock, pairs, count


class Floor:
    """一站的两格等高，合成一个顶点。相邻站间有长度为 1 的额外连接。"""

    def __init__(self, raw, base, distance):
        self.base = base.astype(np.int8)
        delta = CELLS[:, None] % N - CELLS % N
        valid = (DIAG[:, None] == DIAG) & (delta >= 0) & (delta <= LIMIT)
        u, v = np.nonzero(valid)
        self.serial = np.zeros(valid.shape, np.int16)
        self.serial[u, v] = np.arange(len(u))
        lower = np.maximum(raw + 2, base)
        self.minimum = np.maximum(lower[u], lower[v]).astype(np.int8)
        # 从一站到底图的距离取两端中较短者。两站可经底图任意两端相连，
        # 也可沿连续的支座以每站 1 分米传递约束。
        self.distance = np.minimum(distance[u], distance[v]).astype(np.int8)
        via_floor = np.minimum(self.distance[:, u], self.distance[:, v])
        self.edges = np.minimum(via_floor, abs(DIAG[u, None] - DIAG[u])).astype(np.int8)

    def evaluate(self, paths, mode="full"):
        """部分方案只加已有的轨道约束，故每个格的可挖量都是完工后的上界。"""
        if mode not in ("full", "footprint", "station"):
            raise ValueError("未知的便道对照条件")
        a, b = paths.transpose(2, 0, 1)
        ids = self.serial[a, b]
        h = self.minimum[ids]
        if mode == "full":
            edges = self.edges[ids[:, :, None], ids[:, None, :]]
            for _ in range(h.shape[1] - 1):
                new = np.max(h[:, :, None] - edges, axis=1)
                if np.array_equal(h, new):
                    break
                h = new
        floor = np.broadcast_to(self.base, (len(a), N * N)).copy()
        if mode != "footprint":
            for value, edge in zip(h.T, ids.T, strict=True):
                np.maximum(floor, value[:, None] - self.distance[edge], out=floor)
        rows = np.arange(len(paths))[:, None]
        floor[rows, a] = floor[rows, b] = CLOSED
        return floor


class Book:
    """体积以统一公分母精确比较。向下取整的定点数只用于筛选不可能胜出的路线。"""

    def __init__(self, table):
        den = lcm(*(v.denominator for z in table for q in z.values() for v in q.values()))
        cells = np.zeros((4, N * N, 14), dtype=object)
        for z, zone in enumerate(table):
            for c, levels in zone.items():
                for f, v in levels.items():
                    cells[z, c, f + 6] = int(v * den)
        nominal = list(cells.max(axis=2).sum(axis=1))
        if min(nominal) <= 0:
            raise ValueError("不留便道时各区均须有挖方")
        self.common = lcm(*nominal)
        self.rows = []
        for values, scale in zip(cells, nominal, strict=True):
            ids = np.flatnonzero(values.max(axis=1))
            table = values[ids].ravel()
            coarse = (table * UNIT // scale).astype(np.int64)
            self.rows.append((ids, 14 * np.arange(len(ids)) + 6, table, coarse, self.common // scale))

    def upper(self, floors, region=None):
        """每个分区的保留比例向下截断，误差严格小于 SLACK 个定点单位。"""
        totals = []
        for idx, key, _, ticks, _ in self.rows:
            if region is not None:
                key, idx = key[region[idx]], idx[region[idx]]
            totals.append(ticks[key + floors[:, idx]].sum(axis=1))
        return np.array(totals)

    def choose(self, paths, floors):
        """从这批中求精确的最高比例、最大总量与最小步序。"""
        coarse = self.upper(floors)
        low = coarse.min(axis=0)
        take = np.flatnonzero(low >= low.max() - SLACK)
        near = coarse[:, take]
        levels = floors[take]
        # 极小差距或精确平局都不能凭浮点数决定。先只算有机会成为最低比例的区。
        worst = np.full(len(take), self.common, dtype=object)
        for z, (ids, key, values, _, factor) in enumerate(self.rows):
            possible = near[z] <= low[take] + SLACK
            if possible.any():
                amount = values[key + levels[possible][:, ids]].sum(axis=1)
                worst[possible] = np.minimum(worst[possible], amount * factor)
        share = max(worst)
        keep = take[worst == share]
        total = sum(values[key + floors[keep][:, ids]].sum(axis=1) for ids, key, values, _, _ in self.rows)
        gross = max(total)
        equal = keep[total == gross]
        # 单条轨道的格号正序就是在第一处不同时优先向东。
        tied = paths[equal].transpose(0, 2, 1).reshape(len(equal), -1)
        best = equal[np.lexsort(tied.T[::-1])[0]]
        return (-share, -gross, directions(paths[best])), share * UNIT // self.common, floors[best].copy()


def _heads(own, other, rows):
    # 仅挑选可行下界。没有选中的方案仍将完整参加下方的界内比较。
    est = own[:, rows] + other.max(axis=1, keepdims=True)
    guess = est.min(axis=0) + est.sum(axis=0) // 16
    return rows[np.argsort(-guess, kind="stable")[:6]]


def search(floor, book, mode="full"):
    front, back, lock, pairs, count = halves()
    left = floor.evaluate(front, mode)
    right = floor.evaluate(back, mode)
    # 每个格只计一次。西南半按前半路线的结果估计，东北半由后半路线估计。
    a = book.upper(left, DIAG < N)
    b = book.upper(right, DIAG >= N)
    best, bound, levels = None, -1, None
    evaluated = 0

    def improve(i, j):
        nonlocal best, bound, levels, evaluated
        paths = np.concatenate([front[i], back[j, 1:]], axis=1)
        expanded = floor.evaluate(paths, mode)
        record, cutoff, actual = book.choose(paths, expanded)
        evaluated += len(expanded)
        if best is None or record < best:
            best, bound, levels = record, cutoff, actual

    seeds = []
    for i, j in pairs:
        x = _heads(a, b[:, j], i)
        y = _heads(b, a[:, i], j)
        r, t = np.where(~lock[x, None] | ~lock[y])
        seeds.extend(zip(x[r], y[t]))
    if seeds:
        improve(*np.asarray(seeds).T)

    for rows, cols in pairs:
        i = rows[(a[:, rows] + b[:, cols].max(axis=1, keepdims=True)).min(axis=0) >= bound - SLACK]
        if not len(i):
            continue
        j = cols[(b[:, cols] + a[:, i].max(axis=1, keepdims=True)).min(axis=0) >= bound - SLACK]
        if not len(j):
            continue
        for u in range(0, len(i), 128):
            group = i[u : u + 128]
            possible = ~lock[group, None] | ~lock[j]
            for z in range(4):
                possible &= a[z, group, None] + b[z, j] >= bound - SLACK
            p, q = np.where(possible)
            if not len(p):
                continue
            x, y = group[p], j[q]
            if len(x) > 2048:
                high = (a[:, x] + b[:, y]).min(axis=0)
                subset = np.argpartition(-high, 24)[:24]
                improve(x[subset], y[subset])
                viable = high >= bound - SLACK
                x, y = x[viable], y[viable]
            for v in range(0, len(x), 2048):
                l, r = x[v : v + 2048], y[v : v + 2048]
                if mode != "footprint":
                    # 两侧单独抬升的高度逐格取大值，可进一步收紧上界。
                    keep = book.upper(np.maximum(left[l], right[r])).min(axis=0) >= bound - SLACK
                    l, r = l[keep], r[keep]
                if len(l):
                    improve(l, r)
    return best[-1], levels, dict(candidate_pairs=count, individual_evaluations=evaluated)
