from functools import lru_cache
from heapq import heappop, heappush
from itertools import accumulate
from math import lcm
import numpy as np
from ._integral import ONE, cross, dot, edges, faces, integral, intersect, outside, overlap, positive, shift, world, zones
from ._plans import CAPS, ZONES
from ._bridge import Book, Floor, search, stations


N = 12

RESERVE = 6  # 旧版单线的高度下限，也是双轨支座可能达到的最高下限，dm

CLOSED = RESERVE + 1  # 仅用作体积表中“不挖”的下标，不沿边传播


def _cell(box):
    return round(box[0]/4) + N*round(box[1]/4)


def _distances(shoulders):
    """共边中点决定边长，零长边照常参与最短路。"""
    graph = [[] for _ in range(N*N)]
    for u in range(N*N):
        x, y = u % N, u // N
        for v, p in ((u+1, (4*x+4, 4*y+2, 1)), (u+N, (4*x+2, 4*y+4, 1))):
            if v >= N*N or v == u+1 and x == N-1:
                continue
            weight = next((i for i, poly in enumerate(shoulders)
                           if all(dot(cross(a,b), p) >= 0 for a,b in edges(poly))), 3)
            graph[u].append((v, weight))
            graph[v].append((u, weight))

    def shortest(start):
        d = [100] * len(graph)
        d[start] = 0
        queue = [(0, start)]
        while queue:
            cost, u = heappop(queue)
            if d[u] == cost:
                for v, w in graph[u]:
                    if cost+w < d[v]:
                        d[v] = cost+w
                        heappush(queue, (cost+w, v))
        return d
    return np.array([shortest(u) for u in range(len(graph))], dtype=np.int16)


def _without(parts, mask):
    for part in parts:
        if intersect(part, mask):
            yield from outside(part, mask)
        else:
            yield part


def _allowed(poly, masks):
    # 按管带实际轮廓分出不动土、限深 3、限深 6 和无限深四种区域。
    parts = [poly]
    for core in masks["core"]:
        parts = list(_without(parts, core))
    for cap, band in zip(CAPS, masks["apron"]):
        for part in parts:
            if cut := intersect(part, band):
                yield cut, cap
        parts = list(_without(parts, band))
    for part in parts:
        yield part, None


def _table(layers, base, masks, unlimited, stats):
    # 每区每格在各个可能控制高度下的体积，单位为 1/40 m³。
    table = [{} for _ in ZONES]
    lots = list(zones(layers[2]))
    pits = list(faces(24, layers[1]))
    for box, face, height, _ in faces(24, layers[0]):
        for other, pit, _, _ in pits:
            if not overlap(box, other):
                continue
            cell = _cell(other)
            first = int(base[cell])
            for name, area, boundary in lots:
                if not overlap(box, area):
                    continue
                poly = intersect(intersect(face, pit), boundary)
                if not poly or not integral(poly, ONE):
                    continue
                stats["fragments"] += 1
                level = shift(height, first)
                stats["cut_fill_splits"] += min(dot(level,p) for p in poly) < 0 < max(
                    dot(level,p) for p in poly)
                values = table[ZONES.index(name)].setdefault(cell, {})
                for part, cap in _allowed(poly, masks):
                    if cap is not None:
                        f = shift(level, cap)
                        stats["extra_contours"] += min(dot(f,p) for p in part) < 0 < max(
                            dot(f,p) for p in part)
                    for floor in range(first, first+1 if unlimited else CLOSED):
                        f = shift(height, floor)
                        above = positive(part, f)
                        if not above:
                            break
                        v = integral(above, f)
                        if cap is not None:
                            excess = shift(f, cap)
                            v -= integral(positive(above, excess), excess)
                        values[floor] = values.get(floor, 0) + v
    return table


@lru_cache(maxsize=1)
def _halves():
    """按 x+y=11 上的相遇格分组。从两端各走 11 步。"""
    groups = [[] for _ in range(N)]
    for code in range(1 << (N-1)):
        steps = [N if code & (1 << k) else 1 for k in range(N-2, -1, -1)]
        groups[steps.count(N)].append(list(accumulate(steps, initial=0)))
    return [(np.array(front), N*N-1-np.array(back)[:, ::-1])
            for front, back in zip(groups, reversed(groups))]


def _exact(left, right, weights, i, j):
    """一对半程只有共同保留的体积能挖。相同的保留集合只累加一次大整数。"""
    masks = left[i] & right[j]
    if len(masks) <= 8:
        rows, inverse = masks, np.arange(len(masks))
    else:
        keys = masks.view(np.dtype((np.void, masks.shape[1]))).ravel()
        _, unique, inverse = np.unique(keys, return_index=True, return_inverse=True)
        rows = masks[unique]
    values = [sum(weights[t] for t in np.flatnonzero(row)) for row in np.unpackbits(rows, axis=1)]
    return np.array(values,dtype=object)[inverse]


def _choices(table, effect):
    """先按固定精度内积排除必输的方案，在界内用同一公分母精确比较。"""
    unit = 1 << 40
    den = lcm(*(v.denominator for zone in table for vals in zone.values() for v in vals.values()))
    events, nominal = [], []
    for zone in table:
        changes = [(cell, f, int((v-values.get(f+1,0))*den))
                   for cell,values in zone.items() for f,v in values.items()
                   if v > values.get(f+1,0)]
        if not changes:
            return None
        cells, floors, weights = zip(*changes)
        total = sum(weights)
        nominal.append(total)
        quantized = np.array([w*unit//total for w in weights],dtype=float)
        events.append((list(cells),np.array(floors),weights,quantized))

    common = lcm(*nominal)
    # 归一化后各项向下取整。总和不超过 2^40，双精度整数乘加没有舍入。
    slack = max(len(w) for _,_,w,_ in events)
    best = -1
    winner = None
    for front, back in _halves():
        left = effect[front].max(axis=1)
        right = effect[back].max(axis=1)
        scores, encoded = [], []
        for cells, floors, weights, quantized in events:
            # 两半路线均未抬过 f 的时候，才保有该格从 f 到 f+1 的挖方。
            a = left[:,cells] <= floors
            b = right[:,cells] <= floors
            scores.append((a*quantized) @ b.astype(float).T)
            encoded.append((np.packbits(a,axis=1),np.packbits(b,axis=1),weights))
        low = np.minimum.reduce(scores)
        best = max(best,low.max())
        i,j = np.where(low >= best-slack)
        if not i.size:
            continue
        # 只对可能决定最低比例的区做精算。低于舍入误差的差别也不按平局处理。
        minimum = np.full(i.size,common,dtype=object)
        for score, record, scale in zip(scores,encoded,nominal):
            possible = score[i,j] <= best+slack
            if np.any(possible):
                exact = _exact(*record, i[possible], j[possible]) * (common//scale)
                minimum[possible] = np.minimum(minimum[possible], exact)
        share = max(minimum)
        tied = minimum == share
        i,j = i[tied], j[tied]
        # 次级比较也先作有界筛选。浮点加权四项的误差小于 1 个定点单位。
        rough = sum(s[i,j]*(w/sum(nominal)) for s,w in zip(scores,nominal))
        near = rough >= rough.max()-slack-2
        i,j = i[near],j[near]
        total = sum(_exact(*record,i,j) for record in encoded)
        most = max(total)
        tied = total == most
        # 比较从西南至东北的实际步序。前半程已按 E 在 N 之前排序。
        first = i[tied].min()
        candidates = j[tied & (i==first)]
        last = min(candidates, key=lambda k: tuple(back[k]))
        ids = np.concatenate((front[first],back[last,1:]))
        route = "".join("E" if d == 1 else "N" for d in np.diff(ids))
        key = (-share, -most, route)
        if winner is None or key < winner:
            winner = key
    return winner[2]


def _result(table, levels):
    return {k: float(sum(vals.get(int(levels[c]), 0) for c,vals in zone.items())/40)
            for k,zone in zip(ZONES, table)}


def corridor(layers, unlimited=False, *, comparisons=True):
    pipes = layers[3]
    masks = {key: [[world(24, pipes, p) for p in strip[key]] for strip in pipes["strips"]]
             for key in ("core", "apron")}
    raw = np.zeros(N*N, dtype=np.int16)
    for box, _, f, _ in faces(24, layers[1]):
        raw[_cell(box)] = f[2]
    distance = _distances(masks["apron"])
    base = raw if unlimited else (raw-distance).max(axis=1)
    stats = dict(fragments=0, cut_fill_splits=0, extra_contours=0)
    table = _table(layers, base, masks, unlimited, stats)
    nominal = _result(table, base)
    if unlimited:
        return nominal, stats

    if min(nominal.values()) <= 0:
        return nominal,stats
    floor = Floor(raw,base,distance)
    book = Book(table)
    route,levels,counts = search(floor,book)
    actual = _result(table,levels)

    def retained(v):
        return min(v[k]/nominal[k] for k in ZONES)

    stats["challenge"] = details = dict(without_road_m3=nominal, route=route,
                                          min_retained=retained(actual), **counts)
    if not comparisons:
        return actual,stats

    # 一项对照仍全局安排两轨，按不挖的格子扣量，却没有把新高度传给周围坑底。
    naive,footprint,_ = search(floor,book,"footprint")
    replayed = floor.evaluate(stations(naive)[None,:])[0]
    shortcut = _result(table,replayed)
    # 另一项在选定的双轨上给每站单独定最低高度，不继续沿轨道传递高差。
    direct = floor.evaluate(stations(route)[None,:],"station")[0]
    independent = _result(table,direct)
    # 保留试测时求单线的整套规则，量化沿用原方法会给出的排名。
    effect = np.maximum(base, RESERVE-distance)
    np.fill_diagonal(effect, CLOSED)
    old_route = _choices(table, effect)
    ids = list(accumulate((1 if step == "E" else N for step in old_route), initial=0))
    old = _result(table,effect[ids].max(axis=0))
    outside = levels != CLOSED
    stats.update(lifted_cells=int((outside & (levels>raw)).sum()),
                 max_lift_dm=int((levels-raw)[outside].max()))
    details.update(local_route=naive, local_estimate_m3=_result(table,footprint),
                   local_replayed_m3=shortcut, local_min_retained=retained(shortcut),
                   off_road_raised_cells=int((outside & (levels > base)).sum()),
                   independent_stations_m3=independent,
                   raised_by_other_stations=int((levels>direct).sum()),
                   single_route=old_route, single_road_m3=old)
    return actual, stats
