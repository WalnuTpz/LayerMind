from functools import lru_cache
from heapq import heappop, heappush
from math import isqrt


PORTS = 'ABCDEFGH'

LOAD = {29: 2, 30: 2, 31: 2, 32: 3}

LIMIT = {29: 90, 30: 117, 31: 235, 32: 158}


def release(item, port):
    if item == 32:
        return {'S': 0, 'T': 16}[port] if port in ('S', 'T') else 1+2*PORTS.index(port)
    return 17*PORTS.index(port)


def window(item, site):
    if item == 31:
        return 25 if site == 3 else 9
    if item == 32:
        return 26 if site in (3, 6) else 12 if site in (2, 4, 7) else 11
    return 12 if item == 30 else LIMIT[29]


@lru_cache(maxsize=192)
def _graph(floor):
    side = isqrt(len(floor))
    graph = [[] for _ in floor]
    for i, kind in enumerate(floor):
        if kind == '#':
            continue
        for step in (1, -1, side, -side):
            j = i + step
            if (0 <= j < len(floor) and (abs(step) == side or i // side == j // side)
                    and floor[j] != '#'):
                graph[i].append((j, step, {'!': 4, '~': 2}.get(floor[j], 1)))
    return graph


@lru_cache(maxsize=4096)
def walk(floor, source, turns=False):
    """按进入格计费。长托盘的状态还要记上一步方向。"""
    graph = _graph(floor)
    best = [999]*len(floor)
    best[source] = 0
    if not turns:
        queue = [(0, source)]
        while queue:
            t, i = heappop(queue)
            if t != best[i]:
                continue
            for j, _, w in graph[i]:
                if t+w < best[j]:
                    best[j] = t+w
                    heappush(queue, (t+w, j))
    else:
        queue = [(0, source, 0)]
        seen = set()
        while queue:
            t, i, prev = heappop(queue)
            if (i, prev) in seen:
                continue
            seen.add((i, prev))
            best[i] = min(best[i], t)
            for j, step, w in graph[i]:
                if (j, step) not in seen:
                    heappush(queue, (t+w+(2 if prev and prev != step else 0), j, step))
    return best


def tables(scene):
    """将每个落点到本库各车位的时间与班次并列，便于在给定窗口内检索。"""
    return [table(layer['floor'], tuple(layer['bays']), tuple(map(tuple, layer['lines'])))
            for layer in scene['layers']]


@lru_cache(128)
def table(floor, bays, lines):
    rows = {}
    for b in bays:
        d = walk(floor, b)
        rows[b] = sorted((d[row[0]], k, *row) for k, row in enumerate(lines, 1))
    return rows
