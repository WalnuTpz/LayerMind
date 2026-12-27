from heapq import heappop, heappush
from math import inf
from .model import SIZE


N = SIZE[6]


def adjusted(network, plan, mode="auto"):
    """从原图重建一套设置。用在重放、逐条路径核算和方向对照中。"""
    floor, adj = network
    result = [[] for _ in adj]
    rows, cols = plan
    for u, row in enumerate(adj):
        for v, h, drop, gate in row:
            if not drop:
                result[u].append((v, h, drop, gate))
                continue
            flip = drop == 3 and ((u//N+1 in rows) != (u % N+1 in cols))
            if mode == "both" or not flip:
                result[u].append((v, h, drop, gate))
            if mode == "both" or flip:
                result[v].append((u, h, drop, gate))
    return floor, result


def backward(network, start, zones):
    """固定所有方向。求各区在一套设置下最早能进水的路径。"""
    floor, adj = network
    incoming = [[] for _ in adj]
    for u, rows in enumerate(adj):
        for v, lip, loss, _ in rows:
            incoming[v].append((u, lip, loss))
    levels, routes = {}, {}
    for z, targets in zones.items():
        need = [inf]*len(adj)
        succ = [-1]*len(adj)
        queue = []
        for t in targets:
            need[t] = floor[t]
            heappush(queue, (floor[t], t))
        while queue:
            h, v = heappop(queue)
            if h > need[v]:
                continue
            if v == start:
                break
            for u, lip, loss in incoming[v]:
                value = max(floor[u], lip, h+loss)
                if value < need[u]:
                    need[u], succ[u] = value, v
                    heappush(queue, (value, u))
        levels[z] = need[start]
        u = start
        routes[z] = []
        while u != -1:
            routes[z].append(u)
            u = succ[u]
    return levels, routes
