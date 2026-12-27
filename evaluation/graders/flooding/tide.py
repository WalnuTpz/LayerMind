from heapq import heappop, heappush
from math import inf


def tide(scene, network, mode="auto", locked=()):
    floor, adj = network
    gates, control = scene["layers"][2:]
    rows = gates["gates"]
    probes = {a: (i, d) for i, (a, d) in enumerate(control["sensors"])}
    targets = {}
    for z, cells in scene["base"]["zones"].items():
        for u in cells:
            targets.setdefault(u, []).append(z)
    starts = list(zip(scene["base"]["inlets"], control["offsets"]))
    levels = {z: inf for z in scene["base"]["zones"]}
    routes = {z: [] for z in levels}
    # 每闸至多开启一次，区间左闭右开。试验中各级独立排空，测点记忆不复位。
    on = [0 if mode == "open" and i not in locked else inf for i in range(len(rows))]
    off = [inf]*len(rows)
    fired = set()
    watching = [[] for _ in control["sensors"]]
    for g, (_, _, _, _, i, j, _) in enumerate(rows):
        watching[i].append(g)
        watching[j].append(g)

    begin = 0
    while begin != inf:
        best = [inf]*len(adj)
        trail = [()] * len(adj)
        queue = []
        deadline = inf
        for u, dh in starts:
            heappush(queue, (max(begin, floor[u]-dh), -dh, u, (u,)))

        def send(u, v, lip, loss, g):
            if g >= 0 and not on[g] <= h < off[g]:
                return
            debt = best[u]
            new = debt + (0 if mode == "lossless" else loss)
            if new < best[v]:
                when = max(h, lip+debt, floor[v]+new)
                heappush(queue, (when, new, v, trail[u]+(v,)))

        while queue and queue[0][0] < deadline:
            h, debt, u, path = heappop(queue)
            if u < 0:
                probe = -u-1
                if probe in fired:
                    continue
                fired.add(probe)
                for g in watching[probe]:
                    a, b, _, one_way, i, j, votes = rows[g]
                    count = (i in fired)+(j in fired)
                    if g in locked or mode == "closed" or count < votes:
                        continue
                    if on[g] == inf:
                        on[g] = h
                        # 闸开启后，两岸早到的水均需重新尝试过闸。
                        for bank in ([a] if one_way else [a, b]):
                            for v, lip, loss, idx in adj[bank]:
                                if idx == g:
                                    send(bank, v, lip, loss, g)
                    if votes == 1 and count == 2 and mode not in ("latched", "open"):
                        off[g] = deadline = h+1
            elif debt < best[u]:
                best[u], trail[u] = debt, path
                for z in targets.get(u, []):
                    if levels[z] == inf:
                        levels[z], routes[z] = h, list(path)
                if u in probes:
                    p, depth = probes[u]
                    if p not in fired:
                        heappush(queue, (max(h, floor[u]+depth+debt), 0, -p-1, ()))
                for v, lip, loss, g in adj[u]:
                    send(u, v, lip, loss, g)
        # 下一级若有关闸，丢弃依赖旧通道的全部水头和未来事件，再从各入口供水。
        begin = deadline
    return levels, routes, (on, off)


def at_stage(network, scene, windows, route, h):
    """只核验指定级。并联的漫顶与闸门可能有不同损失，保留能通过的最高水头。"""
    floor, adj = network
    on, off = windows
    inlet = scene["base"]["inlets"].index(route[0])
    head = h+scene["layers"][-1]["offsets"][inlet]
    if head < floor[route[0]]:
        return False
    for u, v in zip(route, route[1:]):
        head = max((head-loss for t, lip, loss, g in adj[u]
                    if t == v and head >= lip and (g < 0 or on[g] <= h < off[g])), default=-inf)
        if head < floor[v]:
            return False
    return True
