from heapq import heappop, heappush
from math import inf
from .continuity import labels
from .interdict import BEND, M, SHAFT, span


def prepare(scene, network, *, retain=True, bend=BEND, reverse=False):
    """第二轮地面和管网，加上第一轮的管网副本。逆向状态附带下一段管轴。"""
    floor, adj = network
    back = [[] for _ in range(15*M)]

    def link(u, v, h, axis=0, cost=0, pipe=None, early=False):
        # 地面没有管轴方向，出发或上井后都处于同一个状态。
        for direction in ((0,) if v < M else (0, 1, 2)):
            loss = cost + (bend if axis and direction and axis != direction else 0)
            back[v*3+direction].append((u*3+axis, h, loss, pipe, early))

    for u, row in enumerate(adj):
        for v, lip, *_ in row:
            edge = span(u, v)
            if edge:
                axis = 1 if edge[1]-edge[0] == 1 else 2
                link(u, v, lip, axis, pipe=edge)
                if retain:
                    link(u+2*M, v+2*M, lip, axis, pipe=edge, early=True)
            elif reverse and (u < M) != (v < M):
                link(v, u, max(lip, floor[v]), cost=SHAFT)
            else:
                link(u, v, max(lip, floor[u]), cost=SHAFT if (u < M) != (v < M) else 0)
    if retain:
        for u, h, kind in scene["layers"][3]["wells"]:
            if kind == "B":
                link(u+3*M, u+M, h)
    s, left, right = scene["base"]["inlets"]
    # 三个供水状态分别允许从横管、纵管或本地水罐出发。第二轮只取已预报的一路。
    sources = {(right if reverse else left)*3}
    if retain:
        sources.update(3*(s+3*M)+axis for axis in range(3))
    return back, floor, sources


def routes(prepared, targets, early=None, late=None):
    """在一支预报和一套实际操作下，反向定标，取首条贯通的完整水路。"""
    back, floor, sources = prepared
    nxt, need, q = {}, {}, []
    for t in targets:
        need[3*t] = floor[t]
        heappush(q, (floor[t], t*3))
    while q:
        h, k = heappop(q)
        if need[k] != h:
            continue
        if k in sources:
            path = []
            while k is not None:
                path.append(k//3)
                k = nxt.get(k)
            return h, path
        for i, lip, loss, edge, first in back[k]:
            if edge and (edge == early or not first and edge == late):
                continue
            value = max(lip, h+loss)
            if value < need.get(i, inf):
                need[i], nxt[i] = value, k
                heappush(q, (value, i))
    return inf, []


def execute(prepared, cells, plan):
    """先装共用管塞，再分别重放两种预报对应的补塞。"""
    return tuple(routes(prepared[i], cells, plan[0], later)[0]
                 for i, later in enumerate(plan[1:]))


def access(scene, network):
    """早班从 D 井施工，晚班从 U 井施工。B 井占用为蓄水罐。"""
    kinds = {u: k for u, _, k in scene["layers"][3]["wells"]}
    vectors = labels(network, M)
    options = {}
    for k in ("D", "U"):
        options[k] = [None] + sorted(e for e in vectors if vectors[e] and
                                    (kinds.get(e[0]) == k or kinds.get(e[1]) == k))
    return options["D"], options["U"], vectors
