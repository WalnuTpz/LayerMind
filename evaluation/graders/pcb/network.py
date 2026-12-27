from collections import defaultdict
from functools import cache
from itertools import combinations


def wiring(layers, *, geometry=False):
    groups = {}
    pads = {}
    columns = defaultdict(list)

    def root(p):
        while p in groups:
            p = groups[p]
        return p

    def join(a, b):
        x, y = root(a), root(b)
        if x == y:
            raise ValueError("铜线闭环")
        groups[x] = y

    for z, layer in enumerate(layers):
        for x, y, name in layer["pads"]:
            pads[name] = (z, x, y)
        for x, y, kind in layer["holes"]:
            if kind != "clear":
                columns[x, y].append((z, x, y))
        for wire in layer["tracks"][layer["choice"]]:
            join((z, *wire[0]), (z, *wire[-1]))
    for ends in columns.values():
        for k in range(0, len(ends), 2):
            join(ends[k], ends[k+1])
    sockets = {root(p): name for name, p in pads.items() if name[0] in "PQ"}
    ports = {name: sockets[root(p)] for name, p in pads.items() if name[0] in "XY"}
    copper = defaultdict(list)
    if geometry:
        for z, layer in enumerate(layers):
            for wire in layer["tracks"][layer["choice"]]:
                socket = sockets[root((z, *wire[0]))]
                for (x, y), (a, b) in zip(wire, wire[1:]):
                    # 以左端或上端为起点，d=1 表示竖边。
                    for k in range(abs(a-x) + abs(b-y)):
                        copper[socket].append((z, min(x, a)+k*(x != a),
                                               min(y, b)+k*(y != b), int(x == a)))
    return ports, copper


@cache
def connections(item, n):
    """按题面规定的偏移、方向和反接顺序列出所有外部接法。下标从 0 起。"""
    if item == 21:
        return tuple(range(n)), tuple(reversed(range(n)))
    if item == 23:
        # 每两路为一组。反接组数为偶数，同档按从 X 第一组开始的反接标记排序。
        return tuple(tuple(2*((i//2+shift) % 5) + (i % 2 ^ (bits >> (4-i//2) & 1))
                           for i in range(n))
                     for shift in range(5) for bits in range(32) if bits.bit_count() % 2 == 0)
    if item == 24:
        return tuple(tuple((start+step*i) % n for i in range(n))
                     for start in range(n) for step in (1, -1))
    return (tuple(range(n)),)


def modes(ports, item):
    n = len(ports)//2
    x, y = ([ports[f"{s}{i+1}"] for i in range(n)] for s in "XY")
    return [{socket: y[i] for socket, i in zip(x, assignment)} for assignment in connections(item, n)]


def ordered(m):
    return tuple(int(m[f"P{i}"][1:]) for i in range(1, len(m)+1))


def bridge(copper, goal):
    """22 拔掉两线后，两条开链各由若干完整的 Y-X 通道串联而成。"""
    owners = {}
    dest = [None]*(len(goal)+1)
    for k, plug in enumerate(goal):
        dest[plug] = k
        for name in (f"P{k+1}", f"Q{plug}"):
            for edge in copper[name]:
                owners[edge] = k
    near = defaultdict(int)
    for (z, x, y, d), a in owners.items():
        b = owners.get((z, x+d, y+1-d, d))
        if b is not None and b != a:
            near[z, 1 << a, 1 << b] += 1

    @cache
    def hot(left, right):
        lengths = [0]*6
        for (z, u, v), count in near.items():
            if (left & u and right & v) or (right & u and left & v):
                lengths[z] += count
        return sum(1 << z for z, length in enumerate(lengths) if length >= 3)

    def measure(plugs, i, j):
        stop = (1 << (i-1)) | (1 << (j-1))

        def branch(k):
            path = 0
            while not path & stop:
                k = dest[plugs[k]]
                path |= 1 << k
            return path

        return hot(branch(i-1), branch(j-1))

    return measure


def followers(copper, *, full=False):
    """24 同侧两网在每一投影格点按层对计分，邻层额外计一次。"""
    projection = defaultdict(set)
    strength = {s: {t: 0 for t in copper if t[0] == s[0] and t != s} for s in copper}
    for name, edges in copper.items():
        for z, x, y, d in edges:
            projection[name[0], x, y].add((name, z))
            projection[name[0], x+1-d, y+d].add((name, z))
    for hits in projection.values():
        for (a, z), (b, w) in combinations(hits, 2):
            if a != b:
                weight = 1 + (abs(z-w) == 1)
                strength[a][b] += weight
                strength[b][a] += weight
    return {name: tuple(int(t[1:]) for t in sorted(row, key=lambda t: (-row[t], int(t[1:])))[:None if full else 2])
            for name, row in strength.items()}
