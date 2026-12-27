SIZE = {5: 10, 6: 15, 7: 18, 8: 20}

ZONES = "ABCD"

BLOCK = 1000  # 墙没有可跨越的高度


def borders(n):
    for u in range(n*n):
        if u % n < n-1:
            yield u, u+1
        if u < n*(n-1):
            yield u, u+n


def graph(scene):
    """弧含终点、入口高度、损失和闸号。并行的堤面与通道分别保留。"""
    item = scene["item"]
    n = SIZE[item]
    m = n*n
    terrain, bank, third, *tail = scene["layers"]
    heights = terrain["floor"] + ([0]*(2*m) if item == 7 else [])
    adj = [[] for _ in heights]

    def link(a, b, crest, one_way=False, loss=0, gate=-1):
        adj[a].append((b, crest, loss, gate))
        if not one_way:
            adj[b].append((a, crest, loss, gate))

    barriers = {(a, b): h for a, b, h in bank["walls"]}
    for a, b in borders(n):
        h = barriers.get((a, b), 0)
        if h != BLOCK:
            link(a, b, h)
    if item == 5:
        for a, b, h in third["cuts"]:
            link(a, b, h)
    elif item == 6:
        for a, b, h, loss in third["tubes"]:
            link(a, b, h, True, loss)
    elif item == 7:
        bridge = set(third["bridges"])
        for a, b, h in third["pipes"]:
            x = a+m+(m if b-a == n and a in bridge else 0)
            y = b+m+(m if b-a == n and b in bridge else 0)
            link(x, y, h)
        for a, h, kind in tail[0]["wells"]:
            if kind != "U":
                link(a, a+m, h, True)
            if kind != "D":
                link(a+m, a, h, True)
    else:
        for g, (a, b, h, one_way, *_rule) in enumerate(third["gates"]):
            link(a, b, h, one_way, loss=4 if one_way else 2, gate=g)
    return heights, adj
