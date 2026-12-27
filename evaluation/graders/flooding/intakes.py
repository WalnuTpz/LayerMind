from .model import graph


def scenarios(scene):
    """同一次洪水最多冲开一处。原有堤顶始终保留，冲开的通道与它并联。"""
    land, banks, plates = scene["layers"]
    floor, base = graph(dict(scene, layers=[land, banks, {"cuts": []}]))
    yield None, (floor, base)
    for cut in plates["cuts"]:
        u, v, h = cut
        adj = base.copy()
        adj[u] = [*base[u], (v, h, 0, -1)]
        adj[v] = [*base[v], (u, h, 0, -1)]
        yield cut, (floor, adj)
