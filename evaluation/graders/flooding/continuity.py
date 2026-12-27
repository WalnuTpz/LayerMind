from collections import defaultdict


def labels(network, m):
    """由独立基本回路构造每段的回路列向量。两列非零且不同即可共同拆除。"""
    floor, adj = network
    seen, stack, parent, order = set(), [], {}, []
    bits = defaultdict(int)
    vector = {}
    for u in range(m,len(floor)):
        if u in parent:
            continue
        parent[u] = None
        stack.append(u)
        while stack:
            x = stack.pop()
            order.append(x)
            for y,*_ in adj[x]:
                if y<m:
                    continue
                edge = tuple(sorted((x%m,y%m)))
                if edge in seen:
                    continue
                seen.add(edge)
                if y not in parent:
                    parent[y] = x,edge
                    stack.append(y)
                else:
                    code = 1<<len(vector)
                    vector[edge] = code
                    bits[x] ^= code
                    bits[y] ^= code
    for x in reversed(order):
        if parent[x]:
            y,edge = parent[x]
            vector[edge] = bits[x]
            bits[y] ^= bits[x]
    return vector


def legal(vector, group):
    return len(group)<=2 and all(vector.get(e) for e in group) and len({vector[e] for e in group})==len(group)
