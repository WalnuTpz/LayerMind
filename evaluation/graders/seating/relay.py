from collections import deque
from itertools import product
from .geometry import cone, interval


def shadows(eye, goal, panels, reverse=False):
    x0, x1, y, z = goal
    hits = []
    for panel in panels:
        span = interval(cone(eye, y, panel), z, x0, x1, horizontal=True)
        if span is None:
            continue
        a, b = span
        lo, hi = (x1-b, x1-a) if reverse else (a-x0, b-x0)
        hits.append((lo/(x1-x0), hi/(x1-x0)))
    merged = []
    for a, b in sorted(hits):
        if merged and a <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(b, merged[-1][1])
        else:
            merged.append((a, b))
    return merged


def rectangles(eye, goals, panels):
    p, q = goals
    return list(product(shadows(eye, p, panels), shadows(eye, q, panels, True)))


class Schedule:
    """必须从某个同时不可见区间上方通过时，传播到其余区间。"""

    def __init__(self, rectangles):
        # 在 P 的 [a,b] 上，Q 不能取 [c,d]。Q 严格递增，
        # 所以必须 q(a)>d 或 q(b)<c。两端锚定在 (0,0)、(1,1)。
        self.ids = sorted(rectangles)
        self.bands = [(1 << j, a, b, c, d) for j, i in enumerate(self.ids)
                      for (a, b), (c, d) in rectangles[i]]
        self.start, self.end = [], set()
        self.edges = [[] for _ in self.bands]

        # 若 q(a)>d，则 q(b) 必须严格超过
        # d+min((b-a)/2, 2(b-a))。将两个斜率分别移到不等式两侧。
        high, low = [], []
        for i, (_, a, b, c, d) in enumerate(self.bands):
            upper = (2*d-a, d-2*a)
            lower = (2*c-b, c-2*b)
            must = lower[0] <= 0 or lower[1] <= -1
            impossible = upper[0] >= 1 or upper[1] >= 0
            if must:
                self.start.append(i)
            else:
                low.append((i, *lower))
            if impossible:
                self.end.add(i)
            else:
                high.append((i, *upper))
        # 按精确有理数排序一次，后续只需比较整数次序。
        order = {v: i for i, v in enumerate(sorted({x for _, a, b in high+low for x in (a, b)}))}
        lower = [(i, order[a], order[b]) for i, a, b in low]
        for i, p, q in high:
            u, v = order[p], order[q]
            self.edges[i] = [j for j, a, b in lower if u >= a and v >= b and i != j]

    def conflict(self, active):
        # 一条从强制走上侧到不许走上侧的链即可证明这些座位无法全留。
        queue = deque(i for i in self.start if self.bands[i][0] & active)
        origin = {i: self.bands[i][0] for i in queue}
        while queue:
            i = queue.popleft()
            if i in self.end:
                return origin[i]
            for j in self.edges[i]:
                owner = self.bands[j][0]
                if owner & active and j not in origin:
                    origin[j] = origin[i] | owner
                    queue.append(j)
        return 0

    def serve(self, ids):
        return not self.conflict(sum(1 << self.ids.index(i) for i in ids))

    def best(self, *, individual=False):
        possible = sum(1 << j for j in range(len(self.ids)) if not self.conflict(1 << j))

        def ids(active):
            return [i for j, i in enumerate(self.ids) if active & (1 << j)]

        if individual or not self.conflict(possible):
            return ids(possible)
        incompatible = {}
        bits = [1 << j for j in range(len(self.ids)) if possible & (1 << j)]
        for bit in bits:
            incompatible[bit] = sum(other for other in bits if bit != other and self.conflict(bit | other))

        best = []
        seen = set()

        def branch(active, locked):
            nonlocal best
            if active.bit_count() < len(best) or (active, locked) in seen:
                return
            seen.add((active, locked))
            # 先解决两席冲突。选定一席就能同时排除与之矛盾的全部位置。
            scores = [((active & incompatible[b]).bit_count(), b) for b in bits if b & active]
            degree, bit = max(scores, default=(0, 0))
            if degree:
                branch(active ^ bit, locked)
                branch(active & ~incompatible[bit], locked | bit)
                return
            # 两两相容仍可能整体不可行。沿证据链分支，每条分支固定此前的席位。
            bad = self.conflict(active)
            if not bad:
                result = ids(active)
                if len(result) > len(best) or (len(result) == len(best) and result < best):
                    best = result
                return
            bad &= ~locked
            while bad:
                bit = 1 << (bad.bit_length()-1)
                branch(active ^ bit, locked)
                locked |= bit
                bad ^= bit

        branch(possible, 0)
        return best
