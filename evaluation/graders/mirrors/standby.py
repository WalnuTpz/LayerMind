from collections import defaultdict
from fractions import Fraction as F
from itertools import product
from .receiver import PERIOD, delay


WIDTH = F(1, 4)

END = 1 - WIDTH


def _profile(marks, independent):
    """任一遮挡方案返回被切断的光路对位集和概率质量，孤立端点质量为零。"""
    cuts = {F(0), END}
    events = defaultdict(list)
    for i, u in marks:
        a, b = max(F(0), u-WIDTH), min(u, END)
        events[a].append((i, 1))
        events[b].append((i, -1))
        cuts.update((a, b))
    mass = defaultdict(F)
    last = F(0)
    if independent:
        def hit(t):
            return sum(1 << j for j in {i for i, x in marks if t <= x <= t+WIDTH})
        for t in sorted(cuts):
            mass[hit(t)] += 0
            mass[hit((last+t)/2)] += (t-last)/END
            last = t
    else:
        active, blocked = defaultdict(int), 0
        for t in sorted(cuts):
            if t > last:
                mass[blocked] += (t-last)/END
            # 闭区间端点既有新进入也有即将离开的折点。重复命中同一路径需计数。
            for i, delta in events[t]:
                if delta > 0:
                    active[i] += 1
                    blocked |= 1 << i
            mass[blocked] += 0
            for i, delta in events[t]:
                if delta < 0:
                    active[i] -= 1
                    if not active[i]:
                        blocked &= ~(1 << i)
            last = t
    if sum(mass.values()) != 1:
        raise ValueError("镜面受损位置的概率质量不为 1")
    return dict(mass)


def _profiles(s, paths, bids, independent):
    mirrors = s["layers"][1]["mirrors"]
    marks = [[] for _ in mirrors]
    for j, (name, pair, _) in enumerate(bids):
        for key in pair:
            for m, p in zip(key[1], paths[name][key], strict=True):
                a, b = sorted(mirrors[m])
                if independent:
                    # 镜上归一化位置的最简分母至多为 2×74×24。
                    delta = [b[i]-a[i] for i in range(2)]
                    u = sum((p[i]-a[i])*delta[i] for i in range(2))/sum(x*x for x in delta)
                    exact = F(u).limit_denominator(4096)
                    if abs(exact-u) >= 1e-10:
                        raise ValueError("反向复核未能恢复镜上位置")
                else:
                    axis = int(a[0] == b[0])
                    exact = (p[axis]-a[axis])/(b[axis]-a[axis])
                if not 0 < exact < 1:
                    raise ValueError("反射点不在镜内")
                marks[m].append((j, exact))
    return [_profile(row, independent) for row in marks]


def _neighbors(index):
    settings = [sorted((x+d) % PERIOD for d in range(-3, 4)) for x in delay(index)]
    for q, r, t in product(*settings):
        yield (q*PERIOD+r)*PERIOD+t
