from functools import lru_cache
import numpy as np
from .model import N


@lru_cache(None)
def _angles(d, first, last):
    # 时间用 1/8 步，角度用 1/24 格。固定时刻能达到的偏移是一个闭区间。
    # 上下界均分段线性，折点只在 1/4、1/2、3/4，轴向接触区间两端也在这张网格上。
    values = []
    for i in range(first, last+1):
        edge = min(i, 8-i)
        low, high = 4*edge, min(24, 12*edge)
        for amount in (low, high):
            values.append(3*d*i+(-amount if d > 0 else amount if d < 0 else 0))
    return min(values), max(values)


def envelope(end, groups):
    free = np.ones((4, end+5, N, 3, 5), bool)
    for mode, wall in enumerate(groups):
        for x, y, large in wall:
            radius = 3+large
            for z in range(max(-4, x//2-1), min(end, x//2+2)+1):
                for dz in (-1, 0, 1):
                    ticks = [k for k in range(9) if abs(8*z+dz*k-4*x) <= radius]
                    if not ticks:
                        continue
                    for d in range(-2, 3):
                        lo, hi = _angles(d, ticks[0], ticks[-1])
                        first = (12*y-hi-3*radius+23)//24
                        last = (12*y-lo+3*radius)//24
                        for a in range(first, last+1):
                            free[mode, z+4, a % N, dz+1, d+2] = False
    return free


def safe(machine, pose, target, tube, slot):
    z, a, _, m, _, h = pose
    x, b, _, new, _, gap = target
    d = (b-a+8) % N-8
    for k, patch in enumerate(tube):
        y, end = (z, x) if k else (z-2-h, x-2-gap)
        t = a+slot+4*(patch-1)
        if not (machine.guard[m, y+4, t % N, end-y+1, d+2] and
                machine.guard[new, end+4, (t+d) % N, 1, 2]):
            return False
    return True


def load_safe(machine, pose, target, before, after, slot):
    if not after:
        return True
    # 第一片从前端向后滑。每次交接都在旧开关下完成，再核对新凸块。
    z, a, g, m, q, h = pose
    if not before or len(after) < len(before):
        for step in range(2+h):
            t = (a+slot+4*(after[0]-1)) % N
            if not machine.guard[m, z-step+4, t, 0, 2]:
                return False
    return safe(machine, pose, target, after, slot)


def squeeze(pose, dest):
    z, a, g, m, q, h = pose
    x, b, _, _, final, _ = dest
    if (z, a) == (x, b):
        return False
    if abs(final) == 3:
        return True
    if z == x:
        return False
    # 分别从进给起点和回退终点反算中间读数。
    middle = (q if z < x else final)+(1 if not m & 1 else -1)
    return abs(middle) == 3
