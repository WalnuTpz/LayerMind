from functools import lru_cache
from itertools import combinations
from math import gcd
import numpy as np
from .geometry import area
from .stereo import UNIT, _clear, _shadows


DIV = 1 << 34

AREA = 1 << 54

SHIFT = 14  # DIV² / AREA = 2^14


@lru_cache(None)
def settings(n):
    return tuple(m for m in range(1 << n) if m.bit_count() <= 3)


def _polygons(eye, goals, fixed, panels):
    # 每屏占 2n+1 位。低 n 位是原位板，中间 n 位是抬高的板，最高位是固定板。
    n = len(panels)
    for j, goal in enumerate(goals):
        shift = j*(2*n+1)
        for planes in _shadows(eye, goal, fixed, j):
            yield 1 << (shift+2*n), planes
        for i, panel in enumerate(panels):
            lifted = [[x, y, a+18, b+18] for x, y, a, b in panel]
            for up, shape in enumerate((panel, lifted)):
                for planes in _shadows(eye, goal, [shape], j):
                    yield 1 << (shift+i+n*up), planes


def _edges(polys):
    # 逆时针边界上的 -∫y dx 等于面积。竖边与 y=0 没有贡献。
    # 每条线取 b>0 的标准式 ax+by+c=0。共线边要合并，否则会重复计面积。
    polygons = [[(1, 0, 0), (-1, 0, 1), (0, 1, 0), (0, -1, 1)]]
    tags = [0]
    lines = {(0, 1, -1): 0}
    owners = [(0, 0, -1)]
    for tag, planes in polys:
        group = []
        for a, b, c in planes:
            d = gcd(a, b, c)
            a, b, c = a//d, b//d, c//d
            group.append((a, b, c))
            if b and min(a, 0)+min(b, 0)+c < 0:
                key = (a, b, c) if b > 0 else (-a, -b, -c)
                owners.append((lines.setdefault(key, len(lines)), len(tags), 1 if b > 0 else -1))
        polygons.append(group)
        tags.append(tag)
    side = np.zeros((len(lines), len(tags)), dtype=np.int8)
    rows, cols, sign = zip(*owners)
    side[rows, cols] = sign
    return (np.array(list(lines), dtype=np.int64).T, np.asarray(polygons, dtype=np.int64),
            np.asarray(tags, dtype=np.int64), side)


def _sections(lines, polygons):
    """每条直线与各四边形相交。横坐标向下取整，误差严格小于 1/DIV。"""
    a, b, c = lines[:, :, None]
    low = np.zeros((len(a), len(polygons)), dtype=np.int64)
    high = np.full_like(low, DIV)
    for p, q, r in polygons.transpose(1, 2, 0):
        # 代入半平面后得到 m*x >= u。保留单点交与共线关系。
        m, u = b*p-a*q, c*q-b*r
        high[u > np.maximum(m, 0)] = -1
        u = np.clip(u, np.minimum(m, 0), np.maximum(m, 0))
        # 先取 17 位再取 17 位，避免构造超出 int64 的分子。
        divisor = np.where(m == 0, 1, m)
        lead, remainder = np.divmod(u << 17, divisor)
        x = (lead << 17) + (remainder << 17)//divisor
        low = np.maximum(low, np.where(m > 0, x, 0))
        high = np.minimum(high, np.where(m < 0, x, DIV))
    return low, high


def _bounds(polys, n):
    """同时包住所有配置下两项真实面积，面积单位是原稿的 1/AREA。"""
    axy, planes, tags, side = _edges(polys)
    a, b, c = axy
    # 这两个上界保证交点、积分及任意中间累加均不会溢出。
    if len(a) > 240 or np.abs(planes).max() > 1 << 22:
        return None
    lo, hi = _sections(axy, planes)
    edges = (side != 0) & (hi >= lo)
    left = np.maximum(np.min(lo, axis=1, where=edges, initial=DIV), lo[:, 0])
    right = np.minimum(np.max(hi, axis=1, where=edges, initial=0), hi[:, 0])
    lo = np.maximum(lo, left[:, None])
    hi = np.minimum(hi, right[:, None])
    valid = hi >= lo
    lo[~valid], hi[~valid] = 0, 0
    ends = np.sort(np.concatenate((lo, hi), axis=1))
    row, col = np.nonzero((ends[:, 1:] > ends[:, :-1]) & (ends[:, :-1] >= left[:, None]))
    x, y = ends[row, col], ends[row, col+1]
    hit = (lo[row] <= x[:, None]) & (hi[row] >= y[:, None])
    direction = side[row]
    below = np.bitwise_or.reduce(np.where(hit & (direction <= 0), tags, 0), axis=1)
    above = np.bitwise_or.reduce(np.where(hit & (direction >= 0), tags, 0), axis=1)
    above[row == 0] = (1 << (3*(2*n+1)))-1  # 纸张上方不贡献面积。
    use = above != below
    x, y, row = x[use], y[use], row[use]
    # 直线段的平均纵坐标等于中点纵坐标，只在最后一次整除时向下取整。
    height = -(a[row]*(x+y)+2*c[row]*DIV)//(2*b[row])
    # 分两段精确计算 floor(height*(y-x)/2^SHIFT)，不构造 69 位乘积。
    pieces = (height >> SHIFT)*(y-x) + (((height % (1 << SHIFT))*(y-x)) >> SHIFT)
    states, index = np.unique(np.concatenate((below[use], above[use])), return_inverse=True)
    areas = np.zeros_like(states)
    np.add.at(areas, index, np.concatenate((pieces, -pieces)))
    raised = np.asarray(settings(n), dtype=np.int64)
    present = (raised ^ ((1 << n)-1)) | (raised << n) | (1 << (2*n))
    readable_count = sum(((states[:, None] & (present << (j*(2*n+1)))) == 0).astype(np.int8)
                         for j in range(3))
    # 每次截线的两个端点各自至多移动 1/DIV。仅在这些窄条内两侧的
    # 可读性差可能改变，差值变化至多 2。纸外延伸处 |y|<2。
    # 每条线再给裁至纸面的端点和平均纵坐标的取整留出余量。
    error = int(4*valid.sum()+8*len(a))*(AREA//DIV) + len(pieces)
    return areas @ (readable_count >= 1), areas @ (readable_count >= 2), error


def _exact(polys, n, raised):
    """用一、二、三屏交集的面积和 S1、S2、S3 对临界席作精确判定。"""
    present = (raised ^ ((1 << n)-1)) | (raised << n) | (1 << (2*n))
    planes = [[p for tag, p in polys if tag & (present << (j*(2*n+1)))] for j in range(3)]
    s1, s2, s3 = (sum(area(_clear(UNIT, (p for j in group for p in planes[j])))
                      for group in combinations(range(3), size)) for size in (1, 2, 3))
    return 20*(s1-s2+s3) >= 19 and 5*(s2-2*s3) >= 3


def readable(eye, goals, fixed, panels):
    n = len(panels)
    polys = list(_polygons(eye, goals, fixed, panels))
    limits = _bounds(polys, n)
    if limits is None:
        return [_exact(polys, n, row) for row in settings(n)]
    a, b, err = limits
    pass_one = (19*AREA+19)//20
    pass_two = (3*AREA+4)//5
    yes = (a-err >= pass_one) & (b-err >= pass_two)
    no = (a+err < pass_one) | (b+err < pass_two)
    for i in np.flatnonzero(~(yes | no)):
        yes[i] = _exact(polys, n, settings(n)[i])
    return yes.tolist()
