import numpy as np
from .geometry import cone
from .model import ZONES


def _masks(base, number, goal, panels):
    """在 (秒, 升降指令) 平面生成板的投影。实际高度误差向两侧各扩一分米。"""
    x, y, h = base
    sign = 1 if number % 2 else -1
    forward = 1 if (number-1)//4 % 2 == 0 else -1
    offset = h if sign == 1 else h+34
    for p in panels:
        sides = cone(goal, y, p)
        if sides[0][0]*(x+2)+sides[0][2] < 0 or sides[1][0]*(x-2)+sides[1][2] < 0:
            continue
        mask = [(a*forward, b*sign, a*(x-2*forward)+b*offset+c+abs(b)) for a, b, c in sides]
        if all(max(4*a, 0) + max(8*b, 26*b) + c >= 0 for a, b, c in mask[2:]):
            yield mask


def clips(masks, steps):
    """一次算出所有影带与各秒内匀速段的闭交集，用分数保存两个端点。"""
    n, m = len(masks), len(steps)
    lo = np.zeros((n, m), dtype=np.int64)
    ld = np.ones_like(lo)
    hi, hd = ld.copy(), ld.copy()
    valid = np.ones_like(lo, dtype=bool)
    t, h, end = steps.T
    # 系数只涉及 0..32 的水平坐标和 0..52 的标高。交叉乘积在 int64 内。
    for side in np.asarray(masks, dtype=np.int64).reshape(n, 4, 3).transpose(1, 2, 0):
        a, b, c = side[:, :, None]
        first = a*t + b*h + c
        slope = a + b*(end-h)
        valid &= (slope != 0) | (first >= 0)
        later = (slope > 0) & (-first*ld > lo*slope)
        earlier = (slope < 0) & (first*hd < -hi*slope)
        lo, ld = np.where(later, -first, lo), np.where(later, slope, ld)
        hi, hd = np.where(earlier, first, hi), np.where(earlier, -slope, hd)
    return lo, ld, hi, hd, valid & (lo*hd <= hi*ld)


def _project(scene, zone):
    floor, w, l, levels = scene["layers"]
    panels = w["panels"] + l["panels"]
    h = {(x, y): z for x, y, z in levels["levels"]}
    owners, masks = [], []
    size = len(floor["seats"])//4
    start = size*ZONES.index(zone)
    for i, (x, y) in enumerate(floor["seats"][start:start+size]):
        for k, goal in enumerate(floor["goals"]):
            for mask in _masks((x, y, h[x, y]), start+i+1, goal, panels):
                owners.append((i, k))
                masks.append(mask)
    return size, owners, masks


def _edges(size, owners, spans, *, snapshots=False, both=False):
    lo, ld, hi, hd, hit = spans
    if snapshots:
        hit = hit & ((lo == 0) | (hi == hd))
    half = size//2
    blocked = np.zeros((size, hit.shape[1]), dtype=bool)
    # P 是配准点，不能被任何一台漏拍。其余点允许两台互补。
    groups = {}
    for j, (i, k) in enumerate(owners):
        if not hit[j].any():
            continue
        if not k or both:
            blocked[i] |= hit[j]
        else:
            groups.setdefault(k, ([], []))[i % 2].append((i//2, j))
    bad = blocked[::2, None, :] | blocked[None, 1::2, :]
    for odds, evens in groups.values():
        # 同一目标、同一指令下，两台的遮挡时间闭区间必须不相交。
        if not odds or not evens:
            continue
        for odd, a in odds:
            for even, b in evens:
                overlap = hit[a] & hit[b]
                if snapshots:
                    overlap &= ((lo[a] == 0) & (lo[b] == 0)) | ((hi[a] == hd[a]) & (hi[b] == hd[b]))
                else:
                    overlap &= (lo[a]*hd[b] <= hi[b]*ld[a]) & (lo[b]*hd[a] <= hi[a]*ld[b])
                bad[odd, even] |= overlap
    # 每个奇号一行，用同一整数的不同位表示可配合的偶号。
    weights = np.array([1 << j for j in range(half)], dtype=np.uint32)
    return np.einsum("ijk,j->ki", ~bad, weights, dtype=np.uint32)


def replay(scene, zone, lift, odds, evens):
    """用提交的四个节点重放全时域，只返回真正合格的完整配对。"""
    size, owners, masks = _project(scene, zone)
    steps = np.array([(k, a, b) for k, (a, b) in
                      enumerate(zip(lift, lift[1:]+lift[:1]))], dtype=np.int64)
    edges = np.bitwise_and.reduce(_edges(size, owners, clips(masks, steps)), axis=0)
    offset = size*ZONES.index(zone)
    accepted = []
    for a, b in zip(odds, evens):
        if int(edges[(a-1-offset)//2]) & (1 << ((b-1-offset)//2)):
            accepted.extend((a, b))
    return accepted
