from functools import lru_cache
import json
from math import fsum
import numpy as np
from ._integral import ONE, cells, clip, dot, faces, integral, intersect, open_integral, open_moments, overlap, positive, subtract, zones
from ._plans import ZONES
from ._sweep import panels, SHOE


def _matrix(poly, disks):
    # b = (1, (X-12)/12, (Y-12)/12)。返回扣桩后 ∫bbᵀ，横坐标以半米计。
    area, x, y, xx, xy, yy = open_moments(poly, disks)
    u, v = x/24-area, y/24-area
    uv = xy/576-u-v-area
    return np.array([[area,u,v], [u,xx/576-2*u-area,uv], [v,uv,yy/576-2*v-area]])


def _partial(poly, field, matrix, disks):
    signs = [dot(field,p) for p in poly]
    if max(signs) <= 0:
        return 0.
    if min(signs) >= 0:
        return matrix
    return _matrix(clip(poly,field), disks)


def plan(pieces, disks):
    """拟合统一限深平面。用保留区的二阶矩计算体积、两个静矩和解析雅可比。"""
    # R 为可挖岩厚，L 为限深。实际挖深在 L>R 取 R，在 0<L<R 取 L。
    # 全片被桩遮住时对所有设定均无影响。
    records = []
    for name, poly, r in pieces:
        m = _matrix(poly, disks)
        if m[0,0] > 1e-12:
            a,b,c,d = r
            coeff = [(24*a+24*b+c)/d, 24*a/d, 24*b/d]
            records.append((ZONES.index(name), poly, r, m, coeff))
    if not records:
        return None
    labels, _, _, moments, rock = zip(*records)
    moments, rock = np.array(moments), np.array(rock)
    full = np.einsum("ijk,ik->ij", moments, rock)
    target = full.sum(axis=0)*.5
    scale = 10**10

    def assess(setting):
        a,b,c = (round(float(v)*scale) for v in setting)
        ceiling = (b, c, 24*(a-b-c), 24*scale)
        coeff = np.array([a/scale,b/scale,c/scale])
        # 若限深在全场均非负，可省去第一轮裁剪。
        above = moments if a >= abs(b)+abs(c) else moments.copy()
        capped = np.zeros_like(moments)
        for k, (_, poly, r, m, _) in enumerate(records):
            if above is not moments:
                above[k] = _partial(poly, ceiling, m, disks)
            capped[k] = _partial(poly, subtract(ceiling,r), m, disks)
        free = above - capped
        result = np.einsum("ijk,ik->ij", capped, rock) + free @ coeff
        return result, free.sum(axis=0)

    setting = np.round([target[0]/moments[:,0,0].sum(), 0., 0.], 10)
    previous = float("inf")
    for _ in range(20):
        actual, jac = assess(setting)
        error = actual.sum(axis=0)-target
        residual = float(max(abs(error))/target[0])
        if residual <= 1e-10:
            break
        if residual >= previous:
            setting = (setting+last)/2
            continue
        previous, last = residual, setting
        step, *_ = np.linalg.lstsq(jac, error, rcond=None)
        setting = np.round(setting-step, 10)
    else:
        raise ValueError(f"浮台配平未收敛，归一化残差 {residual}")
    a,b,_ = setting
    potential = np.bincount(labels, full[:,0], minlength=4)
    lost = np.bincount(labels, full[:,0]-actual[:,0], minlength=4)
    return dict(zip(ZONES, lost.tolist())), dict(
        plane_dm=setting.tolist(), end_depth_dm=[float(a-b), float(a+b)],
        potential_m3=dict(zip(ZONES, (potential/40).tolist())),
        centroid_m=(12+12*target[1:]/target[0]).tolist(), residual_fraction=residual)


def _rocks(skin, design, lots):
    # 板内含中心，故最低岩顶超过设计面时，中心必然需要清土。
    for box, foot, control in skin:
        for other, grade, g, _ in design:
            if not overlap(box, other):
                continue
            bed = subtract(control,g)
            hit = positive(intersect(foot,grade), bed)
            if not hit:
                continue
            for name, region, lot in lots:
                if overlap(region,box) and overlap(region,other):
                    part = intersect(hit,lot)
                    if part and integral(part, ONE):
                        yield name, part, bed


@lru_cache(maxsize=6)
def _bed(raw, shoe, corners_only):
    # 桩位的单图替换不改变探测板运动及岩顶与设计的交线。
    ground, grade, lots = json.loads(raw)
    skin = panels(ground, shoe=shoe, corners_only=corners_only)
    return len(skin), list(_rocks(skin, list(faces(24, grade)), list(zones(lots))))


def platform(layers, unlimited=False, *, shoe=SHOE, corners_only=False):
    disks = list(cells(24, layers[3]))
    lots = list(zones(layers[2]))
    design = list(faces(24, layers[1]))
    soil = {k: [] for k in ZONES}
    stats = dict(fragments=0, cut_fill_splits=0, extra_contours=0)
    for box, ground, z, t in faces(24, layers[0]):
        nearby = [zone for zone in lots if overlap(box, zone[1])]
        for other, grade, g, _ in design:
            if not overlap(box,other):
                continue
            common = intersect(ground,grade)
            if not common:
                continue
            h = subtract(z,g)
            rock = subtract(h,t)
            for name, region, lot in nearby:
                if not overlap(other,region):
                    continue
                part = intersect(common,lot)
                if not part or not integral(part,ONE):
                    continue
                stats["fragments"] += 1
                pos = positive(part,h)
                if pos:
                    stats["cut_fill_splits"] += any(dot(h,p)<0 for p in part)
                    stats["extra_contours"] += min(dot(rock,p) for p in pos)<0<max(dot(rock,p) for p in pos)
                    soil[name].append(open_integral(pos,t,disks))
                    if unlimited:
                        soil[name].append(open_integral(positive(pos,rock), rock, disks))
    base = {k: fsum(values)/40 for k,values in soil.items()}
    if unlimited:
        return base, stats
    size, pieces = _bed(json.dumps(layers[:3],sort_keys=True), shoe, corners_only)
    stats.update(swept_panels=size, hard_faces=len(pieces))
    solution = plan(pieces, disks)
    if solution is None:
        stats["challenge"] = dict(soft_m3=base, uniform_half_m3=base)
        return base, stats
    lost, stats["quota"] = solution
    full = stats["quota"]["potential_m3"]
    stats["challenge"] = dict(soft_m3=base, uniform_half_m3={k: base[k]+full[k]/2 for k in ZONES})
    return {k: base[k]+full[k]-lost[k]/40 for k in ZONES}, stats
