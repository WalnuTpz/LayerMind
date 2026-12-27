from collections import defaultdict
from functools import lru_cache
import json
from math import gcd
from ._integral import ONE, bounds, clip, cross, dot, edges, faces, integral, intersect, outside, overlap, plane, subtract


SHOE = ((-2, -1), (2, -1), (0, 2))


def _center(p, offset):
    return p[0]-offset[0], p[1]-offset[1], 1


def _regions(mesh, shoe, corners_only):
    """板角对面、板边对网边、板内对网点的候选接触。"""
    x, y = zip(*shoe)
    left, right, bottom, top = -min(x), 48-max(x), -min(y), 48-max(y)
    domain = [(left,bottom,1), (right,bottom,1), (right,top,1), (left,top,1)]
    starts, more, heights = [], [], {}
    neighbors = defaultdict(set)
    shared = defaultdict(set)
    for _, triangle, z, t in mesh:
        f = subtract(z, t)
        a,b,c,d = f
        for u,v in edges(triangle):
            heights[u] = dot(f,u)//d
            neighbors[u].update(triangle)
            shared[tuple(sorted((u,v)))].update(triangle)

        # 用第一个板角的整张测网作初始覆盖。面内只有最低端的板角可能决定结果。
        values = [a*i+b*j for i,j in shoe]
        for k, offset in enumerate(shoe):
            if k and not corners_only and values[k] > min(values):
                continue
            poly = intersect([_center(p,offset) for p in triangle], domain)
            if poly and integral(poly, ONE):
                (more if k else starts).append((poly, (a,b,c+values[k],d)))
    if corners_only:
        return starts, more, domain

    for (u,v), vertices in shared.items():
        for r,s in (edges(shoe) if len(shoe)>2 else [shoe]):
            ring = [_center(u,r), _center(u,s), _center(v,s), _center(v,r)]
            det = dot(cross(*ring[:2]), ring[2])
            if not det:  # 平行边相遇只在零面积集合上单独发生。
                continue
            h, k = heights[u], heights[v]
            if det < 0:
                ring.reverse()
                h, k = k, h
            field = plane(ring[:3], (h,h,k))
            # 在相邻任一三角面上若存在更低的可实现高度，该边接触面就不支撑底面。
            if all(dot(field, _center(p,d)) <= heights[p]*field[3]
                   for p in vertices for d in shoe):
                more.append((ring, field))

    if len(shoe) > 2:
        for p, near in neighbors.items():
            h = heights[p]
            if all(heights[q] >= h for q in near):
                more.append(([_center(p,d) for d in shoe], (0,0,h,1)))
    return starts, more, domain


def _join(p, q):
    """若反向共边两端拼起来仍是凸角，就删除那条内边。"""
    for i,b in enumerate(p):
        a = p[i-1]
        if a not in q:
            continue
        j = q.index(a)
        if q[j-1] != b:
            continue
        if (dot(cross(p[i-2],a), q[(j+1)%len(q)]) >= 0 and
                dot(cross(q[j-2],b), p[(i+1)%len(p)]) >= 0):
            return (p[i:]+p[:i])[:-1] + (q[j:]+q[:j])[:-1]
    return None


def _merge(pieces):
    # 局部比较会把同一个接触面切碎。只合并完全同面的相邻凸片，后续仍可直接裁剪。
    groups = defaultdict(list)
    for _, poly, field in pieces:
        d = gcd(*field)
        groups[tuple(v//d for v in field)].append(poly)
    for field, pending in groups.items():
        while pending:
            poly = pending.pop()
            while True:
                for k, other in enumerate(pending):
                    combined = _join(poly,other)
                    if combined:
                        poly = combined
                        pending.pop(k)
                        break
                else:
                    break
            poly = [p for i,p in enumerate(poly) if dot(cross(poly[i-1],p),poly[(i+1)%len(poly)])]
            yield bounds(poly), poly, field


@lru_cache(maxsize=12)
def envelope(raw, shoe=SHOE, corners_only=False):
    starts, candidates, domain = _regions(faces(24, json.loads(raw)), shoe, corners_only)
    pieces = [(bounds(poly), poly, f) for poly,f in starts]
    for footprint, lower in candidates:
        region = bounds(footprint)
        updated = []
        for box, poly, field in pieces:
            if not overlap(box, region):
                updated.append((box,poly,field))
                continue
            gap = subtract(field, lower)
            if not any(dot(gap,p)>0 for p in poly):
                updated.append((box,poly,field))
                continue
            switch = clip(footprint, gap)
            cut = intersect(poly,switch) if switch else []
            if not cut or not integral(cut, ONE):
                updated.append((box,poly,field))
                continue
            updated.append((bounds(cut),cut,lower))
            for rest in outside(poly, switch):
                if integral(rest, ONE):
                    updated.append((bounds(rest),rest,field))
        pieces = updated
    pieces = list(_merge(pieces))
    if sum(integral(p,ONE) for _,p,_ in pieces) != integral(domain,ONE):
        raise ValueError("探测板覆盖面积异常")
    return pieces


def panels(layer, *, shoe=SHOE, corners_only=False):
    return envelope(json.dumps(layer,sort_keys=True), shoe, corners_only)
