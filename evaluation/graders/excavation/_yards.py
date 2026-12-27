from fractions import Fraction
from ._integral import bounds, dot, faces, integral, intersect, overlap, positive, subtract, world
from ._plans import ZONES


def _surfaces(layers, side):
    design = list(faces(side, layers[1]))
    for box, base, ground, _ in faces(side, layers[0]):
        for other, grade, target, _ in design:
            if overlap(box, other):
                part = intersect(base, grade)
                if part:
                    yield part, subtract(ground, target)


def _corners(layers):
    """配准和调土都正确，但用每格四角的正、负高差平均值分别估算挖填。"""
    ground, design = (layer["z"] for layer in layers[:2])

    def estimate(pad, sign):
        x,y = pad
        readings = [ground[j][i]-design[-1-j][-1-i]
                    for u in (2*x,2*x+1) for v in (2*y,2*y+1)
                    for i in (u,u+1) for j in (v,v+1)]
        return sum(max(0,h*sign) for h in readings)*4.5**2/40

    return {k: estimate(end,1) + max(0., estimate(start,1)-estimate(end,-1))
            for k,(start,end) in layers[2]["routes"].items()}


def yard(layers, unlimited):
    # 以坪为单位结算。分开记正挖深和负挖深，不能直接对整区净额取正。
    pads = []
    for k, route in layers[2]["routes"].items():
        for end, (x, y) in enumerate(route):
            cell = [world(27, layers[2], p) for p in ((x,y), (x+1,y), (x+1,y+1), (x,y+1))]
            pads.append((k, end, cell, bounds(cell)))
    cut = {k: [Fraction(0), Fraction(0)] for k in ZONES}
    net = {k: [Fraction(0), Fraction(0)] for k in ZONES}
    stats = dict(fragments=0, cut_fill_splits=0, extra_contours=0)
    for poly, h in _surfaces(layers, 27):
        box = bounds(poly)
        for k, end, pad, region in pads:
            if not overlap(box, region):
                continue
            part = intersect(poly, pad)
            if not part:
                continue
            stats["fragments"] += 1
            net[k][end] += integral(part, h)
            pos = positive(part, h)
            if pos:
                cut[k][end] += integral(pos, h)
                stats["cut_fill_splits"] += any(dot(h,p) < 0 for p in part)

    def cubic(values):
        return {k: float(v/40) for k, v in values.items()}

    need = {k: cut[k][1] - net[k][1] for k in ZONES}
    reused = {k: min(cut[k][0], need[k]) for k in ZONES}
    gross = {k: sum(cut[k]) for k in ZONES}
    stats.update(signed_m3=cubic({k: sum(net[k]) for k in ZONES}),
                 challenge=dict(before_transfer_m3=cubic(gross), receiver_fill_m3=cubic(need),
                                donor_cut_m3=cubic({k: cut[k][0] for k in ZONES}),
                                sent_m3=cubic(reused), corner_mean_m3=_corners(layers)))
    return cubic(gross if unlimited else {k: gross[k]-reused[k] for k in ZONES}), stats
