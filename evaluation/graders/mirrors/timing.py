from fractions import Fraction
from math import ceil, dist, isqrt


def _points(s, lamp, key, middle):
    first, _, third, *_ = s["layers"]
    return [first["cameras"][key[0]][:2], *middle, third["lights"][lamp]]


def _arrival(s, name, key, middle, independent):
    mirrors = s["layers"][1]["mirrors"]
    pts = _points(s, name, key, middle)
    if independent:
        result = ceil(sum(map(dist, pts, pts[1:]))-1e-9)
        for i, point in zip(key[1], middle):
            a, b = mirrors[i]
            if min(dist(point, a), dist(point, b)) <= dist(a, b)/4+1e-9:
                result += 3
        return result
    from .optics import reflect
    target = pts[-1]
    for i in reversed(key[1]):
        target = reflect(target, mirrors[i])
    length2 = sum((x-y)**2 for x, y in zip(pts[0], target))
    result = isqrt(length2-1)+1
    for i, p in zip(key[1], middle):
        a, b = mirrors[i]
        k = int(a[0] == b[0])
        x = Fraction(p[k])
        if min(abs(x-a[k]), abs(x-b[k]))*4 <= abs(a[k]-b[k]):
            result += 3
    return result
