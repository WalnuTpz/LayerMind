from fractions import Fraction
from math import gcd


def cone(eye, y, panel):
    """屏的两竖边、两斜边投影到 y 平面，返回内侧为非负的四个半平面。"""
    x0, y0, z0 = eye
    a, b = panel
    # 让两个端点的齐次分母为正，包括从目标反向投向机位的情况。
    sign = 1 if y > y0 else -1
    d = abs(y - y0)

    def edge(p):
        x, v, lo, hi = p
        w = (v - y0) * sign
        return x0 * w + (x - x0) * d, z0 * w + (lo - z0) * d, z0 * w + (hi - z0) * d, w

    l, r = edge(a), edge(b)
    if l[0] * r[3] > r[0] * l[3]:
        l, r = r, l
    u, f, g, s = l
    v, h, k, t = r
    span = v*s - u*t
    if span == 0:
        # 从眼点看恰好侧对屏，只挡一条闭线。纵向范围取四角的包络。
        low = (s, f) if f*t <= h*s else (t, h)
        high = (s, g) if g*t >= k*s else (t, k)
        return ((s, 0, -u), (-s, 0, u), (0, low[0], -low[1]), (0, -high[0], high[1]))
    return ((s, 0, -u), (-t, 0, v),
            (f*t - h*s, span, u*h - v*f), (k*s - g*t, -span, v*g - u*k))


def interval(planes, fixed, low, high, *, horizontal=False):
    """投影闭集与一条水平或竖直标段相交，保留仅触及一点的情形。"""
    a, b, c, d = low, 1, high, 1
    for i, j, k in planes:
        m, n = (i, j) if horizontal else (j, i)
        value = -k - n * fixed
        if m > 0:
            if value*b > a*m:
                a, b = value, m
        elif m < 0:
            if value*d > c*m:
                c, d = -value, -m
        elif value > 0:
            return None
        if a*d > b*c:
            return None
    return Fraction(a, b), Fraction(c, d)


def split(poly, plane):
    """沿一条直线分出内、外两片。交点约分，控制多轮裁剪的整数位数。"""
    a, b, c = plane
    inside, outside = [], []
    p = poly[-1]
    f = a*p[0] + b*p[1] + c*p[2]
    for q in poly:
        g = a*q[0] + b*q[1] + c*q[2]
        if f*g < 0:
            x, z, w = (g*p[i] - f*q[i] for i in range(3))
            scale = gcd(x, z, w) * (1 if w > 0 else -1)
            hit = x // scale, z // scale, w // scale
            inside.append(hit)
            outside.append(hit)
        if g >= 0:
            inside.append(q)
        if g <= 0:
            outside.append(q)
        p, f = q, g
    return inside, outside


def subtract(pieces, planes):
    """逐片剔除一个阴影。仅继续裁剪尚在所有已处理半平面内的那部分。"""
    visible = []
    for poly in pieces:
        # 若整片在某条边外，连分片也不需要。
        if any(all(a*x + b*z + c*w <= 0 for x, z, w in poly) for a, b, c in planes):
            visible.append(poly)
            continue
        for plane in planes:
            poly, out = split(poly, plane)
            if len(out) >= 3:
                visible.append(out)
            if len(poly) < 3:
                break
    return visible


def area(polys):
    double = Fraction()
    for poly in polys:
        u, v, w = poly[-1]
        for x, z, t in poly:
            double += Fraction(u*z - v*x, w*t)
            u, v, w = x, z, t
    return double / 2
