from collections import defaultdict
from fractions import Fraction
from functools import lru_cache, reduce
from itertools import permutations
from operator import or_
import numpy as np


CAMERAS = ("P", "Q", "R")

ORDERS = tuple("".join(p) for p in permutations(CAMERAS))

CASES = 19  # 完好 + 分别有一次拉帘指令未执行


def program(moves, order, start):
    return (
        type(moves) is str
        and len(moves) == 18
        and moves.count("X") == moves.count("Y") == 9
        and "XXXX" not in moves
        and "YYYY" not in moves
        and type(order) is str
        and order in ORDERS
        and type(start) is int
        and 1 <= start <= 5
    )


def _changes(word):
    return sum(u != v for u, v in zip(word, word[1:]))


@lru_cache(1)
def _words():
    # 只在连续相同指令数、两组的总数均合规时继续。
    def extend(w, x, y):
        if x + y == 0:
            yield w
        if x and not w.endswith("XXX"):
            yield from extend(w + "X", x - 1, y)
        if y and not w.endswith("YYY"):
            yield from extend(w + "Y", x, y - 1)

    return sorted(extend("", 9, 9), key=lambda w: (_changes(w), w))


def _states(moves, start):
    """每次曝光期间两组的起止位移。列 0 为正常，列 1–18 各漏一次。"""
    result = []
    for t in range(start, start + 11, 5):
        frames = []
        for skip in range(CASES):
            w = moves[: skip - 1] + "." + moves[skip:] if skip else moves
            frames.append(tuple(w[:j].count(c) for c in "XY" for j in (t, t + 3)))
        result.append(frames)
    return result


@lru_cache(1)
def _choices():
    """同一段中漏掉的同字母指令对曝光位移有相同影响，不重复比较等效指令串。"""
    rows = []
    for t in range(1, 6):
        seen = set()
        for w in _words():
            key = tuple(w[: t + j].count("X") for j in (0, 3, 5, 8, 10, 13))
            if key not in seen:
                seen.add(key)
                rows.append((w, t))
    rows.sort(key=lambda z: (_changes(z[0]), z[1], z[0]))
    states = [_states(w, t) for w, t in rows]
    unique, index = np.unique(np.array(states, dtype=np.int8).reshape(-1, 4), axis=0, return_inverse=True)
    return rows, unique, index.reshape(len(rows), 3, CASES)


def _intersections(pts, screens):
    """把折线裁到帘的长度范围，将实际的交点投影到该组沿移动方向的位移。"""
    for a, b in screens:
        axis = int(a[1] == b[1])
        side = 1 - axis
        lo, hi = sorted((a[side], b[side]))
        sign = 1 if a[axis] <= 12 else -1
        for p, q in zip(pts, pts[1:]):
            height = q[side] - p[side]
            if height:
                first, last = sorted(((lo - p[side]) / height, (hi - p[side]) / height))
                first, last = max(0, first), min(1, last)
                if first > last:
                    continue
            elif lo <= p[side] <= hi:
                first, last = 0, 1
            else:
                continue
            left, right = sorted(sign * (p[axis] + k * (q[axis] - p[axis]) - a[axis]) for k in (first, last))
            if right >= 0 and left <= 9:
                yield axis, left, right


def _visible(pts, screens, frames, snapshots):
    pts = [[Fraction(x) for x in p] for p in pts]
    good = np.ones(len(frames), bool)
    # 遮挡区间为有理数闭区间，曝光前后位移为整数。只对参与不等式的端点作有向取整。
    for axis, lo, hi in _intersections(pts, screens):
        a, b = frames[:, axis * 2 : axis * 2 + 2].T
        top = hi.numerator // hi.denominator
        bottom = -((-lo.numerator) // lo.denominator)
        if snapshots:
            good &= ~(((a >= bottom) & (a <= top)) | ((b >= bottom) & (b <= top)))
        else:
            good &= (a > top) | (b < bottom)
    return good


def flags(s, paths, closed, frames, snapshots=False):
    first, _, third = s["layers"]
    result = {}
    for lamp, rays in paths.items():
        before = {cam for cam, chain in closed.get(lamp, {})}
        for key, points in rays.items():
            if key[0] in before:
                continue
            pts = [first["cameras"][key[0]][:2], *points, third["lights"][lamp]]
            result[lamp, key] = _visible(pts, first["screens"], frames, snapshots)
    return result


def _covers(paths, mask):
    """列举所有不含多余光路的证明，不要求最短，相互补足的不同证明均可交付。"""
    paths = sorted((key, bits) for key, bits in paths if bits)
    covers = []

    def visit(picked, seen, after):
        if seen == mask:
            if all(
                reduce(or_, (b for i, (k, b) in enumerate(picked) if i != j), 0) != mask
                for j in range(len(picked))
            ):
                covers.append(tuple(k for k, _ in picked))
            return
        for i in range(after, len(paths)):
            key, bits = paths[i]
            if bits & ~seen:
                visit(picked + [(key, bits)], seen | bits, i + 1)

    visit([], 0, 0)
    return sorted(covers, key=lambda c: (len(c), c))


def certify(s, paths, closed, moves, order, start, *, snapshots=False, normal_only=False):
    if not program(moves, order, start):
        raise ValueError("指令或拍摄设置不合法")
    frames = np.array(_states(moves, start), dtype=np.int8).reshape(-1, 4)
    successes = defaultdict(list)
    cases = 1 if normal_only else CASES
    for (n, k), seen in flags(s, paths, closed, frames, snapshots).items():
        i = order.index(k[0])
        mask = sum(1 << j for j, b in enumerate(seen[i * CASES : i * CASES + cases]) if b)
        if mask:
            successes[n].append((k, mask))
    return {n: proofs for n, options in successes.items() if (proofs := _covers(options, (1 << cases) - 1))}


def select(s, paths, closed, *, snapshots=False, normal_only=False):
    rows, frames, index = _choices()
    lamps = sorted(paths)
    mask = np.zeros((3, len(frames)), np.uint64)
    for (n, k), seen in flags(s, paths, closed, frames, snapshots).items():
        mask[CAMERAS.index(k[0]), seen] |= 1 << lamps.index(n)
    subsets = []
    for order in ORDERS:
        seen = mask[np.array([CAMERAS.index(c) for c in order])[:, None], index]
        every = np.bitwise_or.reduce(seen, axis=1)
        subsets.append(every[:, 0] if normal_only else np.bitwise_and.reduce(every, axis=1))
    selected = np.stack(subsets)
    # 同分按切换次数、第一台起拍、相机顺序、整条指令串依次比较。
    scores = np.bitwise_count(selected)
    levels = scores.max(axis=1)
    total = int(levels.max())
    candidates = []
    for j in np.flatnonzero(levels == total):
        row = int(np.flatnonzero(scores[j] == total)[0])
        moves, t = rows[row]
        candidates.append((_changes(moves), t, ORDERS[j], moves, row))
    changes, t, order, moves, row = min(candidates)
    valid = certify(s, paths, closed, moves, order, t, snapshots=snapshots, normal_only=normal_only)
    expected = int(selected[ORDERS.index(order), row])
    if sum(1 << lamps.index(n) for n in valid) != expected:
        raise ValueError("逐条光路核对与全场登记结果不符")
    local = int(np.bitwise_or.reduce(selected, axis=None)).bit_count()
    return valid, dict(
        moves=moves,
        order=order,
        start=t,
        changes=changes,
        counts=levels.tolist(),
        schedules=len(_words()) * 5 * 6,
        local_union=local,
        multi=sum(len(opts[0]) > 1 for opts in valid.values()),
    )
