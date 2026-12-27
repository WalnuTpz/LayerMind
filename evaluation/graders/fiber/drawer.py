from functools import lru_cache
from typing import NamedTuple
import numpy as np


def grid(n):
    m = n//4
    return [(x, y) for y in range(m+1) for x in range(m+1) if x in (0, m) or y in (0, m)]

RIM = [0, 1, 2, 3, 5, 7, 11, 10, 9, 8, 6, 4]


def face_order(face):
    """按对齐后的行序读线号。先由基准孔位反求图上位置。"""
    n = len(face["pins"])
    holes = grid(n)
    pins = []
    for x, y in holes:
        if face["back"]:
            x, y = y, x
        for _ in range(face["corner"]):
            x, y = n//4-y, x
        pins.append(face["pins"][holes.index((x, y))])
    return pins


def _shift(times, delay):
    def span(k):
        arrivals = [t + delay[(i+k) % 12] for i, t in enumerate(times)]
        return max(arrivals)-min(arrivals)

    return min(range(12), key=span)


class Return(NamedTuple):
    # 按背右孔号列未转动时的背左孔和耗时，再按延时线号列去程写入量。
    holes: tuple
    ticks: tuple
    delay: tuple


def _prepare(layers):
    ports = list(range(12))
    time = [0]*12
    paths = [[] for _ in ports]
    backs = []
    for front, back in layers:
        left, right = (face_order(f) for f in front["faces"])
        delay = [0]*12
        for i, p in enumerate(ports):
            a = left[RIM[p]]
            b = front["turns"][a]
            ports[i] = RIM.index(right.index(b))
            time[i] += abs(2*a - (2*b+1))
            paths[i].append([a+1, b+1])
            delay[ports[i]] = time[i]
        left, right = (face_order(f) for f in back["faces"])
        holes, ticks = [], []
        for p in RIM:
            b = right[p]
            a = back["turns"].index(b)
            holes.append(RIM.index(left.index(a)))
            ticks.append(abs(2*a - (2*b+1)))
        backs.append(Return(tuple(holes), tuple(ticks), tuple(t-min(time) for t in delay)))
    return (tuple(ports), tuple(time), tuple(reversed(backs))), paths


class Selection(NamedTuple):
    best: tuple
    no_window: tuple | None
    no_motor: tuple | None
    no_priority: tuple
    count: int
    tied: int
    first_penalty: int
    forced_gap: int


def _digits(code):
    return tuple(int(code//12**j % 12) for j in reversed(range(5)))


@lru_cache(maxsize=1024)
def _select(ports, time, backs, *, relaxed=False):
    """按原输入保留十二路。先只展开合规前缀，需要计算放宽对照时再保留满足任一限制的前缀。"""
    pos = np.array([ports], dtype=np.int16)
    t = np.array([time], dtype=np.int16)
    # 竖线最多 10×23 拍，五组延时线最多 22×(1+...+5) 拍。
    index = np.zeros(1, dtype=np.int32)
    cost = prev = older = np.zeros(1, dtype=np.int16)
    motor = window = np.ones(1, dtype=bool)
    for j, step in enumerate(backs):
        out, durations, delay = np.asarray(step, dtype=np.int16)
        k = np.arange(12, dtype=np.int16)
        distance = np.abs(k - (index % 12)[:, None]).astype(np.int16)
        turn = np.minimum(distance, 12-distance)
        ok = motor[:, None] & ((older+prev)[:, None]+turn <= 8)
        viable = ok | window[:, None] if relaxed else ok & window[:, None]
        row, setting = np.nonzero(viable)
        if not len(row):
            return None
        motor = ok[row, setting]
        index = 12*index[row]+k[setting]
        older, prev = prev[row], turn[row, setting]
        cost = cost[row]+prev
        before = (t+durations[pos])[row]
        pos = (out[pos][row]+k[setting, None]) % 12
        t = before+delay[pos]
        span = np.ptp(t, axis=1)
        window = window[row]
        if j < 4:
            window &= span <= 64
        if j == 0:
            opening = span

    def narrow(candidates, criterion):
        return candidates[criterion[candidates] == criterion[candidates].min()]

    def pick(valid, priority=True):
        keys = np.flatnonzero(valid)
        tied = narrow(keys, span)
        finalists = narrow(tied, early) if priority else tied
        return int(narrow(finalists, cost)[0]), len(tied)

    legal = motor & window
    if not legal.any():
        return None
    early = t[:, :6].sum(axis=1)
    winner, tied = pick(legal)
    initial = opening[index//12**4]
    forced = legal & (initial == opening.min())
    gap = int(span[forced].min()-span[winner]) if forced.any() else -1
    no_window = _digits(index[pick(motor)[0]]) if relaxed else None
    no_motor = _digits(index[pick(window)[0]]) if relaxed else None
    return Selection(_digits(index[winner]), no_window, no_motor, _digits(index[pick(legal, False)[0]]),
                     int(legal.sum()), tied,
                     int(initial[winner]-opening.min()), gap)


def _replay(layers, prepared, shifts=None, forget=False, *, spans=None):
    (ports, time, backs), paths = prepared
    ports, time = list(ports), list(time)
    paths = [p.copy() for p in paths]
    for j, step in enumerate(backs):
        card = layers[4-j][1]
        right = face_order(card["faces"][1])
        by_hole = [0]*12
        for i, p in enumerate(ports):
            b = right[RIM[p]]
            a = card["turns"].index(b)
            ports[i] = step.holes[p]
            time[i] += step.ticks[p]
            paths[i].append([b+1, a+1])
            by_hole[ports[i]] = time[i]
        k = _shift(by_hole, step.delay) if shifts is None else shifts[j]
        for i, p in enumerate(ports):
            ports[i] = (p+k) % 12
            if not forget:
                time[i] += step.delay[ports[i]]
            paths[i][-1].append(ports[i]+1)
        if spans is not None:
            spans.append(max(time)-min(time))
    return [p+1 for p in ports], paths


def assess(layers, paths, probes, parts):
    """由背左线号和延时线号恢复五个位置，再用同一设置重放各路。"""
    if any(not isinstance(paths.get(str(i)), list) or len(paths[str(i)]) != 10 for i in probes):
        return False, False
    shifts = []
    for j, row in enumerate(paths[str(probes[0])][5:]):
        if (not isinstance(row, list) or len(row) != 3 or
                any(type(x) is not int or not 1 <= x <= 12 for x in row)):
            return False, False
        left = face_order(layers[4-j][1]["faces"][0])
        pin = RIM.index(left.index(row[1]-1))
        shifts.append((row[2]-1-pin) % 12)
    prepared = _prepare(layers)
    spans = []
    _, actual = _replay(layers, prepared, shifts, spans=spans)
    for i in probes:
        for row, expected in zip(paths[str(i)], actual[i-1]):
            if not isinstance(row, list) or row != expected or any(type(x) is not int for x in row):
                return False, False
    delta = [abs(a-b) for a, b in zip([0]+shifts, shifts)]
    travel = [min(d, 12-d) for d in delta]
    parts.update(shifts=shifts, span_ticks=spans, travel=travel)
    legal = max(spans[:4]) <= 64 and all(sum(travel[i:i+3]) <= 8 for i in range(3))
    return legal, legal and tuple(shifts) == _select(*prepared[0]).best
