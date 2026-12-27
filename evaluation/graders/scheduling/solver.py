from collections import defaultdict
from dataclasses import dataclass, replace
from .model import LANES, YARDS, strands, world


def approach(scene, delay, trace=None, *, lane=2, bit=0):
    t = delay
    for stage in scene["layers"][3:]:
        if stage["reverse"]:
            lane = LANES - 1 - lane
        moves = active = 0
        for j, bank in enumerate(stage["bank"]):
            bit ^= lane in bank["flips"]
            cost = bank["times"][lane]
            k, lower = divmod(lane - j % 2, 2)
            if 0 <= k < len(bank["switches"]):
                switch = bank["switches"][k]
                cross = (switch == "X" or (switch == "F" and bit)
                         or (switch[0] == "T" and (t - int(switch[1])) % 6 < 3)
                         or (switch[0] == "S" and (t - int(switch[1])) % 7 < 3))
                if cross:
                    moves += 1
                    active += switch == "F"
                    lane += -1 if lower else 1
            t += cost
        if stage["reverse"]:
            lane = LANES - 1 - lane
        if trace is not None:
            trace.append((lane, bit, t, moves, active))
    return t


@dataclass(frozen=True)
class Visit:
    t: int
    length: int
    point: tuple
    dest: tuple
    seam: bool
    repeat: bool


def timetable(item, route):
    path = [world(item, route["turn"], x, y) for x, y, _ in strands(item, route)]
    start = route["origin"]
    visits = defaultdict(list)
    t = 0
    for i in range(len(path)):
        idx = (i + start) % len(path)
        p, q = path[idx], path[(idx + 1) % len(path)]
        dt = route["travel"][idx]
        visits[p].append(Visit(t, dt, p, q, i == len(path) - 1, bool(visits[p])))
        t += dt
    return visits, t


def hazards(item, rules):
    """生成一对触发位置及其锁型、时长参数。"""
    w = YARDS[item].width
    for i, cell in enumerate(rules["cells"]):
        if cell:
            p = i % w + 1, i // w + 1
            yield p, p, "point", *cell
    for x, y, u, v, length, heavy in rules["links"]:
        p, q = (x, y), (u, v)
        if item in (26, 27):
            yield p, q, "aisle", length, length
        else:
            kind = "lift" if heavy else "link"
            yield p, q, kind, length, length
            yield q, p, kind, length, length


def reservations(scene, *, convoy=True):
    item = scene["item"]
    a, b, rules = scene["layers"][:3]
    rows, ta = timetable(item, a)
    cols, tb = timetable(item, b)
    if item == 25 and convoy:
        for row in rows.values():
            row.extend([replace(v, t=v.t+7, repeat=True) for v in row])
    for p, q, kind, ca, cb in hazards(item, rules):
        if kind == "aisle":
            left = [v for v in rows[p] + rows[q] if {v.point, v.dest} == {p, q}]
            right = [v for v in cols[p] + cols[q] if {v.point, v.dest} == {p, q}]
        else:
            left, right = rows[p], cols[q]
        for va in left:
            for vb in right:
                da, db = ca, cb
                if kind == "aisle":
                    da += va.length
                    db += vb.length
                yield va, vb, kind, da, db, ta, tb
