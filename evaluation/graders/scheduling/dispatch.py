from .model import YARDS
from .solver import approach, reservations


ALL = (1 << 6) - 1

EXTRA = 8


def hazards(scene):
    """计算每个起跑相位、方向下可能产生冲突的货位。A 连续运行。"""
    pa, pb = (sum(route["travel"]) for route in scene["layers"][:2])
    # B 首趟在全段进场后，A 的任何负圈预约均早已过期。
    danger = [[0, 0] for _ in range(pa)]
    marks = {}
    for x, y, u, v, _, slot in scene["layers"][2]["links"]:
        marks[x, y] = marks[u, v] = (1 << (slot-1)) | (1 << (slot % 6))
    for a, b, kind, da, db, *_ in reservations(scene):
        gate = kind == "aisle"
        back = (-(b.t+b.length) if gate else -b.t) % pb
        for rev, t in enumerate((b.t, back)):
            start = a.t - t
            for offset in range(1-db, da):
                danger[(start+offset) % pa][rev] = ALL
            if gate:
                for offset in range(1-db-EXTRA, 1-db):
                    danger[(start+offset) % pa][rev] |= marks[b.point]
    return pa, pb, danger


def entries(scene):
    for d in range(YARDS[scene["item"]].delays):
        trace = []
        time = approach(scene, d, trace)
        lane, bit = trace[-1][:2]
        first = 5-lane if bit else lane
        yield time, sum(1 << ((first+i) % 6) for i in range(3))


def replay(scene, delay, policy):
    """只按操作表行号和实际灯色读指令，逐一走遍真实货位、相位和电量。"""
    if type(delay) is not int or not 0 <= delay < YARDS[27].delays or not isinstance(policy, list) or not policy:
        return False
    for row in policy:
        if (not isinstance(row, list) or len(row) != 2
                or any(type(x) is not int or not 1 <= abs(x) <= len(policy) for x in row)):
            return False
    period, lap, danger = hazards(scene)
    time, initial = list(entries(scene))[delay]
    todo = [(0, time % period, 3, k) for k in range(6) if initial & (1 << k)]
    visited = set()
    while todo:
        current = row, phase, battery, position = todo.pop()
        if current in visited:
            continue
        visited.add(current)
        value = policy[row][position >= 2]
        direction, target = int(value < 0), abs(value)-1
        if (direction and not battery) or danger[phase][direction] & (1 << position):
            return False
        when = (phase+lap+(36 if direction else 18)) % period
        step = -1 if direction else 1
        charge = min(3, battery+step)
        for shift in ([1, 2] if position in (1, 4) else [1]):
            todo.append((target, when, charge, (position+step*shift) % 6))
    return True
