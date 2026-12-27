from math import inf
from evaluation import scoring
from . import intakes, staged, switches
from .continuity import legal
from .model import SIZE, ZONES, graph
from .tide import at_stage, tide


def _integer(value, expected):
    return type(value) is int and value == expected


def _ids(value, limit, maximum):
    return (type(value) is list and len(value) <= maximum
            and all(type(t) is int and 1 <= t <= limit for t in value)
            and len(value) == len(set(value)))


def _walk(scene, network, z, word, start):
    """拒绝绕回、越界、越过目标继续走、跳过涵洞方向或省去中间步。"""
    n = SIZE[scene["item"]]
    if not isinstance(word, str) or len(word) >= n*n:
        return None
    floor, adj = network
    path, visited = [start], {start}
    direction = {"U": -n, "R": 1, "D": n, "L": -1}
    targets = scene["base"]["zones"][z]
    for ch in word:
        u = path[-1]
        if u in targets:
            return None
        if ch == "J" and scene["item"] == 6:
            v = next((b for b, _, loss, _ in adj[u] if loss), None)
        elif ch in direction:
            v = u+direction[ch]
            if abs(v % n-u % n)+abs(v//n-u//n) != 1 or not 0 <= v < len(floor):
                return None
        else:
            return None
        if v is None or v in visited or not any(b == v for b, *_ in adj[u]):
            return None
        visited.add(v)
        path.append(v)
    return path if path[-1] in targets else None


def _cost(network, path):
    floor, adj = network
    high, spent = floor[path[0]], 0
    for u, v in zip(path, path[1:]):
        lip, drop = min(((h, d) for w, h, d, _ in adj[u] if w == v), default=(inf, 0))
        high = max(high, lip+spent, floor[v]+spent+drop)
        spent += drop
    return high


def _double(scene, network, conditions, z, raw, ref):
    if type(raw) is not list or len(raw) != 2:
        return False, False
    start = scene["base"]["inlets"][0]
    a, b = [_walk(scene, network, z, word, start) for word in raw]
    if not a or not b or set(a[1:]).intersection(b[1:]):
        return False, False
    # 两路都在同一个冲开位置下才算可执行。高度报错不改变这项判定。
    cost = min(max(_cost(net, a), _cost(net, b)) for net in conditions)
    return cost < inf, cost == ref


def _warehouse(scene, network, z, raw, word, ref, count):
    if type(raw) is not list or len(raw) != 2 or not all(_ids(row, SIZE[6], 2) for row in raw):
        return False, False, False
    net = switches.adjusted(network, raw)
    source = scene["base"]["inlets"][0]
    actual = switches.backward(net, source, {z: scene["base"]["zones"][z]})[0][z]
    plan_ok = actual == ref and sum(map(len, raw)) == count
    path = _walk(scene, net, z, word, source)
    return bool(path), plan_ok, bool(path and actual == ref and _cost(net, path) == ref)


def _pipe(raw):
    n = SIZE[7]
    if type(raw) is not list or len(raw) != 2:
        return None
    if any(type(pt) is not list or len(pt) != 2 or
           any(type(i) is not int or not 1 <= i <= n for i in pt) for pt in raw):
        return None
    return tuple(sorted((y-1)*n+x-1 for x, y in raw))


def read_plan(raw, access):
    if type(raw) is not list or len(raw) != 3:
        return None
    early, late, vectors = access
    actions = []
    for i, value in enumerate(raw):
        if value == []:
            actions.append(None)
        else:
            edge = _pipe(value)
            if not edge or edge not in (late if i else early):
                return None
            actions.append(edge)
    for second in actions[1:]:
        pair = tuple(e for e in (actions[0], second) if e)
        if not legal(vectors, pair):
            return None
    return tuple(actions)


def _harbour(scene, network, windows, z, raw, h):
    n = SIZE[8]
    if type(raw) is not list or len(raw) != 3 or any(type(t) is not int or not 1 <= t <= n for t in raw[:2]):
        return False, False
    start = (raw[1]-1)*n+raw[0]-1
    if start not in scene["base"]["inlets"]:
        return False, False
    path = _walk(scene, network, z, raw[2], start)
    if not path:
        return False, False
    if at_stage(network, scene, windows, path, h):
        return True, True
    # 同一组开放闸门内随 H 升高只会更容易。每次关闸前一级和最后一段各验一次。
    on, off = windows
    ends = {t-1 for t in off if t != inf}
    final = max([0, *ends, *(t for t in on if t != inf)])
    ends.add(final+max(network[0])+4*len(path)+max(abs(x) for x in scene["layers"][3]["offsets"])+100)
    return any(at_stage(network, scene, windows, path, t) for t in ends), False


def score(scene, gold, reply):
    item = scene["item"]
    reply = reply if type(reply) is dict else {}
    main = scoring.equal(reply.get("answer"), gold["answer"])
    ref = gold["evidence"]
    ev = reply.get("evidence")
    if type(ev) is not dict or not ev.keys() <= ref.keys():
        ev = {}

    def field(key):
        obj = ev.get(key)
        return obj if type(obj) is dict and obj.keys() <= set(ZONES) else {}

    net = graph(scene)
    if item == 5:
        conditions = [case for _, case in intakes.scenarios(scene)]
    if item == 7:
        access = staged.access(scene, net)
        networks = [staged.prepare(scene, net, reverse=v) for v in (False, True)]
    errors, parts = [], {}
    valid = optimal = True
    if item == 8:
        locks = ev.get("locks")
        valid = _ids(locks, len(scene["layers"][2]["gates"]), 3)
        actual, minimal = {}, False
        windows = None
        if valid:
            actual, _, windows = tide(scene, net, locked=tuple(i-1 for i in locks))
            minimal = actual == ref["levels"] and len(locks) == len(ref["locks"])
        optimal = valid and minimal
        if not valid:
            errors.append("挡板清单缺失、重复或越界")
        elif not minimal:
            errors.append("全港方案的水位或挡板数未达到最优")
        parts["locks"] = int(minimal)

    for z in ZONES:
        claimed = field("levels").get(z)
        target = ref["levels"][z]
        word = field("paths").get(z)
        numbers = int(_integer(claimed, target))
        if item == 5:
            possible, best = _double(scene, net, conditions, z, word, target)
            parts[z] = (numbers+best)/2
        elif item == 6:
            count = sum(map(len, ref["switches"][z]))
            possible, control, path = _warehouse(scene, net, z, field("switches").get(z), word, target, count)
            best = control and path
            parts[f"switches_{z}"] = int(control)
            if not control:
                errors.append(f"{z} 区开关设置缺失、无效或未达到最优水位和最少开关数")
            parts[z] = (numbers+control+path)/3
        elif item == 7:
            plan = read_plan(field("plans").get(z), access)
            possible = plan is not None
            best = False
            if possible:
                actual = staged.execute(networks, scene["base"]["zones"][z], plan)
                count = sum(bool(p) for p in ref["plans"][z])
                best = sorted(actual) == target and sum(bool(a) for a in plan) == count
            numbers = 0
            if type(claimed) is list and len(claimed) <= 2:
                numbers = sum(_integer(v, x) for v, x in zip(claimed, target))/2
            parts[z] = (numbers+best)/2
        else:
            possible, path = (False, False) if windows is None else _harbour(
                scene, net, windows, z, word, actual[z])
            # 方案全局比较，水路逐区给分。别区未达标不抹去本区已经证实的结果。
            best = actual.get(z) == target and path
            parts[z] = (numbers+minimal+best)/3
        parts[f"levels_{z}"] = numbers
        if item == 7:
            parts[f"plans_{z}"] = int(best)
        else:
            parts[f"paths_{z}"] = int(path if item == 6 else best)
        if numbers != 1:
            errors.append(f"{z} 区水位缺失或不符")
        task = {5: "两条水路", 6: "开关调整后的水路", 7: "两轮施工计划", 8: "挡板安装后的水路"}[item]
        if not possible:
            errors.append(f"{z} 区{task}缺失或不可行")
        elif not (path if item == 6 else best):
            errors.append(f"{z} 区{task}未达到规定最优值")
        valid &= possible
        optimal &= best
    evidence = sum(parts[z] for z in ZONES)/4
    return scoring.result(main, evidence, parts=parts, errors=errors, legal=valid, optimal=optimal)
