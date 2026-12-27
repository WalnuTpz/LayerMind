from fractions import Fraction
from itertools import combinations
from evaluation import scoring
from . import curtains, receiver, relay
from .engine import ZONES, _catalog


def _ray_key(ray, options):
    if not isinstance(ray, dict):
        return
    fields = {"camera", "mirrors", "points"}
    if set(ray) != fields and set(ray) != fields | {"start"}:
        return
    cam, ids, points = ray["camera"], ray["mirrors"], ray["points"]
    if not (type(cam) is str and isinstance(ids, list) and all(type(i) is int for i in ids)):
        return
    key = cam, tuple(i - 1 for i in ids)
    if "start" in ray:
        if type(ray["start"]) is not int:
            return
        key += (ray["start"],)
    exact = options.get(key)
    if not exact or not isinstance(points, list) or len(points) != len(exact):
        return
    for p, q in zip(points, exact, strict=True):
        if not isinstance(p, list) or len(p) != 2:
            return
        for x, y in zip(p, q, strict=True):
            if not scoring.number(x) or not -1 < x < 25:
                return
            if abs(scoring.fraction(x) - y) > Fraction(1, 100):
                return
    return key


def _lights(s, actual, submitted, errors):
    all_lamps = s["layers"][2]["lights"]
    scores = {}
    for z, reference in actual.items():
        universe = [n for n in all_lamps if n.startswith(z)]
        scores[z] = scoring.selection(reference, submitted.get(z), universe)
        if scores[z] < 1:
            errors.append(f"{z} 区灯集合不符、重复或越区")
    if set(submitted) - set(ZONES):
        errors.append("存在多余的分区")
        return {z: 0 for z in ZONES}
    return scores


def _recovery(rec, expected, ratios, test_pairs, paths):
    detail = dict(delay=0.0, tests=0.0, worst=0.0, means=0.0)
    if not isinstance(rec, dict):
        return detail
    for key in ("primary", "standby"):
        if rec.get(key) == expected[key] and all(type(x) is int for x in rec[key]):
            detail["delay"] += 0.5
    tests = rec.get("tests")
    if isinstance(tests, dict):
        checked = _decode(tests, paths)
        # 同一盏灯须两路都正确。只能提交两盏，重复键已由统一入口排除。
        if len(tests) <= 2 and set(tests) == set(checked):
            correct = sum(
                len(checked.get(n, ())) == 2 and frozenset(checked[n]) == frozenset(pair)
                for n, pair in test_pairs.items()
            )
            num = len(test_pairs.keys() | tests.keys())
            detail["tests"] = correct / num if num else 1.0
    if type(rec.get("worst")) is int and rec["worst"] == expected["worst"]:
        detail["worst"] = 1.0
    means = rec.get("means")
    if isinstance(means, list) and len(means) == len(ratios):
        detail["means"] = sum(
            scoring.number(x)
            and 0 <= x <= 56
            and abs(scoring.fraction(x) - Fraction(a, b)) <= Fraction(1, 1000)
            for x, (a, b) in zip(means, ratios, strict=True)
        ) / len(ratios)
    return detail


def _joint(s, gold, paths, rays, parsed, rec, setup, errors, parts):
    """按整套等价方案计分，同一张答卷不能跨方案拼出满分。"""
    from .engine import role_table

    table = role_table(s, paths)
    chosen = None
    unexpected = isinstance(rec, dict) and bool(set(rec) - set(gold["evidence"]["recovery"]))
    matches = False
    for j, option in enumerate(setup["plans"]):
        expected = {table[i][0]: [table[i][1]] for i in option["normal"]}
        tests = dict(table[i] for i in option["tests"])
        messages = []
        credit, _ = _routes(s, paths, expected, rays, parsed, messages)
        ratios = option["ratios"] if j else gold["mean_ratios"]
        data = _recovery(rec, gold["evidence"]["recovery"], ratios, tests, paths)
        recovery = 0.0 if unexpected else sum(data.values()) / 4
        if credit == data["tests"] == 1:
            matches = True
        if chosen is None or credit + recovery > chosen[0]:
            chosen = (credit + recovery, credit, recovery, data, messages)
    _, credit, recovery, data, messages = chosen
    if unexpected:
        errors.append("恢复记录含多余字段")
    parts.update(data, recovery=recovery)
    errors.extend(messages)
    for key, reason in (
        ("delay", "主备用延迟"),
        ("tests", "试拍灯号或光路"),
        ("worst", "最少灯数"),
        ("means", "相邻两镜的平均灯数"),
    ):
        if data[key] < 1:
            errors.append(reason + "不符")
    return credit, matches


def _decode(rays, paths):
    parsed = {}
    for n, pair in rays.items():
        if n in paths and isinstance(pair, list):
            parsed[n] = tuple(_ray_key(ray, paths[n]) for ray in pair)
    return parsed


def _listed(sets, lamps):
    if not isinstance(sets, dict) or set(sets) != set(ZONES):
        return
    names = set()
    for z, group in sets.items():
        if not isinstance(group, list):
            return
        for n in group:
            if type(n) is not str or n not in lamps or n[0] != z or n in names:
                return
            names.add(n)
    return names


def _delay(rec):
    if not isinstance(rec, dict) or not {"primary", "standby"} <= set(rec):
        return
    primary, spare = rec["primary"], rec["standby"]
    if any(
        not isinstance(d, list)
        or len(d) != 3
        or not all(type(v) is int and 0 <= v < receiver.PERIOD for v in d)
        for d in (primary, spare)
    ):
        return False
    if any(3 < (u - v) % receiver.PERIOD < receiver.PERIOD - 3 for u, v in zip(primary, spare)):
        return False
    return (0, *primary)


def _relay_decision(s, rays, paths, valid, setup):
    """按实交次序推算开拍位置。即使名单不对，也独立检查能否执行。"""
    events = {}
    for n, pair in rays.items():
        if not isinstance(pair, list) or len(pair) != 2 or n not in paths:
            return False, None
        if any(not isinstance(r, dict) or type(r.get("start")) is not int for r in pair):
            return False, None
        a, b = sorted(pair, key=lambda r: r["start"])
        t = a["start"]
        if t in events or not 0 <= t < relay.SLOTS or b["start"] != t+1:
            return False, None
        events[t] = n, a, b

    heads = {}
    progress = dict.fromkeys(s["layers"][0]["cameras"], 0)
    for t in sorted(events):
        n, a, b = events[t]
        mirrors = set()
        for ray, change in ((a, -1), (b, 1)):
            c = ray.get("camera")
            if type(c) is not str or c not in progress or abs(progress[c]+change) > 1:
                return False, None
            start = ray["start"]
            pos, span = start+progress[c], 2+change
            routes = {(cam, ids, start): pts for (cam, ids, p, step), pts in paths[n].items()
                      if (cam, p, step) == (c, pos, span)}
            key = _ray_key(ray, routes)
            if not key or mirrors.intersection(key[1]):
                return False, None
            mirrors.update(key[1])
            angles = relay.bearings(s, n, (c, key[1], pos, span))
            heads[c] = relay.follow(heads.get(c), start, angles)
            if heads[c] is None:
                return False, None
            progress[c] += change
    if any(progress.values()):
        return False, None
    costs = [v[3] for v in heads.values()]
    return True, (rays.keys() == valid.keys() and max(costs, default=0) == setup["peak"]
                  and sum(costs) == setup["total"])


def _relay_credit(s, paths, rays, setup, errors, legal):
    """各灯的两条记录须能在同一套最优安排中同时成立。"""
    bids = relay.offers(s, paths)
    marks = {}
    for i in {i for plan in setup["plans"] for i in plan}:
        t, n, x, y = bids[i]
        pair = rays.get(n)
        if not isinstance(pair, list) or len(pair) != 2:
            marks[i] = 0
            continue
        exact = {(*k[:2], t+j): paths[n][k] for j, k in enumerate((x, y))}
        hits = {_ray_key(ray, exact) for ray in pair} - {None}
        marks[i] = 1 if len(hits) == 2 else len(hits)/4
    # 从实交记录中找出能同时保留的配对。一个集合若能再加灯，就不能据它判定其余灯冲突。
    groups = {frozenset(bids[i][1] for i in plan if marks[i] == 1) for plan in setup["plans"]}
    local = set().union(*groups)
    together = set.intersection(*(set(g) for g in groups if not any(g < h for h in groups)))
    wanted = {bids[i][1] for i in setup["plans"][0]}
    if wanted != rays.keys():
        errors.append("接力光路表的灯号不符")
    if wanted - local:
        errors.append("时刻、光路或反射点与最优安排不符 " + "、".join(sorted(wanted-local)))
    if local - together:
        errors.append("接力分工冲突 " + "、".join(sorted(local-together)))
    credit = {n: 1 if n in together else 0.5 for n in local}
    for i, value in marks.items():
        n = bids[i][1]
        if n not in local:
            credit[n] = 0.5 if legal and n in rays else max(credit.get(n, 0), value)
    total = len(wanted | rays.keys())
    return sum(credit.values())/total if total else 1


def _decision(s, ev, rays, parsed, paths, closed, valid, setup, matches=False):
    """按实交设置重放。合法的次优安排与最优安排上的填报错误分别记录。"""
    item = s["item"]
    lights = s["layers"][2]["lights"]
    names = _listed(ev.get("lights"), lights)
    if names is None or "rays" not in ev:
        return None, None
    if names != rays.keys() or names != parsed.keys():
        return False, None
    if any(
        not pair or (item != 14 and len(pair) != 2) or None in pair or len(set(pair)) != len(pair)
        for pair in parsed.values()
    ):
        return False, None

    if item == 13:
        return all(frozenset(pair) in map(frozenset, valid.get(n, ())) for n, pair in parsed.items()), None
    if item == 14:
        data = ev["rays"]
        if not isinstance(data, dict) or not {"moves", "order", "start", "paths"} <= set(data):
            return None, None
        program = data["moves"], data["order"], data["start"]
        if not curtains.program(*program) or not isinstance(data["paths"], dict):
            return False, None
        optimal = program == (setup["moves"], setup["order"], setup["start"])
        options = valid if optimal else curtains.certify(s, paths, closed, *program)
        legal = names == options.keys() and all(
            frozenset(pair) in map(frozenset, options[n]) for n, pair in parsed.items()
        )
        return legal, legal and optimal
    rec = ev.get("recovery")
    offsets = _delay(rec)
    if not offsets:
        return offsets, None
    if "tests" not in rec:
        return None, None
    tests = rec["tests"]
    if not isinstance(tests, dict) or not set(tests) <= names or len(tests) > 2:
        return False, None
    shots = _decode(tests, paths)
    if shots.keys() != tests.keys():
        return False, None
    for recording, delays in ((parsed, offsets), (shots, (0, *rec["standby"]))):
        occupied = []
        for n, pair in recording.items():
            if len(pair) != 2 or None in pair:
                return False, None
            x, y = pair
            if x[0] == y[0] or len(x[1]) == len(y[1]) or set(x[1]).intersection(y[1]):
                return False, None
            recs = receiver.pulses(s, n, pair, paths[n])
            a, b = (t + delays[i] for i, t in recs)
            if 2 < (a - b) % receiver.PERIOD < receiver.PERIOD - 2 or not receiver.compatible(recs, occupied):
                return False, None
            occupied.extend(recs)
    optimal = (
        matches
        and names == valid.keys()
        and all(rec[k] == setup["recovery"][k] for k in ("primary", "standby"))
    )
    return True, optimal


def _routes(s, paths, valid, rays, parsed, errors):
    credit, accepted = {}, {}
    for n, options in valid.items():
        pair = rays.get(n)
        if not isinstance(pair, list) or not pair or (s["item"] != 14 and len(pair) != len(options[0])):
            errors.append(f"{n} 光路条数不符")
            continue
        keys = parsed[n]
        if len(set(keys)) != len(keys) or frozenset(keys) not in {frozenset(opt) for opt in options}:
            good = {key for opt in options for key in opt}
            credit[n] = len(set(keys) & good) / (2 * max(len(keys), len(options[0])))
            errors.append(f"{n} 的光路、反射点或配对不符")
            continue
        credit[n] = 1
        if s["item"] == 16:
            accepted[n] = receiver.pulses(s, n, keys, paths[n])
    conflicts = set()
    for a, b in combinations(accepted, 2):
        if not receiver.compatible(accepted[a], accepted[b]):
            conflicts.update((a, b))
    if conflicts:
        for n in conflicts:
            credit[n] = 0.5
        errors.append("相机时间冲突 " + "、".join(sorted(conflicts)))
    if set(rays) - set(valid):
        errors.append("光路表含有多余的灯")
    total = len(set(valid) | set(rays))
    return sum(credit.values()) / total if total else 1, bool(conflicts)


def score(s, gold, reply):
    main = scoring.equal(reply["answer"], gold["answer"])
    ev = reply["evidence"]
    errors = []
    sets = ev.get("lights")
    parts = _lights(s, gold["evidence"]["lights"], sets if isinstance(sets, dict) else {}, errors)
    group_credit = sum(parts.values()) / 4
    submitted = ev.get("rays")
    rays = submitted if isinstance(submitted, dict) else {}
    fields = {"lights", "rays"}
    paths, closed, valid, setup = _catalog(s)
    if s["item"] == 14:
        parts["moves"] = int(rays.get("moves") == setup["moves"])
        parts["order"] = int(rays.get("order") == setup["order"])
        parts["start"] = int(type(rays.get("start")) is int and rays["start"] == setup["start"])
        rays = rays.get("paths", {})
        if not isinstance(rays, dict):
            rays = {}
    parsed = {} if s["item"] == 15 else _decode(rays, paths)
    matches = clash = False
    if s["item"] == 15:
        executable, optimal = _relay_decision(s, rays, paths, valid, setup)
        ray_credit = _relay_credit(s, paths, rays, setup, errors, executable)
        names = _listed(sets, s["layers"][2]["lights"])
        if names is None or "rays" not in ev:
            legal = optimal = None
        elif names != rays.keys() or not isinstance(submitted, dict):
            legal, optimal = False, None
        else:
            legal = executable
    elif s["item"] == 16:
        ray_credit, matches = _joint(s, gold, paths, rays, parsed, ev.get("recovery"), setup, errors, parts)
    else:
        ray_credit, clash = _routes(s, paths, valid, rays, parsed, errors)
    if s["item"] == 14:
        parts["plan"] = (2 * parts["moves"] + parts["order"] + parts["start"]) / 4
        if isinstance(submitted, dict) and set(submitted) - {"moves", "order", "start", "paths"}:
            parts["plan"] = 0
            errors.append("移帘方案含多余字段")
        if parts["plan"] < 1:
            errors.append("拉帘指令、相机顺序或开拍时刻不符")
    parts["rays"] = ray_credit
    components = [group_credit, ray_credit]
    if s["item"] == 14:
        components.append(parts["plan"])
    if s["item"] == 16:
        fields.add("recovery")
        components.append(parts["recovery"])
    ev_score = sum(components) / len(components)
    if set(ev) - fields:
        ev_score = 0
        errors.append("证据含多余字段")
    if s["item"] != 15:
        legal, optimal = _decision(s, ev, rays, parsed, paths, closed, valid, setup, matches)
    if clash:
        legal = False
    return scoring.result(main, ev_score, parts=parts, errors=errors, legal=legal, optimal=optimal)
