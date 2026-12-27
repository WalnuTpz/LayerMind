from evaluation import scoring
from .coverage import settings
from .duets import replay
from .exhibition import attendance, seats_of
from .model import ZONES
from .solve import schedules


def _ids(submitted, universe):
    return (isinstance(submitted, list) and len(submitted) <= len(universe)
            and all(type(x) is int and x in universe for x in submitted)
            and len(submitted) == len(set(submitted)))


def _map(evidence, key):
    rows = evidence.get(key)
    return rows if isinstance(rows, dict) and set(rows) <= set(ZONES) else {}


def _team(scene, zone, ids, mates, lift):
    if not (isinstance(lift, list) and len(lift) == 4 and
            all(type(h) is int and 8 <= h <= 26 for h in lift) and
            all(abs(u-v) <= 3 for u, v in zip(lift, lift[1:]+lift[:1]))):
        return False, 0
    odds = sorted(k for k in ids if k % 2)
    evens = {k for k in ids if k % 2 == 0}
    if not (_ids(mates, evens) and len(mates) == len(odds) == len(evens)):
        return False, 0
    usable = replay(scene, zone, lift, odds, mates)
    return len(usable) == len(ids), len(usable)/len(ids) if ids else 1


def _show(scene, shows):
    n = len(scene["layers"][2]["panels"])
    if not (isinstance(shows, list) and len(shows) == 2 and
            all(_ids(row, range(1, n+1)) and len(row) <= 3 for row in shows)
            and not set(shows[0]).intersection(shows[1])):
        return None
    table = attendance(scene)
    a, b = [settings(n).index(sum(1 << (i-1) for i in row)) for row in shows]
    population = (table[a] | table[b]) & ~table[0]
    return seats_of(population, len(scene["layers"][0]["seats"]))


def score(scene, gold, reply):
    reply = reply if isinstance(reply, dict) else {}
    main = scoring.equal(gold["answer"], reply.get("answer"))
    evidence = reply.get("evidence")
    wanted = gold["evidence"]
    if not isinstance(evidence, dict) or set(evidence)-set(wanted):
        evidence = {}
    ids = _map(evidence, "seats")
    errors = []
    n = scene["item"]
    size = len(scene["layers"][0]["seats"])//4
    options = {z: range(j*size+1, (j+1)*size+1) for j, z in enumerate(ZONES)}

    def selection(rows):
        return {z: scoring.selection(wanted["seats"][z], rows.get(z), options[z]) for z in ZONES}

    parts = selection(ids)
    ev = sum(parts.values())/4
    legal = optimal = None
    for z in ZONES:
        if not _ids(ids.get(z), options[z]):
            errors.append(f"{z} 区名单缺失、重复或编号无效")
        elif parts[z] < 1:
            expected = set(wanted["seats"][z])
            submitted = set(ids[z])
            errors.append(f"{z} 区漏报 {len(expected-submitted)} 个，多报 {len(submitted-expected)} 个")
    if n == 10:
        legal = True
        for z in ZONES:
            if not _ids(ids.get(z), options[z]):
                legal = False
            elif not schedules(scene)[z].serve(ids[z]):
                errors.append(f"{z} 区无法用同一组车速满足所报全部座位")
                legal = False
        optimal = legal and ev == 1
    if n == 11:
        lifts, mates = _map(evidence, "lift"), _map(evidence, "partners")
        legal, proof = True, 0.
        for z in ZONES:
            ok, portion = _team(scene, z, ids[z], mates.get(z), lifts.get(z)) if (
                _ids(ids.get(z), options[z])) else (False, 0)
            if not ok:
                errors.append(f"{z} 区搭档或升降指令无效，或有组不能全程拍摄")
            parts[f"paired_{z}"] = parts[z]*portion
            proof += parts[f"paired_{z}"]/4
            legal &= ok
        optimal = legal and ev == 1
        ev = (ev+proof)/2
    if n == 12:
        shows = evidence.get("shows")
        result = _show(scene, shows)
        legal = result is not None
        actual = selection(result or {})
        optimal = (legal and all(x == 1 for x in actual.values())
                   and sum(map(len, shows)) == sum(map(len, wanted["shows"])))
        if not legal:
            errors.append("两场抬板安排缺失、重复、超量或板号有误")
        elif not optimal:
            errors.append("实交安排的新增名单或抬板数量未达到目标")
        for z in ZONES:
            parts[f"screened_{z}"] = actual[z]
        # 局部可服务的名单、全场共同最优各占方案的一半。
        parts["shows"] = (sum(actual.values())/4 + int(optimal))/2
        ev = (ev+parts["shows"])/2
    return scoring.result(main, ev, parts=parts, legal=legal, optimal=optimal, errors=errors)
