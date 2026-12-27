from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
import json
from evaluation import scoring
from ._integral import integrate as _integrate
from ._plans import ZONES


@lru_cache(maxsize=128)
def _cached(spec):
    return _integrate(json.loads(spec))


def integrate(scene):
    return deepcopy(_cached(json.dumps(scene, sort_keys=True)))


def score(scene, gold, reply):
    reply = reply if isinstance(reply, dict) else {}
    main = scoring.equal(reply.get("answer"), gold["answer"])
    ev = reply.get("evidence")
    if not isinstance(ev, dict):
        ev = {}
    schema = not (set(reply) - {"answer", "evidence"} or set(ev) - set(gold["evidence"]))
    v = ev.get("volumes") if schema else None
    if not isinstance(v, dict) or not set(v).issubset(ZONES):
        v = {}

    def matches(value, target):
        return (scoring.number(value) and 0 <= value <= 10000
                and abs(scoring.fraction(value)-scoring.fraction(target)) <= Fraction(1, 1000))
    parts = {k: int(matches(v.get(k), target)) for k, target in gold["evidence"]["volumes"].items()}
    proportion = sum(parts.values()) / 4
    errors = [f"{k} 区体积不符" for k in ZONES if not parts[k]]
    if scene["item"] == 2:
        from ._runway import legal_modes, peak_for
        modes = ev.get("modes")
        legal = legal_modes(modes)
        optimal = legal and modes == gold["evidence"]["modes"]
        # 容量属于实交程序。合法但次优的安排也能核实它本身需要的料箱。
        peak = gold["evidence"]["peak"]
        if legal and not optimal:
            peak = peak_for(integrate(scene)[1]["challenge"]["loads_m3"], modes)
        parts["modes"] = int(schema and optimal)
        parts["peak"] = int(schema and legal and matches(ev.get("peak"),peak))
        if not parts["peak"]:
            errors.append("无法核实料箱容量或与实交设置不符")
        evidence = (2*proportion+parts["modes"]+parts["peak"])/4
        return scoring.result(main,evidence,parts=parts,legal=legal,optimal=optimal,errors=errors)
    if scene["item"] == 3:
        from ._bridge import legal_route
        route = ev.get("route")
        legal = legal_route(route)
        # 两个目标并列后，题面先比甲轨再比乙轨，步序唯一。
        optimal = legal and route == gold["evidence"]["route"]
        parts["route"] = int(schema and optimal)
        return scoring.result(main, (proportion + parts["route"]) / 2, parts=parts,
                              legal=legal, optimal=optimal, errors=errors)
    return scoring.result(main, proportion, parts=parts, errors=errors)
