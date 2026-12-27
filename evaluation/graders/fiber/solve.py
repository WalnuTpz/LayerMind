from fractions import Fraction
from evaluation import scoring
from .model import PROBES
from .drawer import assess
from .rack import valid_release
from .relay import button_plans, stages


def _prefix(expected, actual):
    """整行比较，截断后不再重新对齐。尾部多交的行也进入分母。"""
    if not isinstance(actual, list):
        return 0, len(expected)
    matched = 0
    for row, target in zip(actual, expected):
        if (not isinstance(row, list) or len(row) != len(target)
                or any(type(x) is not int or x != y for x, y in zip(row, target))):
            break
        matched += 1
    return matched, max(len(expected), len(actual))


def _release(target, submitted, parts):
    moves = submitted if isinstance(submitted, list) else []
    matched = 0
    for x, y in zip(moves, target):
        if type(x) is not int or x != y:
            break
        matched += 1
    size = max(len(moves), len(target))
    legal = valid_release(moves)
    parts.update(release_prefix=matched, release_denominator=size)
    return Fraction(matched, size), legal, legal and matched == size


def _emergency(scene, evidence, parts):
    buttons, losses = evidence.get("buttons"), evidence.get("losses")
    legal = (isinstance(buttons, list) and len(buttons) == 2
             and all(type(x) is int and 1 <= x <= 20 for x in buttons) and buttons[0] != buttons[1])
    losses = losses if isinstance(losses, list) else []
    size = max(20, len(losses))
    optimal, correct = False, 0
    if legal:
        # 在本场景选定的正式状态下复算提交的这一对，允许不同的并列方案产生不同的损失表。
        pair = tuple(sorted(buttons))
        candidates = button_plans(stages(scene))
        cost, _, expected = next(record for record in candidates if record[1] == pair)
        optimal = cost == candidates[0][0]
        correct = sum(type(x) is int and x == y for x, y in zip(losses, expected))
    parts.update(buttons=int(optimal), losses=correct, loss_denominator=size)
    return (int(optimal)+Fraction(correct, size))/2, legal, optimal


def score(scene, gold, reply):
    if not isinstance(reply, dict):
        reply = {}
    answer, evidence = reply.get("answer"), reply.get("evidence")
    target, required = gold["answer"]["mapping"], gold["evidence"]
    mapping = answer["mapping"] if isinstance(answer, dict) and set(answer) == {"mapping"} else None
    ports = 0
    if isinstance(mapping, list) and len(mapping) <= len(target):
        ports = sum(type(a) is int and a == b for a, b in zip(mapping, target))

    if (not isinstance(evidence, dict) or not evidence.keys() <= required.keys()
            or reply.keys()-{"answer", "evidence"}):
        evidence = {}
    traces, paths = required["traces"], evidence.get("traces")
    if not isinstance(paths, dict) or not paths.keys() <= traces.keys():
        paths = {}
    rows = {k: _prefix(seq, paths.get(k)) for k, seq in traces.items()}
    credit = sum(Fraction(p, n) for p, n in rows.values())/len(traces)
    parts = {"ports": ports, "paths": sum(p == n for p, n in rows.values()),
             "prefix_rows": {k: p for k, (p, _) in rows.items()},
             "path_denominators": {k: n for k, (_, n) in rows.items()},
             "traces": float(credit)}
    legal = optimal = None
    if scene["item"] == 18:
        legal, optimal = assess(scene["layers"], paths, PROBES[18], parts)
    elif scene["item"] == 19:
        decision, legal, optimal = _release(required["release"], evidence.get("release"), parts)
        credit = (credit+decision)/2
    elif scene["item"] == 20:
        decision, legal, optimal = _emergency(scene, evidence, parts)
        credit = (credit+decision)/2
    return scoring.result(ports == len(target), credit, parts=parts, main_fraction=ports/len(target),
                          legal=legal, optimal=optimal)
