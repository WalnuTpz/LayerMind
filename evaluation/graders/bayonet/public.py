from evaluation import scoring
from .motion import parts_of


def _fraction(pair, expected):
    return (isinstance(pair, list) and len(pair) == 2 and all(type(n) is int for n in pair)
            and pair[1] > 0 and pair[0] * expected[1] == pair[1] * expected[0])


def _correct(record, actual):
    if not isinstance(record, dict) or record.keys() != actual.keys():
        return False
    pairs = record["pairs"]
    return (isinstance(pairs, list) and len(pairs) == len(actual["pairs"])
            and all(isinstance(x, str) for x in pairs) and sorted(pairs) == actual["pairs"]
            and all(_fraction(record[key], actual[key]) for key in ("time", "depth")))


def score(scene, gold, reply):
    if not isinstance(reply, dict):
        return scoring.result(False, 0)
    answer, evidence = reply.get("answer"), reply.get("evidence")
    main = scoring.equal(answer, gold["answer"]) and type(answer["slot"]) is int
    expected = gold["evidence"]["collisions"]
    schema = set(reply) == {"answer", "evidence"} and isinstance(evidence, dict)
    if not schema or not evidence.keys() <= gold["evidence"].keys():
        evidence = {}
    given = evidence.get("collisions")
    if not isinstance(given, dict):
        given = {}
    parts = {k: int(_correct(given.get(k), rec)) for k, rec in expected.items()}
    fraction = sum(parts.values()) / len(expected.keys() | given.keys())
    details = {"collisions": parts}
    legal = main
    if "policy" in gold["evidence"]:
        from .rescue import replay

        slot = answer.get("slot") if isinstance(answer, dict) else None
        legal = replay(parts_of(scene), slot, evidence.get("policy"))
        details.update(policy=int(legal), collision_fraction=fraction)
        fraction = (int(legal) + fraction) / 2
    # 合法操作表可以有多套。其余档的最优值与所交安全档的操作表无关。
    optimal = None
    if scene["item"] in (35, 36):
        optimal = given.keys() == expected.keys() and all(
            isinstance(given[k], dict) and _fraction(given[k].get("time"), rec["time"])
            for k, rec in expected.items())
    return scoring.result(main, fraction, parts=details, legal=legal, optimal=optimal)
