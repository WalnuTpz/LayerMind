from evaluation import scoring


def _rate(row, expected):
    return (type(row) is list and len(row) == 2
            and all(type(x) is int for x in row) and row[1] > 0
            and row[0]*expected[1] == row[1]*expected[0])


def _detail(given, expected):
    if not isinstance(given, dict) or given.keys()-expected.keys():
        return 0
    if not expected:
        return 1
    d = given.get("delay")
    if type(d) is not int or d != expected["delay"]:
        return 0
    correct = 0
    for car in ("a", "b"):
        point, time = given.get(car), given.get("t"+car)
        if (point == expected[car] and isinstance(point, list) and all(type(x) is int for x in point)
                and type(time) is int and time == expected["t"+car]):
            correct += 1
    return correct/2


def score(scene, gold, reply):
    if not isinstance(reply, dict):
        reply = {}
    answer = reply.get("answer")
    candidate = (answer.get("delay") if isinstance(answer, dict) and set(answer) == {"delay"} else None)
    main = type(candidate) is int and candidate == gold["answer"]["delay"]
    target = gold["evidence"]
    legal = (type(candidate) is int and str(candidate) in target["rates"]) if "rates" in target else main
    evidence = reply.get("evidence")
    if not isinstance(evidence, dict):
        evidence = {}
    parts, errors = {}, []
    for key, expected in target.items():
        block = evidence.get(key)
        if key == "policy":
            from .dispatch import replay
            legal = replay(scene, candidate, block)
            parts["policy"] = int(legal)
            if not legal:
                errors.append("操作表缺失、指令有误，或存在会冲突或耗尽电量后逆行的情形")
            continue
        if key == "detail":
            parts["detail"] = _detail(block, expected)
            if parts["detail"] < 1:
                errors.append("最晚发生首次冲突的延迟、位置或占用时刻不符")
            continue
        if type(block) is not dict:
            block = {}
        missed = []
        for d, value in expected.items():
            row = block.get(d)
            if not (_rate(row, value) if key == "rates" else type(row) is int and row == value):
                missed.append(d)
        hits = len(expected)-len(missed)
        total = max(len(block), len(expected))
        parts[f"correct_{key}"] = hits
        parts[f"required_{key}"] = len(expected)
        parts[key] = hits/total if total else int(evidence.get(key) == {})
        if parts[key] < 1:
            errors.append(f"{key} 漏交或不符的延迟 {missed}" if missed else f"{key} 含多余记录")
    if evidence.keys()-target.keys():
        fraction = 0
        errors.append("证据含多余字段")
    elif "laps" in target:
        fraction = (parts["laps"] + parts["policy"])/2
    else:
        fraction = (2*parts["conflicts"] + parts["detail"])/3
        if "rates" in target:
            fraction = (fraction + parts["rates"])/2
    return scoring.result(main, fraction, parts=parts, errors=errors,
                          legal=legal, optimal=main if "rates" in target else None)
