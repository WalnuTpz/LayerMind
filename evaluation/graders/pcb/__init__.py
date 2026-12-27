from evaluation import scoring
from .network import ordered
from .repair import Workshop, replay


def score(scene, gold, reply):
    reply = reply if isinstance(reply, dict) else {}
    answer, evidence = reply.get("answer"), reply.get("evidence")
    target = gold["answer"]["mapping"]
    raw = answer.get("mapping") if isinstance(answer, dict) and set(answer) == {"mapping"} else None
    valid = isinstance(raw, dict) and raw.keys() <= target.keys()
    matched = sum(raw.get(p) == q for p, q in target.items()) if valid else 0
    correct = matched == len(target)
    if (set(reply) != {"answer", "evidence"} or not isinstance(evidence, dict)
            or not evidence.keys() <= gold["evidence"].keys()):
        evidence = {}
    shop = Workshop(scene)
    outcome = replay(scene, evidence.get("swaps"), shop=shop, lag=evidence.get("lag"))
    legal = outcome is not None and outcome[0] in shop.goals
    exact = legal and type(evidence.get("cost")) is int and evidence["cost"] == outcome[1]
    optimal = legal and outcome == (ordered(target), gold["optimum"])
    parts = dict(ports=matched, repaired=legal, cost_correct=exact, minimum=optimal)
    errors = []
    if not correct:
        errors.append(f"{len(target)-matched} 个槽位未交或插头不符")
    if outcome is None:
        errors.append({
            21: "交换记录缺失或用了不允许的槽对",
            22: "换线记录缺失、钳口受限或超出发热限制",
            23: "七站交换或共同启动时差无效，或存在同层检查干扰",
            24: "两板无法共同执行所交指令或交接时插头不一致",
        }[scene["item"]])
    elif not legal:
        errors.append("操作后的插法不符合接线要求")
    else:
        # 七站累计的时差可能比合法输入多一位，超过解释器的十进制转换上限。
        try:
            str(outcome[1])
        except ValueError:
            parts["replayed_cost_hex"] = hex(outcome[1])
        else:
            parts["replayed_cost"] = outcome[1]
        if not exact:
            errors.append("填报工时与实际工时不符")
        if not optimal:
            errors.append("工时还能降低" if outcome[1] > gold["optimum"] else "同价时接法优先次序不符")
    return scoring.result(correct, (2*legal + exact + optimal) / 4, parts=parts, errors=errors,
                          main_fraction=matched / len(target), legal=legal, optimal=optimal)
