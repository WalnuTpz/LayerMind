"""统一解析、严格数值类型和完整通过判据。"""
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import json
import math
import re
from importlib import import_module


def number(x):
    return (type(x) is int or (type(x) is float and math.isfinite(x))
            or (type(x) is Decimal and x.is_finite()))


def fraction(x):
    """模型原文保留十进制精度。程序直接传入的浮点数取其 JSON 十进制表示。"""
    return Fraction(str(x)) if type(x) is float else Fraction(x)


def selection(reference, submitted, universe):
    """分区筛选。按命中率减误选率给分，对常量真值要求精确匹配。"""
    options, wanted = set(universe), set(reference)
    if not wanted <= options:
        raise ValueError("标准集合超出候选范围")
    if not isinstance(submitted, list) or len(submitted) > len(options):
        return 0.
    # 不能把 True、1.0 和 1 当成同一个候选编号。
    allowed = {(type(x), x) for x in options}
    if any(type(x) not in (int, str) or (type(x), x) not in allowed for x in submitted):
        return 0.
    actual = set(submitted)
    if len(actual) != len(submitted):
        return 0.
    if not wanted or wanted == options:
        return float(actual == wanted)
    hit = len(actual & wanted) / len(wanted)
    false_alarm = len(actual - wanted) / (len(options) - len(wanted))
    return max(0., hit - false_alarm)


def equal(a, b):
    if number(a):
        return number(b) and a == b
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    return a == b


def _pairs(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("JSON 含重复键")
    return obj


def _decimal(value):
    try:
        n = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("数字超出可用范围") from exc
    if not n.is_finite() or not math.isfinite(float(n)):
        raise ValueError("非有限数")
    if n and not float(n):
        raise ValueError("数字超出可用范围")
    return n if n else Decimal(0)


def _finite(value):
    n = _decimal(value)
    x = float(n)
    if x.is_integer() and n != int(x):
        raise ValueError("浮点舍入改变整数判定")
    return x


def parse(raw, *, exact=False):
    s = raw.strip()
    fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", s, re.I | re.S)
    try:
        obj = json.loads(fence[1] if fence else s, object_pairs_hook=_pairs,
                         parse_constant=_finite, parse_float=_decimal if exact else _finite)
    except RecursionError as exc:
        raise ValueError("JSON 嵌套过深") from exc
    if not isinstance(obj, dict):
        raise ValueError("需要 JSON 对象")
    return obj


def result(main, evidence, *, parts=None, errors=None, legal=None, optimal=None, main_fraction=None):
    main = bool(main)
    answer = float(main if main_fraction is None else main_fraction)
    ev = float(evidence)
    if not (0 <= answer <= 1 and 0 <= ev <= 1):
        raise ValueError("分数不在 [0,1]")
    if main != (answer == 1):
        raise ValueError("主答案分与完整判定不一致")
    if main and ev == 1 and (legal is False or optimal is False):
        raise ValueError("方案未满足必要约束却得到全部证据分")
    reasons = list(errors or [])
    for check, why in [(main, "主答案不符"), (ev == 1, "证据不全或不符"),
                       (legal, "方案不合法"), (optimal, "未达到最优")]:
        if check is not None and not check and why not in reasons:
            reasons.append(why)
    return dict(main_correct=main, evidence_correct=ev == 1,
                passed=main and ev == 1 and legal is not False and optimal is not False,
                score=(answer + ev) / 2, parts={**(parts or {}), "main": answer, "evidence": ev},
                errors=reasons, legal=legal, optimal=optimal)


def grade(scene, gold, reply):
    from .registry import task_for
    if isinstance(reply, str):
        try:
            reply = parse(reply, exact=True)
        except ValueError as e:
            return result(False, 0, errors=[str(e)])
    if not isinstance(reply, dict):
        return result(False, 0, errors=["需要 JSON 对象"])
    fields = {"answer", "evidence"}
    canonical = {k: reply[k] if isinstance(reply.get(k), dict) else {} for k in fields}
    report = import_module("evaluation.graders." + task_for(scene["item"])).score(scene, gold, canonical)
    if set(reply) != fields or any(not isinstance(reply[k], dict) for k in fields):
        # 保留已核实的分项，但不为错误的提交结构授予完整分。
        report["passed"] = False
        if set(reply) - fields:
            report["parts"]["schema"] = 0
            report["parts"]["evidence"] = 0
            report["evidence_correct"] = False
            report["score"] = report["parts"]["main"] / 2
        report["errors"].append("顶层须且仅须含 answer、evidence 两个对象")
    return report
