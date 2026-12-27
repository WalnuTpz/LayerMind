from copy import deepcopy
from functools import lru_cache
from itertools import combinations
import json
from . import curtains, curtains_check, optics, receiver, relay, sweep


ZONES = "ABCD"


def qualify(item, paths, closed):
    """保留旧的独见、双机异镜对照及周期接收的局部配对接口。"""
    for name, rays in paths.items():
        if item == 13:
            if len({cam for cam, _ in rays}) == 1:
                yield name, [(k,) for k in rays]
        else:
            pairs = [(x, y) for x, y in combinations(sorted(rays), 2)
                     if x[0] != y[0] and (x[1][-1] != y[1][-1] if item == 14 else
                                          len(x[1]) != len(y[1]) and not set(x[1]) & set(y[1]))]
            if pairs:
                yield name, pairs


def halves(s, paths, independent=False):
    mirrors = s["layers"][1]["mirrors"]
    valid = {}
    for n, rays in paths.items():
        for i, (a, b) in enumerate(mirrors):
            x, y = ("P", (i,)), ("Q", (i,))
            if x not in rays or y not in rays:
                continue
            p, q = rays[x][0], rays[y][0]
            if independent:
                # 分别判定更接近哪一个端点，等距时不计。
                def nearer(pt):
                    return sum((pt[k]-a[k])**2-(pt[k]-b[k])**2 for k in (0, 1))
                opposite = nearer(p)*nearer(q) < -1e-7
            else:
                k = int(a[0] == b[0])
                middle = a[k]+b[k]
                opposite = (2*p[k]-middle)*(2*q[k]-middle) < 0
            if opposite:
                valid.setdefault(n, []).append((x, y))
    return valid


def _geometry(s):
    """归区和绘图姿态均不参与决定灯位。接线反事实复用相同的几何计算。"""
    layers = [{k: v for k, v in layer.items() if k not in ("connections", "frame")}
              for layer in s["layers"]]
    layers[2]["lights"] = sorted(layers[2]["lights"].values())
    key = {k: s[k] for k in ("item", "gate", "bounces", "pair_cap", "roster_cap", "work_cap") if k in s}
    return json.dumps(dict(key, layers=layers), sort_keys=True)


def _compute(key, independent=False, *, limit=None):
    s = json.loads(key)
    lamps = s["layers"][2]["lights"]
    s["layers"][2]["lights"] = {tuple(p): p for p in lamps}
    if s["item"] == 15:
        paths, endpoints = optics.moving_check(s) if independent else sweep.motion(s)
        valid, setup = relay.options(s, paths, independent, limit)
        return paths, endpoints, valid, setup

    checker = optics.backward if independent else optics.shot
    paths = optics.enumerate_paths(s, checker)
    if s["item"] == 13:
        return paths, {}, halves(s, paths, independent), {}
    if s["item"] == 14:
        closed = optics.enumerate_paths(s, checker, closed=True)
        select = curtains_check.verify if independent else curtains.select
        valid, setup = select(s, paths, closed)
        return paths, closed, valid, setup

    if independent:
        eligible = {}
        for n, rays in paths.items():
            pairs = [tuple(sorted((x, y))) for x in rays if len(x[1]) == 2
                     for y in rays if len(y[1]) == 3 and x[0] != y[0]
                     and all(i not in y[1] for i in x[1])]
            if pairs:
                eligible[n] = sorted(pairs)
    else:
        eligible = dict(qualify(16, paths, {}))
    if s.get("pair_cap") and sum(map(len, eligible.values())) > s["pair_cap"]:
        raise receiver.DenseLayout("回波对超出逐组复核预算")
    valid, setup = receiver.synchronize(s, paths, eligible, independent)
    return paths, {}, valid, setup


@lru_cache(16)
def _primary(key, limit=210_000):
    return _compute(key, limit=limit)


def _catalog(s, independent=False, *, trial=False):
    key = _geometry(s)
    try:
        paths, closed, valid, setup = _compute(key, True) if independent else _primary(key)
    except receiver.DenseLayout:
        if trial or s["item"] != 15 or independent:
            raise
        # 预算只能排除正在抽样的整图。单独给出的场景仍求完整最优。
        paths, closed, valid, setup = _primary(key, None)
    labels = {tuple(p): n for n, p in s["layers"][2]["lights"].items()}

    def relabel(items):
        return {labels[pos]: values for pos, values in items.items()}

    return relabel(paths), relabel(closed), relabel(valid), deepcopy(setup)


def role_table(s, paths):
    return receiver.ordered(s, dict(qualify(16, paths, {})))[1]
