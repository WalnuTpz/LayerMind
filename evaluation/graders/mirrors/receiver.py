from collections import defaultdict
from functools import lru_cache
from itertools import product
import numpy as np
from .timing import _arrival


PERIOD = 21


class DenseLayout(ValueError):
    """生成时排除超过独立复核预算的候选场景。"""


def pulses(s, name, pair, rays, independent=False):
    return tuple((ord(k[0])-80, _arrival(s, name, k, rays[k], independent) % PERIOD) for k in pair)


def compatible(x, y):
    return all(i != j or 2 <= (a-b) % PERIOD <= PERIOD-2 for i, a in x for j, b in y)


def delay(index):
    return index // PERIOD**2, index // PERIOD % PERIOD, index % PERIOD


def _active(bids):
    """每一行表示一组三机延迟下符合两路同步条件的光路对。"""
    grid = (0, *np.ogrid[:PERIOD, :PERIOD, :PERIOD])
    shape = (PERIOD,)*3
    enabled = np.zeros((len(bids), *shape), bool)
    groups = defaultdict(list)
    for i, (name, _, ((a, t), (b, v))) in enumerate(bids):
        enabled[i] = (t-v+grid[a]-grid[b]+2) % PERIOD <= 4
        groups[name].append(i)
    local_count = np.zeros(shape, dtype=np.int16)
    for ids in groups.values():
        local_count += np.any(enabled[ids], axis=0)
    bits = np.packbits(enabled.reshape(len(bids), PERIOD**3).T, axis=1, bitorder="little")
    return [int.from_bytes(row, "little") for row in bits], local_count.ravel()


def _nominees(names, bids, limit, primary=None):
    """同相机的公共延迟相消，冲突关系可在选择延迟前确定。"""
    actives, upper = _active(bids)
    masks = [sum(1 << j for j, (m, _, y) in enumerate(bids) if n == m or not compatible(x, y))
             for n, _, x in bids]
    values = [1 << (len(names)-1-names.index(n)) for n, _, _ in bids]

    @lru_cache(160000)
    def size(active):
        if not active:
            return 0
        bit = active & -active
        rest = active & ~masks[bit.bit_length()-1]
        take = 1 + size(rest)
        return take if rest == active ^ bit else max(take, size(active ^ bit))

    @lru_cache(30000)
    def rosters(active):
        if not active:
            return {0}
        bit = active & -active
        i = bit.bit_length()-1
        rest = active & ~masks[i]
        selected = set()
        if size(rest)+1 == size(active):
            selected.update(s | values[i] for s in rosters(rest))
        if size(active ^ bit) == size(active):
            selected.update(rosters(active ^ bit))
        if limit and len(selected) > limit:
            raise DenseLayout("需要逐一复核的满负荷名单过多")
        return selected

    best = -1
    candidates = []
    settings = np.argsort(-upper, kind="stable") if primary is None else [primary]
    for k in settings:
        if upper[k] < best:
            break
        count = size(actives[k])
        if count > best:
            best, candidates = count, []
        if count == best:
            candidates.append(int(k))
    if limit and len(candidates) > limit:
        raise DenseLayout("需要逐一复核的正常延迟过多")
    choices = {k: rosters(actives[k]) for k in sorted(candidates)}
    rosters.cache_clear()
    return choices, int(upper.max()), actives, size


def _reference_choices(names, bids, primary=None):
    """逐设置逐灯试占循环接收时间，保存所有并列最优名单。"""
    flags = {n: 1 << (len(names)-1-j) for j, n in enumerate(names)}
    best, maximum, choices, actives = -1, 0, {}, []
    for k, d in enumerate(product(range(PERIOD), repeat=3)):
        offset = (0, *d)
        groups = defaultdict(list)
        active = 0
        for i, (name, _, ((a, t), (b, u))) in enumerate(bids):
            diff = abs((t+offset[a]) % PERIOD - (u+offset[b]) % PERIOD)
            if min(diff, PERIOD-diff) <= 2:
                active |= 1 << i
                groups[name].append(((a, t), (b, u)))
        actives.append(active)
        maximum = max(maximum, len(groups))
        if len(groups) < best or (primary is not None and k != primary):
            continue
        ordered = sorted(groups.items(), key=lambda row: len(row[1]))
        used = set()

        def search(i, count, mask):
            nonlocal best, choices
            if count+len(ordered)-i < best:
                return
            if i == len(ordered):
                if count > best:
                    best, choices = count, {}
                choices.setdefault(k, set()).add(mask)
                return
            name, options = ordered[i]
            for rec in options:
                if any((c, (v+a) % PERIOD) in used for c, v in rec for a in (-1, 0, 1)):
                    continue
                used.update(rec)
                search(i+1, count+1, mask | flags[name])
                used.difference_update(rec)
            search(i+1, count, mask)

        search(0, 0, 0)
    return choices, maximum, actives


def ordered(s, eligible):
    names = sorted(eligible, key=s["layers"][2]["lights"].get)
    return names, [(n, pair) for n in names for pair in sorted(eligible[n])]


def synchronize(s, paths, eligible, independent=False, *, nominal=None):
    from .inspection import compare

    names, sequence = ordered(s, eligible)
    bids = [(n, pair, pulses(s, n, pair, paths[n], independent)) for n, pair in sequence]
    limit = s.get("roster_cap")
    primary = None
    if nominal is not None:
        if len(nominal) != 3 or any(type(t) is not int or not 0 <= t < PERIOD for t in nominal):
            raise ValueError("正常延迟应为三个 0 至 20 的整数")
        q, r, t = nominal
        primary = (q*PERIOD+r)*PERIOD+t
    if independent:
        choices, local, actives = _reference_choices(names, bids, primary)
        size = None
    else:
        choices, local, actives, size = _nominees(names, bids, limit, primary)
    total = sum(map(len, choices.values()))
    try:
        if limit and total > limit:
            raise DenseLayout("待比较的正常延迟与名单组合过多")
        k, flags, joint = compare(s, names, paths, bids, choices, actives, size, independent)
    finally:
        if size is not None:
            size.cache_clear()
    options = {n: [] for i, n in enumerate(names) if flags & (1 << (len(names)-1-i))}
    for i, (n, pair, _) in enumerate(bids):
        if n in options and actives[k] & (1 << i):
            options[n].append(pair)
    return options, dict(delay=list(delay(k)), local_union=len(names), relaxed=local,
                         pairings=len(bids), settings=len(choices), nominations=total,
                         rosters=len(set().union(*choices.values())), **joint)
