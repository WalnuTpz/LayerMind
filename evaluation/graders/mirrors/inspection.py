from collections import defaultdict
from functools import lru_cache
from math import lcm
from .receiver import DenseLayout, compatible
from .standby import _neighbors, _profiles


def _parts(mask):
    while mask:
        bit = mask & -mask
        yield bit
        mask ^= bit


def damage(s, paths, bids):
    """触点按闭区间处理。两个独立的损伤起点给出乘积测度。"""
    singles = _profiles(s, paths, bids, False)
    u = lcm(*(weight.denominator for profile in singles for weight in profile.values()))
    integers = [{m: int(u * w) for m, w in row.items()} for row in singles]
    paired = []
    for i, left in enumerate(integers):
        combined = defaultdict(int)
        for c, x in left.items():
            for d, y in integers[(i + 1) % len(integers)].items():
                combined[c | d] += x * y
        if sum(combined.values()) != u * u:
            raise ValueError("相邻两镜的位置权重未覆盖完整区间")
        paired.append(dict(combined))
    return u * u, paired


class Inspector:
    """编号先按灯位再按相机与镜序确定。一个二进制位代表某盏灯的一对光路。"""

    def __init__(self, names, bids, choices, actives, capacity, paired):
        self.capacity = capacity
        self.active = actives
        self.choices = choices
        self.busy = {}
        self.lights = defaultdict(int)
        self.reports = [0] * 4
        for i, (name, _, time) in enumerate(bids):
            for k in bids[i][1]:
                self.reports[ord(k[0]) - 80] |= 1 << i
            self.busy[1 << i] = sum(
                1 << j for j, (n, _, t) in enumerate(bids) if name == n or not compatible(time, t)
            )
            self.lights[1 << (len(names) - 1 - names.index(name))] |= 1 << i
        all_cases = defaultdict(int)
        for row in paired:
            for state, w in row.items():
                all_cases[state] += w
        self.cases = {}
        self.rosters = {}
        self._normal = lru_cache(maxsize=2250)(self._normal)
        self._readouts = lru_cache(maxsize=1200)(self._readouts)
        self.full = {}
        for flags in set().union(*choices.values()):
            mask = sum(self.lights[bit] for bit in _parts(flags))
            self.rosters[flags] = mask
            projected = defaultdict(int)
            for case, w in all_cases.items():
                projected[case & mask] += w
            self.cases[flags] = tuple(projected.items())

    def check_work(self, limit):
        if limit is None:
            return
        # 最坏复算量的确定性上界。把备用可用的任两条都算成可一起试拍，
        # 不合并损伤位置产生的相同报告。超过预算只换底图，不截断搜索。
        total = 0
        for k, rosters in self.choices.items():
            for flags in rosters:
                mask = self.rosters[flags]
                counts = [b.bit_count() for b in {self.active[q] & mask for q in _neighbors(k)}]
                per_plan = len(self.cases[flags]) * sum(1 + c * (c + 1) // 2 for c in counts)
                for _ in self._plans(flags, self.active[k] & mask):
                    total += per_plan
                    if total > limit:
                        raise DenseLayout("试拍组合超出独立复核预算")

    def _options(self):
        """先按包容关系留下极大的备用集合。后续还要检查它们的全部子集。"""
        rows = []
        for k, rosters in self.choices.items():
            for flags in sorted(rosters):
                mask = self.rosters[flags]
                p = self.active[k] & mask
                dest = {}
                for q in _neighbors(k):
                    dest.setdefault(self.active[q] & mask, q)
                supersets = {}
                for reserve in sorted(dest, key=int.bit_count, reverse=True):
                    head = next((m for m in supersets if not reserve & ~m), reserve)
                    supersets.setdefault(head, []).append((dest[reserve], reserve))
                for head, members in supersets.items():
                    if (p, head) not in self.full:
                        table = self._normal(flags, p, None)
                        self.full[p, head] = self._restore(table, head)
                    rows.append((self.full[p, head], k, flags, p, head, sorted(members)))
        return sorted(rows, key=lambda row: (row[0], -row[1], row[2]), reverse=True)

    def _readouts(self, flags, base):
        # 四个相机各报告参与成功登记的灯数。各机预定数已知，
        # 因此按各自的失败数分组与按成功数分组完全等价。
        a, b, c, d = (base & r for r in self.reports)
        groups = defaultdict(list)
        for loss, w in self.cases[flags]:
            key = (
                (loss & a).bit_count(),
                (loss & b).bit_count(),
                (loss & c).bit_count(),
                (loss & d).bit_count(),
            )
            groups[key].append((loss, w))
        return tuple(groups.values())

    def _pool(self, flags, base, tests):
        # 试拍每盏分别报告是否两路都成功。一组内任一种损伤可能切断的光路，
        # 在要求保证的恢复名单中都不可用。保留仅在孤立点出现的结果。
        for block in self._readouts(flags, base):
            if len(block) == 1:
                yield block[0]
                continue
            pools = {}
            for loss, w in block:
                key = loss & tests
                if key in pools:
                    pools[key][0] |= loss
                    pools[key][1] += w
                else:
                    pools[key] = [loss, w]
            yield from pools.values()

    def _normal(self, flags, p, observable):
        source = self.cases[flags] if observable is None else self._pool(flags, *observable)
        rows = sorted((self.capacity(p & ~loss), loss, w) for loss, w in source)
        return rows, sum(v * w for v, loss, w in rows)

    def _restore(self, table, reserve, bound=()):
        """按可继续使用正常组的最低灯数排序。备用组的完好容量给出逐项上界。"""
        rows, total = table
        floor = rows[0][0]
        limit = self.capacity(reserve)
        if floor >= limit:
            return floor, total
        worst = limit
        for primary, loss, w in rows:
            if primary >= limit:
                break
            count = max(primary, self.capacity(reserve & ~loss))
            worst = min(worst, count)
            if bound and worst < bound[0]:
                return ()
            total += w * (count - primary)
        return worst, total

    def _plans(self, flags, available):
        """正常时每灯选一对相容光路。"""
        if not flags:
            yield 0
            return
        first = min(_parts(flags), key=lambda bit: (self.lights[bit] & available).bit_count())
        for bit in _parts(self.lights[first] & available):
            for rest in self._plans(flags ^ first, available & ~self.busy[bit]):
                yield bit | rest

    def _trials(self, available):
        yield 0
        for bit in _parts(available):
            yield bit
            available ^= bit
            for second in _parts(available & ~self.busy[bit]):
                yield bit | second

    def _better(self, maxima, known=False):
        """最大保证、均值之和、正常延迟，前三项同优才继续比较备用延迟。
        备用可用光路变多，只会提供额外的试拍或恢复选择，不能降低这三个目标。
        每个子集若达到相同最优值，所用的正常分工和试拍也一定在父集合的最优记录中。
        """
        best = ()
        keep = []
        for row in maxima:
            upper, k, flags, p, head, members = row
            if best and (*upper, -k) < best:
                break
            if known:
                best = (*upper, -k)
                keep.append((row, None))
                continue
            for base in self._plans(flags, p):
                for test in self._trials(head):
                    obs = (base, test)
                    value = self._restore(self._normal(flags, p, obs), head, best)
                    if not value:
                        continue
                    score = (*value, -k)
                    if score > best:
                        best = score
                        keep.clear()
                    if score == best:
                        keep.append((row, obs))
        # 上界已达到。每个子集都须重算自身值，不能借用更有利的备用设置。
        chosen = ()
        winners = set()
        for row, obs in keep:
            upper, k, flags, p, head, members = row
            for q, reserve in members:
                if chosen and q > -chosen[0]:
                    break
                cost = 0 if known else obs[1].bit_count()
                if not known and obs[1] & ~reserve:
                    continue
                key = -q, flags, -cost
                if chosen and key < chosen:
                    continue
                if reserve != head and self._restore(self._normal(flags, p, obs), reserve, best) != best[:2]:
                    continue
                if key > chosen:
                    chosen = key
                    winners.clear()
                winners.add(obs)
                break
        return best + chosen, sorted(winners)

    def optimize(self):
        options = self._options()
        perfect, _ = self._better(options, True)
        answer, winners = self._better(options)
        return answer, winners, perfect[:-1]

    def clear(self):
        self._normal.cache_clear()
        self._readouts.cache_clear()


def _summarize(s, names, bids, choices, active, unit, paired, capacity, best, winners, ideal, independent):
    """从每种分工真正收到的回报重放，按各对相邻镜子分别求平均。"""
    from fractions import Fraction

    from .receiver import delay

    def lights(flags):
        return [n for j, n in enumerate(names) if flags & (1 << (len(names) - j - 1))]

    def sites(flags):
        return [s["layers"][2]["lights"][n] for n in lights(flags)]

    def records(flags, k, q, normal, test):
        roster = lights(flags)
        allowed = sum(1 << j for j, (n, _, _) in enumerate(bids) if n in roster)
        # 这里也按信号逐对计数。使用主程序时记录各组的失效并集，复算时按读数取交集。
        reports = defaultdict(int)
        for i, (_, _, signals) in enumerate(bids):
            if normal >> i & 1:
                for cam, t in signals:
                    reports[cam] |= 1 << i

        def key(case):
            if independent:
                readings = [0] * 4
                for j in indexes(normal & ~case):
                    for cam, t in bids[j][2]:
                        readings[cam] += 1
                return tuple(readings), test & ~case
            return tuple((row & case).bit_count() for row in reports.values()), case & test

        seen = {}
        for profile in paired:
            for case in profile:
                status = key(case)
                if independent:
                    seen[status] = seen.get(status, allowed) & ~case
                else:
                    seen[status] = seen.get(status, 0) | case

        available = {status: (value if independent else allowed & ~value) for status, value in seen.items()}
        retained = {
            status: max(capacity(left & active[k]), capacity(left & active[q]))
            for status, left in available.items()
        }
        means = [sum(w * retained[key(c)] for c, w in profile.items()) for profile in paired]
        return min(retained.values()), means, len(retained)

    h, total, minus_k, minus_q, flags, minus_len = best
    k, q = -minus_k, -minus_q
    proofs = []
    for normal, test in winners:
        worst, means, groups = records(flags, k, q, normal, test)
        if worst != h or sum(means) != total or test.bit_count() != -minus_len:
            raise ValueError("逐组重放所得的最坏或平均灯数与最优解不符")
        fractions = [Fraction(v, unit) for v in means]
        proofs.append(
            dict(
                normal=indexes(normal),
                tests=indexes(test),
                reports=groups,
                ratios=[[a.numerator, a.denominator] for a in fractions],
            )
        )
    normal, test = winners[0]
    first = min(choices)
    old_flags = max(choices[first])
    old_names = lights(old_flags)
    options = [
        [i for i, (n, _, _) in enumerate(bids) if n == name and active[first] >> i & 1] for name in old_names
    ]

    # 一项基线按最小延迟、最靠前的灯和光路选择正常方案，不设置试拍。
    def earliest(todo, occupied):
        if not todo:
            return 0
        for i in todo[0]:
            rec = bids[i][2]
            if compatible(rec, occupied):
                rest = earliest(todo[1:], occupied + rec)
                if rest is not None:
                    return rest | (1 << i)

    old_base = earliest(options, ())
    if old_base is None:
        raise ValueError("基准名单找不到可用的正常分工")
    worst, old_means, _ = records(old_flags, first, first, old_base, 0)
    old = dict(
        delay=list(delay(first)),
        standby=list(delay(first)),
        worst=worst,
        mean_sum=sum(old_means) / unit,
        lights=sites(old_flags),
        normal=indexes(old_base),
    )
    minimum, raw, _ = records(flags, k, k, normal, 0)
    no_test, normal_only, _ = records(flags, k, q, normal, 0)
    ratios = proofs[0]["ratios"]
    rec = dict(primary=list(delay(k)), standby=list(delay(q)), worst=h, means=[a / b for a, b in ratios])
    known = dict(
        primary=list(delay(-ideal[2])),
        standby=list(delay(-ideal[3])),
        worst=ideal[0],
        mean_sum=ideal[1] / unit,
        lights=sites(ideal[4]),
    )
    cases = defaultdict(int)
    for profile in paired:
        for case, w in profile.items():
            cases[case] += w
    return (
        k,
        flags,
        dict(
            recovery=rec,
            mean_ratios=ratios,
            plans=proofs,
            old=old,
            known=known,
            primary_worst=minimum,
            backup_gain=(total - sum(raw)) / unit,
            no_test_worst=no_test,
            test_gain=(total - sum(normal_only)) / unit,
            fault_cases=len(cases),
            isolated=sum(w == 0 for w in cases.values()),
        ),
    )


def indexes(mask):
    return [x.bit_length() - 1 for x in _parts(mask)]


def compare(s, names, paths, bids, choices, actives, capacity, independent):
    from . import inspection_check as check

    if independent:
        unit, paired = check._damage(s, paths, bids)
        resources, capacity = check._receivers(names, bids)
        best, winners, perfect = check.audit(names, bids, choices, actives, paired, capacity, resources)
    else:
        unit, paired = damage(s, paths, bids)
        solver = Inspector(names, bids, choices, actives, capacity, paired)
        try:
            solver.check_work(s.get("work_cap"))
            best, winners, perfect = solver.optimize()
        finally:
            solver.clear()
    try:
        return _summarize(
            s, names, bids, choices, actives, unit, paired, capacity, best, winners, perfect, independent
        )
    finally:
        capacity.cache_clear()
