from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product
from math import lcm
from .receiver import PERIOD, delay
from .standby import _profiles


def _damage(s, paths, bids):
    # 反向折点求出每面镜所有临界点和相邻开区间的命中。这里直接累加概率乘积。
    singles = _profiles(s, paths, bids, True)
    unit = lcm(*(w.denominator for profile in singles for w in profile.values())) ** 2
    records = []
    for left, right in zip(singles, singles[1:] + singles[:1], strict=True):
        mass = defaultdict(int)
        for (a, x), (b, y) in product(left.items(), right.items()):
            amount = unit * x * y
            if amount.denominator != 1:
                raise ValueError("故障组合没有精确化为整数")
            mass[a | b] += amount.numerator
        records.append(dict(mass))
    return unit, records


def _receivers(names, bids):
    """每个光路对占用一个灯名、两台设备各两个相邻时间槽。"""
    resources, users = [], defaultdict(int)
    for i, (n, _, signals) in enumerate(bids):
        occupied = {(cam, (t + d) % PERIOD) for cam, t in signals for d in (0, 1)}
        occupied.add((-1, names.index(n)))
        resources.append(occupied)
        for k in occupied:
            users[k] |= 1 << i
    constraints = {v for v in users.values() if v.bit_count() > 1}
    blocked = [sum(1 << j for j, r in enumerate(resources) if not r.isdisjoint(t)) for t in resources]

    def remove(mask):
        take = mask & -mask
        exclude = blocked[take.bit_length() - 1]
        return take, exclude

    @lru_cache(maxsize=400000)
    def capacity(mask):
        # 若某一接收槽冲突，要么这个槽空着，要么其中恰有一组获选。
        for conflict in constraints:
            group = mask & conflict
            if group & (group - 1):
                best = capacity(mask ^ group)
                while group:
                    bit, occupied = remove(group)
                    group ^= bit
                    best = max(best, 1 + capacity(mask & ~occupied))
                return best
        return mask.bit_count()

    return resources, capacity


def _normal(resources, options):
    for arrangement in product(*options):
        occupied = set()
        for i in arrangement:
            if not resources[i].isdisjoint(occupied):
                break
            occupied.update(resources[i])
        else:
            yield sum(1 << i for i in arrangement)


def _tests(resources, opts):
    yield 0
    for i in opts:
        yield 1 << i
    for i, j in combinations(opts, 2):
        if resources[i].isdisjoint(resources[j]):
            yield (1 << i) | (1 << j)


def _counters(bids, base):
    # 灯成功时两台负责该灯的相机各计一盏。
    readings = {}
    for i, (_, _, signals) in enumerate(bids):
        if base >> i & 1:
            readings[1 << i] = sum(1 << (6 * c) for c, t in signals)

    @lru_cache(None)
    def count(active):
        return sum(x for bit, x in readings.items() if active & bit)

    return count


def grouped(bids, events, base, trial):
    """逐个演算相机计数和试拍是否成功，求出各组中始终幸存的光路。"""
    read = _counters(bids, base)
    rows = {}
    for lost, w in events:
        key = read(base & ~lost), trial & ~lost
        if key not in rows:
            rows[key] = [~lost, w]
        else:
            rows[key][0] &= ~lost
            rows[key][1] += w
    return [(~available, w) for available, w in rows.values()]


def _neighbors(k):
    def near(source):
        return [i for i in range(PERIOD) if abs(source - i) in (0, 1, 2, 3, 18, 19, 20)]

    for x, y, z in product(*(near(j) for j in delay(k))):
        yield x * PERIOD**2 + y * PERIOD + z


def audit(names, bids, choices, actives, paired, capacity, resources):
    candidates = defaultdict(list)
    for k, sets in choices.items():
        for flags in sets:
            candidates[flags].append(k)
    index = {n: 1 << j for j, n in enumerate(reversed(names))}
    best = perfect = ()
    winners = set()

    for flags, normal_delays in candidates.items():
        tracks = defaultdict(list)
        for i, (n, *_) in enumerate(bids):
            if index[n] & flags:
                tracks[n].append(i)
        ids = [i for row in tracks.values() for i in row]
        keep = sum(1 << i for i in ids)
        pool = defaultdict(int)
        for row in paired:
            for loss, w in row.items():
                pool[loss & keep] += w
        events = list(pool.items())

        @lru_cache(maxsize=1400)
        def groups(base, test):
            return grouped(bids, events, base, test)

        # 正常和备用设置分别枚举。若两种延迟使同样的光路可用，先出现的数值更小。
        modes = {}
        for k in sorted(normal_delays):
            for q in _neighbors(k):
                modes.setdefault((actives[k] & keep, actives[q] & keep), (k, q))

        @lru_cache(maxsize=1000)
        def rows(p, base, test):
            seq = events if base is None else groups(base, test)
            ranks = sorted((capacity(p & ~lost), w, lost) for lost, w in seq)
            return ranks, sum(x * w for x, w, _ in ranks)

        def evaluate(p, b, base, test, at_least):
            ranked, total = rows(p, base, test)
            high = capacity(b)
            floor = max(high, ranked[0][0])
            if floor < at_least:
                return ()
            for n, w, case in ranked:
                if n >= high:
                    break
                kept = max(n, capacity(b & ~case))
                if kept < at_least:
                    return ()
                floor = min(floor, kept)
                total += w * (kept - n)
            return floor, total

        top = []
        for (p, b), (k, q) in modes.items():
            value = evaluate(p, b, None, None, best[0] if best else 0)
            if value:
                score = (*value, -k, -q, flags)
                perfect = max(perfect, score)
                top.append((score, p, b))
        # 假定能看到真实损伤只用于上界。能超越或追平当前解的组合仍逐一复核。
        for score, p, b in sorted(top, reverse=True):
            if best and score < best[:5]:
                break
            plans = [tuple(i for i in choices if p >> i & 1) for choices in tracks.values()]
            attempts = list(_tests(resources, [i for i in ids if b >> i & 1]))
            for normal in _normal(resources, plans):
                for test in attempts:
                    key = (*score, -test.bit_count())
                    if key < best:
                        continue
                    val = evaluate(p, b, normal, test, best[0] if best else 0)
                    if val:
                        job = (*val, *key[2:])
                        if job > best:
                            best = job
                            winners.clear()
                        if job == best:
                            winners.add((normal, test))
        rows.cache_clear()
        groups.cache_clear()
    return best, sorted(winners), perfect
