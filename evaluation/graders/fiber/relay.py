from functools import lru_cache
from itertools import combinations
from typing import NamedTuple
import numpy as np


def follow(card, row, backward=False, inverted=False, shared=False):
    crossing = "x" + ("=" if inverted else "X") + ("-" if shared else "+")
    for col in reversed(card["columns"]) if backward else card["columns"]:
        if row < len(col) and col[row] in crossing:
            row += 1
        elif row and col[row-1] in crossing:
            row -= 1
    return row


def stages(scene):
    return sorted((card for page in scene["layers"] for card in page), key=lambda c: c["stage"])


def _end(card, side):
    """按相接孔序列出一侧的本地线号。反向试光仍用原来的端面定义。"""
    rows = []
    step = 1 if side == card["reverse"] else -1
    n = len(card["leads"][side])//2
    for group in range(2):
        bank = group ^ card["keys"][side]
        key = card["rings"][2*side+bank]
        rows.extend(card["leads"][side][n*bank+(key+step*k) % n] for k in range(n))
    return tuple(rows)


class Section(NamedTuple):
    entry: tuple
    exit: tuple
    taps: tuple
    lines: tuple
    bank: int | None
    orange: int
    purple: int


@lru_cache(maxsize=512)
def _transfers(columns, entry, end, side, has_shared):
    # 一张图改动时只需重新沿线走改动的段。
    lines = []
    for bit in range(4 if has_shared else 2):
        card = {"columns": columns}
        forward = tuple(end.index(follow(card, r, side, bit & 1, bit & 2)) for r in entry)
        lines.append((forward, tuple(forward.index(j) for j in range(len(entry)))))
    return tuple(lines)


def _section(card):
    side = card["reverse"]
    entry, end = _end(card, side), _end(card, 1-side)
    taps = []
    for direction, rows in enumerate((entry, end)):
        sensors = card["sensors"][side ^ direction] if "sensors" in card else (1, 4, 6)
        taps.append(frozenset(rows.index(i) for i in sensors))
    lines = _transfers(tuple(card["columns"]), entry, end, side, "bank" in card)
    wires = "".join(card["columns"])
    return Section(entry, end, tuple(taps), lines, card.get("bank"),
                   sum(c in "=X" for c in wires), sum(c in "-+" for c in wires))


def _weights(network):
    counts = [s.orange for s in network]
    if network[0].bank is not None:
        counts.extend(sum(s.purple for s in network if s.bank == j) for j in range(4))
    return counts


def _mode(s, state, j, n):
    return int(state[j]) + (2*state[n+s.bank] if s.bank is not None else 0)


def _source(n, reverse):
    if reverse:
        return tuple(j for j in range(n) if j % (n//2) < n//4)
    return tuple(range(0, n, 2))


@lru_cache(maxsize=512)
def _tables(section, reverse):
    # 灯的组合用位集表示。分成上下两半查表，避免把整条线路的状态全部展开。
    half = len(section.entry)//2
    permutations = []
    for pair in section.lines:
        chunks = []
        for offset in (0, half):
            lut = [0]
            for r in pair[reverse][offset:offset+half]:
                lut += [v | (1 << r) for v in lut]
            chunks.append(lut)
        permutations.append(chunks)
    sensor = section.taps[reverse]
    return sum(1 << i for i in sensor), len(sensor)//2, permutations


def _scanner(network):
    n, count = len(network), len(network[0].entry)
    half = count//2
    low = (1 << half)-1
    groups = [sum(1 << i for i, s in enumerate(network) if s.bank == group)
              for group in range(4) if network[0].bank is not None]
    scans = []
    for reverse in (False, True):
        rows = [(i, n+s.bank if groups else n, *_tables(s, reverse)) for i, s in enumerate(network)]
        scans.append((sum(1 << i for i in _source(count, reverse)), rows[::-1] if reverse else rows))

    def scan(state, reverse):
        light, rows = scans[reverse]
        votes = 0
        for j, bank, sensor, threshold, options in rows:
            if (light & sensor).bit_count() > threshold:
                votes |= 1 << j
            a, b = options[((state >> j) & 1) | ((state >> (bank-1)) & 2)]
            light = a[light & low] | b[light >> half]
        for j, group in enumerate(groups, n):
            if (votes & group).bit_count() >= 2:
                votes |= 1 << j
        return votes

    return scan


def _bits(mask, n):
    return tuple(bool(mask & (1 << i)) for i in range(n))


def _orbit(network, limit, preload, skip=()):
    scan = _scanner(network)
    state = scan(0, True) if preload else 0
    seen, history = {}, []
    while state not in seen:
        if state in skip or (limit is not None and len(history) >= limit):
            return None
        seen[state] = len(history)
        front, back = scan(state, False), scan(state, True)
        history.append((state, front, back))
        state ^= front ^ back
    return history, seen[state]


def _moves(cycle, weights):
    # 每个框一位。对候选状态逐一算切换代价，不含任何故障。
    patterns = [int("".join(("1" if x else "0")*w for x, w in zip(a, weights)) or "0", 2)
                for a in cycle]
    for a in patterns:
        moves = [(a ^ b).bit_count() for b in patterns]
        yield max(moves), sum(moves)


def _damage(network, cycle):
    # 单故障，或单故障后拨动一个健康控制器。不同顺序可能产生同一套开关位置。
    bits = len(cycle[0])
    trials = [0, *(1 << j for j in range(bits))]
    index = np.empty((bits, bits), dtype=int)
    for a, b in combinations(range(bits), 2):
        index[a, b] = index[b, a] = len(trials)
        trials.append((1 << a) | (1 << b))
    np.fill_diagonal(index, np.arange(1, bits+1))  # 故障本身不能复位
    n, ports = len(network), len(network[0].entry)
    codes = np.asarray(cycle, dtype=np.int32) @ (1 << np.arange(bits, dtype=np.int32))
    masks = (codes[:, None] ^ np.array(trials, dtype=np.int32)).ravel()
    wires = np.arange(ports, dtype=np.uint8)
    for j, s in enumerate(network):
        table = np.array([fwd for fwd, _ in s.lines], dtype=np.uint8)
        mode = ((masks >> j) & 1) | (((masks >> (n+s.bank)) & 1) << 1)
        # 四种接法共 48 个表项，索引压成单字节，以便一次推完各故障组合。
        offsets = (mode*ports).astype(np.uint8)
        wires = table.ravel()[offsets[:, None]+wires]
    runs = wires.reshape(len(cycle), -1, ports)
    losses = (runs != runs[:, :1]).sum(axis=2, dtype=np.uint8)
    return np.minimum(losses[:, 1:bits+1, None], losses[:, index])


def _islands(edges):
    """同时向相邻状态传播最小编号，直到每个连通分量都只有一个编号。"""
    u, v = np.nonzero(edges)
    labels = np.arange(len(edges))
    while True:
        old = labels.copy()
        np.minimum.at(labels, u, old[v])
        labels = labels[labels]
        if np.array_equal(labels, old):
            return labels


def _recall(cycle, weights, links, immediate):
    """按钮只能在首次调用前用。先按卡住的位拆开图，再从所有允许的入口找最好出口。"""
    states = np.asarray(cycle, dtype=np.int16)
    weight = np.asarray(weights, dtype=np.int16)
    flips = states*weight
    # 加权距离等于两行各自的框数之和减去两次共有框数。
    size = flips.sum(axis=1, dtype=np.int16)
    dist = size[:, None]+size-2*(flips @ states.T)
    errors = (links[:, None, :] != links).sum(axis=2, dtype=np.uint8)
    full, once, unlimited = immediate.copy(), immediate.copy(), immediate.copy()
    for fault, fee in enumerate(weights):
        different = states[:, fault, None] != states[:, fault]
        unrestricted = np.where(different, errors, 13).min(axis=1)
        np.minimum(unlimited[:, fault], unrestricted[:, None], out=unlimited[:, fault])
        island = _islands((dist <= 56) & ~different)
        # 每个出口相对每个原状态单独计错接数，再按可相互切换的分量取最小值。
        group = np.full_like(errors, 13)
        np.minimum.at(group, island, errors)
        reachable = group[island].T
        limit = 56+fee
        direct = different & (dist <= limit)
        # 故障翻转已经发生。只有再翻转一处与目标不同的位，才可能够到更远的入口。
        x, y = np.nonzero(different & (dist > limit) & (dist <= limit+max(weights)))
        gain = (states[x] != states[y])*weight
        allowed = gain >= (dist[x, y]-limit)[:, None]
        allowed[:, fault] = False
        for table, losses in ((full, reachable), (once, errors)):
            row = table[:, fault]
            base = np.where(direct, losses, 13).min(axis=1)
            np.minimum(row, base[:, None], out=row)
            np.minimum.at(row, x, np.where(allowed, losses[x, y, None], 13))
    return full, once, unlimited


def _rank(costs, *, total_only=False):
    a, b = np.triu_indices(costs.shape[1], 1)
    loss = np.minimum(costs[:, :, a], costs[:, :, b])
    worst = loss.max(axis=1)
    sums = loss.sum(axis=1, dtype=np.int16)
    if total_only:
        return sums.min(axis=1)
    prices = worst.astype(np.int32)*241+sums
    winners = prices.argmin(axis=1)
    return [(int(worst[i, w]), int(sums[i, w])) for i, w in enumerate(winners)]


def transmit(network, modes):
    if len(modes) != len(_weights(network)):
        raise ValueError("控制器设置数与线路不符")
    ports = list(range(len(network[0].entry)))
    paths = [[] for _ in ports]
    for j, s in enumerate(network):
        forward = s.lines[_mode(s, modes, j, len(network))][0]
        for i, port in enumerate(ports):
            ports[i] = forward[port]
            paths[i].append([s.entry[port]+1, s.exit[ports[i]]+1])
    return [p+1 for p in ports], paths


class Decision(NamedTuple):
    chosen: tuple
    shortcuts: dict
    damage: tuple


@lru_cache(maxsize=96)
def _analysis(network, masks):
    cycle = [_bits(mask, 20) for mask in masks]
    weights = _weights(network)
    fees = list(_moves(cycle, weights))
    immediate = _damage(network, cycle)
    links = np.array([transmit(network, state)[0] for state in cycle])
    full, once, unlimited = _recall(cycle, weights, links, immediate)

    def best(loss):
        return min(range(len(cycle)), key=lambda i: (loss[i], fees[i], i))

    def fixed(table):
        return best(list(zip(table.max(axis=1), table.sum(axis=1))))

    index = best(_rank(full))
    guesses = dict(late_buttons=fixed(full.min(axis=2)), old_lock=best([0]*len(fees)),
                   no_repair=fixed(immediate.diagonal(axis1=1, axis2=2)),
                   sum_only=best(_rank(full, total_only=True)), unlimited=best(_rank(unlimited)),
                   no_buttons=fixed(full.diagonal(axis1=1, axis2=2)),
                   no_recall=best(_rank(immediate)), one_recall=best(_rank(once)))
    return Decision(cycle[index], {k: cycle[i] for k, i in guesses.items()},
                    tuple(map(tuple, full[index].tolist())))


@lru_cache(maxsize=64)
def _decision(network):
    hist, start = _orbit(network, None, True)
    return _analysis(network, tuple(s for s, _, _ in hist[start:]))


@lru_cache(maxsize=64)
def _plans(network):
    # 正式状态的并列已按出现次序消除。这个状态下，保留每对按钮各自的二十次故障结果。
    damage = np.array(_decision(network).damage)
    records = []
    for a, b in combinations(range(20), 2):
        losses = tuple(np.minimum(damage[:, a], damage[:, b]).tolist())
        records.append(((max(losses), sum(losses)), (a+1, b+1), losses))
    return tuple(sorted(records))


def button_plans(cards):
    """按最坏值、合计值排序。按钮按 1–20 编码，位置顺序仅用于生成一份稳定的参考答卷。"""
    return _plans(tuple(_section(c) for c in cards))
