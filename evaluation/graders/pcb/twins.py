from itertools import combinations


AUTO = ((1, 7, 4, 1), (2, 5, 3, 1), (3, 9, 3, 1), (4, 10, 4, 1),
        (1, 5, 3, 2), (2, 8, 3, 2), (3, 6, 2, 2), (7, 10, 3, 2))

MANUAL = tuple((i, j, 0, 0) for i, j in combinations(range(1, 11), 2))

LIMIT = 6

TALL = (1, 4, 6, 9)

ALT = (2, 5, 7, 10)

SECOND = tuple(12 if q in ALT else 2 for q in range(11))

WEIGHT = tuple(12 if q in TALL else 2 for q in range(11))

GATES = {1: (2, 6), 2: (4, 8), 3: (3, 7)}


def transfer(plugs, a, b, second=False):
    if a == b:
        return 0
    u, v = GATES[a ^ b]
    sleeves = ALT if second else TALL
    count = (plugs[u-1] in sleeves) + (plugs[v-1] in sleeves)
    return None if count == 2 else 3 + 3*count


def exchange(plugs, i, j):
    q = list(plugs)
    q[i-1], q[j-1] = q[j-1], q[i-1]
    return tuple(q)


def second_board(p):
    return exchange(exchange(p, 2, 6), 4, 8)


def _opposite(i):
    return 1+(i+4) % 10


def secondary(links, p, i, j, mold):
    """给定主钳刚松开时的插法，返回副钳应达到的配对。"""
    if mold == 1:
        a, b = _opposite(i), _opposite(j)
        slots = links[f"P{i}"]
        plugs = links[f"Q{p[i-1]}"]
        target = a if slots.index(a) < slots.index(b) else b
        pick = min((p[a-1], p[b-1]), key=plugs.index)
        return target, pick
    return links[f"P{j}"][1], links[f"Q{p[j-1]}"][1]


def operate(links, p, head, entry, second=False):
    i, j, base, mold = entry
    change = transfer(p, head, mold, second)
    if change is None:
        return None
    q = exchange(p, i, j)
    if not mold:
        price = SECOND if second else WEIGHT
        return q, change + price[p[i-1]] + price[p[j-1]]
    slot, plug = secondary(links, q, i, j, mold)
    k = q.index(plug)+1
    if slot != k:
        return exchange(q, slot, k), change+base+2
    return q, change+base


def predecessors(links, p, head, entry, second=False):
    """反向诊断。head 是逆向下一模，先在 p 上计费，再撤副钳和主钳。"""
    i, j, base, mold = entry
    change = transfer(p, head, mold, second)
    if change is None:
        return
    if not mold:
        price = SECOND if second else WEIGHT
        yield exchange(p, i, j), change + price[p[i-1]] + price[p[j-1]]
        return
    slot, plug = secondary(links, p, i, j, mold)
    if p[slot-1] == plug:
        sources = (_opposite(i), _opposite(j)) if mold == 1 else (k for k in range(1, 11) if k != j)
        for k in sources:
            yield exchange(exchange(p, slot, k), i, j), change + base + 2*(k != slot)


def _commands(raw, entries):
    if type(raw) is not list:
        return None
    lookup = {e[:2]: e for e in entries}
    commands = []
    for pair in raw:
        if type(pair) is not list or len(pair) != 2 or any(type(i) is not int for i in pair):
            return None
        entry = lookup.get(tuple(sorted(pair)))
        if entry is None:
            return None
        commands.append(entry)
    return commands


def play(start, swaps, links, *, details=None):
    if type(swaps) is not dict or set(swaps) != {"auto", "manual"}:
        return None
    auto = _commands(swaps["auto"], AUTO)
    manual = _commands(swaps["manual"], MANUAL)
    if auto is None or len(auto) > LIMIT or manual is None:
        return None
    ends, costs = [], []
    for second, p in enumerate((start, second_board(start))):
        total = head = 0
        for entry in auto:
            result = operate(links, p, head, entry, second)
            if result is None:
                return None
            p, fee = result
            total += fee
            head = entry[-1]
        fee = transfer(p, head, 0, second)
        if fee is None:
            return None
        ends.append(p)
        costs.append(total+fee)
    if ends[0] != ends[1]:
        return None
    q = ends[0]
    manual_cost = second_cost = 0
    for i, j, _, _ in manual:
        a, b = q[i-1], q[j-1]
        manual_cost += WEIGHT[a]+WEIGHT[b]
        second_cost += SECOND[a]+SECOND[b]
        q = exchange(q, i, j)
    extra = [manual_cost, second_cost]
    if details is not None:
        details.update(auto_costs=costs, manual_costs=extra)
    return q, max(costs[0]+extra[0], costs[1]+extra[1])
