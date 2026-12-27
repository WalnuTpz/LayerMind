from . import line, twins
from .network import bridge, followers, modes, ordered, wiring
from .twins import exchange, transfer


TOOLS = {
    21: [(1, 2, 3, 0), (2, 3, 4, 0), (3, 4, 2, 0), (4, 5, 5, 0),
         (5, 6, 3, 0), (1, 6, 4, 0), (2, 5, 2, 0), (3, 6, 4, 0)],
    22: [(1, 2, 4, 1), (2, 3, 3, 2), (3, 4, 5, 3), (4, 5, 3, 4),
         (5, 6, 5, 5), (6, 7, 3, 6), (7, 8, 4, 7), (8, 9, 3, 8),
         (1, 6, 2, 3), (2, 7, 2, 4), (4, 8, 2, 6), (3, 5, 1, 4), (5, 9, 2, 7),
         (1, 4, 5, 2), (3, 7, 5, 5), (6, 9, 5, 7)],
    23: [(i, j, 0, k) for k, station in enumerate(line.STATIONS, 1) for i, j in station],
    24: list(twins.MANUAL + twins.AUTO),
}

NARROW = {(1, 6), (2, 7), (4, 8), (3, 5), (5, 9)}

HEAVY = {22: (2, 5, 7), 24: twins.TALL}


def moves(item, plugs):
    for i, j, base, tag in TOOLS[item]:
        if item == 22:
            thick = (plugs[i-1] in HEAVY[22]) + (plugs[j-1] in HEAVY[22])
            if thick and (i, j) in NARROW:
                continue
            base += 2*thick
        yield i, j, base, tag


class Workshop:
    def __init__(self, scene):
        self.item = scene["item"]
        ports, copper = wiring(scene["layers"], geometry=self.item != 21)
        self.targets = modes(ports, self.item)
        self.goals = [ordered(m) for m in self.targets]
        self.home = (0, 0) if self.item == 22 else 0
        if self.item == 21:
            self.top = {int(t[1:]) for x, y, t in scene["layers"][0]["pads"] if t.startswith("Q")}
        if self.item == 22:
            self.measure = bridge(copper, self.goals[0])
        if self.item == 23:
            self.red = {int(ports[f"X{i}"][1:]) for i in range(1, 11, 2)}
            self.lengths = line.lengths(copper)
            self.contacts = line.adjacent(copper)
            self.equipment = line.equipment(tuple((s,tuple(v)) for s,v in sorted(self.lengths.items())),
                                            self.contacts)
        if self.item == 24:
            self.links = followers(copper, full=True)

    def fee(self, p, a, b):
        if self.item == 22:
            return 2 * (abs(a[0]-b[0]) + (a[1] & b[1]).bit_count())
        return transfer(p, a, b) if self.item == 24 else 0

    def successors(self, p, head, reverse=False):
        """21、22 的换线，24 的单板前后继诊断。流水线的每站须按整批重放。"""
        if self.item == 23:
            raise ValueError("流水线工时须按七站和最终接法共同计算")
        for i, j, base, tag in moves(self.item, p):
            if self.item == 24:
                entry = i, j, base, tag
                if reverse:
                    for q, cost in twins.predecessors(self.links, p, head, entry):
                        yield q, tag, cost, (i, j)
                else:
                    outcome = twins.operate(self.links, p, head, entry)
                    if outcome is not None:
                        yield outcome[0], tag, outcome[1], (i, j)
                continue
            if self.item == 21:
                base += 7*((p[i-1] in self.top) != (p[j-1] in self.top))
            else:
                mask = self.measure(p, i, j)
                if j > i+1 and mask.bit_count() >= 4:
                    continue
                base += mask.bit_count()
                tag = tag, mask
            yield exchange(p, i, j), tag, base+self.fee(p, head, tag), (i, j)


def replay(scene, swaps, *, shop=None, lag=None):
    """接受等价的动作写法，始终从来料重新计算实际终态与费用。"""
    shop = shop or Workshop(scene)
    plugs, head, cost = tuple(scene["initial"]), shop.home, 0
    if shop.item == 23:
        return line.play(plugs, swaps, shop.goals, shop.red, shop.equipment, lag)
    if shop.item == 24:
        return twins.play(plugs, swaps, shop.links)
    if type(swaps) is not list:
        return None
    for pair in swaps:
        if type(pair) is not list or len(pair) != 2 or any(type(x) is not int for x in pair):
            return None
        command = tuple(sorted(pair))
        for q, h, add, key in shop.successors(plugs, head):
            if command == key:
                plugs, head, cost = q, h, cost + add
                break
        else:
            return None
    return plugs, cost + shop.fee(plugs, head, shop.home)
