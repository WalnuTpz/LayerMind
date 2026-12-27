from .model import COST, N
from .guard import load_safe, safe, squeeze


def station(machine, pose, slot):
    """读头不同，同一姿态可能有两个选择。修补时按后端的深度查。"""
    z, a, g, m, q, h = pose
    if abs(q) > 1:
        return
    for op, depth in (("P", z), ("E", z-2-h)):
        event = machine.dock.get((op, depth, (a+slot) % N, g, m))
        if event is not None:
            yield op, *event


def transit(tube, label):
    if label > 0 and len(tube) < 2:
        return tube+(label,)
    if label < 0 and tube and tube[0] == -label:
        return tube[1:]
    return None


def replay(machine, slot, actions, trace=None):
    pose = machine.start
    done = cost = 0
    tube = ()
    fatigue = {}
    if not machine.clear(0, slot, 0):
        return 0, 0, False
    for op in actions:
        if type(op) is not str:
            break
        label = None
        extra = 0
        if op in ("P", "E"):
            event = next((e for e in station(machine, pose, slot) if op == e[0]), None)
            if event is None:
                break
            _, bit, label = event
            updated = transit(tube, label)
            dest = machine.sample(pose, slot)
            if bit & done or updated is None or dest is None:
                break
            if not load_safe(machine, pose, dest, tube, updated, slot):
                break
            if label > 0:
                fatigue[label] = 0
            else:
                del fatigue[-label]
            done |= bit
            tube = updated
        else:
            dest = dict(machine.moves(pose, slot)).get(op)
            if dest is None or not safe(machine, pose, dest, tube, slot):
                break
            if squeeze(pose, dest):
                if 2 in fatigue.values():
                    break
                for k in tube:
                    fatigue[k] += 1
                extra = len(tube)
        pose = dest
        cost += COST[op]+extra
        if trace is not None:
            trace.append((pose, label, tube, cost, tuple(fatigue[k] for k in tube)))
    else:
        if (not tube and done.bit_count() == len(machine.ports)
                and pose[:4] == machine.exit and pose[5] == 0):
            return len(machine.ports), cost, True
    return done.bit_count(), cost, False
