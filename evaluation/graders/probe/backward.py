from .model import COST, N


def branch(machine, pose, target, op, slot, q):
    """按真实动作顺序逐段检查。返回所有 (新齿位, 本次费用)，空表示整步违规。"""
    z, a, g, _ = pose
    x, y, lane, _ = target
    b = -q if g == 1 else q
    t = a+slot+b
    fee = COST[op]
    if op in "FBRL":
        turn = (y-a+8) % N-8
        if not machine.rear_clear(z, t, x-z, turn, 1-g if x != z else 0):
            return ()
        if turn*b < 0:
            fee += abs(turn)*2
        if abs(turn) != 2:
            return ((q, fee),)
        # 先完成进退，再由棘爪在新深度拨动后肩。漏拨分支没有第二段。
        step = 1 if turn > 0 else -1
        end = max(-2, min(2, b+step))
        if not machine.rear_clear(x, t+turn, 0, end-b):
            return ()
        result = ((-end if g == 1 else end, fee+abs(end-b)),)
        if b*step <= 0:
            result += ((q, fee),)
        return result
    if op == "P":
        q = (q+1, -q, q-1)[g]
        if abs(q) > 2:
            return ()
    if op == "C":
        q = 0
    delta = (-q if lane == 1 else q)-b
    if machine.rear_clear(z, t, 0, delta):
        return ((q, fee+abs(delta)),)
    return ()


def _options(machine, pose, slot):
    moves = dict(machine._base(pose, slot))
    if "U" in moves or "D" in moves:
        moves["C"] = pose
    if machine.port(pose, slot):
        moves["P"] = pose
    return moves


def _read(machine, pose, slot, q, flow):
    z, a, g, _ = pose
    old = -q if g == 1 else q
    if not machine.rear_clear(z, a+slot+old, 0, flow-old):
        return ()
    return ((-flow if g == 1 else flow, COST["P"]+abs(flow-old)),)


def _walk(machine, slot, path, pose, done, costs, trace, *, assisted=False):
    """先检查同一指令覆盖的全部历史，再统一提交检查结果、位置和费用。"""
    for op in path:
        if not assisted and 0 not in costs and done.bit_count() == 3:
            break
        if type(op) is not str:
            break
        target = _options(machine, pose, slot).get(op)
        bit = machine.port(pose, slot) if op == "P" else 0
        if target is None or done & bit:
            break
        turn = (target[1]-pose[1]+8) % N-8
        updated = {}
        for flow, old in costs.items():
            extra = 2*abs(turn) if turn*flow < 0 else 0
            row = updated[flow] = {}
            for q, paid in old.items():
                if flow and bit and done.bit_count() == 2:
                    outcomes = _read(machine, pose, slot, q, flow)
                else:
                    outcomes = branch(machine, pose, target, op, slot, q)
                if not outcomes:
                    return pose, done, costs, False
                for new, fee in (outcomes[:1] if assisted else outcomes):
                    row[new] = max(row.get(new, 0), paid+fee+extra)
        costs, pose, done = updated, target, done | bit
        if trace is not None:
            for flow, row in costs.items():
                trace.setdefault(flow, []).append((pose, row))
    else:
        return pose, done, costs, True
    return pose, done, costs, False


def _start(machine, slot):
    return machine.clear(0, slot, 0) and all(machine.rear_clear(0, slot+q) for q in (-1, 1))


def policy(machine, slot, actions, trace=None):
    if (not _start(machine, slot) or not isinstance(actions, list) or not actions
            or type(actions[0]) is not str):
        return 0, 0, False
    initial = {r: {-1: 0, 1: 0} for r in (-1, 1)}
    pose, done, costs, ok = _walk(machine, slot, actions[0], machine.start, 0, initial, trace)
    if not ok or done.bit_count() != 3:
        return done.bit_count(), max(max(row.values()) for row in costs.values()), False
    # 公共段只算一次。后续段互斥，一段遇错即停止该段，另一段按自己的实际进度计分。
    completed, worst, legal = 0, 0, len(actions) == 3
    for i, flow in enumerate((-1, 1), 1):
        suffix = actions[i] if i < len(actions) and type(actions[i]) is str else ""
        end, mask, paid, ok = _walk(machine, slot, suffix, pose, done, {flow: costs[flow]},
                                    trace, assisted=True)
        completed += (mask ^ done).bit_count()
        worst = max(worst, max(paid[flow].values()))
        if not suffix or not ok or end != machine.exit or mask.bit_count() != len(machine.ports):
            legal = False
    return done.bit_count()+completed/2, worst, legal
