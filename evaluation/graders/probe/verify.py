import numpy as np
from evaluation import scoring
from .model import COST, END, N, fields


def _bitmap(wall, pads, end):
    # 在深度 −2 至 end 上按 1/16 格精确标记禁入区。
    bitmap = bytearray((16*(end+2)+1)*16*N)
    for x, y, wide in wall:
        radius = 8 if wide else 6
        for dx, dy in pads:
            z, a = 8*(x-dx)+32, 8*(y-dy)
            for i in range(max(0, z-radius), min((end+2)*16, z+radius)+1):
                for j in range(a-radius, a+radius+1):
                    bitmap[i*16*N + j % (16*N)] = 1
    return bitmap


def _free(bitmap, z, t, dz, da):
    # 两轴分量速度只可能为 0、1、2，首次闭接触必在 k/16 拍。
    return not any(bitmap[(16*(z+2)+i*dz)*16*N + (16*t+i*da) % (16*N)]
                   for i in (range(17) if dz or da else (0,)))


class Machine:
    def __init__(self, scene):
        d = fields(scene)
        self.end = END[scene["item"]]
        self.cam = d["cam"]
        self.turn = set(map(tuple, d["turn"]))
        self.clutch = [set(map(tuple, sites)) for sites in d.get("clutch", [])]
        self.switch = [set(map(tuple, sites)) for sites in d.get("lock", {}).get("switches", [])]
        self.ports = {tuple(p): 1 << i for i, p in enumerate(d["ports"])}
        self.scanner = scene["item"] == 37
        self.carrier = scene["item"] == 38
        if self.scanner:
            self.bands = {z: t for z, t, *_ in self.ports}
            self.scan_bits = {z: bit for (z, *_), bit in self.ports.items()}
        if self.carrier:
            self.dock = {(z, t, g): (delta, bit) for (z, t, g, delta), bit in self.ports.items()}
        self.flex = scene["item"] == 39
        self.reel = scene["item"] == 40
        self.start = (0, 0, 0, 0, 0) if self.reel or self.carrier else (0, 0, 0, 0)
        if self.scanner:
            # 在实际顺序中记下导线转角、是否已折返和未复测的偏移。
            self.start = (0, 0, False, ())
        if self.reel:
            self.start += (0,)
            self.dock = {("P" if sign > 0 else "E", z, t, g, m): (bit, sign)
                         for (z, t, g, m, sign), bit in self.ports.items()}
            self.trailing = []
        self.exit = (self.end, 0, len(self.cam)-1, 0)
        if self.scanner:
            self.exit = (0, 0, True, ())
        if self.carrier:
            self.exit = self.start[:4]
            self.drum = np.zeros(((self.end+1)*16, 16*N), bool)
            self.drum_cache = {}
            for x, y, wide in d["wall"]:
                r = 8 if wide else 6
                for dx, dy in d["swing"]:
                    z, a = 8*(x-dx), 8*(y-dy)
                    self.drum[z-r:z+r+1, np.arange(a-r, a+r+1) % (16*N)] = True
        self.blocked = []
        self.cache = {}
        pads = d["nose"] + ([] if self.flex or self.reel else d.get("tail", []))
        if self.flex:
            # 后肩半拍折线的角速度可达 4，1/96 同时覆盖 1/8 除以 1、2、3、4。
            self.rear = np.zeros((self.end*96+1, N*96), bool)
            self.rear_cache = {}
            for x, y, wide in d["wall"]:
                radius = 48 if wide else 36
                for dx, dy in d["tail"]:
                    z, a = 48*(x-dx), 48*(y-dy)
                    if z-radius <= self.end*96:
                        self.rear[max(0, z-radius):z+radius+1,
                                  np.arange(a-radius, a+radius+1) % (N*96)] = True
        # 将相撞的基准点直接涂在 1/16 格的周期坐标纸上，含闭边界。
        banks = []
        for mode in range(1 << len(self.switch)):
            wall = d["wall"].copy()
            for bit in range(len(self.switch)):
                bank = d["lock"]["pins"][2*bit + ((mode >> bit) & 1)]
                wall += [[z, a, 0] for z, a in bank]
            self.blocked.append(_bitmap(wall, pads, self.end))
            if self.reel:
                self.trailing.append(_bitmap(wall, d["tail"], self.end))
                banks.append(wall)
        if self.reel:
            from .guard import envelope
            self.guard = envelope(self.end, banks)

    def clear(self, z, t, m, dz=0, da=0, h=None):
        key = z, t % N, m, dz, da, h
        if key not in self.cache:
            clear = _free(self.blocked[m], z, t, dz, da)
            if self.reel and clear:
                # h 省略时可单独复核刚性平移。伸缩时后端只在 X=0 下同步进退。
                follow = dz if h is None or m & 1 == 0 else 0
                clear = _free(self.trailing[m], z-(h or 0), t, follow, da)
            self.cache[key] = clear
        return self.cache[key]

    def _commands(self, pose):
        """只查槽、导程、转动许可和开关工位。"""
        z, a, g, m = pose
        if z < self.end:
            yield "F", (z+1, (a+self.cam[g][z]) % N, g, m)
        if z:
            yield "B", (z-1, (a-self.cam[g][z-1]) % N, g, m)
        if (z, a) in self.turn:
            yield "R", (z, (a+1) % N, g, m)
        if (z, (a-1) % N) in self.turn:
            yield "L", (z, (a-1) % N, g, m)
        if g < len(self.clutch) and (z, a) in self.clutch[g]:
            yield "U", (z, a, g+1, m)
        if g and (z, a) in self.clutch[g-1]:
            yield "D", (z, a, g-1, m)
        for bit, sites in enumerate(self.switch):
            if (z, a) in sites:
                yield "XY"[bit], (z, a, g, m ^ (1 << bit))

    def _base(self, pose, slot, h=None):
        z, a, _, _ = pose
        for op, target in self._commands(pose):
            nz, end, _, new = target
            if self.clear(z, a+slot, new, nz-z, (end-a+8) % N-8, h):
                yield op, target

    def rear_clear(self, z, t, dz=0, da=0, bow=0):
        """从实际动作方向逐时刻查后肩，回退也从当前姿态开始。"""
        key = z, t % N, dz, da, bow
        if key not in self.rear_cache:
            ok = True
            for i in range(97):
                angle = t*96 + i*da + 2*min(i, 96-i)*bow
                if self.rear[z*96+i*dz, angle % (N*96)]:
                    ok = False
                    break
            self.rear_cache[key] = ok
        return self.rear_cache[key]

    def drum_clear(self, z, t, q, dz, d, push=0):
        """活动环在空隙内静止，抵住限位才转。逐时刻截取相对角，无需预判折点。"""
        key = z, t % N, q, dz, d, push
        if key not in self.drum_cache:
            free = True
            for i in range(17):
                relative = max(-32, min(32, q*16-i*d))
                if self.drum[z*16+i*dz, (t*16+i*(d+push)+relative) % (16*N)]:
                    free = False
                    break
            self.drum_cache[key] = free
        return self.drum_cache[key]

    def moves(self, pose, slot):
        if self.scanner:
            z, w, back, marks = pose
            a = w % N
            for op, dst in self._base((z, a, 0, 0), slot):
                if op == ("F" if back else "B"):
                    continue
                x, angle = dst[:2]
                turn = (angle-a+8) % N-8
                if abs(w+turn) > 10:
                    continue
                pending = marks
                if x != z and min(z, x) in self.bands:
                    center = self.bands[min(z, x)]
                    delta = (slot+w+turn/2-center+8) % N-8
                    if not 0 < abs(delta) <= 1:
                        continue
                    if back:
                        if not marks or marks[-1] != -delta:
                            continue
                        pending = marks[:-1]
                        op = "P"
                    else:
                        pending = marks+(delta,)
                        op = "W"
                yield op, (x, w+turn, back or x == self.end, pending)
            return
        if self.carrier:
            z, a, _, _, q = pose
            for op, dst in self._base(pose[:4], slot):
                d = (dst[1]-a+8) % N-8
                if self.drum_clear(z, a+slot, q, dst[0]-z, d):
                    yield op, (*dst, max(-2, min(2, q-d)))
            return
        if self.flex:
            from .backward import branch
            base, q = pose[:4], pose[4]
            options = dict(self._base(base, slot))
            if "U" in options or "D" in options:
                options["C"] = base
            for op, dst in options.items():
                for new, _ in branch(self, base, dst, op, slot, q):
                    yield op, (*dst, new)
            return
        yield from self.coupled(pose, self._base(pose[:4], slot, pose[5]))

    def coupled(self, pose, commands):
        """将前端指令转换为后端行程与两次电缆调整。"""
        z, a, g, m, q, h = pose
        for op, dst in commands:
            nz = dst[0]
            rear_depth = z-2-h if m & 1 else nz-2-h
            gap = nz-rear_depth-2
            if not 0 <= gap <= 2:
                continue
            if op == "F":
                delta = self.cam[g][z]
            elif op == "B":
                delta = -self.cam[g][nz]
            else:
                delta = {"R": 1, "L": -1}.get(op, 0)
            axial = (nz-z) if not m & 1 else (z-nz)
            angular = -delta if m & 2 else delta
            halfway = q+(angular if op == "B" else axial)
            final = q+angular+axial
            if -3 <= halfway <= 3 and -3 <= final <= 3:
                yield op, (*dst, final, gap)
        if abs(q) >= 2 and any((z, a) in sites for sites in self.switch):
            yield "C", (z, a, g, m, q-2 if q > 0 else q+2, h)

    def sample(self, pose, slot):
        """调用方另查工单与已检集合。这里仅执行联动。"""
        if self.flex:
            from .backward import branch
            result = branch(self, pose[:4], pose[:4], "P", slot, pose[4])
            return (*pose[:4], result[0][0]) if result else None
        elif self.carrier:
            z, a, g, m, q = pose
            delta, bit = self.dock.get((z, (a+slot) % N, g), (0, 0))
            if bit and abs(q+delta) <= 2 and self.drum_clear(z, a+slot, q, 0, 0, delta):
                return z, a, g, m, q+delta
        elif self.reel:
            z, a, g, m, q, h = pose
            after = m ^ (1, 2, 3)[g]
            if abs(q) <= 1 and self.clear(z, a+slot, after, h=h):
                return z, a, g, after, q, h
        else:
            return pose
        return None

    def port(self, pose, slot):
        z, a, g, m = pose[:4]
        if self.carrier:
            return self.dock.get((z, (a+slot) % N, g), (0, 0))[1]
        return self.ports.get((z, (a+slot) % N, g, m), 0)

    def replay(self, slot, actions, trace=None):
        if not self.flex:
            # 公开格式允许自由分段。空段或非字符串须使后缀非法，保留此前的进度。
            actions = (op for part in actions for op in (part if type(part) is str and part else (None,)))
        if self.reel:
            from .linked import replay
            return replay(self, slot, actions)
        if self.flex:
            from .backward import policy
            return policy(self, slot, actions)
        pose = self.start
        done = cost = pressure = 0
        box = ()
        if not self.clear(0, slot, 0):
            return 0, cost, False
        for action in actions:
            if type(action) is not str:
                break
            bit = extra = 0
            if self.scanner:
                target = dict(self.moves(pose, slot)).get(action)
                if target is None:
                    break
                if action == "P":
                    bit = self.scan_bits[target[0]]
                    extra = COST["B"]
                elif action == "W":
                    extra = COST["F"]
            elif action == "H":
                if pose[:4] != self.exit or len(box) < 2 or abs(pressure) > 2:
                    break
                target, box = pose, ()
            else:
                if action == "P":
                    bit = self.port(pose, slot)
                    if not bit or done & bit or len(box) == 3:
                        break
                    target = self.sample(pose, slot)
                else:
                    target = dict(self.moves(pose, slot)).get(action)
                if target is None:
                    break
                # 以环的绝对朝向作差，取样推转结束后新样品才接入。
                angle = (target[1]+target[4]-pose[1]-pose[4]+8) % N-8
                change = sum(sign*angle for sign in box)
                value = -pressure if target[2] != pose[2] else pressure+change
                if abs(value) > 6:
                    break
                pressure = value
                if bit:
                    box += (angle,)
            pose = target
            done |= bit
            cost += COST[action]+extra
            if trace is not None:
                trace.append((pose, box, pressure, cost))
        else:
            if not box and pose[:4] == self.exit and done.bit_count() == len(self.ports):
                return len(self.ports), cost, True
        return done.bit_count(), cost, False


def score(scene, gold, reply):
    answer = reply.get("answer") if isinstance(reply, dict) else None
    evidence = reply.get("evidence") if isinstance(reply, dict) else None
    slot = answer.get("slot") if isinstance(answer, dict) else None
    main = type(slot) is int and scoring.equal(gold["answer"], answer)
    if (type(slot) is not int or not 0 <= slot < N or not isinstance(evidence, dict)
            or not isinstance(evidence.get("actions"), list)):
        return scoring.result(main, 0, legal=False, optimal=False)
    machine = Machine(scene)
    done, cost, legal = machine.replay(slot, evidence["actions"])
    exact = (legal and set(evidence) == {"actions", "cost"}
             and type(evidence["cost"]) is int and evidence["cost"] == cost)
    optimal = legal and cost == gold["optimum"]
    parts = dict(ports=done, finish=legal, cost=exact, optimum=optimal)
    credit = (done + legal + exact + optimal) / (len(machine.ports)+3)
    return scoring.result(main, credit, parts=parts, legal=legal, optimal=optimal)
