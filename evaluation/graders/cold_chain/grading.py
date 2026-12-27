from evaluation import scoring
from .model import PORTS, LIMIT, LOAD, release, walk, window


def integer(x):
    return type(x) is int


def numbers(row, n):
    return type(row) is list and len(row) == n and all(map(integer, row))


def score(scene, gold, reply):
    item = scene['item']
    answer = reply.get('answer')
    ev = reply.get('evidence')
    main = scoring.equal(gold['answer'], answer)
    port = answer.get('port') if isinstance(answer, dict) else None
    if (type(port) is not str or len(port) != 1 or port not in PORTS or type(ev) is not dict
            or not ev or not ev.keys() <= gold['evidence'].keys()):
        return scoring.result(main, 0, legal=False, optimal=False, errors=['起运口或证据字段错误'])
    return {29: grade_pallet, 30: grade_samples, 31: grade_fault, 32: grade_relay}[item](
        scene, port, ev, main, gold['optimum'])


class Violation(ValueError):
    """提交在当前动作第一次违约。"""


def require(condition, message):
    if not condition:
        raise Violation(message)


def symbol(value, choices):
    return type(value) is str and len(value) == 1 and value in choices


def connection(scene, site, t, start, row, size, *, max_wait=None):
    """行程只提交车位和绝对发车时刻。到达时间和下一库由当前班表唯一决定。"""
    require(type(row) is list and len(row) == size and integer(row[0]) and integer(row[1]),
            '车位号与发车时刻须为整数')
    k, d = row[:2]
    require(1 <= site <= len(scene['layers']), '行程已到终点')
    lines = scene['layers'][site-1]['lines']
    require(1 <= k <= len(lines), '车位号越界')
    pad, dest, land, period, phase, ride, extra = lines[k-1]
    require(d >= phase and (d-phase) % period == 0, '不在该车位的发车时刻')
    item = scene['item']
    limit = window(item, site) if max_wait is None else max_wait
    require(LOAD[item] <= d-t <= limit and d+ride <= start+LIMIT[item], '超出在站或总时限')
    return pad, dest, land, d+ride, extra


def finish(main, ev, target, actual, progress, errors, field, expected, **details):
    """只按实交方案核对填报量。30 的合同能否覆盖各放行时刻可以单独核实。"""
    legal = actual is not None
    optimal = legal and list(actual) == target
    given = ev.get(field)
    if isinstance(expected, list):
        units = len(expected)
        hits = sum(integer(x) and x == y for x, y in zip(given, expected)) if (
            isinstance(given, list) and len(given) <= units) else 0
        measured = hits / units
    else:
        measured = float(integer(given) and expected == given)
    if not legal and field != 'coverage':
        measured = 0.0
    if measured < 1:
        label = {'duration': '用时', 'coverage': '保障数', 'times': '预警用时', 'arrivals': '到达时刻'}[field]
        errors.append(label + '不符或缺少可核实的安排')
    parts = dict(progress=progress, measurement=measured, optimum=optimal,
                 objective=list(actual) if legal else None, **details)
    return scoring.result(main, (2*progress+measured+optimal)/4,
                          legal=legal, optimal=optimal, errors=errors, parts=parts)


def fail(main, message):
    return scoring.result(main, 0, legal=False, optimal=False, errors=[message])


def grade_pallet(scene, port, ev, main, target):
    path = ev.get('trips')
    layers = scene['layers']
    t = start = release(29, port)
    site, bay = 1, layers[0]['bays'][PORTS.index(port)]
    used, visited = False, set()
    errors, done, actual = [], 0, None
    try:
        require(type(path) is list and 1 <= len(path) <= 4, '行程至多四段')
        for row in path:
            pad, dest, land, arrival, _ = connection(scene, site, t, start, row, 3)
            _, d, motor = row
            require(integer(motor) and motor in (0, 1) and not (used and motor), '转盘标志或使用次数错误')
            require(dest not in visited and (dest != 4 or len(visited) == 2), '重复到库或漏掉查验')
            duration = walk(layers[site-1]['floor'], bay, not motor)[pad]+2*motor
            require(t+duration+2 <= d, '转运或装车时间不足')
            used |= bool(motor)
            visited.add(site)
            site, bay, t = dest, land, arrival
            done += 1
        require(not site and len(visited) == 4, '行程未完成')
        actual = (t-start,)
    except Violation as error:
        errors.append(str(error))
    return finish(main, ev, target, actual, done/4, errors, 'duration', t-start, stages=[done])


def grade_samples(scene, port, ev, main, target):
    from .contracts import catalog, guaranteed, INTERVALS, PACKS
    keys = ev.get('contracts')
    if type(keys) is not list or not 1 <= len(keys) <= 2 or not all(numbers(k, 2) for k in keys):
        return fail(main, '合同须为一至两组车位号')
    keys = list(map(tuple, keys))
    i = PORTS.index(port)
    masks = catalog(scene)
    if len(set(keys)) != len(keys) or any(key not in masks for key in keys):
        return fail(main, '合同重复或不能执行')
    ranges = {key: guaranteed(masks[key][i]) for key in keys}
    if not all(ranges.values()):
        return fail(main, '每份合同须在所选起点至少保障一个预计时刻')
    covered = 0
    for value in ranges.values():
        covered |= value
    count = covered.bit_count()
    start = t = (covered & -covered).bit_length()+1
    site, bay = 1, scene['layers'][0]['bays'][i]
    left = list(PACKS)
    visited = {}
    allowed = [k for k, value in ranges.items() if value & (1 << (start-2))]
    path = ev.get('trips')
    errors, done, actual = [], 0, None
    try:
        require(type(path) is list and 1 <= len(path) <= 6, '取样行程至多六段')
        for row in path:
            pad, dest, land, arrival, cold = connection(scene, site, t, start, row, 3)
            k, d, plate = row
            require(integer(plate) and plate in (1, 2), '须指定蓄冷板 1 或 2')
            require(dest not in visited and (dest != 6 or len(visited) == 4), '重复到库或未完成取样')
            if site in (2, 3):
                allowed = [pair for pair in allowed if k == pair[site-2]]
                require(allowed, '不符合能保障最早预计时刻的同一份合同')
            visited[site] = t
            if dest in (4, 5):
                lo, hi = INTERVALS[dest-4]
                require(dest-2 in visited and lo <= arrival-visited[dest-2] <= hi, '送检先后或间隔不符')
            require(walk(scene['layers'][site-1]['floor'], bay)[pad]+2 <= d-t, '搬运和装车时间不足')
            left[plate-1] -= d-t
            require(left[plate-1] >= 0, '指定蓄冷板余量不足')
            left[2-plate] = min(PACKS[2-plate], left[2-plate]+cold)
            t, site, bay = arrival, dest, land
            done += 1
        require(not site and len(visited) == 6, '行程未抵达终点')
        actual = (-count,)
    except Violation as error:
        errors.append(str(error))
    return finish(main, ev, target, actual, done/6, errors, 'coverage', count,
                  stages=[done], coverage=count, forecast=start)


def _crew(layer, parking, order, bay, pad, budget, impaired, stop):
    from .fault import TRUCKS
    require(type(order) is str and len(order) == 2 and order[0] != order[1]
            and all(name in TRUCKS for name in order), '须派两辆不同的搬运车')
    require(stop not in order, '检修中的搬运车不能出勤')
    empty = []
    for name, target in zip(order, (pad, bay)):
        position, remaining = parking[name]
        require(remaining > 0, '搬运车出勤超过两次')
        slow = name == impaired
        floor = layer['floor'].replace('~', '!') if slow else layer['floor']
        empty.append(4*slow+walk(floor, position)[bay])
        if target == pad:
            drive = walk(floor, bay)[pad]
        parking[name] = target, remaining-1
    require(max(empty)+drive <= budget, '搬运车赶不上预订班车')


def _case(scene, port, path, orders, truck):
    from .fault import TRUCKS
    layers = scene['layers']
    t = start = release(31, port)
    site, bay = 1, layers[0]['bays'][PORTS.index(port)]
    parking = {letter: (p, 2) for letter, p in zip(TRUCKS, layers[2]['machines'])}
    labs, seals = set(), set()
    done = 0
    try:
        for row in path:
            pad, dest, land, arrival, tag = connection(scene, site, t, start, row, 2)
            budget = row[1]-t-2
            if site == 3:
                j = len(labs)
                _crew(layers[2], parking, orders[j], bay, pad, budget,
                      truck if j == 1 else '', truck if j == 2 else '_')
                if dest == 7:
                    require(labs == {4, 5, 6}, '联检未完成')
                else:
                    require(dest not in labs and tag not in seals, '重复送检或封签已用')
                    labs.add(dest)
                    seals.add(tag)
            else:
                require(walk(layers[site-1]['floor'], bay)[pad] <= budget, '搬运和装车时间不足')
            t, site, bay = arrival, dest, land
            done += 1
        require(not site, '尚未到达终点')
        return done, t-start, None
    except Violation as error:
        return done, None, str(error)


def grade_fault(scene, port, ev, main, target):
    from .fault import REPORTS, TRUCKS
    stem, tails, dispatch = (ev.get(k) for k in ('trips', 'contracts', 'dispatch'))
    if type(stem) is not list or not 1 <= len(stem) <= 4:
        return fail(main, '共同前段须有四段班车')
    stages, errors, times, used = [], [], [], set()
    if (type(tails) is not list or not 1 <= len(tails) <= 2
            or any(type(x) is not list or len(x) > 6 for x in tails)):
        errors.append('须有一至两套后续班车，每套六段')
        tails = []
    if len(tails) == 2 and tails[0] == tails[1]:
        errors.append('不能重复预订同一套班车')
        tails = []
    if type(dispatch) is not dict or not dispatch.keys() <= {'first', 'reports'}:
        errors.append('派车记录字段错误')
        dispatch = {}
    first, reports = dispatch.get('first'), dispatch.get('reports')
    if type(reports) is not list or len(reports) > 6:
        errors.append('须按六种预警提交派车记录')
        reports = []
    # 缺一份预警仍能执行已交的共同前段。缺字与写错在同一次派车时停止。
    for i, pair in enumerate(REPORTS):
        entry = reports[i] if i < len(reports) else None
        valid = (type(entry) is list and len(entry) == 2 and integer(entry[0])
                 and 1 <= entry[0] <= len(tails) and type(entry[1]) is str and len(entry[1]) <= 10)
        if valid:
            choice, word = entry
            used.add(choice)
            path = stem+tails[choice-1] if len(stem) == 4 else stem
        else:
            errors.append(f'第 {i+1} 种预警的派车记录有误')
            word, path = '', stem
        for j, truck in enumerate(pair):
            rest = word[2+4*j:6+4*j]
            orders = [first, word[:2], rest[:2], rest[2:]]
            done, elapsed, error = _case(scene, port, path, orders, TRUCKS[truck])
            stages.append(done)
            if error:
                errors.append(f'第 {i+1} 种预警，{TRUCKS[truck]} 故障，完成 {done} 段后{error}')
            else:
                times.append(elapsed)
    if len(used) != len(tails):
        errors.append('只能提交实际采用的班次组合')
    actual = None if errors else (max(times), sum(times)//2)
    return finish(main, ev, target, actual, sum(stages)/120, errors, 'times',
                  list(actual) if actual else None, stages=stages, outcomes=len(times))


def _exchange(layer, jobs, participants, tanks, record):
    from .resources import SUPPLY, TANK
    require(type(record) is list and len(record) == 4 and symbol(record[0], 'XY')
            and all(integer(x) for x in record[1:]), '两箱补冷记录须含设备、时刻与两笔分配量')
    machine, s, *given = record
    index = 'XY'.index(machine)
    require((s-5*index) % 10 <= 2, '补冷启动时刻不符')
    pad = layer['machines'][2+index]
    pool = SUPPLY[index]
    for j in participants:
        t, d, bay, gate = jobs[j]
        require(t+walk(layer['floor'], bay)[pad] <= s and
                s+2+walk(layer['floor'], pad)[gate]+3 <= d, '无法在同一台设备按时会合并赶上装车')
        before = tanks[j]-(s-t)
        require(before >= 0, '会合前冷量不足')
        pool += before
    require(all(0 <= v <= TANK for v in given) and sum(given) <= pool, '分配超过箱容量或可用总量')
    for j, q in zip(participants, given):
        tanks[j] = q-(jobs[j][1]-s-2)
        require(tanks[j] >= 0, '补冷后冷量不足')


def grade_relay(scene, port, ev, main, target):
    from .resources import INITIAL
    proof = ev.get('trips')
    if type(proof) is not dict or not proof.keys() <= {'routes', 'order', 'cooling'}:
        return fail(main, '联运行程字段错误')
    paths, order, cooling = (proof.get(k) for k in ('routes', 'order', 'cooling'))
    if (type(paths) is not list or len(paths) != 3 or
            any(type(seq) is not list or len(seq) > 8 for seq in paths)):
        return fail(main, '须有甲乙丙三箱的行程，每箱至多八段')
    layers = scene['layers']
    starts = [release(32, p) for p in (port, 'S', 'T')]
    clocks = starts.copy()
    bays = [layers[0]['bays'][i] for i in (PORTS.index(port), 8, 9)]
    sites, tanks, pos = [1]*3, [INITIAL]*3, [0]*3
    errors, done, meetings, actual = [], 0, 0, None
    try:
        for site, layer in enumerate(layers, 1):
            if site == 3:
                require(numbers(order, 3) and set(order) == {1, 2, 3}, '补冷顺序须将三个箱号各列一次')
                require(type(cooling) is list and len(cooling) <= 2, '须交两次补冷记录')
            order_index = 0 if site == 3 else 1
            participants = [j-1 for j in order[order_index:order_index+2]] if site in (3, 6) else []
            booked, cranes, jobs = set(), {}, {}
            for j in range(3):
                if sites[j] != site:
                    continue
                require(pos[j] < len(paths[j]), '行程提前结束')
                row = paths[j][pos[j]]
                limit = window(32, site) if j in participants or site not in (3, 6) else window(32, 1)
                pad, dest, land, arrival, closure = connection(scene, site, clocks[j], starts[j], row, 3,
                                                               max_wait=limit)
                k, d, crane = row
                t, bay = clocks[j], bays[j]
                require(closure != PORTS.index(port)+1, '该班车本轮停运')
                require((k, d) not in booked, '同一班车只能装一箱')
                booked.add((k, d))
                require(symbol(crane, 'PQ'), '吊机编号错误')
                base = layer['machines']['PQ'.index(crane)]
                travel = (walk(layer['floor'], base)[pad]+3)//4
                lo, hi = d-3-travel, d+travel
                require(t <= lo, '吊机来不及到车位')
                require(all(hi <= a or b <= lo for a, b in cranes.get(crane, [])), '同库吊机冲突')
                cranes.setdefault(crane, []).append((lo, hi))
                jobs[j] = t, d, bay, pad
                if j not in participants:
                    require(t+walk(layer['floor'], bay)[pad]+3 <= d, '搬运或装车时间不足')
                    tanks[j] -= d-t
                    require(tanks[j] >= 0, '途中冷量不足')
                clocks[j], sites[j], bays[j] = arrival, dest, land
                pos[j] += 1
                require(dest or pos[j] == len(paths[j]), '终点后仍有多余行程')
            require(jobs, '三箱都没有到访该库')
            if participants:
                require(all(j in jobs for j in participants), '补冷参与者未到齐')
                require(order_index < len(cooling), '缺少共同补冷记录')
                _exchange(layer, jobs, participants, tanks, cooling[order_index])
                meetings += 1
            done = site
        require(not any(sites), '还有货箱未送到终点')
        actual = (sum(pos)-3, max(clocks), sum(clocks)-sum(starts))
    except Violation as error:
        errors.append(f'图 {site} {error}')
    return finish(main, ev, target, actual, done/8, errors, 'arrivals', clocks,
                  stages=[done]*3, meetings=meetings)
