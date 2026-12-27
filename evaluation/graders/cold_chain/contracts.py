from collections import defaultdict
from functools import lru_cache
import json
from .model import LIMIT, tables


LAST = 239

PACKS = (13, 16)

INTERVALS = ((19, 64), (20, 67))

DWELL = 12


def packs(states, dwell, recovery, greedy=False):
    """同一停留只能用一块板。并列余量允许选任一块。"""
    after = set()
    for a, b in states:
        if a >= dwell and (not greedy or a >= b):
            after.add((a-dwell, min(PACKS[1], b+recovery)))
        if b >= dwell and (not greedy or b >= a):
            after.add((min(PACKS[0], a+recovery), b-dwell))
    return frozenset(after)


def _allowance(tail, greedy=False, unlimited=False, alternating=False):
    """给定后五段，能承受的最大首库停留时间。每段保留未使用板可回冷的余量。"""
    if unlimited:
        return (DWELL,)
    if alternating:
        # 允许每次实际放行后再选择先用哪一块，但后续必须交替。
        limits = []
        for first in (0, 1):
            required = [0, 0]
            for j in range(len(tail)-1, -1, -1):
                _, _, minutes, cold = tail[j]
                active = (first+j+1)%2
                required[active] += minutes
                required[1-active] = max(0, required[1-active]-cold)
                if required[active] > PACKS[active]:
                    break
            else:
                limits.append(min(DWELL, PACKS[first]-required[first]))
        return (max(limits),) if limits else ()
    if greedy:
        support = []
        for dwell in range(3, DWELL+1):
            states = {(PACKS[0], PACKS[1]-dwell)}
            for _, _, minutes, cold in tail:
                states = packs(states, minutes, cold, True)
                if not states:
                    break
            if states:
                support.append(dwell)
        return support
    need = {(0, 0)}
    for _, _, minutes, cold in reversed(tail):
        before = set()
        for x, y in need:
            if x+minutes <= PACKS[0]:
                before.add((x+minutes, max(0, y-cold)))
            if y+minutes <= PACKS[1]:
                before.add((max(0, x-cold), y+minutes))
        if not before:
            return ()
        need = before
    return (min(DWELL, max(max(PACKS[0]-a, PACKS[1]-b) for a, b in need)),)


def _runs(scene, *, untimed=False):
    """先枚举首班的绝对发车时刻，同车后续运行与起运口、首库等待时间无关。"""
    choices = tables(scene)

    def visit(site, bay, clock, seen, clocks, key, tail):
        if site in (2, 3):
            clocks = (*clocks[:site-2], clock, *clocks[site-1:])
        if site in (4, 5):
            sample = clocks[site-4]
            lo, hi = INTERVALS[site-4]
            if not sample or not untimed and not lo <= clock-sample <= hi:
                return
        seen |= 1 << site
        for w, k, pad, to, land, period, phase, ride, cold in choices[site-1][bay]:
            if w+2 > DWELL:
                break
            if seen & (1 << to) or to == 6 and seen & 60 != 60:
                continue
            ready = clock+w+2
            d = ready+(phase-ready) % period
            if d-clock > DWELL:
                continue
            new = tail + ((k, d, d-clock, cold),)
            if to:
                fixed = key
                if site == 2:
                    fixed = k, key[1]
                if site == 3:
                    fixed = key[0], k
                yield from visit(to, land, d+ride, seen, clocks, fixed, new)
            else:
                yield key, new, d+ride

    first = scene['layers'][0]
    for k, (pad, dest, bay, period, phase, ride, _) in enumerate(first['lines'], 1):
        walks = [next(row[0] for row in choices[0][b] if row[1] == k) for b in first['bays']]
        if min(walks)+2 > DWELL:
            continue
        for d in range(phase, LAST+DWELL+1, period):
            for key, tail, end in visit(dest, bay, d+ride, 0, (0, 0), (0, 0), ()):
                if end-d+3 <= LIMIT[30]:
                    yield k, d, walks, key, tail, end


@lru_cache(48)
def _catalog(serialized, greedy, unlimited, untimed, alternating):
    scene = json.loads(serialized)
    masks = defaultdict(lambda: [0]*8)
    for k, d, walks, key, tail, end in _runs(scene, untimed=untimed):
        for allowance in _allowance(tail, greedy, unlimited, alternating):
            lo = max(0, d-allowance, end-LIMIT[30])
            for i, w in enumerate(walks):
                hi = min(LAST, d-w-2, d-allowance if greedy else LAST)
                if lo <= hi:
                    masks[key][i] |= (1 << (hi+1)) - (1 << lo)
    return {k: tuple(row) for k, row in masks.items()}


def catalog(scene, greedy=False, unlimited=False, untimed=False, alternating=False):
    return _catalog(json.dumps(scene, sort_keys=True), greedy, unlimited, untimed, alternating)


def guaranteed(mask):
    # 第 i 位表示预计时刻 i+2，要求实际的 i..i+4 全部成功。
    return mask & (mask >> 1) & (mask >> 2) & (mask >> 3) & (mask >> 4)
