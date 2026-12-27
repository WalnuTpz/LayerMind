from functools import lru_cache
import json
from .coverage import readable, settings
from .model import ZONES


def attendance(scene):
    return _attendance(json.dumps(scene["layers"], sort_keys=True))


@lru_cache(32)
def _attendance(key):
    floor, w, m, f = json.loads(key)
    fixed = w["panels"] + f["panels"]
    heights = floor["heights"]
    table = [0]*len(settings(len(m["panels"])))
    for j, (x, y) in enumerate(floor["seats"]):
        eye = (x, y, heights[j//4 % len(heights)])
        result = readable(eye, floor["goals"], fixed, m["panels"])
        for i, yes in enumerate(result):
            table[i] = (table[i] << 1) | yes
    return tuple(table)


def seats_of(mask, total):
    block = total//4
    return {z: [i+1 for i in range(j*block, (j+1)*block) if mask & (1 << (total-i-1))]
            for j, z in enumerate(ZONES)}
