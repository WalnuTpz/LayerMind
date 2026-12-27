from functools import lru_cache
import json
from .model import ZONES
from .relay import Schedule, rectangles


def views_from(floor):
    size = len(floor["seats"])//4
    for j, (x, y) in enumerate(floor["seats"]):
        yield ZONES[j//size], j+1, (x, y, floor["heights"][(j % size)//4])


@lru_cache(12)
def _schedules(key):
    floor, w, l = json.loads(key)
    panels = w["panels"]+l["panels"]
    by_zone = {z: {} for z in ZONES}
    for z, seat, eye in views_from(floor):
        by_zone[z][seat] = rectangles(eye, floor["goals"], panels)
    return {z: Schedule(rows) for z, rows in by_zone.items()}


def schedules(scene):
    return _schedules(json.dumps(scene["layers"], sort_keys=True))
