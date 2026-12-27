PERIOD = 120

SLOTS = {33: 12, 34: 15, 35: 20, 36: 24}

PARTS = {
    33: ("front", "liner", "lead", "shaft"),
    34: ("front", "liner", "feed", "drive", "shaft"),
    35: ("front", "liner", "feed", "drive", "sleeve", "shaft"),
    36: ("front", "rear", "liner", "feed", "drive", "trim", "shaft", "spacer"),
}


def parts_of(scene):
    """接好同一控制器上的两条曲线，保留分图前的物理层和顺序。"""
    p = dict(zip(PARTS[scene["item"]], scene["layers"], strict=True))
    if isinstance(p.get("feed"), dict):
        feed, drive = p["feed"], p["drive"]
        p.update(feed=feed["points"], drive=drive["points"], count=SLOTS[scene["item"]],
                 sleeve={"lift": feed["lift"], "ring": drive["ring"]})
    if "shift" in p["shaft"]:
        turn = p["feed"][0][1]
        p.update(turn=turn, feed=[[t, y-turn] for t, y in p["feed"]])
    return p


def phase(part):
    # 两个视图分别从正反面观测，反面读数增大时实际方位递减。
    face, back = part["face"], part["back"]
    key, = [k for k in range(PERIOD)
            if sorted((k - b) % PERIOD for b in back) == face]
    return key
