from dataclasses import dataclass


@dataclass(frozen=True)
class Yard:
    width: int
    height: int
    stages: int
    delays: int
    laps: tuple[int, int]
    folds: tuple[int, int]
    bridges: int

YARDS = {
    25: Yard(4, 3, 1, 16, (3, 4), (0, 0), 0),
    26: Yard(6, 5, 2, 42, (3, 4), (3, 3), 10),
    27: Yard(8, 6, 3, 48, (6, 6), (4, 4), 16),
    28: Yard(9, 7, 5, 72, (6, 5), (4, 5), 54),
}

LANES = 6


def grid(item, turn):
    y = YARDS[item]
    return (y.height, y.width) if turn % 2 else (y.width, y.height)


def world(item, turn, col, row):
    """纸面格点（1 起）逆转回厂区东、南坐标。"""
    y = YARDS[item]
    return ((col, row), (row, y.height + 1 - col),
            (y.width + 1 - col, y.height + 1 - row),
            (y.width + 1 - row, col))[turn]


def strands(item, route):
    """依线路顺序，每个停靠记录纸面列、排、排内分线。"""
    w, h = grid(item, route["turn"])
    right = route["right"]
    for row in range(1, h + 1):
        count = 2 if row in route["folds"] else 1
        for branch in range(count):
            for i in range(w):
                yield (i + 1 if right else w - i, row, branch)
            right = not right
