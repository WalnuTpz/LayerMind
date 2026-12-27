from .geometry import cone, subtract


UNIT = [[(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]]


def _shadows(mid, screen, panels, rotated):
    # 横坐标改用厘米，纵深仍用格。两眼分别偏移 3 厘米。
    x, y, z = mid
    left, right, v, bottom, top = screen
    width, height = 50*(right-left), top-bottom
    for panel in panels:
        scaled = [(50*u, d, low, high) for u, d, low, high in panel]
        for offset in (-3, 3):
            planes = cone((50*x+offset, y, z), v, scaled)
            if planes[0][2]*planes[1][0] == planes[1][2]*planes[0][0]:
                continue  # 正好侧对眼点，阴影只有一条线，面积为零。
            if planes[0][0]*50*right + planes[0][2] <= 0 or planes[1][0]*50*left + planes[1][2] <= 0:
                continue
            if rotated == 2:
                # R 在屏幕上对应 (1-b, a)。
                clip = [(b*height, -a*width, c + a*50*right + b*bottom) for a, b, c in planes]
            elif rotated:
                # Q 的横向随原稿纵坐标增大，竖向随原稿横坐标减小。
                clip = [(-b*height, a*width, c + a*50*left + b*top) for a, b, c in planes]
            else:
                clip = [(a*width, b*height, c + a*50*left + b*bottom) for a, b, c in planes]
            if all(max(a, 0)+max(b, 0)+c > 0 for a, b, c in clip):
                yield clip


def _clear(pieces, shadows):
    for mask in shadows:
        pieces = subtract(pieces, mask)
    return pieces
