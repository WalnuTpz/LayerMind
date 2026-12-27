from .model import SIZE


N = SIZE[7]

M = N*N

BEND = 2

SHAFT = 2


def span(u, v):
    if u < M or v < M:
        return None
    a, b = u % M, v % M
    return (a, b) if a < b else (b, a)
