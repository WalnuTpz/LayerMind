N = 16

END = {37: 12, 38: 16, 39: 22, 40: 20}

COST = dict(F=3, B=4, R=2, L=2, U=5, D=5, X=7, Y=7, P=1, C=4, H=2, E=1, W=1)


def fields(scene):
    layers = {}
    for layer in scene["layers"]:
        layers.update(layer)
    return layers
