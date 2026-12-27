def valid_release(moves):
    return (len(moves) == 12 and all(type(m) is int and m in (0, 1, 2) for m in moves)
            and moves[:3].count(2) == 1 and 2 not in moves[3:])
