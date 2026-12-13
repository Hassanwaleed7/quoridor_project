from . import pathfinding

WIN_SCORE = 10_000

DEFAULT_WEIGHTS = {"path": 1.0, "tempo": 0.4, "race": 1.5, "walls": 0.35, "flex": 0.0, "urgency": 0.0}
H2_WEIGHTS = {"flex": 0.5, "urgency": 1.0}


def race_leader(game, d_me, d_opp, me):
    if game.turn == me:
        my_ply, opp_ply = 2 * d_me - 1, 2 * d_opp
    else:
        my_ply, opp_ply = 2 * d_me, 2 * d_opp - 1
    return 1 if my_ply < opp_ply else -1


def _terminal(game, me, depth_left):
    win = game.winner()
    if win is None:
        return None
    return (WIN_SCORE + depth_left) if win == me else -(WIN_SCORE + depth_left)


class Heuristic:
    name = "weighted"

    def __init__(self, **weights):
        self.w = dict(DEFAULT_WEIGHTS)
        unknown = set(weights) - set(self.w)
        if unknown:
            raise TypeError(f"unknown weight(s): {sorted(unknown)}")
        self.w.update(weights)
        self.calls = 0

    def __call__(self, game, me, depth_left=0):
        self.calls += 1
        opp = 1 - me
        end = _terminal(game, me, depth_left)
        if end is not None:
            return end
        w = self.w
        if w["flex"] or w["urgency"]:
            maps = [pathfinding.distance_map(game, 0 if p == 0 else 8) for p in (me, opp)]
            d_me, d_opp = maps[0][game.pawns[me]], maps[1][game.pawns[opp]]
        else:
            maps = None
            d_me = pathfinding.shortest_distance(game, me)
            d_opp = pathfinding.shortest_distance(game, opp)
        urgency = 1 + w["urgency"] / max(1, min(d_me, d_opp))
        score = w["path"] * urgency * (d_opp - d_me)
        if maps and w["flex"]:
            score += w["flex"] * (self._flex(game, maps[0], me) - self._flex(game, maps[1], opp))
        score += w["tempo"] * (1 if game.turn == me else -1)
        score += w["race"] * race_leader(game, d_me, d_opp, me)
        score += w["walls"] * (game.walls_left[me] - game.walls_left[opp])
        return score


    @staticmethod
    def _flex(game, dist, player):
        r, c = game.pawns[player]
        d = dist[(r, c)]
        return sum(1 for n in pathfinding._neighbours(game.blocked, r, c) if dist.get(n, 1 << 20) == d - 1)


class H1(Heuristic):
    name = "H1"
    label = "H1 - path difference"

    def __init__(self):
        super().__init__(tempo=0.0, race=0.0, walls=0.0)

    def __call__(self, game, me, depth_left=0):
        self.calls += 1
        end = _terminal(game, me, depth_left)
        if end is not None:
            return end
        return (pathfinding.shortest_distance(game, 1 - me)
                - pathfinding.shortest_distance(game, me))


class H2(Heuristic):
    name = "H2"
    label = "H2 - urgency*path + tempo + race + walls + flexibility"

    def __init__(self, **weights):
        super().__init__(**{**H2_WEIGHTS, **weights})


HEURISTICS = {"H1": H1, "H2": H2}
DEFAULT_HEURISTIC = "H2"


def make_heuristic(name=DEFAULT_HEURISTIC, **kw):
    try:
        return HEURISTICS[name.upper()](**kw)
    except KeyError:
        raise ValueError(f"unknown heuristic {name!r}; choose one of {sorted(HEURISTICS)}") from None
