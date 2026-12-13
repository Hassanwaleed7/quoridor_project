import math
import random
from collections import Counter
import time

from . import pathfinding
from .game import H, V, SIZE, GOAL_ROWS, Quoridor
from .heuristics import Heuristic, WIN_SCORE, make_heuristic


class SearchTimeout(Exception):
    pass


class SearchStats:

    def __init__(self):
        self.nodes = 0
        self.cutoffs = 0
        self.depth = 0
        self.seconds = 0.0
        self.value = 0.0

    def as_dict(self):
        return dict(nodes=self.nodes, cutoffs=self.cutoffs, depth=self.depth,
                    seconds=round(self.seconds, 3), value=self.value)


def candidate_walls(game, target_player):
    goal = GOAL_ROWS[target_player]
    path = pathfinding.bfs_path(game, game.pawns[target_player], goal)
    slots, seen = [], set()
    if not path:
        return slots
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        if r1 != r2:
            r = min(r1, r2)
            options = ((H, r, c1 - 1), (H, r, c1))
        else:
            c = min(c1, c2)
            options = ((V, r1 - 1, c), (V, r1, c))
        for o, r, c in options:
            if (o, r, c) in seen or not (0 <= r < SIZE - 1 and 0 <= c < SIZE - 1):
                continue
            seen.add((o, r, c))
            if game._static_wall_error(o, r, c) is None:
                slots.append((o, r, c))
    return slots


def ordered_moves(game, use_walls=True, all_walls=False):
    p = game.turn
    goal = GOAL_ROWS[p]
    path = pathfinding.bfs_path(game, game.pawns[p], goal)
    on_path = set(path[1:2]) if path else set()
    pawn = sorted(game.pawn_moves(p),
                  key=lambda cell: (cell not in on_path, abs(cell[0] - goal)))
    for r, c in pawn:
        yield ("M", r, c)
    if use_walls and game.walls_left[p] > 0:
        slots = game.all_wall_slots() if all_walls else candidate_walls(game, 1 - p)
        for o, r, c in slots:
            if game.can_place_wall(o, r, c, p):
                yield ("W", o, r, c)


class Agent:
    name = "agent"

    def choose_move(self, game):
        raise NotImplementedError


class RandomAgent(Agent):
    name = "Random"

    def __init__(self, seed=None, wall_prob=0.3):
        self.rng = random.Random(seed)
        self.wall_prob = wall_prob
        self.stats = SearchStats()

    def choose_move(self, game):
        pawn = [("M", r, c) for r, c in game.pawn_moves()]
        if game.walls_left[game.turn] > 0 and self.rng.random() < self.wall_prob:
            slots = game.all_wall_slots()
            self.rng.shuffle(slots)
            for o, r, c in slots:
                if game.can_place_wall(o, r, c):
                    return ("W", o, r, c)
        return self.rng.choice(pawn)


class GreedyPathAgent(Agent):
    name = "ShortestPath"

    def __init__(self):
        self.stats = SearchStats()

    def choose_move(self, game):
        p = game.turn
        path = pathfinding.bfs_path(game, game.pawns[p], GOAL_ROWS[p])
        target = path[1] if path and len(path) > 1 else None
        dests = game.pawn_moves()
        if target in dests:
            return ("M", *target)
        best = min(dests, key=lambda cell: pathfinding.bfs_distance(game, cell, GOAL_ROWS[p]) or 99)
        return ("M", *best)


REPETITION_PENALTY = 0.5


def seen_positions(game):
    g = Quoridor(game.first_player)
    seen = Counter([g.position_key()])
    for move in game.moves_played:
        g.apply(move)
        seen[g.position_key()] += 1
    return seen


class MinimaxAgent(Agent):

    def __init__(self, depth=3, heuristic=None, use_walls=True, time_limit=None, iterative=False,
                 all_walls=False, random_order=False, pruning=True):
        self.random_order = random_order
        self._rng = random.Random(0)
        self.depth = depth
        self.all_walls = all_walls
        self.heuristic = heuristic or Heuristic()
        self.use_walls = use_walls
        self.time_limit = time_limit
        self.iterative = iterative
        self.pruning = pruning
        self.stats = SearchStats()
        self._deadline = None
        hname = getattr(self.heuristic, "name", "H")
        base = "Minimax+AlphaBeta" if pruning else "Minimax"
        self.name = f"{base}({hname}, d={depth})"

    def choose_move(self, game):
        g = game.copy()
        me = g.turn
        self.stats = SearchStats()
        self._seen = seen_positions(g)
        start = time.perf_counter()
        self._deadline = start + self.time_limit if self.time_limit else None
        best_move, best_value = None, -math.inf
        try:
            for depth in self._depth_schedule():
                move, value = self._root_search(g, me, depth)
                best_move, best_value = move, value
                self.stats.depth = depth
                if abs(value) >= WIN_SCORE:
                    break
        except SearchTimeout:
            pass
        self.stats.seconds = time.perf_counter() - start
        self.stats.value = best_value
        if best_move is None:
            best_move = next(ordered_moves(g, self.use_walls))
        return best_move

    def _depth_schedule(self):
        return range(1, self.depth + 1) if self.iterative else [self.depth]

    def _moves(self, g):
        moves = ordered_moves(g, self.use_walls, self.all_walls)
        if self.random_order:
            moves = list(moves)
            self._rng.shuffle(moves)
        return moves

    def _root_search(self, g, me, depth):
        best_move, best_value = None, -math.inf
        alpha, beta = -math.inf, math.inf
        for move in self._moves(g):
            g.apply(move)
            penalty = REPETITION_PENALTY * self._seen.get(g.position_key(), 0)
            value = self._search(g, depth - 1, alpha + penalty, beta, me) - penalty
            g.undo()
            if value > best_value or best_move is None:
                best_value, best_move = value, move
            if self.pruning:
                alpha = max(alpha, best_value)
        return best_move, best_value

    def _tick(self):
        self.stats.nodes += 1
        if self._deadline and (self.stats.nodes & 31) == 0 and time.perf_counter() > self._deadline:
            raise SearchTimeout()

    def _search(self, g, depth, alpha, beta, me):
        self._tick()
        if depth == 0 or g.winner() is not None:
            return self.heuristic(g, me, depth)
        maximizing = (g.turn == me)
        best = -math.inf if maximizing else math.inf
        for move in self._moves(g):
            g.apply(move)
            value = self._search(g, depth - 1, alpha, beta, me)
            g.undo()
            if maximizing:
                best = max(best, value)
                alpha = max(alpha, best)
            else:
                best = min(best, value)
                beta = min(beta, best)
            if self.pruning and alpha >= beta:
                self.stats.cutoffs += 1
                break
        return best if best not in (math.inf, -math.inf) else self.heuristic(g, me, depth)


def make_agent(level="Medium", heuristic="H2", pruning=True):
    """Build the AI player.

    level      Easy / Medium / Hard  -> search depth 1 / 2 / 4 (Hard has a 6 s time limit)
    heuristic  "H1" (path difference) or "H2" (path + tempo + race + walls)
    pruning    True = Minimax + Alpha-Beta, False = plain Minimax (same decision, more nodes)
    """
    depth, limit = {"Easy": (1, None), "Medium": (2, None), "Hard": (4, 6.0)}[level]
    return MinimaxAgent(depth=depth, heuristic=make_heuristic(heuristic), time_limit=limit,
                        iterative=True, pruning=pruning)
