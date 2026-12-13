from collections import deque

from . import pathfinding

SIZE = 9
WALLS_PER_PLAYER = 10
H, V = "H", "V"
DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))

START_POSITIONS = ((8, 4), (0, 4))
GOAL_ROWS = (0, 8)


class IllegalMove(Exception):
    pass


class Quoridor:

    def __init__(self, first_player=0):
        self.pawns = [START_POSITIONS[0], START_POSITIONS[1]]
        self.walls_left = [WALLS_PER_PLAYER, WALLS_PER_PLAYER]
        self.walls = {}
        self.blocked = set()
        self.turn = first_player
        self.first_player = first_player
        self._history = []
        self.moves_played = []

    def copy(self):
        g = Quoridor(self.first_player)
        g.pawns = list(self.pawns)
        g.walls_left = list(self.walls_left)
        g.walls = dict(self.walls)
        g.blocked = set(self.blocked)
        g.turn = self.turn
        g._history = list(self._history)
        g.moves_played = list(self.moves_played)
        return g

    def position_key(self):
        return (tuple(self.pawns), frozenset(self.walls), self.turn)

    def opponent(self, player=None):
        return 1 - (self.turn if player is None else player)

    def winner(self):
        if self.pawns[0][0] == GOAL_ROWS[0]:
            return 0
        if self.pawns[1][0] == GOAL_ROWS[1]:
            return 1
        return None

    def open_edge(self, r, c, nr, nc):
        return 0 <= nr < SIZE and 0 <= nc < SIZE and (r, c, nr, nc) not in self.blocked

    def pawn_moves(self, player=None):
        p = self.turn if player is None else player
        r, c = self.pawns[p]
        orow, ocol = self.pawns[1 - p]
        dests = []
        for dr, dc in DIRS:
            nr, nc = r + dr, c + dc
            if not self.open_edge(r, c, nr, nc):
                continue
            if (nr, nc) != (orow, ocol):
                dests.append((nr, nc))
                continue
            jr, jc = nr + dr, nc + dc
            if self.open_edge(nr, nc, jr, jc):
                dests.append((jr, jc))
            else:
                sides = ((0, -1), (0, 1)) if dr != 0 else ((-1, 0), (1, 0))
                for sr, sc in sides:
                    tr, tc = nr + sr, nc + sc
                    if self.open_edge(nr, nc, tr, tc):
                        dests.append((tr, tc))
        return dests

    def wall_error(self, o, r, c, player=None):
        p = self.turn if player is None else player
        if self.walls_left[p] <= 0:
            return "no walls left"
        reason = self._static_wall_error(o, r, c)
        if reason:
            return reason
        self._add_wall(o, r, c, p)
        try:
            ok = (pathfinding.bfs_distance(self, self.pawns[0], GOAL_ROWS[0]) is not None and
                  pathfinding.bfs_distance(self, self.pawns[1], GOAL_ROWS[1]) is not None)
        finally:
            self._remove_wall(o, r, c)
        return None if ok else "illegal: wall would completely block a pawn's path (no-trapping rule)"

    def _static_wall_error(self, o, r, c):
        if o not in (H, V) or not (0 <= r < SIZE - 1 and 0 <= c < SIZE - 1):
            return "wall is outside the board"
        w = self.walls
        if (o, r, c) in w:
            return "a wall is already there"
        if (V if o == H else H, r, c) in w:
            return "walls cannot cross each other"
        if o == H and ((H, r, c - 1) in w or (H, r, c + 1) in w):
            return "walls cannot overlap"
        if o == V and ((V, r - 1, c) in w or (V, r + 1, c) in w):
            return "walls cannot overlap"
        return None

    def can_place_wall(self, o, r, c, player=None):
        return self.wall_error(o, r, c, player) is None

    def _wall_edges(self, o, r, c):
        if o == H:
            return [(r, c, r + 1, c), (r + 1, c, r, c), (r, c + 1, r + 1, c + 1), (r + 1, c + 1, r, c + 1)]
        return [(r, c, r, c + 1), (r, c + 1, r, c), (r + 1, c, r + 1, c + 1), (r + 1, c + 1, r + 1, c)]

    def _add_wall(self, o, r, c, owner):
        self.walls[(o, r, c)] = owner
        self.blocked.update(self._wall_edges(o, r, c))

    def _remove_wall(self, o, r, c):
        del self.walls[(o, r, c)]
        self.blocked.difference_update(self._wall_edges(o, r, c))

    def all_wall_slots(self):
        return [(o, r, c) for o in (H, V) for r in range(SIZE - 1) for c in range(SIZE - 1)]

    def legal_moves(self, player=None):
        p = self.turn if player is None else player
        moves = [("M", r, c) for r, c in self.pawn_moves(p)]
        if self.walls_left[p] > 0:
            moves += [("W", o, r, c) for o, r, c in self.all_wall_slots()
                      if self.can_place_wall(o, r, c, p)]
        return moves

    def is_legal(self, move):
        if move[0] == "M":
            return (move[1], move[2]) in self.pawn_moves()
        return self.can_place_wall(move[1], move[2], move[3])

    def apply(self, move):
        p = self.turn
        if move[0] == "M":
            self._history.append((move, self.pawns[p]))
            self.pawns[p] = (move[1], move[2])
        else:
            _, o, r, c = move
            self._add_wall(o, r, c, p)
            self.walls_left[p] -= 1
            self._history.append((move, None))
        self.turn = 1 - p

    def undo(self):
        move, prev = self._history.pop()
        self.turn = 1 - self.turn
        p = self.turn
        if move[0] == "M":
            self.pawns[p] = prev
        else:
            _, o, r, c = move
            self._remove_wall(o, r, c)
            self.walls_left[p] += 1

    def play(self, move):
        if self.winner() is not None:
            raise IllegalMove("the game is already over")
        if move[0] == "M":
            if (move[1], move[2]) not in self.pawn_moves():
                raise IllegalMove("illegal pawn move")
        else:
            reason = self.wall_error(move[1], move[2], move[3])
            if reason:
                raise IllegalMove(reason)
        self.apply(move)
        self.moves_played.append(move)

    def undo_played(self):
        self.undo()
        self.moves_played.pop()

    def to_dict(self):
        return {"first_player": self.first_player, "moves": [list(m) for m in self.moves_played]}

    @classmethod
    def from_dict(cls, data):
        g = cls(data.get("first_player", 0))
        for m in data["moves"]:
            g.play(tuple(m))
        return g

    def __str__(self):
        sym = {self.pawns[0]: "X", self.pawns[1]: "O"}
        lines = ["    " + "   ".join(chr(97 + c) for c in range(SIZE))]
        for r in range(SIZE):
            row = f" {SIZE - r}  "
            for c in range(SIZE):
                row += sym.get((r, c), ".")
                if c < SIZE - 1:
                    row += " | " if (r, c, r, c + 1) in self.blocked else "   "
            lines.append(row + f"  {SIZE - r}")
            if r < SIZE - 1:
                sep = "    "
                for c in range(SIZE):
                    sep += "-" if (r, c, r + 1, c) in self.blocked else " "
                    if c < SIZE - 1:
                        sep += "   "
                lines.append(sep)
        lines.append("    " + "   ".join(chr(97 + c) for c in range(SIZE)))
        lines.append(f" walls left  X(player 0): {self.walls_left[0]}   O(player 1): {self.walls_left[1]}"
                     f"   turn: {'X' if self.turn == 0 else 'O'}")
        return "\n".join(lines)


def move_to_str(move):
    if move[0] == "M":
        return f"{chr(97 + move[2])}{SIZE - move[1]}"
    _, o, r, c = move
    return f"{chr(97 + c)}{SIZE - 1 - r}{o.lower()}"


def str_to_move(text):
    t = text.strip().lower()
    if len(t) == 2 and t[0] in "abcdefghi" and t[1] in "123456789":
        return ("M", SIZE - int(t[1]), ord(t[0]) - 97)
    if len(t) == 3 and t[0] in "abcdefgh" and t[1] in "12345678" and t[2] in "hv":
        return ("W", t[2].upper(), SIZE - 1 - int(t[1]), ord(t[0]) - 97)
    raise ValueError(f"cannot read move '{text}'  (examples: e2   d3h   f5v)")
