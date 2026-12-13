import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from quoridor import pathfinding
from quoridor.ai import (MinimaxAgent, GreedyPathAgent,
                         RandomAgent, ordered_moves)
from quoridor.game import (Quoridor, IllegalMove, move_to_str, str_to_move)


def put(g, *walls, owner=0):
    for o, r, c in walls:
        g._add_wall(o, r, c, owner)


class PawnRules(unittest.TestCase):
    def test_start_position(self):
        g = Quoridor()
        self.assertEqual(g.pawns, [(8, 4), (0, 4)])
        self.assertEqual(sorted(g.pawn_moves()), [(7, 4), (8, 3), (8, 5)])
        self.assertEqual(len(g.legal_moves()), 3 + 128)

    def test_straight_jump(self):
        g = Quoridor()
        g.pawns = [(4, 4), (3, 4)]
        self.assertIn((2, 4), g.pawn_moves(0))
        self.assertNotIn((3, 4), g.pawn_moves(0))

    def test_diagonal_when_wall_behind_opponent(self):
        g = Quoridor()
        g.pawns = [(4, 4), (3, 4)]
        put(g, ("H", 2, 4))
        moves = g.pawn_moves(0)
        self.assertNotIn((2, 4), moves)
        self.assertIn((3, 3), moves)
        self.assertIn((3, 5), moves)

    def test_diagonal_at_board_edge(self):
        g = Quoridor()
        g.pawns = [(1, 4), (0, 4)]
        moves = g.pawn_moves(0)
        self.assertIn((0, 3), moves)
        self.assertIn((0, 5), moves)

    def test_wall_blocks_step(self):
        g = Quoridor()
        put(g, ("H", 7, 4))
        self.assertNotIn((7, 4), g.pawn_moves(0))


class WallRules(unittest.TestCase):
    def test_bounds_overlap_cross(self):
        g = Quoridor()
        self.assertIsNotNone(g.wall_error("H", 8, 0))
        self.assertIsNotNone(g.wall_error("V", 0, 8))
        g.play(("W", "H", 4, 4))
        g.play(("M", 1, 4))
        self.assertIsNotNone(g.wall_error("H", 4, 4))
        self.assertIsNotNone(g.wall_error("H", 4, 5))
        self.assertIsNotNone(g.wall_error("H", 4, 3))
        self.assertIsNotNone(g.wall_error("V", 4, 4))
        self.assertIsNone(g.wall_error("H", 4, 6))
        self.assertIsNone(g.wall_error("V", 4, 3))

    def test_wall_counter(self):
        g = Quoridor()
        g.walls_left[0] = 0
        self.assertEqual(g.wall_error("H", 0, 0), "no walls left")

    def test_no_trapping_rule(self):
        g = Quoridor()
        g.pawns = [(8, 4), (0, 0)]
        put(g, ("V", 0, 0))
        reason = g.wall_error("H", 1, 0, player=0)
        self.assertIn("no-trapping", reason)
        self.assertRaises(IllegalMove, g.play, ("W", "H", 1, 0))
        self.assertIsNone(g.wall_error("H", 5, 5, player=0))
        self.assertIsNone(g.wall_error("H", 1, 1, player=0))

    def test_wall_check_leaves_state_untouched(self):
        g = Quoridor()
        before = (dict(g.walls), set(g.blocked), list(g.walls_left))
        g.wall_error("H", 3, 3)
        self.assertEqual(before, (g.walls, g.blocked, g.walls_left))


class MakeUndo(unittest.TestCase):
    def test_random_playout_and_full_undo(self):
        rng = random.Random(7)
        g = Quoridor()
        snap = (list(g.pawns), dict(g.walls), set(g.blocked), list(g.walls_left), g.turn)
        for _ in range(40):
            if g.winner() is not None:
                break
            g.play(rng.choice(g.legal_moves()))
        while g.moves_played:
            g.undo_played()
        self.assertEqual(snap, (g.pawns, g.walls, g.blocked, g.walls_left, g.turn))

    def test_win_detection(self):
        g = Quoridor()
        g.pawns = [(1, 0), (0, 5)]
        g.play(("M", 0, 0))
        self.assertEqual(g.winner(), 0)
        self.assertRaises(IllegalMove, g.play, ("M", 1, 5))


class Paths(unittest.TestCase):
    def test_bfs_distance_and_path_agree_on_random_boards(self):
        rng = random.Random(3)
        for _ in range(60):
            g = Quoridor()
            for _ in range(rng.randint(0, 25)):
                if g.winner() is None:
                    g.play(rng.choice(g.legal_moves()))
            for p in (0, 1):
                goal = 0 if p == 0 else 8
                d_bfs = pathfinding.bfs_distance(g, g.pawns[p], goal)
                self.assertIsNotNone(d_bfs)
                self.assertEqual(d_bfs, len(pathfinding.bfs_path(g, g.pawns[p], goal)) - 1)

    def test_initial_distance(self):
        g = Quoridor()
        self.assertEqual(pathfinding.shortest_distance(g, 0), 8)
        self.assertEqual(pathfinding.shortest_distance(g, 1), 8)

    def test_no_path_detected(self):
        g = Quoridor()
        g.pawns = [(8, 4), (0, 0)]
        put(g, ("V", 0, 0), ("H", 0, 0))
        self.assertIsNone(pathfinding.bfs_distance(g, (0, 0), 8))
        self.assertIsNone(pathfinding.bfs_path(g, (0, 0), 8))


class Search(unittest.TestCase):
    def test_pruning_does_not_change_the_decision(self):
        rng = random.Random(11)
        for _ in range(6):
            g = Quoridor()
            for _ in range(rng.randint(2, 12)):
                g.play(rng.choice(g.legal_moves()))
            mm, ab = MinimaxAgent(2, pruning=False), MinimaxAgent(2)
            mm.choose_move(g)
            ab.choose_move(g)
            self.assertAlmostEqual(mm.stats.value, ab.stats.value)
            self.assertLessEqual(ab.stats.nodes, mm.stats.nodes)

    def test_alphabeta_prunes(self):
        g = Quoridor()
        mm, ab = MinimaxAgent(3, pruning=False), MinimaxAgent(3)
        mm.choose_move(g)
        ab.choose_move(g)
        self.assertLess(ab.stats.nodes, mm.stats.nodes / 3)
        self.assertGreater(ab.stats.cutoffs, 0)

    def test_takes_immediate_win(self):
        g = Quoridor()
        g.pawns = [(8, 4), (7, 2)]
        g.turn = 1
        self.assertEqual(MinimaxAgent(2).choose_move(g), ("M", 8, 2))

    def test_blocks_when_opponent_is_about_to_win(self):
        g = Quoridor()
        g.pawns = [(1, 4), (3, 1)]
        g.turn = 1
        move = MinimaxAgent(2).choose_move(g)
        self.assertEqual(move[0], "W")

    def test_agents_only_play_legal_moves(self):
        agents = [MinimaxAgent(2), MinimaxAgent(1, iterative=True), GreedyPathAgent(), RandomAgent(5)]
        for a0 in agents:
            g = Quoridor()
            other = MinimaxAgent(1)
            ag = [a0, other]
            while g.winner() is None and len(g.moves_played) < 120:
                g.play(ag[g.turn].choose_move(g))

    def test_search_does_not_modify_game(self):
        g = Quoridor()
        g.play(("M", 7, 4))
        key = g.position_key()
        MinimaxAgent(3).choose_move(g)
        self.assertEqual(key, g.position_key())

    def test_ordered_moves_are_legal(self):
        g = Quoridor()
        for m in ordered_moves(g):
            self.assertTrue(g.is_legal(m))


class TwoHeuristics(unittest.TestCase):
    def test_h1_is_path_difference_only(self):
        from quoridor.heuristics import H1
        from quoridor import pathfinding
        g = Quoridor()
        g.play(("M", 7, 4))
        for me in (0, 1):
            expect = pathfinding.shortest_distance(g, 1 - me) - pathfinding.shortest_distance(g, me)
            self.assertEqual(H1()(g, me), expect)

    def test_h1_and_h2_are_different_functions(self):
        from quoridor.heuristics import H1, H2
        g = Quoridor()
        self.assertNotEqual(H1()(g, 0), H2()(g, 0))
        self.assertEqual(H1()(g, 0), 0)

    def test_h2_prefers_flexible_position(self):
        from quoridor.heuristics import H2
        g = Quoridor()
        h = H2()
        self.assertEqual(h._flex(g, __import__("quoridor.pathfinding", fromlist=["x"]).distance_map(g, 0), 0), 1)

    def test_registry_and_unknown_name(self):
        from quoridor.heuristics import make_heuristic, H1, H2
        self.assertIsInstance(make_heuristic("H1"), H1)
        self.assertIsInstance(make_heuristic("h2"), H2)
        self.assertRaises(ValueError, make_heuristic, "H9")

    def test_pruning_keeps_decision_for_each_heuristic(self):
        from quoridor.heuristics import make_heuristic
        g = Quoridor()
        g.play(("M", 7, 4))
        g.play(("M", 1, 4))
        for h in ("H1", "H2"):
            a = MinimaxAgent(2, make_heuristic(h), pruning=False)
            b = MinimaxAgent(2, make_heuristic(h), pruning=True)
            self.assertEqual(a.choose_move(g), b.choose_move(g))
            self.assertLess(b.stats.nodes, a.stats.nodes)
            self.assertIn(h, b.name)

    def test_make_agent_options(self):
        from quoridor.ai import make_agent
        a = make_agent("Easy", "H1", pruning=False)
        self.assertFalse(a.pruning)
        self.assertEqual(a.heuristic.name, "H1")
        self.assertTrue(Quoridor().is_legal(a.choose_move(Quoridor())))


class Misc(unittest.TestCase):
    def test_notation_roundtrip(self):
        g = Quoridor()
        for m in g.legal_moves():
            self.assertEqual(str_to_move(move_to_str(m)), m)
        self.assertRaises(ValueError, str_to_move, "z9")

    def test_save_load(self):
        g = Quoridor()
        AB = MinimaxAgent(2)
        for _ in range(10):
            g.play(AB.choose_move(g))
        g2 = Quoridor.from_dict(g.to_dict())
        self.assertEqual(g.position_key(), g2.position_key())


if __name__ == "__main__":
    unittest.main()
