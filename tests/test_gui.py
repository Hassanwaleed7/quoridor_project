import os
import sys
import time
import unittest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

try:
    import tkinter
    REAL_TK = True
except ImportError:
    import fake_tk
    fake_tk.install()
    REAL_TK = False

from quoridor import gui
from quoridor.game import Quoridor


class Geometry(unittest.TestCase):
    def test_cell_centres(self):
        for r in range(9):
            for c in range(9):
                x, y = gui.cell_origin(r, c)
                self.assertEqual(gui.pixel_to_target(x + gui.CELL / 2, y + gui.CELL / 2), ("cell", r, c))

    def test_vertical_and_horizontal_gaps(self):
        for r in range(9):
            for c in range(8):
                x, y = gui.cell_origin(r, c)
                t = gui.pixel_to_target(x + gui.CELL + gui.GAP / 2, y + gui.CELL * 0.75)
                self.assertEqual(t[:2], ("wall", "V"))
                self.assertEqual(t[3], c)
                self.assertIn(t[2], (min(r, 7),))
        for r in range(8):
            for c in range(9):
                x, y = gui.cell_origin(r, c)
                t = gui.pixel_to_target(x + gui.CELL * 0.75, y + gui.CELL + gui.GAP / 2)
                self.assertEqual(t[:2], ("wall", "H"))
                self.assertEqual(t[2], r)
                self.assertEqual(t[3], min(c, 7))

    def test_upper_half_chooses_previous_row(self):
        x, y = gui.cell_origin(3, 3)
        self.assertEqual(gui.pixel_to_target(x + gui.CELL + 4, y + 5), ("wall", "V", 2, 3))
        self.assertEqual(gui.pixel_to_target(x + gui.CELL + 4, y + gui.CELL - 5), ("wall", "V", 3, 3))

    def test_intersection_uses_preferred_orientation(self):
        x, y = gui.cell_origin(3, 3)
        px, py = x + gui.CELL + gui.GAP / 2, y + gui.CELL + gui.GAP / 2
        self.assertEqual(gui.pixel_to_target(px, py, "H"), ("wall", "H", 3, 3))
        self.assertEqual(gui.pixel_to_target(px, py, "V"), ("wall", "V", 3, 3))

    def test_outside_board(self):
        self.assertIsNone(gui.pixel_to_target(1, 1))
        self.assertIsNone(gui.pixel_to_target(gui.CANVAS_PX - 2, gui.CANVAS_PX - 2))

    def test_wall_rect_shapes(self):
        x1, y1, x2, y2 = gui.wall_rect("H", 2, 2)
        self.assertEqual(y2 - y1, gui.GAP)
        self.assertEqual(x2 - x1, 2 * gui.CELL + gui.GAP)
        x1, y1, x2, y2 = gui.wall_rect("V", 2, 2)
        self.assertEqual(x2 - x1, gui.GAP)
        self.assertEqual(y2 - y1, 2 * gui.CELL + gui.GAP)


@unittest.skipIf(REAL_TK, "flow test uses the fake Tk")
class AppFlow(unittest.TestCase):
    def setUp(self):
        self.root = gui.tk.Tk()
        self.app = gui.QuoridorApp(self.root)

    def pump(self, timeout=20):
        end = time.time() + timeout
        while self.app.thinking and time.time() < end:
            fns, self.root.afters = self.root.afters, []
            for f in fns:
                f()
            time.sleep(0.02)
        self.assertFalse(self.app.thinking)

    def click(self, r=None, c=None, wall=None):
        if wall:
            o, r, c = wall
            x1, y1, x2, y2 = gui.wall_rect(o, r, c)
            self.app.on_click(fake_tk.Event((x1 + x2) / 2, (y1 + y2) / 2))
        else:
            x, y = gui.cell_origin(r, c)
            self.app.on_click(fake_tk.Event(x + gui.CELL / 2, y + gui.CELL / 2))

    def test_move_wall_ai_reply_undo(self):
        a = self.app
        self.click(7, 4)
        self.assertEqual(a.game.pawns[0], (7, 4))
        self.pump()
        self.assertEqual(len(a.game.moves_played), 2)
        self.assertEqual(a.game.turn, 0)
        self.click(wall=("H", 2, 3))
        self.assertEqual(a.game.walls_left[0], 9)
        self.pump()
        self.assertEqual(len(a.game.moves_played), 4)
        a.undo()
        self.assertEqual(len(a.game.moves_played), 2)
        self.assertEqual(a.game.walls_left[0], 10)

    def test_illegal_clicks_are_rejected(self):
        a = self.app
        self.click(0, 0)
        self.assertEqual(a.game.moves_played, [])
        self.assertIn("Illegal", a.msg_var.get())
        self.click(wall=("H", 7, 3))
        self.pump()
        self.click(wall=("H", 7, 3))
        self.assertEqual(len(a.game.moves_played), 2)
        self.assertTrue(a.msg_var.get())

    def test_ai_first_and_hint(self):
        a = self.app
        a.ai_first_var.set(True)
        a.new_game()
        self.pump()
        self.assertEqual(len(a.game.moves_played), 1)
        a.hint()
        self.pump()
        self.assertIsNotNone(a.hint_move)
        self.assertTrue(a.game.is_legal(a.hint_move))

    def test_heuristic_and_algorithm_choice_reach_the_agent(self):
        a = self.app
        a.level_var.set("Easy")
        a.heuristic_var.set("H1")
        a.algo_var.set(gui.ALGO_CHOICES[1])
        a.ai_first_var.set(True)
        a.new_game()
        self.pump()
        self.assertIn("Minimax(H1", a.stats_var.get())
        a.algo_var.set(gui.ALGO_CHOICES[0])
        a.heuristic_var.set("H2")
        a.hint()
        self.pump()
        self.assertIn("AlphaBeta(H2", a.stats_var.get())

    def test_full_game_human_walks_straight(self):
        a = self.app
        a.level_var.set("Easy")
        for _ in range(60):
            if a.game.winner() is not None:
                break
            self.pump()
            moves = a.game.pawn_moves()
            best = min(moves, key=lambda m: m[0])
            self.click(*best)
        self.assertIsNotNone(a.game.winner())
        self.assertTrue(gui.messagebox.shown)

    def test_new_game_discards_stale_ai_result(self):
        a = self.app
        self.click(7, 4)
        a.new_game()
        time.sleep(0.5)
        for f in list(self.root.afters):
            f()
        self.assertEqual(a.game.moves_played, [])


if __name__ == "__main__":
    unittest.main()
