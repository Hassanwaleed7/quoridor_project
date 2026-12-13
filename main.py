USAGE = """
Quoridor - intelligent player.                    Run:   python main.py

    python main.py               graphical interface (tkinter)
    python main.py --cli         play in the terminal
    python main.py --selfplay    watch the AI play against itself
    python main.py --cli --level Hard --ai-first --heuristic H1 --no-pruning
"""

import argparse
import sys
import time

from quoridor.ai import make_agent, MinimaxAgent
from quoridor.heuristics import make_heuristic, HEURISTICS
from quoridor.game import Quoridor, IllegalMove, move_to_str, str_to_move


def play_cli(level, ai_first, heuristic="H2", pruning=True):
    human, ai_player = 0, 1
    g = Quoridor(first_player=ai_player if ai_first else human)
    agent = make_agent(level, heuristic, pruning)
    print(f"AI = {agent.name}")
    print(USAGE)
    print("Moves:  e2 = move pawn to e2     d3h / f5v = horizontal / vertical wall      hint   undo   quit\n")
    while g.winner() is None:
        print(g, "\n")
        if g.turn == ai_player:
            t = time.perf_counter()
            move = agent.choose_move(g)
            print(f"AI plays {move_to_str(move)}   ({agent.stats.nodes} nodes, {agent.stats.cutoffs} cut-offs, "
                  f"{time.perf_counter() - t:.2f}s)")
            g.play(move)
            continue
        text = input("your move> ").strip().lower()
        if text in ("q", "quit", "exit"):
            return
        if text == "hint":
            print("hint:", move_to_str(make_agent(level, heuristic, pruning).choose_move(g)))
            continue
        if text == "undo":
            for _ in range(2):
                if g.moves_played:
                    g.undo_played()
            continue
        try:
            g.play(str_to_move(text))
        except (ValueError, IllegalMove) as exc:
            print("  ->", exc)
    print(g)
    print("You win!" if g.winner() == human else "The AI wins.")


def selfplay(depth_a=3, depth_b=3):
    """X uses H1, O uses H2 (both Minimax + Alpha-Beta)."""
    a = MinimaxAgent(depth_a, make_heuristic("H1"), iterative=True)
    b = MinimaxAgent(depth_b, make_heuristic("H2"), iterative=True)
    g = Quoridor()
    agents = [a, b]
    while g.winner() is None and len(g.moves_played) < 200:
        m = agents[g.turn].choose_move(g)
        g.play(m)
        print(f"{len(g.moves_played):>3}. {'X' if g.turn == 1 else 'O'} {move_to_str(m)}")
    print(g)
    print("winner:", {0: f"X = {a.name}", 1: f"O = {b.name}", None: "none (move limit)"}[g.winner()])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Quoridor - intelligent player")
    ap.add_argument("--cli", action="store_true", help="play in the terminal")
    ap.add_argument("--selfplay", action="store_true", help="AI vs AI demo in the terminal")
    ap.add_argument("--level", default="Medium", choices=["Easy", "Medium", "Hard"])
    ap.add_argument("--ai-first", action="store_true")
    ap.add_argument("--heuristic", default="H2", choices=sorted(HEURISTICS),
                    help="H1 = path difference, H2 = path + tempo + race + walls")
    ap.add_argument("--no-pruning", action="store_true", help="plain Minimax (no Alpha-Beta)")
    args = ap.parse_args()
    if args.selfplay:
        selfplay()
    elif args.cli:
        play_cli(args.level, args.ai_first, args.heuristic, not args.no_pruning)
    else:
        try:
            from quoridor import gui
        except ImportError:
            sys.exit("tkinter is not installed.  On Linux:  sudo apt install python3-tk\n"
                     "(Windows / macOS Python from python.org already include it)\n"
                     "Meanwhile you can play in the terminal:  python main.py --cli")
        gui.run()
