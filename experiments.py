import csv
import json
import os
import random
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from quoridor import pathfinding
from quoridor.ai import (MinimaxAgent, GreedyPathAgent, RandomAgent,
                         ordered_moves)
from quoridor.game import Quoridor
from quoridor.heuristics import Heuristic, H1, H2

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)
MOVE_CAP = 150


def build(name):
    table = {
        "Random": lambda: RandomAgent(seed=1),
        "ShortestPath": lambda: GreedyPathAgent(),
        "Minimax-d1": lambda: MinimaxAgent(1),
        "Minimax-d2": lambda: MinimaxAgent(2),
        "Minimax-d3": lambda: MinimaxAgent(3),
        "H1": lambda: MinimaxAgent(3, H1()),
        "H1+tempo": lambda: MinimaxAgent(3, Heuristic(race=0, walls=0)),
        "H1+race": lambda: MinimaxAgent(3, Heuristic(tempo=0, walls=0)),
        "H1+walls": lambda: MinimaxAgent(3, Heuristic(tempo=0, race=0)),
        "H1+flex": lambda: MinimaxAgent(3, Heuristic(tempo=0, race=0, walls=0, flex=0.5, urgency=1.0)),
        "H2": lambda: MinimaxAgent(3, H2()),
    }
    return table[name]()


def play_game(args):
    name0, name1, seed = args
    rng = random.Random(seed)
    g = Quoridor(0)
    for _ in range(4):
        g.play(("M", *rng.choice(g.pawn_moves())))
    agents = [build(name0), build(name1)]
    while g.winner() is None and len(g.moves_played) < MOVE_CAP:
        g.play(agents[g.turn].choose_move(g))
    return g.winner(), len(g.moves_played)


def match(a, b, openings, pool):
    jobs = [(a, b, s) for s in range(openings)] + [(b, a, s) for s in range(openings)]
    results = list(pool.map(play_game, jobs))
    wins = draws = 0
    plies = []
    for (n0, _n1, _s), (w, n) in zip(jobs, results):
        plies.append(n)
        if w is None:
            draws += 1
        elif (w == 0) == (n0 == a):
            wins += 1
    losses = len(jobs) - wins - draws
    return dict(a=a, b=b, games=len(jobs), wins=wins, draws=draws, losses=losses,
                score=(wins + 0.5 * draws) / len(jobs), avg_plies=round(statistics.mean(plies), 1))


def write_csv(name, rows):
    with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def sample_positions(n=12, seed=5):
    rng = random.Random(seed)
    positions = []
    games = 0
    while len(positions) < n:
        g = Quoridor(0)
        agents = [RandomAgent(seed=rng.randint(0, 999), wall_prob=0.35), GreedyPathAgent()]
        while g.winner() is None and len(g.moves_played) < 40:
            g.play(agents[g.turn].choose_move(g))
            if len(g.moves_played) in (6, 12, 18, 24) and g.winner() is None:
                positions.append(g.copy())
        games += 1
    return positions[:n]


def e1_search_efficiency(positions):
    rows = []
    configs = [("No pruning", lambda d: MinimaxAgent(d, pruning=False), (1, 2, 3)),
               ("Alpha-Beta pruning", lambda d: MinimaxAgent(d), (1, 2, 3, 4)),
               ("Alpha-Beta, random order", lambda d: MinimaxAgent(d, random_order=True), (1, 2, 3, 4))]
    values = {}
    for label, make, depths in configs:
        for d in depths:
            nodes, secs, cuts = [], [], []
            for i, pos in enumerate(positions):
                a = make(d)
                a.choose_move(pos)
                nodes.append(a.stats.nodes)
                secs.append(a.stats.seconds)
                cuts.append(a.stats.cutoffs)
                values[(label, d, i)] = a.stats.value
            rows.append(dict(algorithm=label, depth=d, avg_nodes=round(statistics.mean(nodes)),
                             avg_seconds=round(statistics.mean(secs), 4), avg_cutoffs=round(statistics.mean(cuts), 1)))
            print("E1", rows[-1], flush=True)
    same = all(abs(values[("No pruning", d, i)] - values[("Alpha-Beta pruning", d, i)]) < 1e-9
               for d in (1, 2, 3) for i in range(len(positions)))
    write_csv("e1_search_efficiency.csv", rows)
    return rows, same


def e2_tournament(pool, openings=6):
    names = ["Random", "ShortestPath", "Minimax-d1", "Minimax-d2", "Minimax-d3"]
    rows, matrix = [], {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            r = match(a, b, openings, pool)
            rows.append(r)
            matrix[(a, b)], matrix[(b, a)] = r["score"], 1 - r["score"]
            print("E2", r, flush=True)
    write_csv("e2_tournament.csv", rows)
    return names, matrix, rows


def e3_ablation(pool, openings=6):
    variants = ["H1", "H1+tempo", "H1+race", "H1+walls", "H1+flex", "H2"]
    pair_rows, points, played = [], {v: 0.0 for v in variants}, {v: 0 for v in variants}
    for i, a in enumerate(variants):
        for b in variants[i + 1:]:
            r = match(a, b, openings, pool)
            pair_rows.append(r)
            points[a] += r["score"]; points[b] += 1 - r["score"]
            played[a] += 1; played[b] += 1
            print("E3", r, flush=True)
    write_csv("e3_heuristic_pairs.csv", pair_rows)
    rows = [dict(variant=v, avg_score=round(points[v] / played[v], 3)) for v in variants]
    write_csv("e3_heuristic_ablation.csv", rows)
    return rows


def e6_head_to_head(pool, openings=20):
    r = match("H1", "H2", openings, pool)
    print("E6", r, flush=True)
    rows = [r]
    write_csv("e6_h1_vs_h2_games.csv", rows)
    return rows


def e4_branching(positions):
    full, cand = [], []
    for g in positions:
        full.append(len(g.legal_moves()))
        cand.append(len(list(ordered_moves(g))))
    t = {}
    for label, kw in (("candidate walls", {}), ("all walls", {"all_walls": True})):
        secs, nodes = [], []
        for g in positions[:6]:
            a = MinimaxAgent(2, **kw)
            a.choose_move(g)
            secs.append(a.stats.seconds)
            nodes.append(a.stats.nodes)
        t[label] = (statistics.mean(nodes), statistics.mean(secs))
    rows = [dict(move_generator="all legal moves", avg_branching=round(statistics.mean(full), 1),
                 ab_d2_nodes=round(t["all walls"][0]), ab_d2_seconds=round(t["all walls"][1], 3)),
            dict(move_generator="candidate walls (ours)", avg_branching=round(statistics.mean(cand), 1),
                 ab_d2_nodes=round(t["candidate walls"][0]), ab_d2_seconds=round(t["candidate walls"][1], 3))]
    write_csv("e4_branching.csv", rows)
    print("E4", rows, flush=True)
    return rows


def charts(e1, names, matrix, e3):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    C = {"mm": "#0072B2", "ab": "#D55E00", "rand": "#009E73", "ink": "#222222"}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#888888", "axes.titleweight": "bold"})

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    series = {"No pruning": C["mm"], "Alpha-Beta pruning": C["ab"], "Alpha-Beta, random order": C["rand"]}
    for key, color in series.items():
        pts = [(r["depth"], r["avg_nodes"], r["avg_seconds"]) for r in e1 if r["algorithm"] == key]
        ax[0].plot([p[0] for p in pts], [p[1] for p in pts], marker="o", color=color, label=key)
        ax[1].plot([p[0] for p in pts], [p[2] for p in pts], marker="o", color=color, label=key)
    for a, t in zip(ax, ("Nodes visited per move (log scale)", "Thinking time per move, s (log scale)")):
        a.set_yscale("log"); a.set_xlabel("search depth"); a.set_title(t); a.set_xticks([1, 2, 3, 4]); a.grid(axis="y", alpha=.25)
    ax[0].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_nodes_time_vs_depth.png"), dpi=160); plt.close(fig)

    import numpy as np
    m = np.full((len(names), len(names)), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if a != b:
                m[i, j] = matrix[(a, b)]
    fig, ax = plt.subplots(figsize=(6.2, 5))
    im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=30, ha="right"); ax.set_yticks(range(len(names)), names)
    for i in range(len(names)):
        for j in range(len(names)):
            if i != j:
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", color="white" if m[i, j] > .6 else C["ink"])
    ax.set_title("Score of ROW agent vs COLUMN agent\n(win = 1, draw = 0.5)")
    fig.colorbar(im, shrink=.8); fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig2_tournament.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    labels = [r["variant"].replace("H-", "") for r in e3]
    ax.bar(labels, [r["avg_score"] for r in e3], color=C["mm"], width=.55)
    for i, r in enumerate(e3):
        ax.text(i, r["avg_score"] + .015, f"{r['avg_score']:.2f}", ha="center")
    ax.set_ylim(0, 1.05); ax.axhline(.5, color="#888", lw=1, ls="--")
    ax.set_ylabel("average score vs the other 5 variants"); ax.set_title("Heuristic ablation (round-robin, depth-3 Minimax + Alpha-Beta)")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig3_heuristic_ablation.png"), dpi=160); plt.close(fig)


def e5_heuristics_speed_quality(positions):
    heuristics = {"H1": H1, "H2": H2}
    algs = {"Minimax": False, "Alpha-Beta": True}
    rows = []
    chosen = {}
    for hname, hmake in heuristics.items():
        for aname, prune in algs.items():
            for d in (1, 2, 3):
                nodes, secs, gaps = [], [], []
                for i, pos in enumerate(positions):
                    me = pos.turn
                    a = MinimaxAgent(d, hmake(), pruning=prune)
                    move = a.choose_move(pos)
                    chosen[(hname, aname, d, i)] = move
                    nodes.append(a.stats.nodes)
                    secs.append(a.stats.seconds)
                    g = pos.copy()
                    g.play(move)
                    d_me = pathfinding.shortest_distance(g, me)
                    d_opp = pathfinding.shortest_distance(g, 1 - me)
                    gaps.append(d_opp - d_me)
                rows.append(dict(heuristic=hname, algorithm=aname, depth=d, avg_nodes=round(statistics.mean(nodes)),
                                 avg_seconds=round(statistics.mean(secs), 4), avg_path_gap=round(statistics.mean(gaps), 2)))
                print("E5", rows[-1], flush=True)
    same_moves = {"H2 vs H1 (depth %d)" % d: sum(chosen[("H1", "Alpha-Beta", d, i)] == chosen[("H2", "Alpha-Beta", d, i)]
                                                 for i in range(len(positions)))
                  for d in (1, 2, 3)}
    same_pruned = all(chosen[(h, "Minimax", d, i)] == chosen[(h, "Alpha-Beta", d, i)]
                      for h in heuristics for d in (1, 2, 3) for i in range(len(positions)))
    write_csv("e5_heuristics_speed_quality.csv", rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for hname, color in (("H1", "#0072B2"), ("H2", "#D55E00")):
        for aname, style in (("Minimax", "--"), ("Alpha-Beta", "-")):
            sel = [r for r in rows if r["heuristic"] == hname and r["algorithm"] == aname]
            ax[0].plot([r["depth"] for r in sel], [r["avg_nodes"] for r in sel], style, marker="o", color=color, label=hname + " + " + aname)
            ax[1].plot([r["depth"] for r in sel], [r["avg_path_gap"] for r in sel], style, marker="o", color=color, label=hname + " + " + aname)
    ax[0].set_yscale("log")
    ax[0].set_title("Search size (avg. nodes, log scale)")
    ax[1].set_title("Solution quality (path gap after the move)")
    for x in ax:
        x.set_xlabel("depth")
        x.set_xticks([1, 2, 3])
        x.grid(alpha=0.3)
    ax[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_heuristics_speed_quality.png"), dpi=150)
    plt.close(fig)
    return rows, same_moves, same_pruned


def main():
    t0 = time.time()
    positions = sample_positions()
    e1, same = e1_search_efficiency(positions)
    e4 = e4_branching(positions)
    e5, same_moves, same_pruned = e5_heuristics_speed_quality(positions)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as pool:
        names, matrix, e2 = e2_tournament(pool)
        e3 = e3_ablation(pool)
        e6 = e6_head_to_head(pool)
    charts(e1, names, matrix, e3)
    summary = dict(pruning_keeps_decision=same, pruning_keeps_decision_per_heuristic=same_pruned,
                   e1=e1, e2=e2, e3=e3, e4=e4, e5=e5, e5_same_move_count=same_moves, e6=e6,
                   seconds=round(time.time() - t0))
    with open(os.path.join(OUT, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("done in", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
