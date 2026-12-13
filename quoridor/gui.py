import json
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox

from .ai import make_agent
from .heuristics import HEURISTICS
from .game import Quoridor, SIZE, GOAL_ROWS, move_to_str, IllegalMove
from . import pathfinding

CELL, GAP, MARGIN = 54, 12, 34
PITCH = CELL + GAP
BOARD_PX = SIZE * CELL + (SIZE - 1) * GAP
CANVAS_PX = BOARD_PX + 2 * MARGIN

# ---- palette (taken from the reference design) ----
COL_APP = "#F3EBDD"          # window background
COL_BOARD = "#CAAA84"        # tan board / gaps between cells
COL_CELL = "#F9F2DF"         # cell face
COL_CELL_SHADE = "#DCCBA8"   # soft shadow under every cell
COL_GOAL_HUMAN = "#F1D7CF"   # goal row of the human (soft red tint)
COL_GOAL_AI = "#E2DDD3"      # goal row of the AI (soft charcoal tint)
COL_DOT = "#8CA56A"          # legal-move dots
COL_DOT_RING = "#B7CBA0"
COL_PREVIEW_BAD = "#D89C94"  # translucent rose (illegal wall preview)
COL_HINT = "#8CA56A"
COL_PANEL = "#FEFAF1"
COL_CARD = "#F8F5EC"
COL_LINE = "#E9DDCF"
COL_TEXT = "#1D1814"
COL_MUTED = "#8A7A66"
COL_ORNAMENT = "#D8C4A0"
COL_COORD = "#A88C66"
PLAYER_COLOR = ("#9A1322", "#2B2825")        # P1 red, P2 charcoal
PLAYER_LIGHT = ("#C4474D", "#5A5551")        # highlights for pawns
WALL_COLOR = ("#A0282E", "#3D352F")
WALL_LIGHT = ("#C4474D", "#6A625B")
PLAYER_NAME = ("Player", "AI")
ALGO_CHOICES = ("Minimax + Alpha-Beta", "Minimax (no pruning)")


def cell_origin(r, c):
    return MARGIN + c * PITCH, MARGIN + r * PITCH


def wall_rect(o, r, c):
    x, y = cell_origin(r, c)
    if o == "H":
        return x, y + CELL, x + 2 * CELL + GAP, y + CELL + GAP
    return x + CELL, y, x + CELL + GAP, y + 2 * CELL + GAP


def pixel_to_target(x, y, pref_orient="H"):
    px, py = x - MARGIN, y - MARGIN
    if px < 0 or py < 0 or px > BOARD_PX or py > BOARD_PX:
        return None
    c, ix = divmod(px, PITCH)
    r, iy = divmod(py, PITCH)
    c, r = int(min(c, SIZE - 1)), int(min(r, SIZE - 1))
    in_x, in_y = ix < CELL, iy < CELL
    if in_x and in_y:
        return ("cell", r, c)
    clamp = lambda v: max(0, min(SIZE - 2, v))
    if not in_x and in_y:
        if c > SIZE - 2:
            return None
        return ("wall", "V", clamp(r if iy >= CELL / 2 else r - 1), c)
    if in_x and not in_y:
        if r > SIZE - 2:
            return None
        return ("wall", "H", r, clamp(c if ix >= CELL / 2 else c - 1))
    if r > SIZE - 2 or c > SIZE - 2:
        return None
    return ("wall", pref_orient, r, c)


def rrect(cv, x1, y1, x2, y2, r, **kw):
    """Rounded rectangle (a smoothed polygon, since tkinter has none)."""
    pts = [x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r, x2, y2 - r, x2, y2,
           x2 - r, y2, x1 + r, y2, x1, y2, x1, y2 - r, x1, y1 + r, x1, y1]
    return cv.create_polygon(pts, smooth=True, **kw)


def draw_pawn(cv, cx, cy, p, s=1.0):
    """A little chess-pawn figure in the colour of player p, centred on (cx, cy)."""
    dark, light = PLAYER_COLOR[p], PLAYER_LIGHT[p]
    cv.create_oval(cx - 16 * s, cy + 12 * s, cx + 16 * s, cy + 23 * s, fill="#BFA77F", outline="")
    cv.create_oval(cx - 14 * s, cy + 8 * s, cx + 14 * s, cy + 20 * s, fill=dark, outline="")
    cv.create_polygon(cx - 8 * s, cy + 12 * s, cx - 5 * s, cy + 2 * s, cx - 3 * s, cy - 3 * s,
                      cx + 3 * s, cy - 3 * s, cx + 5 * s, cy + 2 * s, cx + 8 * s, cy + 12 * s,
                      fill=dark, outline="")
    cv.create_oval(cx - 9 * s, cy - 5 * s, cx + 9 * s, cy + 1 * s, fill=dark, outline="")
    cv.create_oval(cx - 8 * s, cy - 19 * s, cx + 8 * s, cy - 3 * s, fill=dark, outline="")
    cv.create_oval(cx - 5 * s, cy - 16 * s, cx - 1 * s, cy - 11 * s, fill=light, outline="")
    cv.create_oval(cx - 11 * s, cy + 10 * s, cx - 4 * s, cy + 13 * s, fill=light, outline="")


def draw_wall(cv, rect, fill, light):
    x1, y1, x2, y2 = rect
    rrect(cv, x1, y1 + 1, x2, y2 - 1, 4, fill=fill, outline="") if y2 - y1 < x2 - x1 else \
        rrect(cv, x1 + 1, y1, x2 - 1, y2, 4, fill=fill, outline="")
    if y2 - y1 < x2 - x1:
        cv.create_line(x1 + 5, y1 + 3, x2 - 5, y1 + 3, fill=light)
    else:
        cv.create_line(x1 + 3, y1 + 5, x1 + 3, y2 - 5, fill=light)


class QuoridorApp:
    def __init__(self, root):
        self.root = root
        root.title("Quoridor - Intelligent Player (Minimax + Alpha-Beta)")
        root.configure(bg=COL_APP)
        root.resizable(False, False)

        self.game = Quoridor(0)
        self.human, self.ai_player = 0, 1
        self.orient = "H"
        self.hover = None
        self.hint_move = None
        self.thinking = False
        self.game_id = 0

        self.level_var = tk.StringVar(value="Medium")
        self.heuristic_var = tk.StringVar(value="H2")
        self.algo_var = tk.StringVar(value=ALGO_CHOICES[0])
        self.ai_first_var = tk.BooleanVar(value=False)
        self.paths_var = tk.BooleanVar(value=False)
        self.status_var = tk.StringVar()
        self.msg_var = tk.StringVar()
        self.stats_var = tk.StringVar(value="AI statistics will appear here.")

        self._build_widgets()
        self.new_game()

    def _build_widgets(self):
        self.canvas = tk.Canvas(self.root, width=CANVAS_PX, height=CANVAS_PX, bg=COL_APP,
                                highlightthickness=0)
        self.canvas.pack(side="left", anchor="n", padx=(14, 6), pady=14)
        self.canvas.bind("<Motion>", self.on_motion)
        self.canvas.bind("<Leave>", self.on_leave)
        self.canvas.bind("<Button-1>", self.on_click)
        self.canvas.bind("<Button-3>", self.toggle_orientation)
        self.canvas.bind("<Button-2>", self.toggle_orientation)
        self.root.bind("<space>", self.toggle_orientation)

        panel = tk.Frame(self.root, bg=COL_PANEL, highlightbackground=COL_LINE,
                         highlightcolor=COL_LINE, highlightthickness=1)
        panel.pack(side="right", fill="y", padx=(6, 14), pady=14)
        inner = tk.Frame(panel, bg=COL_PANEL)
        inner.pack(fill="both", expand=True, padx=16, pady=8)
        small = ("Segoe UI", 8)

        # --- title ---
        head = tk.Frame(inner, bg=COL_PANEL)
        head.pack(anchor="w", fill="x")
        logo = tk.Canvas(head, width=56, height=46, bg=COL_PANEL, highlightthickness=0)
        logo.pack(side="left")
        self._draw_logo(logo)
        tk.Label(head, text="QUORIDOR", font=("Georgia", 24, "bold"), bg=COL_PANEL,
                 fg=PLAYER_COLOR[0]).pack(side="left", padx=(8, 0))

        # --- player cards ---
        self.cards = []
        for p in (0, 1):
            self.cards.append(self._player_card(inner, p))
        self._rule(inner)

        # --- status / messages ---
        tk.Label(inner, textvariable=self.status_var, font=("Segoe UI", 11, "bold"), bg=COL_PANEL,
                 fg=COL_TEXT, wraplength=300, justify="left").pack(anchor="w")
        tk.Label(inner, textvariable=self.msg_var, font=("Segoe UI", 9), bg=COL_PANEL,
                 fg=WALL_COLOR[0], wraplength=300, justify="left").pack(anchor="w")
        self._rule(inner)

        # --- options ---
        opts = tk.Frame(inner, bg=COL_PANEL)
        opts.pack(anchor="w", fill="x")
        opts.grid_columnconfigure(1, weight=1)
        self._option(opts, 0, "DIFFICULTY", self.level_var, ("Easy", "Medium", "Hard"))
        self._option(opts, 1, "HEURISTIC", self.heuristic_var, sorted(HEURISTICS))
        self._option(opts, 2, "ALGORITHM", self.algo_var, ALGO_CHOICES)
        tk.Label(inner, text="H1 = path difference only\nH2 = path + tempo + race + walls\n"
                             "(Hard + no pruning is slow: 6 s limit)",
                 bg=COL_PANEL, fg=COL_MUTED, font=small, justify="left").pack(anchor="w", pady=(2, 0))
        for text, var, cmd in (("AI moves first (applies to the next new game)", self.ai_first_var, None),
                               ("Show shortest paths (BFS)", self.paths_var, self.draw)):
            kw = {"command": cmd} if cmd else {}
            tk.Checkbutton(inner, text=text, variable=var, bg=COL_PANEL, fg=COL_TEXT,
                           selectcolor="#FFFFFF", activebackground=COL_PANEL, activeforeground=COL_TEXT,
                           font=("Segoe UI", 9), bd=0, highlightthickness=0, **kw).pack(anchor="w")

        # --- buttons ---
        grid = tk.Frame(inner, bg=COL_PANEL)
        grid.pack(anchor="w", fill="x", pady=(8, 4))
        for i in range(3):
            grid.grid_columnconfigure(i, weight=1, uniform="btn")
        buttons = (("\u21bb  NEW GAME", self.new_game), ("\u21b6  UNDO", self.undo), ("\u2726  HINT", self.hint),
                   ("\u21e9  SAVE", self.save), ("\u21e7  LOAD", self.load))
        for i, (text, cmd) in enumerate(buttons):
            self._button(grid, text, cmd).grid(row=i // 3, column=i % 3, sticky="ew", padx=3, pady=3)

        # --- statistics / log ---
        tk.Label(inner, textvariable=self.stats_var, font=("Segoe UI", 8), bg=COL_PANEL, fg=COL_MUTED,
                 wraplength=300, justify="left").pack(anchor="w", pady=(0, 2))
        tk.Label(inner, text="Move log", bg=COL_PANEL, fg=COL_TEXT,
                 font=("Segoe UI", 10, "bold")).pack(anchor="w")
        self.log = tk.Text(inner, width=38, height=5, state="disabled", font=("Consolas", 9),
                           bg=COL_CARD, fg=COL_TEXT, relief="flat", bd=0, highlightthickness=1,
                           highlightbackground=COL_LINE, highlightcolor=COL_LINE)
        self.log.pack(anchor="w", fill="x")
        for p in (0, 1):
            self.log.tag_configure(f"p{p}", foreground=WALL_COLOR[p])
        tk.Label(inner, text="Click a dot = move   |   click a gap = wall\n"
                             "Right-click / SPACE = rotate wall at intersections",
                 bg=COL_PANEL, fg=COL_MUTED, font=small, justify="left").pack(anchor="w", pady=(6, 0))

    # ----- small widget helpers (look only) -----
    def _rule(self, parent):
        tk.Frame(parent, bg=COL_LINE, height=1).pack(fill="x", pady=5)

    def _draw_logo(self, cv):
        cv.create_rectangle(2, 3, 52, 43, fill=COL_BOARD, outline="")
        for r in range(4):
            for c in range(5):
                x, y = 5 + c * 9.6, 6 + r * 9.4
                cv.create_rectangle(x, y, x + 7.6, y + 7.4, fill=COL_CELL, outline="")
        cv.create_rectangle(14, 6, 16.5, 24, fill=WALL_COLOR[0], outline="")
        cv.create_rectangle(25, 24, 44, 26.5, fill=WALL_COLOR[1], outline="")
        cv.create_rectangle(33, 6, 35.5, 24, fill=WALL_COLOR[0], outline="")

    def _player_card(self, parent, p):
        card = tk.Frame(parent, bg=COL_CARD, highlightbackground=COL_LINE, highlightcolor=COL_LINE,
                        highlightthickness=1)
        card.pack(fill="x", pady=4)
        tk.Frame(card, bg=PLAYER_COLOR[p], width=5).pack(side="left", fill="y")
        icon = tk.Canvas(card, width=44, height=58, bg=COL_CARD, highlightthickness=0)
        icon.pack(side="left", padx=(8, 2), pady=4)
        draw_pawn(icon, 22, 29, p, 1.15)
        body = tk.Frame(card, bg=COL_CARD)
        body.pack(side="left", fill="both", expand=True, padx=(6, 8), pady=4)
        tk.Label(body, text=PLAYER_NAME[p].upper(), font=("Segoe UI", 12, "bold"), bg=COL_CARD,
                 fg=PLAYER_COLOR[p] if p == 0 else COL_TEXT).pack(anchor="w")
        walls_text, turn_text = tk.StringVar(), tk.StringVar()
        tk.Label(body, textvariable=walls_text, font=("Segoe UI", 8), bg=COL_CARD,
                 fg=COL_TEXT).pack(anchor="w")
        bars = tk.Canvas(body, width=146, height=20, bg=COL_CARD, highlightthickness=0)
        bars.pack(anchor="w", pady=2)
        tk.Label(body, textvariable=turn_text, font=("Segoe UI", 9, "bold"), bg=COL_CARD,
                 fg=COL_TEXT).pack(anchor="w")
        return {"walls_text": walls_text, "bars": bars, "turn": turn_text}

    def _button(self, parent, text, command):
        box = tk.Frame(parent, bg=COL_PANEL, highlightbackground=WALL_COLOR[0],
                       highlightcolor=WALL_COLOR[0], highlightthickness=1)
        tk.Button(box, text=text, command=command, font=("Segoe UI", 8, "bold"), fg=WALL_COLOR[0],
                  bg="#F5EBE1", activebackground="#EBD9CC", activeforeground=WALL_COLOR[0],
                  relief="flat", bd=0, cursor="hand2", padx=4, pady=5).pack(fill="both", expand=True)
        return box

    def _option(self, parent, row, label, var, values):
        tk.Label(parent, text=label, bg=COL_PANEL, fg=COL_MUTED,
                 font=("Segoe UI", 8, "bold")).grid(row=row, column=0, sticky="w", padx=(0, 12))
        menu = tk.OptionMenu(parent, var, *values)
        menu.configure(bg=COL_CARD, fg=COL_TEXT, activebackground=COL_LINE, activeforeground=COL_TEXT,
                       relief="flat", bd=0, highlightthickness=1, highlightbackground=COL_LINE,
                       font=("Segoe UI", 9), anchor="w", width=20)
        menu["menu"].configure(bg=COL_CARD, fg=COL_TEXT, activebackground=PLAYER_COLOR[0],
                               activeforeground="white", font=("Segoe UI", 9), bd=0)
        menu.grid(row=row, column=1, sticky="ew", pady=2)

    def new_game(self):
        self.game_id += 1
        self.thinking = False
        first = self.ai_player if self.ai_first_var.get() else self.human
        self.game = Quoridor(first)
        self.hint_move = None
        self.hover = None
        self.msg_var.set("")
        self.stats_var.set("AI statistics will appear here.")
        self.refresh()
        self.maybe_start_ai()

    def human_can_move(self):
        return (not self.thinking and self.game.winner() is None and self.game.turn == self.human)

    def do_move(self, move):
        try:
            self.game.play(move)
        except IllegalMove as exc:
            self.msg_var.set(str(exc))
            return False
        self.hint_move = None
        self.msg_var.set("")
        self.refresh()
        if not self.check_end():
            self.maybe_start_ai()
        return True

    def check_end(self):
        w = self.game.winner()
        if w is None:
            return False
        text = "You win! 🎉" if w == self.human else "The AI wins."
        self.status_var.set(text)
        messagebox.showinfo("Game over", text)
        return True

    def _start_job(self, mode):
        self.thinking = True
        self.refresh()
        job_id = self.game_id
        results = queue.Queue()
        agent = make_agent(self.level_var.get(), self.heuristic_var.get(),
                           pruning=self.algo_var.get() == ALGO_CHOICES[0])
        snapshot = self.game.copy()

        def work():
            try:
                results.put((agent.choose_move(snapshot), agent.stats.as_dict(), None))
            except Exception as exc:
                results.put((None, None, exc))

        threading.Thread(target=work, daemon=True).start()
        self.root.after(60, lambda: self._poll(results, job_id, mode, agent.name))

    def _poll(self, results, job_id, mode, agent_name):
        try:
            move, stats, err = results.get_nowait()
        except queue.Empty:
            self.root.after(60, lambda: self._poll(results, job_id, mode, agent_name))
            return
        if job_id != self.game_id:
            return
        self.thinking = False
        if err is not None:
            self.msg_var.set(f"AI error: {err}")
            self.refresh()
            return
        self.stats_var.set(f"{agent_name}: {stats['nodes']} nodes, {stats['cutoffs']} cut-offs, "
                           f"depth {stats['depth']}, {stats['seconds']} s")
        if mode == "hint":
            self.hint_move = move
            self.msg_var.set(f"Hint: {move_to_str(move)}  ({'move' if move[0] == 'M' else 'wall'})")
            self.refresh()
        else:
            self.do_move(move)

    def maybe_start_ai(self):
        if self.game.winner() is None and self.game.turn == self.ai_player and not self.thinking:
            self._start_job("play")

    def hint(self):
        if self.human_can_move():
            self._start_job("hint")

    def undo(self):
        if self.thinking or not self.game.moves_played:
            return
        self.game.undo_played()
        if self.game.turn != self.human and self.game.moves_played:
            self.game.undo_played()
        self.hint_move = None
        self.msg_var.set("")
        self.refresh()
        self.maybe_start_ai()

    def save(self):
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("Quoridor game", "*.json")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(self.game.to_dict(), f)
            self.msg_var.set("Game saved.")
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc))

    def load(self):
        path = filedialog.askopenfilename(filetypes=[("Quoridor game", "*.json")])
        if not path or self.thinking:
            return
        try:
            with open(path, encoding="utf-8") as f:
                game = Quoridor.from_dict(json.load(f))
        except (OSError, ValueError, KeyError, IllegalMove) as exc:
            messagebox.showerror("Load failed", f"Could not load that file:\n{exc}")
            return
        self.game_id += 1
        self.game = game
        self.hint_move = None
        self.msg_var.set("Game loaded.")
        self.refresh()
        if not self.check_end():
            self.maybe_start_ai()

    def toggle_orientation(self, _event=None):
        self.orient = "V" if self.orient == "H" else "H"
        self.on_motion(None, redraw=True)

    def on_motion(self, event, redraw=False):
        if event is not None:
            self._last_xy = (event.x, event.y)
        xy = getattr(self, "_last_xy", None)
        target = None
        if xy and self.human_can_move():
            t = pixel_to_target(xy[0], xy[1], self.orient)
            if t and t[0] == "wall":
                target = t
        if target != self.hover or redraw:
            self.hover = target
            self.draw()

    def on_leave(self, _event):
        self._last_xy = None
        if self.hover is not None:
            self.hover = None
            self.draw()

    def on_click(self, event):
        if not self.human_can_move():
            return
        t = pixel_to_target(event.x, event.y, self.orient)
        if t is None:
            return
        if t[0] == "cell":
            if (t[1], t[2]) in self.game.pawn_moves():
                self.do_move(("M", t[1], t[2]))
            else:
                self.msg_var.set("Illegal pawn move - click one of the dots.")
        else:
            _, o, r, c = t
            error = self.game.wall_error(o, r, c)
            if error:
                self.msg_var.set(error[0].upper() + error[1:])
            else:
                self.do_move(("W", o, r, c))

    def refresh(self):
        g = self.game
        if g.winner() is not None:
            self.status_var.set("You win! 🎉" if g.winner() == self.human else "The AI wins.")
        elif self.thinking:
            self.status_var.set("AI is thinking…" if g.turn == self.ai_player else "Computing hint…")
        elif g.turn == self.human:
            self.status_var.set("Your turn (red, bottom → top)")
        else:
            self.status_var.set("AI's turn")
        for p, card in enumerate(self.cards):
            n = g.walls_left[p]
            card["walls_text"].set(f"WALLS REMAINING: {n}")
            card["bars"].delete("all")
            for i in range(n):
                card["bars"].create_rectangle(2 + i * 14, 2, 10 + i * 14, 20, fill=WALL_COLOR[p], outline="")
            if g.winner() is not None:
                turn = "WINNER!" if g.winner() == p else ""
            elif self.thinking:
                turn = "THINKING…" if p == self.ai_player and g.turn == p else (
                    "COMPUTING HINT…" if p == self.human else "")
            elif g.turn == p:
                turn = "YOUR TURN" if p == self.human else "AI'S TURN"
            else:
                turn = ""
            card["turn"].set(turn)
        self._refresh_log()
        self.draw()

    def _refresh_log(self):
        self.log.configure(state="normal")
        self.log.delete("1.0", "end")
        for i, move in enumerate(self.game.moves_played):
            p = (self.game.first_player + i) % 2
            line = f"{i + 1:>3}. {PLAYER_NAME[p]:<6} {move_to_str(move)}"
            self.log.insert("end", line + ("\n" if i + 1 < len(self.game.moves_played) else ""), f"p{p}")
        self.log.see("end")
        self.log.configure(state="disabled")

    def draw(self):
        cv, g = self.canvas, self.game
        cv.delete("all")
        for ox, oy, sx, sy in ((0, 0, 1, 1), (CANVAS_PX, 0, -1, 1), (0, CANVAS_PX, 1, -1),
                               (CANVAS_PX, CANVAS_PX, -1, -1)):
            for off, ln in ((8, 30), (13, 22)):
                cv.create_line(ox + sx * off, oy + sy * (off + ln), ox + sx * off, oy + sy * off,
                               ox + sx * (off + ln), oy + sy * off, fill=COL_ORNAMENT)
        rrect(cv, MARGIN - 8, MARGIN - 8, MARGIN + BOARD_PX + 8, MARGIN + BOARD_PX + 8, 12,
              fill=COL_BOARD, outline="")
        for i in range(SIZE):
            x, y = cell_origin(i, i)
            cv.create_text(x + CELL / 2, MARGIN + BOARD_PX + 21, text=chr(97 + i), fill=COL_COORD,
                           font=("Segoe UI", 9))
            cv.create_text(MARGIN - 21, y + CELL / 2, text=str(SIZE - i), fill=COL_COORD,
                           font=("Segoe UI", 9))
        for r in range(SIZE):
            for c in range(SIZE):
                x, y = cell_origin(r, c)
                color = COL_CELL
                if r == GOAL_ROWS[self.human]:
                    color = COL_GOAL_HUMAN
                elif r == GOAL_ROWS[self.ai_player]:
                    color = COL_GOAL_AI
                rrect(cv, x, y + 2, x + CELL, y + CELL + 2, 9, fill=COL_CELL_SHADE, outline="")
                rrect(cv, x, y, x + CELL, y + CELL, 9, fill=color, outline="")
        if self.paths_var.get():
            for p in (0, 1):
                path = pathfinding.bfs_path(g, g.pawns[p], GOAL_ROWS[p])
                if path and len(path) > 1:
                    pts = []
                    for r, c in path:
                        x, y = cell_origin(r, c)
                        pts += [x + CELL / 2, y + CELL / 2]
                    cv.create_line(*pts, fill=PLAYER_COLOR[p], width=3, dash=(5, 4))
        if self.human_can_move():
            for r, c in g.pawn_moves():
                x, y = cell_origin(r, c)
                cv.create_oval(x + CELL / 2 - 7, y + CELL / 2 - 7, x + CELL / 2 + 7, y + CELL / 2 + 7,
                               fill=COL_DOT, outline=COL_DOT_RING, width=2)
        for (o, r, c), owner in g.walls.items():
            draw_wall(cv, wall_rect(o, r, c), WALL_COLOR[owner], WALL_LIGHT[owner])
        if self.hint_move:
            m = self.hint_move
            if m[0] == "M":
                x, y = cell_origin(m[1], m[2])
                rrect(cv, x + 3, y + 3, x + CELL - 3, y + CELL - 3, 8, fill="", outline=COL_HINT, width=4)
            else:
                draw_wall(cv, wall_rect(m[1], m[2], m[3]), COL_HINT, "#B7CBA0")
        if self.hover and self.human_can_move():
            _, o, r, c = self.hover
            ok = g.wall_error(o, r, c) is None
            x1, y1, x2, y2 = wall_rect(o, r, c)
            rrect(cv, x1, y1, x2, y2, 4, fill=COL_DOT if ok else COL_PREVIEW_BAD,
                  outline="", stipple="gray50")
        for p in (0, 1):
            r, c = g.pawns[p]
            x, y = cell_origin(r, c)
            draw_pawn(cv, x + CELL / 2, y + CELL / 2 + 3, p)


def run():
    root = tk.Tk()
    QuoridorApp(root)
    root.mainloop()
