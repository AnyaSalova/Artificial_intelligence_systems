import tkinter as tk
from tkinter import messagebox, simpledialog
import random
import json
import os
import hashlib
from copy import deepcopy
import numpy as np

# ── Опциональный импорт PyTorch (нужен для NeuralBot) ──
try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

# ─── Константы ────────────────────────────────────────────────────────────────
GRID_SIZE   = 10
CELL_SIZE   = 42
MARGIN      = 50
LABELS_ROWS = ['А','Б','В','Г','Д','Е','Ж','З','И','К']
LABELS_COLS = [str(i) for i in range(1, 11)]

SHIPS_CONFIG = [4, 3, 3, 2, 2, 2, 1, 1, 1, 1]   # палубы кораблей

USERS_FILE = "users.json"

# Цвета (морская тема)
BG_MAIN     = "#0a1628"
BG_PANEL    = "#0d1f3c"
BG_CELL     = "#0e3460"
COLOR_SHIP  = "#4a9eff"
COLOR_HIT   = "#e84343"
COLOR_MISS  = "#95a5c0"
COLOR_KILL  = "#ff6b35"
COLOR_HOVER = "#1a5490"
COLOR_PROB  = "#1e6b2e"
COLOR_TEXT  = "#c8deff"
COLOR_GOLD  = "#ffd700"
COLOR_GREEN = "#2ecc71"

# ─── Утилиты ──────────────────────────────────────────────────────────────────
def hash_password(pwd):
    return hashlib.sha256(pwd.encode()).hexdigest()

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    return {}

def save_users(users):
    with open(USERS_FILE, 'w', encoding='utf-8') as f:
        json.dump(users, f, ensure_ascii=False, indent=2)

# ─── Логика поля ──────────────────────────────────────────────────────────────
def empty_grid():
    return [[0]*GRID_SIZE for _ in range(GRID_SIZE)]

def can_place(grid, r, c, size, horiz):
    for i in range(size):
        nr, nc = (r, c+i) if horiz else (r+i, c)
        if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE):
            return False
        for dr in [-1,0,1]:
            for dc in [-1,0,1]:
                rr, cc = nr+dr, nc+dc
                if 0 <= rr < GRID_SIZE and 0 <= cc < GRID_SIZE and grid[rr][cc] != 0:
                    return False
    return True

def place_ship(grid, r, c, size, horiz, ship_id):
    cells = []
    for i in range(size):
        nr, nc = (r, c+i) if horiz else (r+i, c)
        grid[nr][nc] = ship_id
        cells.append((nr, nc))
    return cells

def random_placement():
    grid = empty_grid()
    ships = []
    for idx, size in enumerate(SHIPS_CONFIG, 1):
        placed = False
        attempts = 0
        while not placed:
            attempts += 1
            if attempts > 1000:
                return random_placement()   # рестарт при зависании
            r = random.randint(0, GRID_SIZE-1)
            c = random.randint(0, GRID_SIZE-1)
            horiz = random.choice([True, False])
            if can_place(grid, r, c, size, horiz):
                cells = place_ship(grid, r, c, size, horiz, idx)
                ships.append({'id': idx, 'size': size, 'cells': cells, 'hits': set()})
                placed = True
    return grid, ships

# ─── Алгоритм бота (Minimax / Probability Density) ───────────────────────────
class BotAI:
    """
    Бот реализует стратегию на основе принципов минимакс:
    - Строит карту вероятностей: для каждой клетки считает,
      сколько способов разместить оставшиеся корабли через неё.
    - Выбирает клетку с максимальной вероятностью (max-узел).
    - В режиме охоты (после попадания) доминирует направление —
      минимизируются бессмысленные ходы (min-ветвь обрезается).
    """
    def __init__(self):
        self.shots      = set()          # уже сделанные выстрелы
        self.hits       = []             # клетки с попаданиями (не уничтожены)
        self.killed     = set()          # клетки уничтоженных кораблей
        self.remaining  = list(SHIPS_CONFIG)  # оставшиеся корабли (размеры)
        self.hunt_dir   = None           # направление охоты
        self.hunt_start = None           # первое попадание в серии

    # ── публичный метод ──────────────────────────────────────────────────────
    def choose(self):
        if self.hits:
            move = self._hunt_mode()
            if move:
                return move
        return self._probability_move()

    def register_shot(self, r, c, result):
        """result: 'miss' | 'hit' | 'kill'"""
        self.shots.add((r, c))
        if result == 'miss':
            self.hunt_dir = None
        elif result == 'hit':
            self.hits.append((r, c))
            if self.hunt_start is None:
                self.hunt_start = (r, c)
        elif result == 'kill':
            self.hits.append((r, c))
            # определяем какой корабль убит — по длине серии попаданий
            self._register_kill()

    # ── приватные методы ─────────────────────────────────────────────────────
    def _register_kill(self):
        # попытка определить размер убитого корабля
        size = len(self.hits)
        if size in self.remaining:
            self.remaining.remove(size)
        else:
            # ищем ближайший подходящий
            for s in sorted(self.remaining):
                if s <= size:
                    self.remaining.remove(s)
                    break
        for cell in self.hits:
            self.killed.add(cell)
            # блокируем соседей
            r, c = cell
            for dr in [-1,0,1]:
                for dc in [-1,0,1]:
                    self.shots.add((r+dr, c+dc))
        self.hits       = []
        self.hunt_dir   = None
        self.hunt_start = None

    def _hunt_mode(self):
        """Охота: продолжаем серию попаданий."""
        if len(self.hits) >= 2:
            # определяем направление по двум точкам
            r0,c0 = self.hits[0]
            r1,c1 = self.hits[1]
            if r0 == r1:
                self.hunt_dir = 'h'
            else:
                self.hunt_dir = 'v'

        if self.hunt_dir == 'h':
            row = self.hits[0][0]
            cols = sorted(h[1] for h in self.hits)
            cands = []
            if cols[-1]+1 < GRID_SIZE: cands.append((row, cols[-1]+1))
            if cols[0]-1  >= 0:        cands.append((row, cols[0]-1))
            for mv in cands:
                if mv not in self.shots:
                    return mv
        elif self.hunt_dir == 'v':
            col = self.hits[0][1]
            rows = sorted(h[0] for h in self.hits)
            cands = []
            if rows[-1]+1 < GRID_SIZE: cands.append((rows[-1]+1, col))
            if rows[0]-1  >= 0:        cands.append((rows[0]-1, col))
            for mv in cands:
                if mv not in self.shots:
                    return mv
        else:
            # одиночное попадание — стреляем вокруг
            r, c = self.hits[-1]
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                mv = (r+dr, c+dc)
                if 0 <= mv[0] < GRID_SIZE and 0 <= mv[1] < GRID_SIZE \
                        and mv not in self.shots:
                    return mv
        return None

    def _probability_move(self):
        """
        Minimax: строим карту вероятностей — для каждой свободной клетки
        считаем, сколько позиций оставшихся кораблей через неё проходит.
        Выбираем клетку с МАКСИМАЛЬНЫМ значением (max-узел минимакса).
        """
        prob = [[0]*GRID_SIZE for _ in range(GRID_SIZE)]
        for size in set(self.remaining):
            for r in range(GRID_SIZE):
                for c in range(GRID_SIZE):
                    for horiz in [True, False]:
                        if self._can_fit(r, c, size, horiz):
                            for i in range(size):
                                nr = r if horiz else r+i
                                nc = c+i if horiz else c
                                prob[nr][nc] += 1

        best_val  = -1
        best_move = None
        # шахматное смещение — дополнительная эвристика (обрезка min-ветвей)
        parity = 0
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                if (r+c) % 2 == parity and (r,c) not in self.shots:
                    if prob[r][c] > best_val:
                        best_val  = prob[r][c]
                        best_move = (r, c)
        if best_move is None:
            # fallback без шахматного паритета
            for r in range(GRID_SIZE):
                for c in range(GRID_SIZE):
                    if (r,c) not in self.shots and prob[r][c] > best_val:
                        best_val  = prob[r][c]
                        best_move = (r, c)
        return best_move

    def _can_fit(self, r, c, size, horiz):
        for i in range(size):
            nr = r if horiz else r+i
            nc = c+i if horiz else c
            if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE):
                return False
            if (nr, nc) in self.shots and (nr, nc) not in self.killed:
                return False   # промах или живое попадание — не подходит
        return True



# ─── NeuralBot: бот на основе обученной DQN-модели ───────────────────────────

STATE_SIZE_DQN  = 33
ACTION_SIZE_DQN = 100
MODEL_PATH_DEFAULT = "dqn_model.pt"


class _DQNNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_SIZE_DQN, 128), nn.ReLU(),
            nn.Linear(128, 128),            nn.ReLU(),
            nn.Linear(128, 64),             nn.ReLU(),
            nn.Linear(64, ACTION_SIZE_DQN)
        )

    def forward(self, x):
        return self.net(x)


class NeuralBot:
    """
    Бот на основе обученной DQN-модели.
    Если модель не найдена или PyTorch недоступен — автоматически
    переключается на вероятностный алгоритм (BotAI).
    """
    def __init__(self, model_path=MODEL_PATH_DEFAULT):
        self._use_neural = False
        self._fallback   = BotAI()
        self.shots       = set()
        self._shots_grid = [[0]*GRID_SIZE for _ in range(GRID_SIZE)]

        if not TORCH_AVAILABLE:
            return
        if not os.path.exists(model_path):
            return
        try:
            self._device = torch.device("cpu")
            self._net    = _DQNNet().to(self._device)
            self._net.load_state_dict(
                torch.load(model_path, map_location=self._device, weights_only=True))
            self._net.eval()
            self._use_neural = True
        except Exception as e:
            print(f"NeuralBot: не удалось загрузить модель ({e}), используется BotAI")

    def _state(self):
        row_miss = [
            sum(1 for c in range(GRID_SIZE) if self._shots_grid[r][c] == 1) / GRID_SIZE
            for r in range(GRID_SIZE)
        ]
        row_hit = [
            sum(1 for c in range(GRID_SIZE) if self._shots_grid[r][c] == 2) / GRID_SIZE
            for r in range(GRID_SIZE)
        ]
        flat   = [self._shots_grid[r][c]
                  for r in range(GRID_SIZE) for c in range(GRID_SIZE)]
        misses = sum(1 for v in flat if v == 1)
        hits   = sum(1 for v in flat if v == 2)
        rem_sizes = [0] * 10
        state = (row_miss + row_hit +
                 [misses / 100.0, hits / 100.0, 1.0] +
                 [v / 4.0 for v in rem_sizes])
        return np.array(state, dtype=np.float32)

    def _valid(self):
        return [r * GRID_SIZE + c
                for r in range(GRID_SIZE)
                for c in range(GRID_SIZE)
                if self._shots_grid[r][c] == 0]

    def choose(self):
        if not self._use_neural:
            return self._fallback.choose()
        valid = self._valid()
        if not valid:
            return None
        state = self._state()
        with torch.no_grad():
            q = self._net(
                torch.tensor(state, dtype=torch.float32).unsqueeze(0))[0]
        mask = torch.full((ACTION_SIZE_DQN,), float("-inf"))
        for a in valid:
            mask[a] = 0.0
        q = q + mask
        action = int(q.argmax().item())
        return divmod(action, GRID_SIZE)   # (row, col)

    def register_shot(self, r, c, result):
        self.shots.add((r, c))
        if not self._use_neural:
            self._fallback.register_shot(r, c, result)
            return
        code = {"miss": 1, "hit": 2, "kill": 3}
        self._shots_grid[r][c] = code.get(result, 1)
        if result == "kill":
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    nr2, nc2 = r + dr, c + dc
                    if (0 <= nr2 < GRID_SIZE and 0 <= nc2 < GRID_SIZE
                            and self._shots_grid[nr2][nc2] == 0):
                        self._shots_grid[nr2][nc2] = 1

    @property
    def using_neural(self):
        return self._use_neural

# ─── Окно авторизации ─────────────────────────────────────────────────────────
class AuthWindow(tk.Toplevel):
    def __init__(self, master, callback):
        super().__init__(master)
        self.title("Морской Бой — Вход")
        self.resizable(False, False)
        self.configure(bg=BG_MAIN)
        self.callback = callback
        self.users = load_users()
        self._build()
        self.grab_set()

    def _build(self):
        tk.Label(self, text="⚓  МОРСКОЙ БОЙ", font=("Georgia", 22, "bold"),
                 bg=BG_MAIN, fg=COLOR_GOLD).pack(pady=(30,5))
        tk.Label(self, text="Авторизация", font=("Georgia", 13),
                 bg=BG_MAIN, fg=COLOR_TEXT).pack(pady=(0,20))

        frame = tk.Frame(self, bg=BG_PANEL, padx=30, pady=25,
                         relief='ridge', bd=2)
        frame.pack(padx=40, pady=10)

        for text, attr in [("Логин:", "e_login"), ("Пароль:", "e_pass")]:
            tk.Label(frame, text=text, bg=BG_PANEL, fg=COLOR_TEXT,
                     font=("Consolas", 11)).pack(anchor='w')
            e = tk.Entry(frame, width=22, font=("Consolas", 12),
                         bg="#0e2a52", fg=COLOR_TEXT, insertbackground=COLOR_TEXT,
                         show="*" if "аро" in text else "")
            e.pack(pady=(0,10), ipady=4)
            setattr(self, attr, e)

        btn_kw = dict(font=("Georgia", 11, "bold"), width=14,
                      relief='flat', cursor='hand2')
        tk.Button(frame, text="Войти", bg="#1a5490", fg="white",
                  command=self._login, **btn_kw).pack(pady=(5,4))
        tk.Button(frame, text="Регистрация", bg="#1e6b2e", fg="white",
                  command=self._do_register, **btn_kw).pack()

    def _login(self):
        login = self.e_login.get().strip()
        pwd   = self.e_pass.get()
        if login in self.users and self.users[login] == hash_password(pwd):
            self.destroy()
            self.callback(login)
        else:
            messagebox.showerror("Ошибка", "Неверный логин или пароль", parent=self)

    def _do_register(self):
        login = self.e_login.get().strip()
        pwd   = self.e_pass.get()
        if not login or not pwd:
            messagebox.showwarning("Внимание", "Заполните все поля", parent=self)
            return
        if login in self.users:
            messagebox.showerror("Ошибка", "Такой пользователь уже существует", parent=self)
            return
        self.users[login] = hash_password(pwd)
        save_users(self.users)
        messagebox.showinfo("Успех", f"Пользователь «{login}» зарегистрирован!", parent=self)

# ─── Главное окно игры ────────────────────────────────────────────────────────
class BattleshipApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Морской Бой")
        self.configure(bg=BG_MAIN)
        self.resizable(False, False)
        self.username  = None
        self.withdraw()
        AuthWindow(self, self._start_game)
        self.mainloop()

    # ── инициализация после логина ──────────────────────────────────────────
    def _start_game(self, username):
        self.username = username
        self.deiconify()
        self._init_state()
        self._build_ui()
        self._new_game()

    def _init_state(self):
        self.player_grid  = None    # сетка игрока (ship_id | 0)
        self.player_ships = []
        self.bot_grid     = None
        self.bot_ships    = []
        self.player_shots = empty_grid()   # выстрелы игрока по боту
        self.bot_shots    = empty_grid()   # выстрелы бота по игроку
        self.bot_ai       = None
        self.game_active  = False
        self.player_turn  = True
        self.placing      = False
        self.place_ship_idx   = 0
        self.place_horiz      = True
        self.hover_cell       = None

    # ── UI ──────────────────────────────────────────────────────────────────
    def _build_ui(self):
        # очистка предыдущего UI
        for w in self.winfo_children():
            if not isinstance(w, tk.Toplevel):
                w.destroy()

        # ── заголовок
        hdr = tk.Frame(self, bg=BG_MAIN)
        hdr.pack(fill='x', padx=20, pady=(12,4))
        tk.Label(hdr, text="⚓  МОРСКОЙ БОЙ", font=("Georgia", 22, "bold"),
                 bg=BG_MAIN, fg=COLOR_GOLD).pack(side='left')
        self.bot_mode_var = tk.StringVar(value="")
        tk.Label(hdr, textvariable=self.bot_mode_var,
                 font=("Consolas", 10), bg=BG_MAIN, fg=COLOR_GOLD).pack(side='right', padx=(0,16))
        tk.Label(hdr, text=f"Игрок: {self.username}",
                 font=("Consolas", 12), bg=BG_MAIN, fg=COLOR_TEXT).pack(side='right')

        # ── кнопки управления
        ctrl = tk.Frame(self, bg=BG_MAIN)
        ctrl.pack(pady=4)
        btn_kw = dict(font=("Consolas", 10, "bold"), relief='flat',
                      cursor='hand2', padx=12, pady=5)
        self.btn_new     = tk.Button(ctrl, text="Новая игра",  bg="#1a5490", fg="white",
                                     command=self._new_game, **btn_kw)
        self.btn_auto    = tk.Button(ctrl, text="Авторасстановка", bg="#1e6b2e", fg="white",
                                     command=self._auto_place, **btn_kw)
        self.btn_start   = tk.Button(ctrl, text="▶  Начать бой", bg=COLOR_HIT, fg="white",
                                     command=self._start_battle, state='disabled', **btn_kw)
        for b in [self.btn_new, self.btn_auto, self.btn_start]:
            b.pack(side='left', padx=4)

        # ── поля
        boards = tk.Frame(self, bg=BG_MAIN)
        boards.pack(padx=20, pady=8)

        left_frame = tk.Frame(boards, bg=BG_MAIN)
        left_frame.grid(row=0, column=0, padx=15)
        tk.Label(left_frame, text="Ваше поле", font=("Georgia", 13, "bold"),
                 bg=BG_MAIN, fg=COLOR_TEXT).pack()
        self.canvas_player = tk.Canvas(
            left_frame,
            width=MARGIN + GRID_SIZE*CELL_SIZE + 10,
            height=MARGIN + GRID_SIZE*CELL_SIZE + 10,
            bg=BG_MAIN, highlightthickness=0)
        self.canvas_player.pack()

        right_frame = tk.Frame(boards, bg=BG_MAIN)
        right_frame.grid(row=0, column=1, padx=15)
        tk.Label(right_frame, text="Поле противника", font=("Georgia", 13, "bold"),
                 bg=BG_MAIN, fg=COLOR_TEXT).pack()
        self.canvas_bot = tk.Canvas(
            right_frame,
            width=MARGIN + GRID_SIZE*CELL_SIZE + 10,
            height=MARGIN + GRID_SIZE*CELL_SIZE + 10,
            bg=BG_MAIN, highlightthickness=0)
        self.canvas_bot.pack()

        # ── строка статуса
        self.status_var = tk.StringVar(value="")
        tk.Label(self, textvariable=self.status_var,
                 font=("Consolas", 11), bg=BG_MAIN, fg=COLOR_GREEN,
                 wraplength=820, justify='center').pack(pady=(4,10))

        # ── события мыши
        self.canvas_player.bind("<Motion>",         self._on_player_hover)
        self.canvas_player.bind("<Button-1>",       self._on_player_click)
        self.canvas_player.bind("<Button-3>",       self._on_player_rclick)
        self.canvas_player.bind("<Leave>",          lambda e: self._clear_hover())
        self.canvas_bot.bind("<Button-1>",          self._on_bot_click)

    # ── новая игра ───────────────────────────────────────────────────────────
    def _new_game(self):
        self._init_state()
        self.placing       = True
        self.place_ship_idx = 0
        self.btn_start.config(state='disabled')
        self._status(f"Расставьте корабли. Следующий корабль: {SHIPS_CONFIG[0]}-палубный. "
                     f"ПКМ на своём поле — повернуть корабль. Или нажмите «Авторасстановка».")
        self.player_grid = empty_grid()
        self.bot_grid, self.bot_ships = random_placement()
        self.bot_ai = NeuralBot()
        bot_label = "🤖 DQN-нейросеть" if self.bot_ai.using_neural else "🧮 MinMax-алгоритм"
        self._bot_type_label = bot_label
        if hasattr(self, "bot_mode_var"):
            self.bot_mode_var.set(f"Противник: {bot_label}")
        self._draw_player()
        self._draw_bot()

    def _auto_place(self):
        if not self.placing and self.game_active:
            return
        self.player_grid, self.player_ships = random_placement()
        self.placing       = False
        self.place_ship_idx = len(SHIPS_CONFIG)
        self.btn_start.config(state='normal')
        self._status("Корабли расставлены автоматически. Нажмите «Начать бой».")
        self._draw_player()

    def _rotate(self):
        self.place_horiz = not self.place_horiz
        direction = "горизонтально" if self.place_horiz else "вертикально"
        self._status(f"Ориентация: {direction}")
        self._draw_player()

    def _start_battle(self):
        if not self.player_ships:
            messagebox.showwarning("Внимание", "Сначала расставьте корабли!")
            return
        self.game_active  = True
        self.placing      = False
        self.player_turn  = random.choice([True, False])
        self.btn_auto.config(state='disabled')
        self.btn_start.config(state='disabled')
        if self.player_turn:
            self._status("⚔  Ваш ход! Нажмите на клетку на поле противника.")
        else:
            self._status("⚔  Первый ход у компьютера...")
            self.after(600, self._bot_turn)

    # ── отрисовка ────────────────────────────────────────────────────────────
    def _draw_player(self):
        c = self.canvas_player
        c.delete("all")
        self._draw_grid_base(c)
        if self.player_grid:
            for r in range(GRID_SIZE):
                for col in range(GRID_SIZE):
                    val = self.player_grid[r][col]
                    if val != 0:
                        self._fill_cell(c, r, col, COLOR_SHIP)
            # подсветка ударов по игроку
            for r in range(GRID_SIZE):
                for col in range(GRID_SIZE):
                    s = self.bot_shots[r][col]
                    if s == 1:   self._fill_cell(c, r, col, COLOR_MISS, sym="•")
                    elif s == 2: self._fill_cell(c, r, col, COLOR_HIT,  sym="✕")
                    elif s == 3: self._fill_cell(c, r, col, COLOR_KILL, sym="✕")
        # предпросмотр расстановки
        if self.placing and self.hover_cell and self.place_ship_idx < len(SHIPS_CONFIG):
            r, col = self.hover_cell
            size   = SHIPS_CONFIG[self.place_ship_idx]
            ok     = can_place(self.player_grid, r, col, size, self.place_horiz)
            color  = "#2ecc71" if ok else "#e74c3c"
            for i in range(size):
                nr = r if self.place_horiz else r+i
                nc = col+i if self.place_horiz else col
                if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                    self._fill_cell(c, nr, nc, color, alpha=True)

    def _draw_bot(self):
        c = self.canvas_bot
        c.delete("all")
        self._draw_grid_base(c)
        for r in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                s = self.player_shots[r][col]
                if s == 1:   self._fill_cell(c, r, col, COLOR_MISS, sym="•")
                elif s == 2: self._fill_cell(c, r, col, COLOR_HIT,  sym="✕")
                elif s == 3:
                    self._fill_cell(c, r, col, COLOR_KILL, sym="✕")

    def _draw_grid_base(self, canvas):
        # буквы строк
        for i, lbl in enumerate(LABELS_ROWS):
            x = MARGIN//2
            y = MARGIN + i*CELL_SIZE + CELL_SIZE//2
            canvas.create_text(x, y, text=lbl, fill=COLOR_TEXT,
                                font=("Consolas", 10, "bold"))
        # цифры столбцов
        for j, lbl in enumerate(LABELS_COLS):
            x = MARGIN + j*CELL_SIZE + CELL_SIZE//2
            y = MARGIN//2
            canvas.create_text(x, y, text=lbl, fill=COLOR_TEXT,
                                font=("Consolas", 10, "bold"))
        # клетки
        for r in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                x1 = MARGIN + col*CELL_SIZE
                y1 = MARGIN + r*CELL_SIZE
                x2, y2 = x1+CELL_SIZE, y1+CELL_SIZE
                canvas.create_rectangle(x1, y1, x2, y2,
                                        fill=BG_CELL, outline="#1a3d6b", width=1)

    def _fill_cell(self, canvas, r, col, color, sym=None, alpha=False):
        x1 = MARGIN + col*CELL_SIZE + 1
        y1 = MARGIN + r*CELL_SIZE   + 1
        x2 = x1 + CELL_SIZE - 2
        y2 = y1 + CELL_SIZE - 2
        canvas.create_rectangle(x1, y1, x2, y2, fill=color,
                                 outline=color if alpha else "#1a3d6b")
        if sym:
            canvas.create_text((x1+x2)//2, (y1+y2)//2, text=sym,
                                fill="white", font=("Consolas", 14, "bold"))

    # ── события ──────────────────────────────────────────────────────────────
    def _cell_from_event(self, event):
        col = (event.x - MARGIN) // CELL_SIZE
        r   = (event.y - MARGIN) // CELL_SIZE
        if 0 <= r < GRID_SIZE and 0 <= col < GRID_SIZE:
            return r, col
        return None

    def _on_player_hover(self, event):
        if not self.placing: return
        cell = self._cell_from_event(event)
        if cell != self.hover_cell:
            self.hover_cell = cell
            self._draw_player()

    def _clear_hover(self):
        self.hover_cell = None
        self._draw_player()

    def _on_player_rclick(self, event):
        if not self.placing: return
        self._rotate()

    def _on_player_click(self, event):
        if not self.placing: return
        cell = self._cell_from_event(event)
        if cell is None: return
        r, col = cell
        if self.place_ship_idx >= len(SHIPS_CONFIG): return
        size = SHIPS_CONFIG[self.place_ship_idx]
        if can_place(self.player_grid, r, col, size, self.place_horiz):
            cells = place_ship(self.player_grid, r, col, size, self.place_horiz,
                               self.place_ship_idx+1)
            self.player_ships.append({'id': self.place_ship_idx+1,
                                       'size': size, 'cells': cells, 'hits': set()})
            self.place_ship_idx += 1
            if self.place_ship_idx >= len(SHIPS_CONFIG):
                self.placing = False
                self.btn_start.config(state='normal')
                self._status("Все корабли расставлены! Нажмите «Начать бой».")
            else:
                next_size = SHIPS_CONFIG[self.place_ship_idx]
                self._status(f"Следующий корабль: {next_size}-палубный.")
            self._draw_player()

    def _on_bot_click(self, event):
        if not self.game_active or not self.player_turn: return
        cell = self._cell_from_event(event)
        if cell is None: return
        r, col = cell
        if self.player_shots[r][col] != 0: return
        self._player_shoot(r, col)

    # ── выстрелы ─────────────────────────────────────────────────────────────
    def _player_shoot(self, r, c):
        result, ship = self._check_hit(r, c, self.bot_ships, self.bot_grid)
        self.player_shots[r][c] = {'miss':1,'hit':2,'kill':3}[result]
        self._draw_bot()
        if result == 'miss':
            self._status(f"Вы выстрелили в {LABELS_ROWS[r]}{c+1} — Промах!")
            self.player_turn = False
            self.after(700, self._bot_turn)
        elif result == 'hit':
            self._status(f"Вы выстрелили в {LABELS_ROWS[r]}{c+1} — Попадание! Стреляйте ещё.")
        elif result == 'kill':
            self._mark_around_ship(ship, self.player_shots, is_player_shooting=True)
            self._status(f"Вы выстрелили в {LABELS_ROWS[r]}{c+1} — Корабль уничтожен!")
            self._draw_bot()
            if self._check_win(self.bot_ships):
                self._end_game(winner="player")
                return

    def _bot_turn(self):
        if not self.game_active: return
        move = self.bot_ai.choose()
        if move is None: return
        r, c = move
        result, ship = self._check_hit(r, c, self.player_ships, self.player_grid)
        self.bot_ai.register_shot(r, c, result)
        self.bot_shots[r][c] = {'miss':1,'hit':2,'kill':3}[result]
        self._draw_player()
        if result == 'miss':
            self._status(f"Компьютер выстрелил в {LABELS_ROWS[r]}{c+1} — Промах! Ваш ход.")
            self.player_turn = True
        elif result == 'hit':
            self._status(f"Компьютер выстрелил в {LABELS_ROWS[r]}{c+1} — Попадание!")
            self.after(700, self._bot_turn)
        elif result == 'kill':
            self._mark_around_ship(ship, self.bot_shots, is_player_shooting=False)
            self._status(f"Компьютер выстрелил в {LABELS_ROWS[r]}{c+1} — Ваш корабль уничтожен!")
            self._draw_player()
            if self._check_win(self.player_ships):
                self._end_game(winner="bot")
                return
            self.after(700, self._bot_turn)

    # ── вспомогательная логика ───────────────────────────────────────────────
    def _check_hit(self, r, c, ships, grid):
        ship_id = grid[r][c]
        if ship_id == 0:
            return 'miss', None
        ship = next(s for s in ships if s['id'] == ship_id)
        ship['hits'].add((r, c))
        if len(ship['hits']) == ship['size']:
            return 'kill', ship
        return 'hit', ship

    def _mark_around_ship(self, ship, shots_grid, is_player_shooting):
        for (r, c) in ship['cells']:
            for dr in [-1,0,1]:
                for dc in [-1,0,1]:
                    nr, nc = r+dr, c+dc
                    if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE \
                            and shots_grid[nr][nc] == 0:
                        shots_grid[nr][nc] = 1   # промах вокруг убитого
        # пометить все клетки корабля как убитые
        for (r, c) in ship['cells']:
            shots_grid[r][c] = 3

    def _check_win(self, ships):
        return all(len(s['hits']) == s['size'] for s in ships)

    def _end_game(self, winner):
        self.game_active = False
        if winner == "player":
            msg = f"🎉 Поздравляем, {self.username}!\nВы победили! Все корабли противника уничтожены."
            self._status("🎉 Победа! Все корабли противника уничтожены.")
        else:
            msg = f"💀 Компьютер победил!\nВсе ваши корабли уничтожены."
            self._status("💀 Поражение. Компьютер уничтожил все ваши корабли.")
        # показать поля бота
        self._reveal_bot()
        messagebox.showinfo("Игра окончена", msg)

    def _reveal_bot(self):
        """Показать все корабли бота после конца игры."""
        c = self.canvas_bot
        for r in range(GRID_SIZE):
            for col in range(GRID_SIZE):
                if self.bot_grid[r][col] != 0 and self.player_shots[r][col] == 0:
                    self._fill_cell(c, r, col, "#2c5f8a")

    def _status(self, text):
        self.status_var.set(text)


# ─── Точка входа ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    BattleshipApp()