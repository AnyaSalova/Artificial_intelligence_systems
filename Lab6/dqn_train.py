"""
dqn_train.py — Обучение DQN-агента для игры «Морской бой»
=============================================================
Запуск:  python dqn_train.py
Результат: файл dqn_model.pt  +  отчёт metrics_report.txt
"""

import random
import math
import os
import json
import time
from collections import deque
from copy import deepcopy

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

# ─── Константы игры ───────────────────────────────────────────────────────────
GRID_SIZE    = 10
SHIPS_CONFIG = [4, 3, 3, 2, 2, 2, 1, 1, 1, 1]   # суммарно 10 кораблей

# ─── Гиперпараметры DQN ───────────────────────────────────────────────────────
REPLAY_BUFFER_SIZE  = 20_000
BATCH_SIZE          = 64
GAMMA               = 0.95          # дисконт
LR                  = 0.001
TARGET_UPDATE_FREQ  = 1_000         # шагов между обновлениями целевой сети
EPS_START           = 1.0
EPS_END             = 0.01
EPS_DECAY_STEPS     = 2_000_000

TRAIN_EPISODES      = 30_000        # эпизоды обучения
EVAL_EVERY          = 3_000         # оценка каждые N эпизодов
EVAL_EPISODES       = 500           # эпизодов на каждую оценку
MODEL_PATH          = "dqn_model.pt"
METRICS_PATH        = "metrics_report.txt"

# ─── Состояние: 33 нейрона ────────────────────────────────────────────────────
#  100 клеток выстрелов (0/1/2) → сжимаем в:
#  [0..9]   — доля промахов по каждой строке (10)
#  [10..19] — доля попаданий по каждой строке (10)
#  [20]     — всего промахов (норм.)
#  [21]     — всего попаданий (норм.)
#  [22]     — кол-во оставшихся кораблей (норм.)
#  [23..32] — оставшиеся корабли по размерам 1..10 (норм.) → 10

STATE_SIZE  = 33
ACTION_SIZE = 100   # все клетки поля 10×10

# ─── Логика игры (упрощённая, без UI) ────────────────────────────────────────

def empty_grid():
    return [[0]*GRID_SIZE for _ in range(GRID_SIZE)]

def can_place(grid, r, c, size, horiz):
    for i in range(size):
        nr, nc = (r, c+i) if horiz else (r+i, c)
        if not (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE):
            return False
        for dr in [-1, 0, 1]:
            for dc in [-1, 0, 1]:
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
        tries = 0
        while not placed:
            tries += 1
            if tries > 2000:
                return random_placement()
            r     = random.randint(0, GRID_SIZE-1)
            c     = random.randint(0, GRID_SIZE-1)
            horiz = random.choice([True, False])
            if can_place(grid, r, c, size, horiz):
                cells = place_ship(grid, r, c, size, horiz, idx)
                ships.append({'id': idx, 'size': size,
                               'cells': cells, 'hits': set()})
                placed = True
    return grid, ships


class BattleEnv:
    """Среда для обучения с подкреплением — игрок стреляет по случайно
    расставленному флоту противника."""

    def reset(self):
        self.bot_grid, self.bot_ships = random_placement()
        self.shots   = [[0]*GRID_SIZE for _ in range(GRID_SIZE)]  # 0=не стрелял,1=мимо,2=попал
        self.killed  = 0
        self.steps   = 0
        self.done    = False
        return self._state()

    def step(self, action):
        """action: 0..99 → (row, col)"""
        assert not self.done
        r, c     = divmod(action, GRID_SIZE)
        reward   = 0.0
        info     = {}

        if self.shots[r][c] != 0:
            # повторный выстрел — большой штраф
            reward = -1.0
            info['repeat'] = True
            return self._state(), reward, self.done, info

        self.steps += 1
        ship_id = self.bot_grid[r][c]

        if ship_id == 0:
            self.shots[r][c] = 1     # промах
            reward = -0.5
        else:
            ship = next(s for s in self.bot_ships if s['id'] == ship_id)
            ship['hits'].add((r, c))
            self.shots[r][c] = 2
            if len(ship['hits']) == ship['size']:
                # корабль потоплен
                self.killed += 1
                reward = 1.0 + 0.5 * ship['size']  # больший корабль → больше награда
                # блокируем соседей
                for (sr, sc) in ship['cells']:
                    for dr in [-1,0,1]:
                        for dc in [-1,0,1]:
                            nr2, nc2 = sr+dr, sc+dc
                            if 0 <= nr2 < GRID_SIZE and 0 <= nc2 < GRID_SIZE \
                                    and self.shots[nr2][nc2] == 0:
                                self.shots[nr2][nc2] = 1
                info['killed'] = True
            else:
                reward = 0.5   # попадание без потопления
                info['hit'] = True

        if self.killed == len(self.bot_ships):
            self.done = True
            # бонус за скорость: чем меньше ходов — тем больше награда
            speed_bonus = max(0, (80 - self.steps) / 80.0) * 10.0
            reward += 5.0 + speed_bonus
        elif self.steps >= 80:
            self.done = True
            # штраф пропорционален числу оставшихся кораблей
            reward -= 3.0 * (len(self.bot_ships) - self.killed)

        return self._state(), reward, self.done, info

    def _state(self):
        """Вектор состояния длиной STATE_SIZE=33."""
        shots_flat = [self.shots[r][c] for r in range(GRID_SIZE) for c in range(GRID_SIZE)]
        misses  = sum(1 for v in shots_flat if v == 1)
        hits    = sum(1 for v in shots_flat if v == 2)

        # доля промахов/попаданий по строкам
        row_miss = [sum(1 for c in range(GRID_SIZE) if self.shots[r][c]==1)/GRID_SIZE
                    for r in range(GRID_SIZE)]
        row_hit  = [sum(1 for c in range(GRID_SIZE) if self.shots[r][c]==2)/GRID_SIZE
                    for r in range(GRID_SIZE)]

        # сколько кораблей каждого размера ещё живы
        remaining_sizes = [0]*10
        for ship in self.bot_ships:
            if len(ship['hits']) < ship['size']:
                remaining_sizes[ship['size']-1] += 1
        remaining_norm = [v/4.0 for v in remaining_sizes]   # max=4 (однопалубных)

        total_ships = len(self.bot_ships)
        state = (row_miss + row_hit +
                 [misses/100.0, hits/100.0,
                  (total_ships - self.killed)/total_ships] +
                 remaining_norm)
        return np.array(state, dtype=np.float32)

    def valid_actions(self):
        return [r*GRID_SIZE + c
                for r in range(GRID_SIZE)
                for c in range(GRID_SIZE)
                if self.shots[r][c] == 0]


# ─── Нейронная сеть ───────────────────────────────────────────────────────────

class DQNNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STATE_SIZE, 128), nn.ReLU(),
            nn.Linear(128, 128),        nn.ReLU(),
            nn.Linear(128, 64),         nn.ReLU(),
            nn.Linear(64, ACTION_SIZE)             # линейная выходная активация
        )

    def forward(self, x):
        return self.net(x)


# ─── Replay Buffer ────────────────────────────────────────────────────────────

class ReplayBuffer:
    def __init__(self, capacity=REPLAY_BUFFER_SIZE):
        self.buf = deque(maxlen=capacity)

    def push(self, s, a, r, s2, done):
        self.buf.append((s, a, r, s2, done))

    def sample(self, n):
        batch = random.sample(self.buf, n)
        s, a, r, s2, d = zip(*batch)
        return (torch.tensor(np.array(s),  dtype=torch.float32),
                torch.tensor(a,            dtype=torch.long),
                torch.tensor(r,            dtype=torch.float32),
                torch.tensor(np.array(s2), dtype=torch.float32),
                torch.tensor(d,            dtype=torch.float32))

    def __len__(self):
        return len(self.buf)


# ─── DQN Агент ────────────────────────────────────────────────────────────────

class DQNAgent:
    def __init__(self):
        self.device   = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.policy   = DQNNet().to(self.device)
        self.target   = DQNNet().to(self.device)
        self.target.load_state_dict(self.policy.state_dict())
        self.target.eval()

        self.optimizer = optim.Adam(self.policy.parameters(), lr=LR)
        self.loss_fn   = nn.MSELoss()
        self.buffer    = ReplayBuffer()

        self.steps         = 0   # шаги обучения (для target network)
        self.action_steps  = 0   # шаги действий (для epsilon-decay)
        self.eps           = EPS_START

    def _epsilon(self):
        """Линейное убывание ε от EPS_START до EPS_END за EPS_DECAY_STEPS шагов действий."""
        progress = min(self.action_steps / EPS_DECAY_STEPS, 1.0)
        return EPS_START + progress * (EPS_END - EPS_START)

    def choose(self, state, valid_actions):
        self.action_steps += 1
        self.eps = self._epsilon()
        if random.random() < self.eps or not valid_actions:
            return random.choice(valid_actions) if valid_actions else 0
        with torch.no_grad():
            q = self.policy(torch.tensor(state, dtype=torch.float32,
                                          device=self.device).unsqueeze(0))[0]
        # маскируем недопустимые действия
        mask = torch.full((ACTION_SIZE,), float('-inf'), device=self.device)
        for a in valid_actions:
            mask[a] = 0.0
        q = q + mask
        return int(q.argmax().item())

    def learn(self):
        if len(self.buffer) < BATCH_SIZE:
            return None
        s, a, r, s2, done = self.buffer.sample(BATCH_SIZE)
        s, a, r, s2, done = (t.to(self.device) for t in (s, a, r, s2, done))

        q_pred = self.policy(s).gather(1, a.unsqueeze(1)).squeeze(1)
        with torch.no_grad():
            q_next = self.target(s2).max(1)[0]
            q_tgt  = r + GAMMA * q_next * (1 - done)

        loss = self.loss_fn(q_pred, q_tgt)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        self.steps += 1
        if self.steps % TARGET_UPDATE_FREQ == 0:
            self.target.load_state_dict(self.policy.state_dict())

        return loss.item()

    def save(self, path=MODEL_PATH):
        torch.save(self.policy.state_dict(), path)
        print(f"  → Модель сохранена: {path}")

    def load(self, path=MODEL_PATH):
        self.policy.load_state_dict(
            torch.load(path, map_location=self.device))
        self.policy.eval()


# ─── Базовые стратегии для сравнения ─────────────────────────────────────────

class RandomStrategy:
    """Стреляет случайно."""
    def choose(self, env):
        va = env.valid_actions()
        return random.choice(va) if va else 0

class ProbabilityStrategy:
    """Вероятностная карта (аналог MinMax-бота из основной игры)."""
    def __init__(self):
        self.remaining = list(SHIPS_CONFIG)
        self.shots_set = set()
        self.hits      = []
        self.hunt_dir  = None

    def reset(self):
        self.remaining = list(SHIPS_CONFIG)
        self.shots_set = set()
        self.hits      = []
        self.hunt_dir  = None

    def choose(self, env):
        va = set(env.valid_actions())
        if self.hits:
            move = self._hunt(va)
            if move is not None:
                return move
        return self._prob_move(va)

    def register(self, action, result):
        self.shots_set.add(action)
        r, c = divmod(action, GRID_SIZE)
        if result == 'miss':
            self.hunt_dir = None
        elif result == 'hit':
            self.hits.append((r, c))
        elif result == 'kill':
            self.hits.append((r, c))
            size = len(self.hits)
            if size in self.remaining:
                self.remaining.remove(size)
            else:
                for s in sorted(self.remaining):
                    if s <= size:
                        self.remaining.remove(s); break
            for (hr, hc) in self.hits:
                for dr in [-1,0,1]:
                    for dc in [-1,0,1]:
                        self.shots_set.add((hr+dr)*GRID_SIZE + (hc+dc))
            self.hits     = []
            self.hunt_dir = None

    def _hunt(self, va):
        if len(self.hits) >= 2:
            r0,c0 = self.hits[0]; r1,c1 = self.hits[1]
            self.hunt_dir = 'h' if r0==r1 else 'v'
        if self.hunt_dir == 'h':
            row  = self.hits[0][0]
            cols = sorted(h[1] for h in self.hits)
            cands = []
            if cols[-1]+1 < GRID_SIZE: cands.append(row*GRID_SIZE + cols[-1]+1)
            if cols[0]-1  >= 0:        cands.append(row*GRID_SIZE + cols[0]-1)
            for mv in cands:
                if mv in va: return mv
        elif self.hunt_dir == 'v':
            col  = self.hits[0][1]
            rows = sorted(h[0] for h in self.hits)
            cands = []
            if rows[-1]+1 < GRID_SIZE: cands.append((rows[-1]+1)*GRID_SIZE + col)
            if rows[0]-1  >= 0:        cands.append((rows[0]-1)*GRID_SIZE  + col)
            for mv in cands:
                if mv in va: return mv
        else:
            r, c = self.hits[-1]
            for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]:
                nr, nc = r+dr, c+dc
                if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
                    mv = nr*GRID_SIZE+nc
                    if mv in va: return mv
        return None

    def _prob_move(self, va):
        prob = [0]*ACTION_SIZE
        for size in set(self.remaining):
            for r in range(GRID_SIZE):
                for c in range(GRID_SIZE):
                    for horiz in [True, False]:
                        ok = True
                        cells = []
                        for i in range(size):
                            nr = r if horiz else r+i
                            nc = c+i if horiz else c
                            if not (0<=nr<GRID_SIZE and 0<=nc<GRID_SIZE):
                                ok = False; break
                            if (nr*GRID_SIZE+nc) in self.shots_set:
                                ok = False; break
                            cells.append(nr*GRID_SIZE+nc)
                        if ok:
                            for cell in cells:
                                prob[cell] += 1
        best, best_val = None, -1
        parity = 0
        for a in va:
            r, c = divmod(a, GRID_SIZE)
            if (r+c) % 2 == parity and prob[a] > best_val:
                best_val = prob[a]; best = a
        if best is None:
            for a in va:
                if prob[a] > best_val:
                    best_val = prob[a]; best = a
        return best if best is not None else (list(va)[0] if va else 0)


# ─── Функция оценки ───────────────────────────────────────────────────────────

def evaluate_agent(agent, n=EVAL_EPISODES):
    env   = BattleEnv()
    wins  = losses = 0
    total_ships = total_steps = 0

    for _ in range(n):
        state = env.reset()
        done  = False
        while not done:
            va     = env.valid_actions()
            action = agent.choose(state, va)
            state, _, done, _ = env.step(action)
        won = env.killed == len(env.bot_ships)
        wins   += int(won)
        losses += int(not won)
        total_ships += env.killed
        total_steps += env.steps

    return {
        'wins':   wins   / n * 100,
        'losses': losses / n * 100,
        'draws':  0.0,
        'avg_ships': total_ships / n,
        'avg_steps': total_steps / n,
    }

def evaluate_strategy(name, strategy_cls, n=EVAL_EPISODES):
    env = BattleEnv()
    wins = losses = 0
    total_ships = total_steps = 0

    for _ in range(n):
        state = env.reset()
        done  = False
        if hasattr(strategy_cls, 'reset'):
            strategy_cls.reset()
        while not done:
            action = strategy_cls.choose(env)
            old_killed = env.killed
            state, _, done, info = env.step(action)
            # регистрируем результат для вероятностной стратегии
            if hasattr(strategy_cls, 'register'):
                r, c = divmod(action, GRID_SIZE)
                if 'repeat' in info:
                    pass
                elif 'killed' in info:
                    strategy_cls.register(action, 'kill')
                elif 'hit' in info:
                    strategy_cls.register(action, 'hit')
                else:
                    strategy_cls.register(action, 'miss')
        won = env.killed == len(env.bot_ships)
        wins   += int(won)
        losses += int(not won)
        total_ships += env.killed
        total_steps += env.steps

    return {
        'wins':   wins   / n * 100,
        'losses': losses / n * 100,
        'draws':  0.0,
        'avg_ships': total_ships / n,
        'avg_steps': total_steps / n,
    }


# ─── Обучение ─────────────────────────────────────────────────────────────────

def train():
    print("=" * 60)
    print("  Обучение DQN-агента для «Морского боя»")
    print(f"  Устройство: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"  Эпизодов: {TRAIN_EPISODES:,}  |  Replay buffer: {REPLAY_BUFFER_SIZE:,}")
    print("=" * 60)

    agent = DQNAgent()
    env   = BattleEnv()

    history = []       # (episode, wins%, avg_ships, avg_steps)
    t0      = time.time()

    for ep in range(1, TRAIN_EPISODES + 1):
        state = env.reset()
        done  = False

        while not done:
            va     = env.valid_actions()
            action = agent.choose(state, va)
            next_s, reward, done, _ = env.step(action)
            agent.buffer.push(state, action, reward, next_s, done)
            agent.learn()
            state = next_s

        # ── вывод прогресса
        if ep % 1000 == 0:
            elapsed = time.time() - t0
            print(f"  Эп. {ep:>6,} / {TRAIN_EPISODES:,}  |  "
                  f"ε={agent.eps:.3f}  |  "
                  f"буфер={len(agent.buffer):>6,}  |  "
                  f"время={elapsed:.0f}с")

        # ── промежуточная оценка
        if ep % EVAL_EVERY == 0:
            m = evaluate_agent(agent)
            history.append((ep, m['wins'], m['avg_ships'], m['avg_steps']))
            print(f"\n  ── Оценка на {ep:,} эп.: "
                  f"Побед={m['wins']:.1f}%  "
                  f"Кораблей={m['avg_ships']:.2f}  "
                  f"Ходов={m['avg_steps']:.1f}\n")

    agent.save()

    # ─── Финальное сравнение стратегий ───────────────────────────────────────
    print("\n" + "=" * 60)
    print("  Сравнение стратегий (по 500 партий)")
    print("=" * 60)

    rand_strat = RandomStrategy()
    prob_strat = ProbabilityStrategy()

    results = {
        'DQN (обученный)':         evaluate_agent(agent),
        'Случайная стратегия':     evaluate_strategy('random',      rand_strat),
        'Вероятностная (MinMax)':  evaluate_strategy('probability', prob_strat),
    }

    lines = []
    lines.append("=" * 60)
    lines.append("  ОТЧЁТ: Сравнение стратегий «Морской бой»")
    lines.append("=" * 60)
    header = f"{'Стратегия':<28} {'Побед%':>7} {'Поражений%':>11} {'Кораблей':>9} {'Ходов':>7}"
    lines.append(header)
    lines.append("-" * 60)
    for name, m in results.items():
        lines.append(
            f"{name:<28} {m['wins']:>7.1f} {m['losses']:>11.1f} "
            f"{m['avg_ships']:>9.2f} {m['avg_steps']:>7.1f}"
        )
    lines.append("-" * 60)
    lines.append("")
    lines.append("История обучения DQN:")
    lines.append(f"{'Эпизод':>8} {'Побед%':>8} {'Кораблей':>10} {'Ходов':>8}")
    for ep, w, sh, st in history:
        lines.append(f"{ep:>8,} {w:>8.1f} {sh:>10.2f} {st:>8.1f}")

    report = "\n".join(lines)
    print(report)
    with open(METRICS_PATH, 'w', encoding='utf-8') as f:
        f.write(report)
    print(f"\n  Отчёт сохранён: {METRICS_PATH}")

    return agent, results


# ─── Точка входа ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    train()