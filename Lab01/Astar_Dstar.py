"""
Lab 1: Grid Path Planning with A* and D* Lite
---------------------------------------------
Scenario
    A robot must drive from START to GOAL on a 2D grid. It starts with a map
    that contains the main walls but NOT some hidden obstacles. The robot has a
    small sensor (radius SENSE_RADIUS) and discovers the hidden obstacles only
    when it gets close to them, so it has to re-plan while moving.

Two planners are compared on exactly the same world:
    1. A*       : re-runs a full search from the robot's position whenever a newly
                  discovered obstacle blocks the current path.
    2. D* Lite  : keeps its search information and repairs only the part of the
                  plan that is affected by the change (incremental re-planning).

Grid: 4-connected, every move costs 1, heuristic = Manhattan distance.
Coordinates are (row, col).

Run:
    python lab1_astar_dstar.py            # saves figures in ./results and shows them
    python lab1_astar_dstar.py --no-show  # only save the figures

Requires: numpy, matplotlib
"""

import argparse
import heapq
import math
import os

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

INF = math.inf
MOVES = [(1, 0), (-1, 0), (0, 1), (0, -1)]
SENSE_RADIUS = 3


# --------------------------------------------------------------------------- #
# Grid helpers
# --------------------------------------------------------------------------- #
def manhattan(a, b):
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def neighbors(grid, p):
    """All in-bounds 4-connected neighbours of p (obstacle or not)."""
    out = []
    for dr, dc in MOVES:
        r, c = p[0] + dr, p[1] + dc
        if 0 <= r < grid.shape[0] and 0 <= c < grid.shape[1]:
            out.append((r, c))
    return out


def edge_cost(grid, a, b):
    """Cost of moving between neighbouring cells a and b (INF if either is blocked)."""
    return INF if grid[a] == 1 or grid[b] == 1 else 1


# --------------------------------------------------------------------------- #
# A*
# --------------------------------------------------------------------------- #
def astar(grid, start, goal):
    """Classic A*. Returns (path, number_of_expanded_nodes); path is None if no route."""
    open_heap = [(manhattan(start, goal), 0, start)]  # (f, g, node)
    g = {start: 0}
    parent = {start: None}
    closed = set()
    expansions = 0

    while open_heap:
        _, g_cur, u = heapq.heappop(open_heap)
        if u in closed:
            continue
        closed.add(u)
        expansions += 1

        if u == goal:
            path = []
            while u is not None:
                path.append(u)
                u = parent[u]
            return path[::-1], expansions

        for v in neighbors(grid, u):
            if grid[v] == 1:
                continue
            g_new = g_cur + 1
            if g_new < g.get(v, INF):
                g[v] = g_new
                parent[v] = u
                heapq.heappush(open_heap, (g_new + manhattan(v, goal), g_new, v))

    return None, expansions


# --------------------------------------------------------------------------- #
# D* Lite  (Koenig & Likhachev, 2002)
# --------------------------------------------------------------------------- #
class DStarLite:
    """
    Searches BACKWARDS from the goal, so the g-values stay valid while the robot
    moves. g(s)   = current cost-to-goal estimate
        rhs(s) = one-step look-ahead value  min_{s'}( c(s,s') + g(s') )
    A vertex with g != rhs is 'inconsistent' and sits in the priority queue.
    """

    def __init__(self, grid, start, goal):
        self.grid = grid          # the robot's current map (updated from outside)
        self.start = start
        self.goal = goal
        self.s_last = start
        self.km = 0               # key modifier: accounts for robot movement
        self.g = {}
        self.rhs = {goal: 0}
        self.heap = []            # (key, node) with lazy deletion
        self.queue = {}           # node -> its currently valid key
        self.expansions = 0
        self._push(goal)

    # -- small accessors ---------------------------------------------------- #
    def G(self, u):
        return self.g.get(u, INF)

    def RHS(self, u):
        return self.rhs.get(u, INF)

    def key(self, u):
        m = min(self.G(u), self.RHS(u))
        return (m + manhattan(self.start, u) + self.km, m)

    def _push(self, u):
        k = self.key(u)
        self.queue[u] = k
        heapq.heappush(self.heap, (k, u))

    def top_key(self):
        while self.heap:
            k, u = self.heap[0]
            if self.queue.get(u) != k:        # stale entry -> discard
                heapq.heappop(self.heap)
                continue
            return k
        return (INF, INF)

    # -- core algorithm ----------------------------------------------------- #
    def update_vertex(self, u):
        if u != self.goal:
            self.rhs[u] = min(
                (edge_cost(self.grid, u, s) + self.G(s) for s in neighbors(self.grid, u)),
                default=INF,
            )
        self.queue.pop(u, None)
        if self.G(u) != self.RHS(u):
            self._push(u)

    def compute_shortest_path(self):
        while (self.top_key() < self.key(self.start)
               or self.RHS(self.start) != self.G(self.start)):
            if not self.heap:
                break
            k_old, u = heapq.heappop(self.heap)
            del self.queue[u]
            self.expansions += 1
            k_new = self.key(u)

            if k_old < k_new:                      # key is out of date -> re-insert
                self._push(u)
            elif self.G(u) > self.RHS(u):          # over-consistent -> lower g
                self.g[u] = self.RHS(u)
                for s in neighbors(self.grid, u):
                    self.update_vertex(s)
            else:                                  # under-consistent -> reset g
                self.g[u] = INF
                self.update_vertex(u)
                for s in neighbors(self.grid, u):
                    self.update_vertex(s)

    def next_step(self):
        """Best neighbouring cell to move to (None if the goal is unreachable)."""
        best, best_val = None, INF
        for s in neighbors(self.grid, self.start):
            val = edge_cost(self.grid, self.start, s) + self.G(s)
            if val < best_val:
                best, best_val = s, val
        return best

    def notify_changes(self, changed_cells):
        """Call after the map has been modified at `changed_cells`."""
        self.km += manhattan(self.s_last, self.start)
        self.s_last = self.start
        for c in changed_cells:
            self.update_vertex(c)
            for n in neighbors(self.grid, c):
                self.update_vertex(n)


# --------------------------------------------------------------------------- #
# World + sensing
# --------------------------------------------------------------------------- #
def build_world():
    n = 30
    walls = np.zeros((n, n), dtype=int)
    walls[0:22, 10] = 1        # wall 1: gap at the bottom (rows 22-29)
    walls[8:30, 20] = 1        # wall 2: gap at the top (rows 0-7)

    hidden = np.zeros((n, n), dtype=int)
    hidden[22:26, 10] = 1      # partly blocks the gap in wall 1
    hidden[4:8, 20] = 1        # partly blocks the gap in wall 2
    hidden[23:28, 24] = 1      # an extra obstacle near the goal

    true_map = np.maximum(walls, hidden)
    known_map = walls.copy()   # robot's initial belief: hidden obstacles unknown
    return true_map, known_map, hidden, (2, 2), (27, 27)


def sense(true_map, known_map, pos, radius=SENSE_RADIUS):
    """Copy true cells within `radius` into the known map; return the changed cells."""
    changed = []
    for r in range(pos[0] - radius, pos[0] + radius + 1):
        for c in range(pos[1] - radius, pos[1] + radius + 1):
            if (0 <= r < true_map.shape[0] and 0 <= c < true_map.shape[1]
                    and known_map[r, c] != true_map[r, c]):
                known_map[r, c] = true_map[r, c]
                changed.append((r, c))
    return changed


# --------------------------------------------------------------------------- #
# Simulations
# --------------------------------------------------------------------------- #
def run_astar(true_map, known0, start, goal, max_steps=2000):
    known = known0.copy()
    pos = start
    sense(true_map, known, pos)
    plan, init_exp = astar(known, pos, goal)
    total_exp, replans = init_exp, 0
    trail, events = [pos], []

    while pos != goal and len(trail) < max_steps and plan:
        plan = plan[1:]
        pos = plan[0]
        trail.append(pos)
        changed = sense(true_map, known, pos)
        # Re-plan only if a newly discovered obstacle blocks the remaining path
        if changed and any(known[p] == 1 for p in plan):
            plan, exp = astar(known, pos, goal)
            total_exp += exp
            replans += 1
            events.append(pos)
    return dict(trail=trail, init_exp=init_exp, total_exp=total_exp,
                replans=replans, events=events, reached=(pos == goal))


def run_dstar(true_map, known0, start, goal, max_steps=2000):
    known = known0.copy()
    pos = start
    sense(true_map, known, pos)
    ds = DStarLite(known, pos, goal)
    ds.compute_shortest_path()
    init_exp = ds.expansions
    trail, events = [pos], []

    while pos != goal and len(trail) < max_steps:
        nxt = ds.next_step()
        if nxt is None or ds.G(pos) == INF:
            break
        pos = nxt
        ds.start = pos
        trail.append(pos)
        changed = sense(true_map, known, pos)
        if changed:
            ds.notify_changes(changed)
            ds.compute_shortest_path()
            events.append(pos)
    return dict(trail=trail, init_exp=init_exp, total_exp=ds.expansions,
                replans=len(events), events=events, reached=(pos == goal))


# --------------------------------------------------------------------------- #
# Plotting
# --------------------------------------------------------------------------- #
def draw_run(ax, walls, hidden, start, goal, res, initial_path, title):
    img = walls + 2 * hidden                       # 0 free, 1 wall, 2 hidden obstacle
    cmap = ListedColormap(["white", "#333333", "#d62728"])
    ax.imshow(img, cmap=cmap, vmin=0, vmax=2)
    ip = np.array(initial_path)
    ax.plot(ip[:, 1], ip[:, 0], "--", color="gray", lw=1.5, label="Initial plan")
    tr = np.array(res["trail"])
    ax.plot(tr[:, 1], tr[:, 0], "-", color="#1f77b4", lw=2.2, label="Executed path")
    if res["events"]:
        ev = np.array(res["events"])
        ax.scatter(ev[:, 1], ev[:, 0], s=40, color="orange", zorder=5, label="Re-plan")
    ax.scatter(start[1], start[0], s=120, color="green", marker="o", zorder=6, label="Start")
    ax.scatter(goal[1], goal[0], s=160, color="gold", marker="*", edgecolors="k", zorder=6, label="Goal")
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])


def save_figures(walls, hidden, start, goal, init_path, ra, rd, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    for name, res, title in [
        ("fig_1_1_astar_path.png", ra,
         f"A* with re-planning  (path length {len(ra['trail']) - 1}, "
         f"{ra['replans']} re-plans, {ra['total_exp']} expansions)"),
        ("fig_1_2_dstar_lite_path.png", rd,
         f"D* Lite  (path length {len(rd['trail']) - 1}, "
         f"{rd['replans']} map updates, {rd['total_exp']} expansions)"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 6))
        draw_run(ax, walls, hidden, start, goal, res, init_path, title)
        ax.legend(loc="lower left", fontsize=7, framealpha=0.9)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, name), dpi=150)

    # Fig 1.3: node expansions
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    labels = ["A*", "D* Lite"]
    initial = [ra["init_exp"], rd["init_exp"]]
    later = [ra["total_exp"] - ra["init_exp"], rd["total_exp"] - rd["init_exp"]]
    ax.bar(labels, initial, color="#7f7f7f", label="Initial search")
    ax.bar(labels, later, bottom=initial, color="#ff7f0e", label="Re-planning")
    for i, tot in enumerate([ra["total_exp"], rd["total_exp"]]):
        ax.text(i, tot + 5, str(tot), ha="center", fontweight="bold")
    ax.set_ylabel("Nodes expanded")
    ax.set_title("Search effort: A* vs D* Lite")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_1_3_expansions.png"), dpi=150)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-show", action="store_true", help="save figures without opening windows")
    parser.add_argument("--out", default="results", help="output folder for figures")
    args = parser.parse_args()

    true_map, known0, hidden, start, goal = build_world()
    walls = known0.copy()

    init_path, _ = astar(known0, start, goal)
    ra = run_astar(true_map, known0, start, goal)
    rd = run_dstar(true_map, known0, start, goal)

    print(f"{'Planner':<10}{'Reached':<9}{'Path len':<10}{'Re-plans':<10}"
          f"{'Initial exp.':<14}{'Total exp.':<11}")
    for name, r in [("A*", ra), ("D* Lite", rd)]:
        print(f"{name:<10}{str(r['reached']):<9}{len(r['trail']) - 1:<10}{r['replans']:<10}"
              f"{r['init_exp']:<14}{r['total_exp']:<11}")
    saved = ra["total_exp"] - rd["total_exp"]
    print(f"\nD* Lite expanded {saved} fewer nodes than A* "
          f"({100 * saved / ra['total_exp']:.1f}% less search effort).")

    save_figures(walls, hidden, start, goal, init_path, ra, rd, args.out)
    print(f"Figures saved in: {args.out}")

    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()