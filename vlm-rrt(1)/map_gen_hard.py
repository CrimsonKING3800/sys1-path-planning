"""
map_gen_hard.py (generator version 3) - map families for the VLM-RRT benchmark.

Standalone (does not import map_gen.py). Same output format as your
generate_map(): a dict you can splat into Environment2D(**m).

    from map_gen_hard import make_map
    m, meta = make_map("walls", seed=3)
    env = Environment2D(**m)

There are NO difficulty levels. Each seed draws its own parameters at random
from the ranges below, and the realised values are logged in `meta`, so
difficulty can still be analysed afterwards.

`meta` (separate from the map dict, so Environment2D(**m) keeps working):
    generator_version, family, seed, split, map_hash, solvable,
    shortest_path_m, straight_m, detour_ratio, reach, bearing_deg,
    bearing_off_compass_deg, n_obstacles, coverage, gap_m, free_gap_m
    plus the family's own drawn parameters (listed below).

Solvable families (report success rates on these)
    clutter  : random rectangles; coverage 15-35 %, gap between them 8-15 m
    walls    : 1-3 full-width walls between start and goal, each with a gap
               of 20-60 m (serpentine route)
    u_trap   : a concave U-shaped trap on the way, 120-160 m wide,
               80-160 m deep, opening towards the start
    narrow   : ONE full-width wall with a single gap of 1.5-3x STEP
               (22.5-45 m)
    enclosed : the start sits in a walled room (100-140 m across) whose only
               exit, 2-4x STEP wide, faces AWAY from the goal
    edge     : start and goal hug the map border (8-20 m) with an obstacle
               edge only 8-20 m away, plus clutter

Unsolvable family (never mix into success rates)
    unsolvable : variant drawn at random: goal sealed in a box, start sealed
                 in a box, or a full-width wall. The planner has no
                 infeasibility detection, so the check is simply that it
                 never reports a path.

Start/goal: distance drawn from three ranges (short 120-200, mid 200-350,
long 350-600 m) and bearing uniform on the circle, so the right direction is
usually NOT one of the 8 compass directions.

Reproducibility: every map carries the generator version, a content hash and
a split label. Seeds 0-999 are DEVELOPMENT, seeds 1000-1999 are the HELD-OUT
test split: make_map refuses them unless allow_test=True.

Solvability: 8-connected Dijkstra on a 5 m grid, obstacles inflated by
`inflate` metres, no diagonal corner-cutting. Keep `inflate` equal to your
planner's collision margin and STEP equal to its step size.
"""

import csv
import hashlib
import heapq
import json
import math
import random
from typing import Dict, List, Optional, Tuple

Obstacle = Tuple[float, float, float, float]  # (x, y, w, h)

GENERATOR_VERSION = "3.0"
FAMILIES = ("clutter", "walls", "u_trap", "narrow", "enclosed", "edge")
UNSOLVABLE_FAMILIES = ("unsolvable",)
ALL_FAMILIES = FAMILIES + UNSOLVABLE_FAMILIES

W = H = 500.0
STEP = 15.0      # planner step size (v_max * dt)
INFLATE = 5.0    # collision margin used by the solvability check

REACH = {"short": (120.0, 200.0), "mid": (200.0, 350.0), "long": (350.0, 600.0)}
DEV_SEEDS = range(0, 1000)
TEST_SEEDS = range(1000, 2000)


def split_of(seed: int) -> str:
    if seed in DEV_SEEDS:
        return "dev"
    if seed in TEST_SEEDS:
        return "test"
    return "unassigned"


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------
def _dist_pt_rect(ob: Obstacle, px: float, py: float) -> float:
    ox, oy, ow, oh = ob
    dx = max(ox - px, 0.0, px - (ox + ow))
    dy = max(oy - py, 0.0, py - (oy + oh))
    return math.hypot(dx, dy)


def _rects_too_close(a: Obstacle, b: Obstacle, gap: float) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw + gap <= bx or bx + bw + gap <= ax
                or ay + ah + gap <= by or by + bh + gap <= ay)


def solve_info(width: float, height: float, start, goal,
               obstacles: List[Obstacle], cell: float = 5.0,
               inflate: float = INFLATE) -> Optional[float]:
    """Shortest grid path length in metres (None if unsolvable)."""
    nx, ny = int(width // cell), int(height // cell)
    blocked = [[False] * ny for _ in range(nx)]
    for (ox, oy, ow, oh) in obstacles:
        i0 = max(0, int((ox - inflate) // cell) - 1)
        i1 = min(nx - 1, int((ox + ow + inflate) // cell) + 1)
        j0 = max(0, int((oy - inflate) // cell) - 1)
        j1 = min(ny - 1, int((oy + oh + inflate) // cell) + 1)
        for i in range(i0, i1 + 1):
            cx = (i + 0.5) * cell
            for j in range(j0, j1 + 1):
                if _dist_pt_rect((ox, oy, ow, oh), cx, (j + 0.5) * cell) <= inflate:
                    blocked[i][j] = True

    def to_cell(p):
        return (min(max(int(p[0] // cell), 0), nx - 1),
                min(max(int(p[1] // cell), 0), ny - 1))

    s, g = to_cell(start), to_cell(goal)
    blocked[s[0]][s[1]] = False
    blocked[g[0]][g[1]] = False

    diag = cell * math.sqrt(2.0)
    dist = {s: 0.0}
    pq = [(0.0, s)]
    while pq:
        d, (cx, cy) = heapq.heappop(pq)
        if (cx, cy) == g:
            return d
        if d > dist.get((cx, cy), 1e18):
            continue
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1),
                       (1, 1), (1, -1), (-1, 1), (-1, -1)):
            x, y = cx + dx, cy + dy
            if not (0 <= x < nx and 0 <= y < ny) or blocked[x][y]:
                continue
            if dx and dy and (blocked[cx + dx][cy] or blocked[cx][cy + dy]):
                continue  # no corner cutting
            nd = d + (diag if dx and dy else cell)
            if nd < dist.get((x, y), 1e18):
                dist[(x, y)] = nd
                heapq.heappush(pq, (nd, (x, y)))
    return None


# --------------------------------------------------------------------------
# orientation randomisation (8 symmetries of the square)
# --------------------------------------------------------------------------
def _transform(m: Dict, flip_x: bool, flip_y: bool, transpose: bool) -> Dict:
    w, h = m["width"], m["height"]

    def pt(p):
        x, y = p
        if transpose:
            x, y = y, x
        if flip_x:
            x = w - x
        if flip_y:
            y = h - y
        return (round(x, 2), round(y, 2))

    def rect(r):
        x, y, rw, rh = r
        if transpose:
            x, y, rw, rh = y, x, rh, rw
        if flip_x:
            x = w - x - rw
        if flip_y:
            y = h - y - rh
        return (round(x, 2), round(y, 2), round(rw, 2), round(rh, 2))

    return {"width": w, "height": h, "start": pt(m["start"]),
            "goal": pt(m["goal"]),
            "obstacles": [rect(r) for r in m["obstacles"]]}


# --------------------------------------------------------------------------
# building blocks
# --------------------------------------------------------------------------
def _pair(rng: random.Random, reaches=("short", "mid", "long"),
          margin: float = 30.0, tries: int = 200):
    """Start/goal in a canonical frame: goal lies within +-45 deg of 'north'
    of the start, at a distance from the chosen reach range. The random
    symmetry applied later spreads the bearing over the whole circle."""
    lo, hi = REACH[rng.choice(reaches)]
    for _ in range(tries):
        sx, sy = rng.uniform(margin, W - margin), rng.uniform(margin, H - margin)
        d = rng.uniform(lo, hi)
        th = math.radians(rng.uniform(45.0, 135.0))
        gx, gy = sx + d * math.cos(th), sy + d * math.sin(th)
        if margin <= gx <= W - margin and margin <= gy <= H - margin:
            return (sx, sy), (gx, gy)
    return None


def _ring(cx: float, cy: float, h: float, t: float) -> List[Obstacle]:
    """Closed square wall of thickness t around an interior of half-size h."""
    return [(cx - h - t, cy + h, 2 * h + 2 * t, t),       # north
            (cx - h - t, cy - h - t, 2 * h + 2 * t, t),   # south
            (cx - h - t, cy - h, t, 2 * h),               # west
            (cx + h, cy - h, t, 2 * h)]                   # east


def _scatter(rng, obs, start, goal, cover, gap, size, clear):
    """Add random rectangles until `cover` of the map is filled."""
    obs = list(obs)
    area = sum(o[2] * o[3] for o in obs)
    tries = 0
    while area < cover * W * H and tries < 4000:
        tries += 1
        w, h = rng.uniform(*size), rng.uniform(*size)
        cand = (rng.uniform(0, W - w), rng.uniform(0, H - h), w, h)
        if (_dist_pt_rect(cand, *start) < clear
                or _dist_pt_rect(cand, *goal) < clear
                or any(_rects_too_close(cand, o, gap) for o in obs)):
            continue
        obs.append(cand)
        area += w * h
    return obs


# --------------------------------------------------------------------------
# families. Each draws its own parameters and returns
# (start, goal, obstacles, info) or None to retry.
# --------------------------------------------------------------------------
def _clutter(rng):
    cover = rng.uniform(0.15, 0.35)
    gap = rng.uniform(8.0, 15.0)
    p = _pair(rng)
    if p is None:
        return None
    start, goal = p
    obs = _scatter(rng, [], start, goal, cover, gap, (25.0, 70.0), 20.0)
    return start, goal, obs, {"target_coverage": cover, "obstacle_gap_m": gap}


def _walls(rng):
    n = rng.randint(1, 3)
    gap = rng.uniform(20.0, 60.0)
    t = 20.0
    p = _pair(rng, ("mid", "long"))
    if p is None:
        return None
    start, goal = p
    dy = goal[1] - start[1]
    if dy < 60.0 * (n + 1):          # corridors between walls must stay wide
        return None
    left_first = rng.random() < 0.5
    obs: List[Obstacle] = []
    for k in range(n):
        y = start[1] + dy * (k + 1) / (n + 1) - t / 2
        on_left = (k % 2 == 0) == left_first
        gx = rng.uniform(0.15 * W, 0.4 * W) if on_left else rng.uniform(0.6 * W, 0.85 * W)
        obs.append((0.0, y, gx - gap / 2, t))
        obs.append((gx + gap / 2, y, W - (gx + gap / 2), t))
    return start, goal, obs, {"n_walls": n, "gap_m": gap}


def _u_trap(rng):
    cw = rng.uniform(120.0, 160.0)
    d = rng.uniform(80.0, 160.0)
    t = 15.0
    p = _pair(rng, ("mid", "long"))
    if p is None:
        return None
    start, goal = p
    dy = goal[1] - start[1]
    if dy < d + 2 * t + 80.0:        # trap plus clearance must fit between them
        return None
    u = rng.uniform(0.4, 0.6)
    cy = start[1] + dy * u
    cx = start[0] + (goal[0] - start[0]) * u + rng.uniform(-30.0, 30.0)
    # opening faces south, i.e. towards the start
    obs = [(cx - cw / 2 - t, cy + d / 2, cw + 2 * t, t),   # back wall
           (cx - cw / 2 - t, cy - d / 2, t, d + t),        # left side
           (cx + cw / 2, cy - d / 2, t, d + t)]            # right side
    return start, goal, obs, {"cavity_width_m": cw, "cavity_depth_m": d}


def _narrow(rng):
    """One full-width wall, one gap; gap width = k * STEP."""
    gap = rng.uniform(1.5, 3.0) * STEP
    t = 20.0
    p = _pair(rng)
    if p is None:
        return None
    start, goal = p
    y = start[1] + (goal[1] - start[1]) * rng.uniform(0.4, 0.6) - t / 2
    gx = rng.uniform(gap / 2 + 20.0, W - gap / 2 - 20.0)
    obs = [(0.0, y, gx - gap / 2, t), (gx + gap / 2, y, W - (gx + gap / 2), t)]
    return start, goal, obs, {"gap_m": gap}


def _enclosed(rng):
    """Start inside a walled room; the exit faces away from the goal."""
    h = rng.uniform(50.0, 70.0)                       # half-size of the room
    gap = rng.uniform(2.0, 4.0) * STEP
    t = 15.0
    p = _pair(rng, ("mid", "long"))
    if p is None:
        return None
    start, goal = p
    sx, sy = start
    m = h + 40.0                      # keeps a >= 25 m strip outside the room
    if not (m <= sx <= W - m and m <= sy <= H - m):
        return None
    x0, y0, x1, y1 = sx - h, sy - h, sx + h, sy + h
    full = (x1 - x0) + 2 * t
    side = "west" if goal[0] > sx else "east"       # horizontal side facing AWAY from the goal
    exit_wall = rng.choice(("south", side))
    obs: List[Obstacle] = [(x0 - t, y1, full, t)]    # north wall (towards the goal), closed
    if exit_wall == "south":
        gx = rng.uniform(x0 + gap / 2, x1 - gap / 2)
        obs += [(x0 - t, y0 - t, gx - gap / 2 - (x0 - t), t),
                (gx + gap / 2, y0 - t, (x1 + t) - (gx + gap / 2), t)]
    else:
        obs.append((x0 - t, y0 - t, full, t))
    for name, wx in (("west", x0 - t), ("east", x1)):
        if exit_wall == name:
            gy = rng.uniform(y0 + gap / 2, y1 - gap / 2)
            obs += [(wx, y0, t, gy - gap / 2 - y0), (wx, gy + gap / 2, t, y1 - (gy + gap / 2))]
        else:
            obs.append((wx, y0, t, y1 - y0))
    return start, goal, obs, {"room_size_m": 2 * h, "gap_m": gap}


def _edge(rng):
    """Start and goal hug the border with an obstacle edge d metres away."""
    b = rng.uniform(8.0, 20.0)       # distance to the border
    d = rng.uniform(8.0, 20.0)       # distance to the nearest obstacle
    if rng.random() < 0.5:                                   # start on the west border
        start = (b, rng.uniform(40.0, H - 40.0))
        slab_s = (b + d, max(0.0, start[1] - 30.0), 30.0, 70.0)
    else:                                                    # start on the south border
        start = (rng.uniform(40.0, W - 40.0), b)
        slab_s = (max(0.0, start[0] - 30.0), b + d, 70.0, 30.0)
    if rng.random() < 0.5:                                   # goal on the east border
        goal = (W - b, rng.uniform(40.0, H - 40.0))
        slab_g = (W - b - d - 30.0, min(H - 70.0, goal[1] - 40.0), 30.0, 70.0)
    else:                                                    # goal on the north border
        goal = (rng.uniform(40.0, W - 40.0), H - b)
        slab_g = (min(W - 70.0, goal[0] - 40.0), H - b - d - 30.0, 70.0, 30.0)
    if math.hypot(goal[0] - start[0], goal[1] - start[1]) < 120.0:
        return None
    obs = _scatter(rng, [slab_s, slab_g], start, goal, 0.10, 15.0, (25.0, 70.0), d)
    return start, goal, obs, {"border_dist_m": b, "obstacle_dist_m": d}


def _unsolvable(rng):
    t = 15.0
    variant = rng.choice(("goal_boxed", "start_boxed", "full_wall"))
    p = _pair(rng)
    if p is None:
        return None
    start, goal = p
    if variant == "goal_boxed":
        if not (60.0 <= goal[0] <= W - 60.0 and 60.0 <= goal[1] <= H - 60.0):
            return None
        obs = _ring(goal[0], goal[1], 40.0, t)
    elif variant == "start_boxed":
        if not (60.0 <= start[0] <= W - 60.0 and 60.0 <= start[1] <= H - 60.0):
            return None
        obs = _ring(start[0], start[1], 40.0, t)
    else:
        y = start[1] + (goal[1] - start[1]) * rng.uniform(0.4, 0.6)
        obs = [(0.0, y - 10.0, W, 20.0)]
    return start, goal, obs, {"variant": variant}


_BUILDERS = {"clutter": _clutter, "walls": _walls, "u_trap": _u_trap,
             "narrow": _narrow, "enclosed": _enclosed, "edge": _edge,
             "unsolvable": _unsolvable}

_STRUCTURED = ("walls", "u_trap", "narrow", "enclosed", "unsolvable")  # get distractors
_CLEARANCE = {"edge": 6.0}


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def _reach_of(d: float) -> str:
    return "short" if d < 200.0 else "mid" if d < 350.0 else "long"


def _compass_offset(deg: float) -> float:
    return min(abs(((deg - 45.0 * k) + 180.0) % 360.0 - 180.0) for k in range(8))


def make_map(family: str, seed: int, randomize_orientation: bool = True,
             distractors: float = 0.06, clearance: float = 20.0,
             inflate: float = INFLATE, max_attempts: int = 500,
             allow_test: bool = False) -> Tuple[Dict, Dict]:
    """Return (map_dict, meta). Deterministic for (version, family, seed)."""
    if family not in _BUILDERS:
        raise ValueError(f"family must be one of {ALL_FAMILIES}")
    split = split_of(seed)
    if split == "test" and not allow_test:
        raise ValueError(f"seed {seed} is in the held-out test split "
                         f"({TEST_SEEDS.start}-{TEST_SEEDS.stop - 1}); "
                         "pass allow_test=True only for the final run")
    rng = random.Random(f"v{GENERATOR_VERSION}-{family}-{seed}")
    must_solve = family not in UNSOLVABLE_FAMILIES
    clear = _CLEARANCE.get(family, clearance)

    for _ in range(max_attempts):
        built = _BUILDERS[family](rng)
        if built is None:
            continue
        start, goal, obs, info = built
        if distractors > 0 and family in _STRUCTURED:
            cover_now = sum(o[2] * o[3] for o in obs) / (W * H)
            obs = _scatter(rng, obs, start, goal, cover_now + distractors,
                           30.0, (20.0, 50.0), 25.0)
        if any(_dist_pt_rect(o, *start) < clear or _dist_pt_rect(o, *goal) < clear
               for o in obs):
            continue
        if any(o[2] <= 0 or o[3] <= 0 or o[0] < -1e-6 or o[1] < -1e-6
               or o[0] + o[2] > W + 1e-6 or o[1] + o[3] > H + 1e-6 for o in obs):
            continue
        sp = solve_info(W, H, start, goal, obs, inflate=inflate)
        if must_solve and sp is None:
            continue
        if not must_solve and sp is not None:
            continue                      # must really be unsolvable
        m = {"width": W, "height": H,
             "start": (round(start[0], 2), round(start[1], 2)),
             "goal": (round(goal[0], 2), round(goal[1], 2)),
             "obstacles": [tuple(round(v, 2) for v in o) for o in obs]}
        if randomize_orientation:
            m = _transform(m, rng.random() < 0.5, rng.random() < 0.5,
                           rng.random() < 0.5)
        straight = math.hypot(goal[0] - start[0], goal[1] - start[1])
        bearing = math.degrees(math.atan2(m["goal"][1] - m["start"][1],
                                          m["goal"][0] - m["start"][0])) % 360.0
        gap = info.get("gap_m")
        digest = hashlib.sha256(json.dumps(m, sort_keys=True).encode()).hexdigest()[:12]
        meta = {"generator_version": GENERATOR_VERSION, "family": family,
                "seed": seed, "split": split, "map_hash": digest,
                "solvable": must_solve,
                "shortest_path_m": None if sp is None else round(sp, 1),
                "straight_m": round(straight, 1),
                "detour_ratio": None if sp is None else round(sp / straight, 3),
                "reach": _reach_of(straight),
                "bearing_deg": round(bearing, 1),
                "bearing_off_compass_deg": round(_compass_offset(bearing), 1),
                "n_obstacles": len(obs),
                "coverage": round(sum(o[2] * o[3] for o in obs) / (W * H), 3),
                "gap_m": None if gap is None else round(gap, 1),
                "free_gap_m": None if gap is None else round(gap - 2 * inflate, 1)}
        for k, v in info.items():
            if k != "gap_m":
                meta[k] = round(v, 3 if 'coverage' in k else 1) if isinstance(v, float) else v
        return m, meta
    raise RuntimeError(f"no valid {family} map for seed {seed}")


def build_manifest(seeds, families=ALL_FAMILIES, **kwargs) -> List[Dict]:
    """One meta row per (family, seed). Pass allow_test=True for test seeds."""
    return [make_map(f, s, **kwargs)[1] for f in families for s in seeds]


def write_manifest_csv(path: str, rows: List[Dict]) -> None:
    fields: List[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    seeds = (1, 2, 3)
    fig, axes = plt.subplots(len(ALL_FAMILIES), len(seeds),
                             figsize=(10, 3.4 * len(ALL_FAMILIES)))
    for r, fam in enumerate(ALL_FAMILIES):
        for c, sd in enumerate(seeds):
            m, meta = make_map(fam, seed=sd)
            ax = axes[r][c]
            ax.set_xlim(0, W)
            ax.set_ylim(0, H)
            ax.set_aspect("equal")
            ax.set_xticks([])
            ax.set_yticks([])
            dr = meta["detour_ratio"]
            ax.set_title(f"{fam}  seed {sd}  {meta['reach']}  "
                         + (f"detour={dr}" if dr else meta.get("variant", "unsolvable")),
                         fontsize=9)
            for ox, oy, ow, oh in m["obstacles"]:
                ax.add_patch(patches.Rectangle((ox, oy), ow, oh, color="black"))
            ax.scatter(*m["start"], color="green", s=40, zorder=5)
            ax.scatter(*m["goal"], color="red", s=40, zorder=5)
    plt.tight_layout()
    plt.savefig("map_hard_preview.png", dpi=70)
    print("Saved map_hard_preview.png")