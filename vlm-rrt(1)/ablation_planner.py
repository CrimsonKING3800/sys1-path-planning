import math
import random
import numpy as np

from vlm_rrt import Node, PromptManager, SnapshotRenderer, VLMRRTPlanner


class AblationVLMRRTPlanner(VLMRRTPlanner):
    """
    Native VLMRRTPlanner with toggleable ablation modifications:
      - use_fallback : rescue colliding VLM steps with uniform RRT on the same iteration
      - use_frontier : select the leaf closest to env.goal instead of uniform random
      - use_tabu     : blacklist a leaf after `tabu_strikes` consecutive collisions
    """

    def __init__(
        self,
        *args,
        use_fallback=False,
        use_frontier=False,
        use_tabu=False,
        tabu_strikes=3,
        render_dpi=64,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.use_fallback = use_fallback
        self.use_frontier = use_frontier
        self.use_tabu = use_tabu
        self.tabu_strikes = tabu_strikes
        self.render_dpi = render_dpi

        self.collision_fallbacks = 0
        self.leaf_strikes = {}
        self.tabu_leaves = set()
        self._last_leaf_idx = None

    def pick_leaf_node(self) -> Node:
        leaf_indices = [idx for idx, count in enumerate(self.children_count) if count == 0]
        if not leaf_indices:
            leaf_indices = list(range(len(self.nodes)))

        candidates = leaf_indices
        if self.use_tabu:
            active = [idx for idx in leaf_indices if idx not in self.tabu_leaves]
            if active:
                candidates = active
            else:
                # Reset tabu set if every leaf is blacklisted to prevent deadlock
                self.tabu_leaves.clear()
                self.leaf_strikes.clear()

        if self.use_frontier:
            gx, gy = self.env.goal
            chosen_idx = min(
                candidates,
                key=lambda idx: (self.nodes[idx].x - gx) ** 2 + (self.nodes[idx].y - gy) ** 2,
            )
        else:
            chosen_idx = random.choice(candidates)

        self._last_leaf_idx = chosen_idx
        return self.nodes[chosen_idx]

    def plan(self):
        for i in range(1, self.cfg.max_iterations + 1):
            used_vlm = False
            self._last_leaf_idx = None

            if random.uniform(0.0, 1.0) <= self.cfg.gamma:
                self.vlm_queries += 1
                v_hat = self.pick_leaf_node()
                E_current = (
                    ""
                    if self.vlm.use_mock
                    else SnapshotRenderer.render_base64(
                        self.env, self.nodes, v_hat, dpi=self.render_dpi
                    )
                )
                d = self.vlm.get_vlm_direction(v_hat, E_current, self.env, iter_num=i)
                if d and d in PromptManager.DIRECTIONS:
                    v_rand = self.sample_state_vlm(v_hat, d)
                    used_vlm = True
                else:
                    self.vlm_failures += 1
                    v_rand = self.sample_state()
            else:
                v_rand = self.sample_state()

            nearest_idx = int(
                np.argmin([(n.x - v_rand[0]) ** 2 + (n.y - v_rand[1]) ** 2 for n in self.nodes])
            )
            v_nearest = self.nodes[nearest_idx]
            v_new_coords = self.steer(v_nearest, v_rand)

            # Handle VLM collision: update tabu strikes and optionally rescue with uniform RRT
            if used_vlm and not self.env.path_free((v_nearest.x, v_nearest.y), v_new_coords):
                if self.use_tabu and self._last_leaf_idx is not None:
                    strikes = self.leaf_strikes.get(self._last_leaf_idx, 0) + 1
                    self.leaf_strikes[self._last_leaf_idx] = strikes
                    if strikes >= self.tabu_strikes:
                        self.tabu_leaves.add(self._last_leaf_idx)

                if self.use_fallback:
                    self.collision_fallbacks += 1
                    v_rand = self.sample_state()
                    nearest_idx = int(
                        np.argmin([(n.x - v_rand[0]) ** 2 + (n.y - v_rand[1]) ** 2 for n in self.nodes])
                    )
                    v_nearest = self.nodes[nearest_idx]
                    v_new_coords = self.steer(v_nearest, v_rand)

            if self.env.path_free((v_nearest.x, v_nearest.y), v_new_coords):
                if used_vlm and self._last_leaf_idx is not None:
                    self.leaf_strikes[self._last_leaf_idx] = 0

                self.nodes.append(Node(v_new_coords[0], v_new_coords[1], parent=nearest_idx))
                self.children_count[nearest_idx] += 1
                self.children_count.append(0)
                new_idx = len(self.nodes) - 1

                # Native Goal Check #1: exact / near hit
                d_goal = math.hypot(
                    v_new_coords[0] - self.env.goal[0],
                    v_new_coords[1] - self.env.goal[1],
                )
                if d_goal <= self.cfg.goal_threshold:
                    path, curr = [], new_idx
                    while curr is not None:
                        path.append((self.nodes[curr].x, self.nodes[curr].y))
                        curr = self.nodes[curr].parent
                    self._print_stats()
                    return list(reversed(path)), i

                # Native Goal Check #2: direct line-of-sight connection within step_size
                if d_goal <= self.cfg.step_size and self.env.path_free(v_new_coords, self.env.goal):
                    self.nodes.append(Node(self.env.goal[0], self.env.goal[1], parent=new_idx))
                    self.children_count[new_idx] += 1
                    self.children_count.append(0)
                    path, curr = [], len(self.nodes) - 1
                    while curr is not None:
                        path.append((self.nodes[curr].x, self.nodes[curr].y))
                        curr = self.nodes[curr].parent
                    self._print_stats()
                    return list(reversed(path)), i

        self._print_stats()
        return None, self.cfg.max_iterations
