import argparse
import math
import os
import random
import time

os.environ["MPLBACKEND"] = "Agg"
os.environ.setdefault("NVIDIA_API_KEY", "local-ollama")

import numpy as np
import pandas as pd

from ablation_planner import AblationVLMRRTPlanner
from clef_navigator import ClefNavigator
from map_gen import generate_map
from vlm_rrt import Environment2D, VLMRRTConfig, VLMRRTPlanner


def build_stages(gamma: float):
    # Headline comparison (Vanilla + Full) first, then intermediate ablations
    return [
        ("0_vanilla_rrt",            0.00,  False, False, False),
        ("4_clef_full_tabu",         gamma, True,  True,  True),
        ("1_clef_raw",               gamma, False, False, False),
        ("2_clef_fallback",          gamma, True,  False, False),
        ("3_clef_fallback_frontier", gamma, True,  True,  False),
    ]


def main():
    parser = argparse.ArgumentParser(description="Run resume-enabled Clef VLM-RRT ablation study.")
    parser.add_argument("--num-seeds", type=int, default=10, help="Number of map seeds (1..N)")
    parser.add_argument("--max-iters", type=int, default=1000, help="Max RRT iterations per seed")
    parser.add_argument("--gamma", type=float, default=0.50, help="VLM guidance probability")
    parser.add_argument("--dpi", type=int, default=64, help="Snapshot render DPI for Clef")
    parser.add_argument("--tabu-strikes", type=int, default=3, help="Collision strikes before blacklisting")
    parser.add_argument("--model", type=str, default="clef-2k", help="Ollama System-1 model name")
    parser.add_argument("--ollama-url", type=str, default=None, help="Ollama server base URL")
    parser.add_argument("--out", type=str, default="results/ablation_clef_vlmrrt.xlsx", help="Output Excel path")
    args = parser.parse_args()

    out_dir = os.path.dirname(args.out)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    if os.path.exists(args.out):
        records = pd.read_excel(args.out).to_dict("records")
        done = {(r["Stage"], int(r["Seed"])) for r in records}
        print(f"Resuming from {args.out}: {len(records)} completed runs loaded.")
    else:
        records = []
        done = set()

    seeds = list(range(1, args.num_seeds + 1))
    stages = build_stages(args.gamma)

    for stage_name, gamma, use_fb, use_fr, use_tb in stages:
        print(f"\n=== STAGE: {stage_name} (gamma={gamma}, fb={use_fb}, fr={use_fr}, tabu={use_tb}) ===")
        for seed in seeds:
            if (stage_name, seed) in done:
                continue

            random.seed(seed)
            np.random.seed(seed)
            env = Environment2D(**generate_map(seed=seed))

            if gamma == 0.0:
                cfg = VLMRRTConfig(
                    max_iterations=args.max_iters,
                    gamma=0.0,
                    model_name="vanilla",
                    disable_thinking=True,
                )
                planner = VLMRRTPlanner(env, cfg, use_mock_vlm=True)
                nav = None
            else:
                cfg = VLMRRTConfig(
                    max_iterations=args.max_iters,
                    gamma=gamma,
                    prompt_mode="few_shot",
                    model_name=args.model,
                    disable_thinking=True,
                )
                planner = AblationVLMRRTPlanner(
                    env,
                    cfg,
                    use_mock_vlm=True,
                    use_fallback=use_fb,
                    use_frontier=use_fr,
                    use_tabu=use_tb,
                    tabu_strikes=args.tabu_strikes,
                    render_dpi=args.dpi,
                )
                nav = ClefNavigator(cfg, model_name=args.model, base_url=args.ollama_url)
                planner.vlm = nav

            t0 = time.time()
            path, iters = planner.plan()
            wall_s = round(time.time() - t0, 2)
            ok = bool(path)
            plen = (
                round(sum(math.dist(path[k], path[k + 1]) for k in range(len(path) - 1)), 2)
                if ok
                else None
            )
            vlm_calls = nav.calls if nav else 0
            fallbacks = getattr(planner, "collision_fallbacks", 0)
            tabu_cnt = len(getattr(planner, "tabu_leaves", set()))

            records.append({
                "Stage": stage_name,
                "Seed": seed,
                "Success": "Yes" if ok else "No",
                "Iterations": iters,
                "Path_Length_m": plen,
                "Wall_Time_s": wall_s,
                "VLM_Calls": vlm_calls,
                "Collision_Fallbacks": fallbacks,
                "Tabu_Blacklisted": tabu_cnt,
            })
            done.add((stage_name, seed))
            pd.DataFrame(records).to_excel(args.out, index=False)

            print(
                f"Seed {seed:2d} | {stage_name:24s} | Success={'Yes' if ok else 'No ':3s} | "
                f"Iters={iters:4d} | PathLen={str(plen):7s} | Wall={wall_s:6.1f}s | "
                f"Calls={vlm_calls:3d} | FB={fallbacks:3d} | Tabu={tabu_cnt:2d}"
            )

    print(f"\nAll stages finished! Full results saved to {args.out}")


if __name__ == "__main__":
    main()
