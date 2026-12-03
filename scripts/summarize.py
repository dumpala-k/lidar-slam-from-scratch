"""Aggregate docs/<day>/<config>/seed*/metrics.json into a markdown table (mean ± std over seeds)."""
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1] if len(sys.argv) > 1 else "docs")
rows = []
for cfg in sorted({p.parent.parent for p in root.glob("day*/*/seed*/metrics.json")}):
    ms = [json.loads(p.read_text()) for p in sorted(cfg.glob("seed*/metrics.json"))]
    n_seeds = len(list(cfg.glob("seed*")))
    def f(k, fmt="{:.2f}"):
        v = np.array([m[k] for m in ms])
        return f"{fmt.format(v.mean())} ± {fmt.format(v.std())}"
    fail = n_seeds - len(ms)
    rows.append(f"| {cfg.relative_to(root)} | {len(ms)}/{n_seeds} | {f('ATE_m')} | {f('drift_t_pct')} | "
                f"{f('drift_r_deg_per_100m')} | {f('fps', '{:.1f}')} |" + (f" ⚠ {fail} diverged" if fail else ""))
print("| config | seeds ok | ATE [m] | drift [%] | rot drift [°/100 m] | FPS |")
print("|---|---|---|---|---|---|")
print("\n".join(rows))
