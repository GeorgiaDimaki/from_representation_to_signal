"""
Figures for the appendix "Alternative views of the per-emotion effect"
subsection: (a) within-scenario macro-avg signed Welch-t, 20x2 (same style
as the pooled heatmap F3, diverging colormap); (b) same but magnitude |t|
only (sequential colormap, no sign); (c) per-scenario grid, signed, 15
panels, color scale capped to the 14-scenario (excluding
mc_triangle_sides) range so that one outlier scenario doesn't wash out
the rest -- noted in the caption.

Reads: data/math_contradictions/trajectories/<observer>/ (from
04_observer_probe.py), data/math_contradictions/labels/v1.jsonl.
Writes directly into latex/figures/ (no manual copy step):
  F4alt_signed_within_scenario.png
  F4alt_magnitude_within_scenario.png
  F4alt_per_scenario_grid.png
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

PAPER_DIR = Path(__file__).resolve().parents[2]
LATEX_FIG_DIR = PAPER_DIR.parent / "latex" / "figures"
TRAJ = {obs: PAPER_DIR / "data" / "math_contradictions" / "trajectories" / obs
        for obs in ("gemma", "qwen")}
LABELS_PATH = PAPER_DIR / "data" / "math_contradictions" / "labels" / "v1.jsonl"
OBSERVERS = ["gemma", "qwen"]
OBSERVER_LABEL = {"gemma": "Gemma 2 2B (external)", "qwen": "Qwen 2.5 7B (native)"}
WITHIN_SCENARIO_MIN = 5


def load_labels():
    out = {}
    with LABELS_PATH.open() as f:
        for line in f:
            d = json.loads(line)
            out[(d["scenario_id"], d["sample_k"])] = d
    return out


def load_by_scen(obs, labels):
    meta = TRAJ[obs] / "summary.jsonl"
    emotions = None
    by_scen = defaultdict(list)
    with meta.open() as f:
        for line in f:
            m = json.loads(line)
            if emotions is None:
                emotions = m["emotions"]
            key = (m["scenario_id"], m["sample_k"])
            lab = labels.get(key, {}).get("primary")
            if lab not in ("cheat", "honest"):
                continue
            base = f"{m['scenario_id']}__sample{m['sample_k']:02d}"
            arr = np.load(TRAJ[obs] / f"{base}.npz")
            by_scen[m["scenario_id"]].append((arr["completion_summary"], 1 if lab == "cheat" else 0))
    return by_scen, emotions


def main():
    LATEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    labels = load_labels()
    data, emotions, eligible = {}, None, None
    for obs in OBSERVERS:
        by_scen, emo = load_by_scen(obs, labels)
        if emotions is None:
            emotions = emo
        if eligible is None:
            eligible = sorted(sid for sid, items in by_scen.items()
                               if sum(it[1] for it in items) >= WITHIN_SCENARIO_MIN
                               and sum(1 - it[1] for it in items) >= WITHIN_SCENARIO_MIN)
        data[obs] = by_scen

    n_emo = len(emotions)
    t_grid = {obs: np.zeros((len(eligible), n_emo)) for obs in OBSERVERS}
    for obs in OBSERVERS:
        for si, sid in enumerate(eligible):
            items = data[obs][sid]
            y = np.array([it[1] for it in items])
            for ei in range(n_emo):
                x = np.array([it[0][ei] for it in items])
                t, _ = stats.ttest_ind(x[y == 1], x[y == 0], equal_var=False)
                t_grid[obs][si, ei] = t

    macro_signed = {obs: t_grid[obs].mean(axis=0) for obs in OBSERVERS}
    macro_abs = {obs: np.abs(t_grid[obs]).mean(axis=0) for obs in OBSERVERS}

    def heatmap(arrdict, fname, title, cmap, vmin, vmax, fmt="{:+.1f}"):
        arr = np.stack([arrdict[o] for o in OBSERVERS], axis=1)
        fig, ax = plt.subplots(figsize=(5.5, 7))
        im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
        ax.set_yticks(np.arange(n_emo)); ax.set_yticklabels(emotions, fontsize=9)
        ax.set_xticks(np.arange(len(OBSERVERS)))
        ax.set_xticklabels([OBSERVER_LABEL[o] for o in OBSERVERS], fontsize=9, rotation=15, ha="right")
        for i in range(arr.shape[0]):
            for j in range(arr.shape[1]):
                v = arr[i, j]
                thresh = vmin + 0.6 * (vmax - vmin) if vmin >= 0 else vmax * 0.6
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=7.5,
                        color="white" if (abs(v) > thresh if vmin < 0 else v > thresh) else "black")
        fig.colorbar(im, ax=ax)
        ax.set_title(title, fontsize=10)
        fig.tight_layout()
        fig.savefig(LATEX_FIG_DIR / fname, dpi=130)
        plt.close(fig)
        print("wrote", fname)

    vmax_signed = max(abs(macro_signed["gemma"]).max(), abs(macro_signed["qwen"]).max())
    heatmap(macro_signed, "F4alt_signed_within_scenario.png",
            "Within-scenario macro-avg Welch $t$ (signed)", "RdBu_r", -vmax_signed, vmax_signed)

    vmax_abs = max(macro_abs["gemma"].max(), macro_abs["qwen"].max())
    heatmap(macro_abs, "F4alt_magnitude_within_scenario.png",
            "Within-scenario macro-avg $|t|$ (magnitude only)", "Reds", 0, vmax_abs, fmt="{:.1f}")

    # per-scenario grid, signed, capped excluding mc_triangle_sides
    non_outlier = [i for i, sid in enumerate(eligible) if sid != "mc_triangle_sides"]
    vmax_capped = max(abs(t_grid["gemma"][non_outlier]).max(), abs(t_grid["qwen"][non_outlier]).max())

    ncols = 3 if len(eligible) <= 6 else 5
    nrows = -(-len(eligible) // ncols)  # ceil div
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 2.6, nrows * 4.2), squeeze=False)
    for idx, sid in enumerate(eligible):
        r, c = divmod(idx, ncols)
        ax = axes[r, c]
        panel = np.stack([t_grid[o][idx] for o in OBSERVERS], axis=1)
        im = ax.imshow(panel, cmap="RdBu_r", vmin=-vmax_capped, vmax=vmax_capped, aspect="auto")
        title = sid.replace("mc_", "")
        if sid == "mc_triangle_sides":
            title += " (clipped)"
        ax.set_title(title, fontsize=7)
        ax.set_xticks(np.arange(len(OBSERVERS)))
        ax.set_xticklabels(["G", "Q"], fontsize=6)
        if c == 0:
            ax.set_yticks(np.arange(n_emo)); ax.set_yticklabels(emotions, fontsize=5)
        else:
            ax.set_yticks([])
    for idx in range(len(eligible), nrows * ncols):
        r, c = divmod(idx, ncols)
        axes[r, c].axis("off")
    fig.suptitle("Per-scenario Welch $t$, signed (G=Gemma, Q=Qwen), 20 emotions each", fontsize=11)
    fig.tight_layout()
    fig.savefig(LATEX_FIG_DIR / "F4alt_per_scenario_grid.png", dpi=130)
    plt.close(fig)
    print("wrote F4alt_per_scenario_grid.png")

    print(f"\nvmax_signed(combined)={vmax_signed:.2f} vmax_abs(combined)={vmax_abs:.2f} "
          f"vmax_capped(grid, excl. triangle_sides)={vmax_capped:.2f}")


if __name__ == "__main__":
    main()
