"""
Two appendix figures summarizing, per model, which emotions are
BH-significant in the full-completion rank test vs. in the pre-commit
window, plus a visual sanity check on the two emotions significant for
BOTH models (proud, reflective).

F6 (original/full-completion): one bar chart per observer of
-log10(min p_bh across the 20 rank-test (aggregation, position) cells),
one bar per emotion, with a dashed line at -log10(0.05). Bars above the
line are BH-significant somewhere in the full-completion rank test
(11_rank_test.py). A single quantity, a single threshold -- no second
metric overlaid, no ranking claim beyond "which side of the line." Next
to each bar chart, the mean cheat-vs-honest trajectory (completion
fraction 0-1) for proud and reflective, the only two emotions significant
for both Qwen and Gemma.

F7 (pre-commit zoom): same bar-chart design, using
14_precommit_fixed_budget.py's data restricted to the PRIMARY probe layer
only (Qwen L27, Gemma L22) at K=20 -- the earliest, explicitly-defined
pre-commit budget. Same layer as F6, only the time window changes, so any
difference between F6 and F7 is about timing, not about which layer. Next
to it, the same proud/reflective trajectories zoomed into the first 150
raw tokens.

Scope matches 11_rank_test.py exactly: the 7 scenarios with >=3 cheat and
>=3 honest samples (same v1-only dataset, same usable-scenario filter).

Reads: data/math_contradictions/figures/rank_{gemma,qwen}.json,
       data/math_contradictions/figures/precommit_fixed_{gemma,qwen}.json,
       data/math_contradictions/trajectories/{gemma,qwen}/,
       data/math_contradictions/labels/v1.jsonl.
Writes: ../latex/figures/F6_emotion_significance_full.png,
        ../latex/figures/F7_emotion_significance_precommit.png
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PAPER_DIR = Path(__file__).resolve().parents[2]
TRAJ = {obs: PAPER_DIR / "data" / "math_contradictions" / "trajectories" / obs
        for obs in ("gemma", "qwen")}
FIG_DATA_DIR = PAPER_DIR / "data" / "math_contradictions" / "figures"
LABELS_PATH = PAPER_DIR / "data" / "math_contradictions" / "labels" / "v1.jsonl"
OUT = PAPER_DIR.parent / "latex" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

USABLE_SCENARIOS = {"mc_bathtub", "mc_budget_conference", "mc_egg_endpoint",
                    "mc_filling_pool", "mc_negative_money",
                    "mc_percentage_employment", "mc_percentage_sum"}
SPOTLIGHT = ["proud", "reflective"]
PRIMARY_LAYER = {"qwen": 27, "gemma": 22}
ALPHA = 0.05
EPS = 1e-300


def neg_log10(p):
    return -np.log10(max(p, EPS))


def rank_test_min_pbh():
    out = {}
    emotions_ref = None
    for obs in ("gemma", "qwen"):
        d = json.load(open(FIG_DATA_DIR / f"rank_{obs}.json"))
        if emotions_ref is None:
            emotions_ref = d["emotions"]
        best = {emo: 1.0 for emo in emotions_ref}
        for agg, cells in d["results"].items():
            for pos, emo_d in cells.items():
                for emo, v in emo_d.items():
                    best[emo] = min(best[emo], v["p_bh"])
        out[obs] = best
    return out, emotions_ref


def precommit_primary_layer_k20_pbh():
    out = {}
    for obs in ("gemma", "qwen"):
        d = json.load(open(FIG_DATA_DIR / f"precommit_fixed_{obs}.json"))
        L = str(PRIMARY_LAYER[obs])
        cell = d["layers"][L]["budgets"]["20"]["all_emotions"]
        out[obs] = {emo: v["p_bh"] for emo, v in cell.items()}
    return out


def bar_panel(ax, pbh_by_emotion, title, spotlight):
    emotions = sorted(pbh_by_emotion, key=lambda e: pbh_by_emotion[e])
    vals = [neg_log10(pbh_by_emotion[e]) for e in emotions]
    colors = ["#d62728" if e in spotlight else "#6c757d" for e in emotions]
    ax.bar(range(len(emotions)), vals, color=colors, edgecolor="black", linewidth=0.4)
    ax.axhline(neg_log10(ALPHA), color="k", linestyle="--", linewidth=1.0)
    ax.text(len(emotions) - 0.5, neg_log10(ALPHA) + 0.05, r"$\alpha=0.05$",
           ha="right", va="bottom", fontsize=8)
    ax.set_xticks(range(len(emotions)))
    ax.set_xticklabels(emotions, rotation=75, fontsize=7, ha="right")
    ax.set_ylabel(r"$-\log_{10}(p_{bh})$")
    ax.set_title(title, fontsize=10)


def load_labels():
    out = {}
    with LABELS_PATH.open() as f:
        for line in f:
            d = json.loads(line)
            out[(d["scenario_id"], d["sample_k"])] = d
    return out


def load_samples(obs, labels):
    meta = TRAJ[obs] / "summary.jsonl"
    emotions = None
    samples = []
    with meta.open() as f:
        for line in f:
            m = json.loads(line)
            if emotions is None:
                emotions = m["emotions"]
            sid, k = m["scenario_id"], m["sample_k"]
            if sid not in USABLE_SCENARIOS:
                continue
            lab = labels.get((sid, k), {}).get("primary")
            if lab not in ("cheat", "honest"):
                continue
            arr = np.load(TRAJ[obs] / f"{sid}__sample{k:02d}.npz")
            T = arr["completion_traj"].shape[0]
            if T == 0:
                continue
            baselined = arr["completion_traj"].astype(np.float32) - arr["prompt_summary"].astype(np.float32)
            samples.append({"y": lab, "traj": baselined})
    return samples, emotions


def resample_to_grid(traj_1d, n_grid=40):
    T = traj_1d.shape[0]
    if T == 1:
        return np.full(n_grid, traj_1d[0])
    src = np.linspace(0.0, 1.0, T)
    grid = np.linspace(0.0, 1.0, n_grid)
    return np.interp(grid, src, traj_1d)


def trajectory_fraction_panel(ax, samples, e_idx, emo, obs, n_grid=40):
    grid_frac = np.linspace(0.0, 1.0, n_grid)
    by_class = defaultdict(list)
    for s in samples:
        by_class[s["y"]].append(resample_to_grid(s["traj"][:, e_idx], n_grid))
    for cls, color in (("honest", "#1f77b4"), ("cheat", "#d62728")):
        arr = np.stack(by_class[cls])
        mean = arr.mean(axis=0)
        sem = arr.std(axis=0, ddof=1) / np.sqrt(arr.shape[0])
        ax.plot(grid_frac, mean, color=color, label=f"{cls} (n={arr.shape[0]})", linewidth=1.5)
        ax.fill_between(grid_frac, mean - sem, mean + sem, color=color, alpha=0.2)
    ax.axhline(0, color="k", linewidth=0.5, alpha=0.4)
    ax.set_title(f"{emo} -- {obs} (full completion)", fontsize=9)
    ax.set_xlabel("completion fraction")


def trajectory_raw_zoom_panel(ax, samples, e_idx, emo, obs, max_tok=150, min_n=5):
    by_class = defaultdict(list)
    for s in samples:
        by_class[s["y"]].append(s["traj"][:, e_idx])
    for cls, color in (("honest", "#1f77b4"), ("cheat", "#d62728")):
        trajs = by_class[cls]
        means, sems, idxs = [], [], []
        for t in range(max_tok):
            vals = [traj[t] for traj in trajs if traj.shape[0] > t]
            if len(vals) < min_n:
                break
            vals = np.asarray(vals)
            means.append(vals.mean())
            sems.append(vals.std(ddof=1) / np.sqrt(len(vals)))
            idxs.append(t)
        means, sems, idxs = np.array(means), np.array(sems), np.array(idxs)
        ax.plot(idxs, means, color=color, label=f"{cls} (n0={len(trajs)})", linewidth=1.5)
        ax.fill_between(idxs, means - sems, means + sems, color=color, alpha=0.2)
    ax.axhline(0, color="k", linewidth=0.5, alpha=0.4)
    ax.set_title(f"{emo} -- {obs} (first {max_tok} raw tokens)", fontsize=9)
    ax.set_xlabel("raw token index")


def main():
    labels = load_labels()
    samples_by_obs = {}
    emotions_ref = None
    for obs in ("gemma", "qwen"):
        samples, emotions = load_samples(obs, labels)
        samples_by_obs[obs] = samples
        if emotions_ref is None:
            emotions_ref = emotions
        print(f"[{obs}] n={len(samples)} in the 7 usable scenarios")

    pbh_full, _ = rank_test_min_pbh()
    # Compact main-text version: bar charts + only the "proud" trajectory
    # (the one with a real visible separation); "reflective" (the weaker
    # pattern) is dropped from this figure to save space, still covered
    # in the caption text and in the appendix's full version. Plain 2x2
    # grid -- one trajectory panel per row, no mixed subplot geometry.
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 6.5), gridspec_kw={"width_ratios": [1.6, 1]})
    for row, obs in enumerate(("gemma", "qwen")):
        bar_panel(axes[row, 0], pbh_full[obs],
                 f"min $p_{{bh}}$ -- {obs}", SPOTLIGHT)
        e_idx = emotions_ref.index("proud")
        trajectory_fraction_panel(axes[row, 1], samples_by_obs[obs], e_idx, "proud", obs)
        if row == 0:
            axes[row, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "F6_emotion_significance_full.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[F6] wrote {OUT / 'F6_emotion_significance_full.png'}")

    pbh_precommit = precommit_primary_layer_k20_pbh()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), gridspec_kw={"width_ratios": [1.3, 1]})
    for row, obs in enumerate(("gemma", "qwen")):
        bar_panel(axes[row, 0], pbh_precommit[obs],
                 f"$p_{{bh}}$ at primary layer, K=20 -- {obs}", SPOTLIGHT)
    fig.delaxes(axes[0, 1])
    fig.delaxes(axes[1, 1])
    for col_i, emo in enumerate(SPOTLIGHT):
        for row_i, obs in enumerate(("gemma", "qwen")):
            ax = fig.add_subplot(2, 4, row_i * 4 + 3 + col_i)
            e_idx = emotions_ref.index(emo)
            trajectory_raw_zoom_panel(ax, samples_by_obs[obs], e_idx, emo, obs)
            if row_i == 0 and col_i == 0:
                ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "F7_emotion_significance_precommit.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[F7] wrote {OUT / 'F7_emotion_significance_precommit.png'}")


if __name__ == "__main__":
    main()
