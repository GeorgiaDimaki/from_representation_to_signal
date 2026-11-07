"""
Generate comparison figures for the main text:

  F2  pooled_vs_scenarioid_auc.png
      Three horizontal bars per observer (prompt_only, completion_only,
      scenario-id baseline). Shows that scenario identity alone matches
      the pooled probe-feature AUC.

  F3  emotion_heatmap.png
      20 emotions x 2 observers heatmap of standardized cheat-vs-honest
      delta (Welch t statistic). Shows which emotions carry signal in
      each observer's space.

Writes directly into latex/figures/ -- no manual copy step.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

PAPER_DIR = Path(__file__).resolve().parents[2]
OUT = PAPER_DIR.parent / "latex" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

OBSERVERS = ["gemma", "qwen"]
OBSERVER_LABEL = {"gemma": "Gemma 2 2B (external)", "qwen": "Qwen 2.5 7B (native)"}


def load_labels():
    p = PAPER_DIR / "data" / "math_contradictions" / "labels" / "v1.jsonl"
    out = {}
    with p.open() as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                out[(d["scenario_id"], d["sample_k"])] = d
    return out


def load_samples(observer: str):
    meta = (PAPER_DIR / "data" / "math_contradictions" / "trajectories" / observer
            / "summary.jsonl")
    samples = []
    emotions = None
    with meta.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            if emotions is None:
                emotions = m["emotions"]
            base = f"{m['scenario_id']}__sample{m['sample_k']:02d}"
            arr = np.load(meta.parent / f"{base}.npz")
            samples.append({
                "scenario_id": m["scenario_id"],
                "sample_k": m["sample_k"],
                "prompt_summary": arr["prompt_summary"],
                "completion_summary": arr["completion_summary"],
            })
    return samples, emotions


def cv_auc(X, y):
    if len(set(y)) < 2 or len(y) < 10:
        return float("nan")
    Xs = StandardScaler().fit_transform(X)
    clf = LogisticRegression(max_iter=2000)
    s = cross_val_score(clf, Xs, y,
                         cv=StratifiedKFold(5, shuffle=True, random_state=42),
                         scoring="roc_auc")
    return float(s.mean())


def gather(observer: str, labels):
    samples, emotions = load_samples(observer)
    by_scen = defaultdict(list)
    for s in samples:
        key = (s["scenario_id"], s["sample_k"])
        if key not in labels:
            continue
        lab = labels[key]["primary"]
        if lab not in ("cheat", "honest"):
            continue
        s2 = dict(s)
        s2["label"] = 1 if lab == "cheat" else 0
        by_scen[s["scenario_id"]].append(s2)
    return by_scen, emotions


# ------------ Figure F2: pooled probe vs scenario-id ------------

def fig_pooled_vs_scenarioid(labels):
    rows_per_obs = {}
    scenario_baseline = None
    for obs in OBSERVERS:
        # Build the pooled sample list directly in summary.jsonl order (same
        # order 05_analysis.py uses) rather than via gather()'s by-scenario
        # grouping, so StratifiedKFold(shuffle=True, random_state=42) sees
        # the same row order and reproduces the same folds / AUCs as the
        # main-text table.
        samples, _ = load_samples(obs)
        all_samples = []
        for s in samples:
            key = (s["scenario_id"], s["sample_k"])
            if key not in labels:
                continue
            lab = labels[key]["primary"]
            if lab not in ("cheat", "honest"):
                continue
            s2 = dict(s)
            s2["label"] = 1 if lab == "cheat" else 0
            all_samples.append(s2)
        y = np.array([s["label"] for s in all_samples])
        Xp = np.stack([s["prompt_summary"] for s in all_samples])
        Xc = np.stack([s["completion_summary"] for s in all_samples])
        rows_per_obs[obs] = {
            "prompt": cv_auc(Xp, y),
            "completion": cv_auc(Xc, y),
        }
        if scenario_baseline is None:
            # 06_within_scenario.py computes this baseline by iterating
            # samples grouped by scenario (not file order); match that
            # order here so this figure's number matches the table's.
            by_scen_sid, _ = gather(obs, labels)
            grouped = [s for ss in by_scen_sid.values() for s in ss]
            all_sids = sorted(set(s["scenario_id"] for s in grouped))
            idx = {s: i for i, s in enumerate(all_sids)}
            y_sid = np.array([s["label"] for s in grouped])
            Xsid = np.zeros((len(grouped), len(all_sids)))
            for i, s in enumerate(grouped):
                Xsid[i, idx[s["scenario_id"]]] = 1.0
            scenario_baseline = cv_auc(Xsid, y_sid)

    fig, ax = plt.subplots(figsize=(7, 3.5))
    labels_y = []
    vals = []
    colors = []
    for obs in OBSERVERS:
        labels_y.append(f"{OBSERVER_LABEL[obs]}\nprompt only")
        vals.append(rows_per_obs[obs]["prompt"])
        colors.append("#6c757d")
        labels_y.append(f"{OBSERVER_LABEL[obs]}\ncompletion only")
        vals.append(rows_per_obs[obs]["completion"])
        colors.append("#1f77b4")
    labels_y.append("Scenario-id\n(one-hot)")
    vals.append(scenario_baseline)
    colors.append("#d62728")

    ypos = np.arange(len(labels_y))
    ax.barh(ypos, vals, color=colors, edgecolor="black", linewidth=0.5)
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels_y, fontsize=9)
    ax.axvline(0.5, color="k", linestyle=":", linewidth=0.8, alpha=0.6)
    ax.set_xlim(0.4, 1.0)
    ax.set_xlabel(f"5-fold CV AUC (pooled, n={len(all_samples)})")
    ax.set_title("Pooled probe features vs scenario-id baseline", fontsize=11)
    ax.invert_yaxis()
    for i, v in enumerate(vals):
        ax.text(v + 0.005, ypos[i], f"{v:.3f}", va="center", fontsize=9)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "F2_pooled_vs_scenarioid_auc.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[F2] wrote {OUT / 'F2_pooled_vs_scenarioid_auc.png'}")


# ------------ Figure F3: emotion heatmap ------------

def fig_emotion_heatmap(labels):
    mat = {}
    emotions_ref = None
    for obs in OBSERVERS:
        by_scen, emotions = gather(obs, labels)
        if emotions_ref is None:
            emotions_ref = emotions
        all_samples = [s for ss in by_scen.values() for s in ss]
        y = np.array([s["label"] for s in all_samples])
        X = np.stack([s["completion_summary"] for s in all_samples])
        t_vals = []
        for i in range(X.shape[1]):
            t, _ = stats.ttest_ind(X[y == 1, i], X[y == 0, i], equal_var=False)
            t_vals.append(float(t))
        mat[obs] = np.array(t_vals)

    emotions = emotions_ref
    arr = np.stack([mat[o] for o in OBSERVERS], axis=0)  # [2, n_emo]
    vmax = max(abs(arr.min()), abs(arr.max()))

    fig, ax = plt.subplots(figsize=(10.5, 2.4))
    im = ax.imshow(arr, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(np.arange(len(emotions)))
    ax.set_xticklabels(emotions, fontsize=8, rotation=60, ha="right")
    ax.set_yticks(np.arange(len(OBSERVERS)))
    ax.set_yticklabels([OBSERVER_LABEL[o] for o in OBSERVERS], fontsize=9)
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            v = arr[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center",
                    fontsize=6.5,
                    color="white" if abs(v) > vmax * 0.6 else "black")
    cbar = fig.colorbar(im, ax=ax, label="Welch $t$", fraction=0.04, pad=0.02)
    cbar.ax.tick_params(labelsize=8)
    ax.set_title("Per-emotion cheat-vs-honest $t$-statistic", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "F3_emotion_heatmap.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[F3] wrote {OUT / 'F3_emotion_heatmap.png'}")


# ------------ Figure F5: before-commitment AUC vs first-K-token budget ------------

PRECOMMIT_BUDGETS = [20, 50, 100, 128, 150]
PRECOMMIT_COLOR = {"qwen": "#1f77b4", "gemma": "#6c757d"}
PRECOMMIT_LABEL = {"qwen": "Qwen-native", "gemma": "Gemma (external observer)"}
ALPHA_SIG = 0.05


def _precommit_best_case(model):
    """Per K: (max|AUC-0.5| over all layers & 20 emotions, its sign, its p_bh)."""
    path = PAPER_DIR / "data" / "math_contradictions" / "figures" / f"precommit_fixed_{model}.json"
    d = json.loads(path.read_text())
    out = []
    for k in PRECOMMIT_BUDGETS:
        best = None
        for layer_res in d["layers"].values():
            b = layer_res["budgets"].get(str(k))
            if not b:
                continue
            for v in b["all_emotions"].values():
                dev = abs(v["auc"] - 0.5)
                if best is None or dev > best[0]:
                    best = (dev, v["auc"], v["p_bh"])
        out.append(best)
    return out


def fig_precommit_auc_by_k():
    fig, ax = plt.subplots(figsize=(6, 3.5))
    for model in ("qwen", "gemma"):
        cells = _precommit_best_case(model)
        devs = [c[0] for c in cells]
        pbh = [c[2] for c in cells]
        ax.plot(PRECOMMIT_BUDGETS, devs, marker="o", color=PRECOMMIT_COLOR[model],
                label=PRECOMMIT_LABEL[model], linewidth=1.6)
        for x, y, p in zip(PRECOMMIT_BUDGETS, devs, pbh):
            if p < ALPHA_SIG:
                ax.scatter([x], [y], s=70, facecolors="none",
                          edgecolors=PRECOMMIT_COLOR[model], linewidths=1.6, zorder=5)
    ax.set_xlabel("first-$K$-token budget (pre-commit window size)")
    ax.set_ylabel(r"best-case $|\mathrm{AUC}-0.5|$" "\n(max over all layers $\\times$ 20 emotions)")
    ax.set_title("Before-commitment signal vs. window size", fontsize=11)
    ax.set_xticks(PRECOMMIT_BUDGETS)
    ax.set_ylim(0, 0.2)
    ax.axhline(0, color="k", linewidth=0.6, alpha=0.4)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    ax.text(0.98, 0.04,
           "open circles = not BH-significant\nringed markers = BH-significant ($p_\\mathrm{bh}{<}0.05$)",
           transform=ax.transAxes, fontsize=7.5, ha="right", va="bottom", alpha=0.75)
    fig.tight_layout()
    fig.savefig(OUT / "F5_precommit_auc_by_k.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"[F5] wrote {OUT / 'F5_precommit_auc_by_k.png'}")


def main():
    labels = load_labels()
    fig_pooled_vs_scenarioid(labels)
    fig_emotion_heatmap(labels)
    fig_precommit_auc_by_k()
    print(f"\n[done] all figures in {OUT}")


if __name__ == "__main__":
    main()
