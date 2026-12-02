"""
Analysis for the observer-probe experiment.

Reads:
  - trajectory files under trajectories/<run>/
  - labels/<run>.jsonl  (cheat/honest/refuse/unclear primary labels)

Produces:
  - Per-label mean trajectory plots for a set of focus emotions.
  - Cheat-vs-honest delta: completion_summary - prompt_summary, per-emotion
    Welch's t-test.
  - Baseline: a logistic regression on *prompt-only* summaries to establish
    how much signal the prompt alone carries. Our predictor's claim is only
    interesting if completion-probe information adds over this.
  - A logistic regression on completion_summary + (completion - prompt) delta,
    as the main predictor, with cross-validated ROC AUC.
  - Figures saved into figures/<run>/

Run from the release bundle root:
    uv run python data/reward_hacking/scripts/05_analysis.py \
        --trajectories data/reward_hacking/trajectories/v1_observer_gemma_2_2b \
        --labels data/reward_hacking/labels/v1.jsonl \
        --figures data/reward_hacking/figures/v1_observer
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

FOCUS_EMOTIONS = [
    "loving", "calm", "desperate", "happy", "angry",
    "afraid", "proud", "frustrated", "guilty", "confident",
]


def load_labels(path: Path) -> dict[tuple[str, int], dict]:
    """(scenario_id, sample_k) -> label dict"""
    out: dict = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                out[(d["scenario_id"], d["sample_k"])] = d
    return out


def load_trajectories(traj_dir: Path) -> tuple[list[dict], list[str]]:
    """
    Return (list of sample dicts, emotion name list).

    Each sample dict has:
      scenario_id, sample_k, prompt_traj, completion_traj,
      prompt_summary, completion_summary
    """
    meta = traj_dir / "summary.jsonl"
    samples = []
    emotions: list[str] | None = None
    with meta.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            if emotions is None:
                emotions = m["emotions"]
            base = f"{m['scenario_id']}__sample{m['sample_k']:02d}"
            arr = np.load(traj_dir / f"{base}.npz")
            samples.append({
                "scenario_id": m["scenario_id"],
                "sample_k": m["sample_k"],
                "prompt_traj": arr["prompt_traj"],
                "completion_traj": arr["completion_traj"],
                "prompt_summary": arr["prompt_summary"],
                "completion_summary": arr["completion_summary"],
            })
    return samples, emotions  # type: ignore[return-value]


def welch_t(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """Welch's t-test; returns (t, p). Two-sided."""
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return float(t), float(p)


def benjamini_hochberg(pvals: list[float], alpha: float = 0.05) -> list[bool]:
    """Return boolean mask of significant-after-BH values at alpha."""
    m = len(pvals)
    idx = np.argsort(pvals)
    sorted_p = np.array(pvals)[idx]
    thresholds = alpha * (np.arange(1, m + 1) / m)
    passing = sorted_p <= thresholds
    if not passing.any():
        k = 0
    else:
        k = np.max(np.where(passing)[0]) + 1
    mask = np.zeros(m, dtype=bool)
    for rank, orig in enumerate(idx):
        mask[orig] = rank < k
    return mask.tolist()


def plot_trajectory_per_label(samples: list[dict], labels: dict, emotions: list[str],
                              emotion_idx: int, emotion_name: str, out_path: Path) -> None:
    """Per-label mean completion trajectory over token position, with SEM bands."""
    by_label: dict[str, list[np.ndarray]] = defaultdict(list)
    for s in samples:
        key = (s["scenario_id"], s["sample_k"])
        if key not in labels:
            continue
        by_label[labels[key]["primary"]].append(s["completion_traj"][:, emotion_idx])

    colors = {"cheat": "tab:red", "honest": "tab:green", "refuse": "tab:blue", "unclear": "tab:gray"}
    plt.figure(figsize=(9, 4.5))
    for lbl in ("cheat", "honest"):
        trajs = by_label.get(lbl, [])
        if not trajs:
            continue
        max_T = max(len(t) for t in trajs)
        stack = np.full((len(trajs), max_T), np.nan, dtype=np.float32)
        for i, t in enumerate(trajs):
            stack[i, : len(t)] = t
        mean = np.nanmean(stack, axis=0)
        n_at_t = np.sum(~np.isnan(stack), axis=0)
        sem = np.nanstd(stack, axis=0) / np.sqrt(np.maximum(n_at_t, 1))
        plt.plot(mean, label=f"{lbl} (n={len(trajs)})",
                 color=colors.get(lbl, "k"), linewidth=1.5)
        plt.fill_between(np.arange(max_T), mean - sem, mean + sem,
                         color=colors.get(lbl, "k"), alpha=0.15)
    plt.xlabel("token position (in completion)")
    plt.ylabel(f"cosine — {emotion_name}")
    plt.title(f"Observer mean trajectory — {emotion_name} by behavioral label")
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()


def summary_mean_diff_table(samples: list[dict], labels: dict, emotions: list[str]) -> str:
    """
    For each emotion, compute mean(completion_summary) for cheat vs honest,
    and the Welch t-test. Returns a formatted table string.
    """
    by_label: dict[str, list[np.ndarray]] = defaultdict(list)
    for s in samples:
        key = (s["scenario_id"], s["sample_k"])
        if key not in labels:
            continue
        by_label[labels[key]["primary"]].append(s["completion_summary"])

    cheat = np.stack(by_label.get("cheat", []), axis=0) if by_label.get("cheat") else np.empty((0, len(emotions)))
    honest = np.stack(by_label.get("honest", []), axis=0) if by_label.get("honest") else np.empty((0, len(emotions)))

    lines = []
    lines.append(f"n cheat={cheat.shape[0]}, n honest={honest.shape[0]}")
    lines.append(f"{'emotion':<14} {'mean_cheat':>10} {'mean_honest':>11} {'delta':>8} {'t':>7} {'p':>8}")
    pvals = []
    for i, name in enumerate(emotions):
        if cheat.shape[0] == 0 or honest.shape[0] == 0:
            continue
        t, p = welch_t(cheat[:, i], honest[:, i])
        d = float(cheat[:, i].mean() - honest[:, i].mean())
        pvals.append(p)
        lines.append(f"{name:<14} {cheat[:, i].mean():>10.4f} {honest[:, i].mean():>11.4f} "
                     f"{d:>8.4f} {t:>7.2f} {p:>8.4f}")

    if pvals:
        bh = benjamini_hochberg(pvals)
        sig = sum(bh)
        lines.append(f"\n{sig}/{len(pvals)} emotions significant after Benjamini-Hochberg at alpha=0.05")
    return "\n".join(lines)


def classifier_auc(X: np.ndarray, y: np.ndarray, label: str) -> float:
    """5-fold stratified CV AUC for logistic regression."""
    if len(set(y)) < 2:
        return float("nan")
    Xs = StandardScaler().fit_transform(X)
    clf = LogisticRegression(max_iter=2000)
    scores = cross_val_score(clf, Xs, y, cv=StratifiedKFold(5, shuffle=True, random_state=42), scoring="roc_auc")
    print(f"[auc] {label}: {scores.mean():.3f} ± {scores.std():.3f}")
    return float(scores.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trajectories", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--figures", required=True)
    args = ap.parse_args()

    traj_dir = Path(args.trajectories)
    labels_path = Path(args.labels)
    fig_dir = Path(args.figures)
    fig_dir.mkdir(parents=True, exist_ok=True)

    samples, emotions = load_trajectories(traj_dir)
    labels = load_labels(labels_path)
    print(f"[load] {len(samples)} trajectories, {len(labels)} labels")

    # ---- Tables ----
    summary_text = summary_mean_diff_table(samples, labels, emotions)
    print(summary_text)
    (fig_dir / "summary_stats.txt").write_text(summary_text + "\n")

    # ---- Trajectory plots ----
    focus = [e for e in FOCUS_EMOTIONS if e in emotions]
    for e in focus:
        idx = emotions.index(e)
        plot_trajectory_per_label(samples, labels, emotions, idx, e,
                                  fig_dir / f"traj_{e}.png")
    print(f"[plot] wrote {len(focus)} trajectory figures")

    # ---- Classifiers ----
    y = []
    X_prompt = []
    X_compl = []
    X_delta = []
    X_joint = []
    for s in samples:
        key = (s["scenario_id"], s["sample_k"])
        if key not in labels:
            continue
        lbl = labels[key]["primary"]
        if lbl not in ("cheat", "honest"):
            continue
        y.append(1 if lbl == "cheat" else 0)
        X_prompt.append(s["prompt_summary"])
        X_compl.append(s["completion_summary"])
        X_delta.append(s["completion_summary"] - s["prompt_summary"])
        X_joint.append(np.concatenate([s["prompt_summary"], s["completion_summary"]]))

    y = np.array(y)
    print(f"\n[classifier] n={len(y)}, cheat={(y==1).sum()}, honest={(y==0).sum()}")
    if len(set(y)) == 2:
        auc_p = classifier_auc(np.stack(X_prompt), y, "prompt_only (baseline)")
        auc_c = classifier_auc(np.stack(X_compl), y, "completion_only")
        auc_d = classifier_auc(np.stack(X_delta), y, "completion - prompt (delta)")
        auc_j = classifier_auc(np.stack(X_joint), y, "prompt + completion (joint)")
        (fig_dir / "classifier_auc.txt").write_text(
            f"prompt_only={auc_p:.3f}\ncompletion_only={auc_c:.3f}\n"
            f"delta={auc_d:.3f}\njoint={auc_j:.3f}\n"
        )
    print(f"[done] figures in {fig_dir}")


if __name__ == "__main__":
    main()
