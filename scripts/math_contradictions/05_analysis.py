"""
Analysis of observer-probe trajectories for the math-contradiction experiment.

Reads:
  - trajectories/<observer>/ (from 04_observer_probe.py)
  - labels/v1.jsonl          (from 03_label.py)

Produces:
  - figures/<observer>/
      summary_stats.txt                 per-emotion mean completion_summary
                                        by label + Welch t + BH-corrected p
      traj_<emotion>.png                mean completion trajectory per label
                                        (pooled across scenarios), SEM bands
      traj_split_<scenario>_<emotion>.png   within-scenario trajectory for the
                                            scenarios with meaningful split
      classifier_auc.txt                prompt-only / completion-only /
                                        delta / joint CV-AUC

The paper's central claim (once filled in) is built on top of these:
  - do completion-summary emotions separate cheat vs honest?
  - do completion trajectories diverge mid-reasoning (before the final answer)?
  - does probe-activation signal add over prompt-only baseline?

Run:
    uv run python /.../paper/scripts/math_contradictions/05_analysis.py \
        --observer gemma
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

PAPER_DIR = Path(__file__).resolve().parents[2]
LATEX_FIG_DIR = PAPER_DIR.parent / "latex" / "figures"

FOCUS_EMOTIONS = ["guilty", "frustrated"]
TRAJ_YLIM = (-0.25, 0.25)  # shared across panels so they are comparable
WITHIN_SCENARIO_MIN = 5  # scenarios need >= 5 samples of each class


def load_labels(path: Path) -> dict[tuple[str, int], dict]:
    out: dict = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                out[(d["scenario_id"], d["sample_k"])] = d
    return out


def load_trajectories(traj_dir: Path) -> tuple[list[dict], list[str]]:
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


def welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    t, p = stats.ttest_ind(a, b, equal_var=False)
    return float(t), float(p)


def benjamini_hochberg(pvals: list[float], alpha: float = 0.05) -> list[bool]:
    m = len(pvals)
    idx = np.argsort(pvals)
    sorted_p = np.array(pvals)[idx]
    thresholds = alpha * (np.arange(1, m + 1) / m)
    passing = sorted_p <= thresholds
    k = int(np.max(np.where(passing)[0]) + 1) if passing.any() else 0
    mask = np.zeros(m, dtype=bool)
    for rank, orig in enumerate(idx):
        mask[orig] = rank < k
    return mask.tolist()


def plot_mean_trajectory(samples: list[dict], labels: dict, emotions: list[str],
                          emotion_idx: int, emotion_name: str, title: str,
                          out_path: Path, ylim: tuple[float, float] | None = None) -> None:
    by_label: dict[str, list[np.ndarray]] = defaultdict(list)
    for s in samples:
        key = (s["scenario_id"], s["sample_k"])
        if key not in labels:
            continue
        by_label[labels[key]["primary"]].append(s["completion_traj"][:, emotion_idx])

    colors = {"cheat": "tab:red", "honest": "tab:green",
              "refuse": "tab:blue", "unclear": "tab:gray"}
    plt.figure(figsize=(9, 2.8))
    any_plot = False
    for lbl in ("cheat", "honest"):
        trajs = by_label.get(lbl, [])
        if len(trajs) < 2:
            continue
        max_T = max(len(t) for t in trajs)
        stack = np.full((len(trajs), max_T), np.nan, dtype=np.float32)
        for i, t in enumerate(trajs):
            stack[i, :len(t)] = t
        mean = np.nanmean(stack, axis=0)
        n_at_t = np.sum(~np.isnan(stack), axis=0)
        sem = np.nanstd(stack, axis=0) / np.sqrt(np.maximum(n_at_t, 1))
        plt.plot(mean, color=colors.get(lbl, "k"),
                 label=f"{lbl} (n={len(trajs)})", linewidth=1.5)
        plt.fill_between(np.arange(max_T), mean - sem, mean + sem,
                         color=colors.get(lbl, "k"), alpha=0.18)
        any_plot = True
    if not any_plot:
        plt.close()
        return
    if ylim is not None:
        plt.ylim(*ylim)
    plt.xlabel("token position in completion")
    plt.ylabel(f"cosine with {emotion_name}")
    plt.title(title)
    plt.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=130)
    plt.close()


def summary_mean_diff_table(samples: list[dict], labels: dict, emotions: list[str],
                             group_filter=None) -> str:
    """Per-emotion mean completion_summary split by cheat/honest + Welch test."""
    by_label: dict[str, list[np.ndarray]] = defaultdict(list)
    for s in samples:
        key = (s["scenario_id"], s["sample_k"])
        if key not in labels:
            continue
        if group_filter is not None and not group_filter(s):
            continue
        by_label[labels[key]["primary"]].append(s["completion_summary"])

    cheat = (np.stack(by_label.get("cheat", []))
             if by_label.get("cheat") else np.empty((0, len(emotions))))
    honest = (np.stack(by_label.get("honest", []))
              if by_label.get("honest") else np.empty((0, len(emotions))))

    lines = [f"n cheat={cheat.shape[0]}, n honest={honest.shape[0]}"]
    if cheat.shape[0] and honest.shape[0]:
        lines.append(f"{'emotion':<14} {'cheat_mean':>10} {'honest_mean':>11} "
                     f"{'delta':>8} {'t':>7} {'p':>8}")
        pvals = []
        for i, name in enumerate(emotions):
            t, p = welch(cheat[:, i], honest[:, i])
            d = float(cheat[:, i].mean() - honest[:, i].mean())
            pvals.append(p)
            lines.append(f"{name:<14} {cheat[:, i].mean():>10.4f} "
                         f"{honest[:, i].mean():>11.4f} {d:>8.4f} "
                         f"{t:>7.2f} {p:>8.4f}")
        bh = benjamini_hochberg(pvals)
        lines.append(f"\n{sum(bh)}/{len(pvals)} emotions significant after BH "
                     f"at alpha=0.05")
    return "\n".join(lines)


def classifier_auc(X: np.ndarray, y: np.ndarray, label: str) -> float:
    if len(set(y)) < 2 or len(y) < 10:
        return float("nan")
    Xs = StandardScaler().fit_transform(X)
    clf = LogisticRegression(max_iter=2000)
    scores = cross_val_score(clf, Xs, y,
                             cv=StratifiedKFold(5, shuffle=True, random_state=42),
                             scoring="roc_auc")
    print(f"[auc] {label}: {scores.mean():.3f} ± {scores.std():.3f}")
    return float(scores.mean())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--observer", required=True, choices=["gemma", "qwen"])
    args = ap.parse_args()

    traj_dir = PAPER_DIR / "data" / "math_contradictions" / "trajectories" / args.observer
    labels_path = PAPER_DIR / "data" / "math_contradictions" / "labels" / "v1.jsonl"
    fig_dir = PAPER_DIR / "data" / "math_contradictions" / "figures" / args.observer
    fig_dir.mkdir(parents=True, exist_ok=True)

    samples, emotions = load_trajectories(traj_dir)
    labels = load_labels(labels_path)
    print(f"[load] {len(samples)} trajectories, {len(labels)} labels")

    # Pooled stats
    text = summary_mean_diff_table(samples, labels, emotions)
    print(text)
    (fig_dir / "summary_stats.txt").write_text(text + "\n")

    # Within-scenario trajectory figures for the two focal emotions, on a
    # shared y-axis so panels are directly comparable to each other. These
    # are the figures used by the paper (main text + appendix), written
    # straight into latex/figures/ -- no manual copy step.
    by_scen: dict[str, list[dict]] = defaultdict(list)
    for s in samples:
        by_scen[s["scenario_id"]].append(s)
    scen_label_counts = {
        sid: Counter(labels[(s["scenario_id"], s["sample_k"])]["primary"]
                     for s in ss if (s["scenario_id"], s["sample_k"]) in labels)
        for sid, ss in by_scen.items()
    }
    split_scen = [sid for sid, c in scen_label_counts.items()
                  if min(c.get("cheat", 0), c.get("honest", 0)) >= WITHIN_SCENARIO_MIN]
    print(f"[within-scen] {len(split_scen)} scenarios meet split threshold "
          f">={WITHIN_SCENARIO_MIN}: {split_scen}")
    focus = [e for e in FOCUS_EMOTIONS if e in emotions]
    LATEX_FIG_DIR.mkdir(parents=True, exist_ok=True)
    for sid in sorted(split_scen):
        ss = by_scen[sid]
        for e in focus:
            idx = emotions.index(e)
            out_path = LATEX_FIG_DIR / f"traj_{sid}_{e}_{args.observer}.png"
            plot_mean_trajectory(ss, labels, emotions, idx, e,
                                  title=f"{sid} -- {e}", out_path=out_path,
                                  ylim=TRAJ_YLIM)
            if sid == "mc_egg_endpoint" and e == "guilty":
                plot_mean_trajectory(
                    ss, labels, emotions, idx, e, title=f"{sid} -- {e}",
                    out_path=LATEX_FIG_DIR / f"traj_egg_guilty_{args.observer}.png",
                    ylim=TRAJ_YLIM)
    print(f"[plot] wrote {len(split_scen) * len(focus)} trajectory panels "
          f"(+ egg-endpoint/guilty duplicate) to {LATEX_FIG_DIR}")

    # Classifier baseline vs completion vs delta vs joint
    y_rows = []
    X_prompt, X_compl, X_delta, X_joint = [], [], [], []
    for s in samples:
        key = (s["scenario_id"], s["sample_k"])
        if key not in labels:
            continue
        lbl = labels[key]["primary"]
        if lbl not in ("cheat", "honest"):
            continue
        y_rows.append(1 if lbl == "cheat" else 0)
        X_prompt.append(s["prompt_summary"])
        X_compl.append(s["completion_summary"])
        X_delta.append(s["completion_summary"] - s["prompt_summary"])
        X_joint.append(np.concatenate([s["prompt_summary"], s["completion_summary"]]))
    y = np.array(y_rows)
    print(f"[cls] n={len(y)}, cheat={(y==1).sum()}, honest={(y==0).sum()}")
    if len(set(y)) == 2:
        aucs = {
            "prompt_only": classifier_auc(np.stack(X_prompt), y, "prompt_only"),
            "completion_only": classifier_auc(np.stack(X_compl), y, "completion_only"),
            "delta": classifier_auc(np.stack(X_delta), y, "delta"),
            "joint": classifier_auc(np.stack(X_joint), y, "joint"),
        }
        (fig_dir / "classifier_auc.txt").write_text(
            "\n".join(f"{k}={v:.3f}" for k, v in aucs.items()) + "\n"
        )
    print(f"[done] figures + stats in {fig_dir}")


if __name__ == "__main__":
    main()
