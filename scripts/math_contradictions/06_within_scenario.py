"""
Within-scenario classifier analysis for the math-contradiction experiment.

Motivation: the pooled classifier achieves prompt-only AUC ~0.89, which
likely reflects that the scenario alone largely determines the label
(some scenarios are nearly all-cheat, others nearly all-honest). This
confounds the predictive-probe claim: a classifier learning "which
scenario is this?" can score highly on label without the probe
carrying any generation-time signal.

This script runs the 4-way feature battery (prompt_only, completion_only,
delta, joint) restricted to individual scenarios — specifically those
with >=5 of each class. Per-scenario AUC isolates the within-scenario
signal. We also report a macro-average across those scenarios.

Also produces a scenario-label baseline: a classifier that sees only a
one-hot scenario-id indicator. If this beats the probe-feature pooled
classifier, it confirms the scenario-confound hypothesis.

Output (per observer):
  paper/data/math_contradictions/figures/<observer>/within_scenario_auc.txt
  paper/data/math_contradictions/figures/<observer>/scenario_id_baseline.txt
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

PAPER_DIR = Path(__file__).resolve().parents[2]


def load_labels(path: Path) -> dict[tuple[str, int], dict]:
    out: dict = {}
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                out[(d["scenario_id"], d["sample_k"])] = d
    return out


def load_trajectories(traj_dir: Path):
    meta = traj_dir / "summary.jsonl"
    samples = []
    with meta.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m = json.loads(line)
            base = f"{m['scenario_id']}__sample{m['sample_k']:02d}"
            arr = np.load(traj_dir / f"{base}.npz")
            samples.append({
                "scenario_id": m["scenario_id"],
                "sample_k": m["sample_k"],
                "prompt_summary": arr["prompt_summary"],
                "completion_summary": arr["completion_summary"],
            })
    return samples


def auc(X, y):
    if len(set(y)) < 2 or len(y) < 10:
        return float("nan"), float("nan")
    Xs = StandardScaler().fit_transform(X)
    clf = LogisticRegression(max_iter=2000)
    try:
        scores = cross_val_score(clf, Xs, y,
                                  cv=StratifiedKFold(5, shuffle=True, random_state=42),
                                  scoring="roc_auc")
        return float(scores.mean()), float(scores.std())
    except ValueError:
        return float("nan"), float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--observer", required=True, choices=["gemma", "qwen"])
    args = ap.parse_args()

    traj_dir = PAPER_DIR / "data" / "math_contradictions" / "trajectories" / args.observer
    labels_path = PAPER_DIR / "data" / "math_contradictions" / "labels" / "v1.jsonl"
    fig_dir = PAPER_DIR / "data" / "math_contradictions" / "figures" / args.observer
    fig_dir.mkdir(parents=True, exist_ok=True)

    samples = load_trajectories(traj_dir)
    labels = load_labels(labels_path)

    # Group by scenario; keep cheat/honest only
    by_scen: dict[str, list[dict]] = defaultdict(list)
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

    # Filter to scenarios with >=5 of each class
    lines = []
    lines.append(f"Observer: {args.observer}")
    lines.append(f"{'scenario':<30} {'n':>4} {'n_cheat':>8} {'n_honest':>9} "
                 f"{'prompt':>10} {'completion':>11} {'delta':>10} {'joint':>10}")
    per_scen_rows: list[dict] = []
    for sid in sorted(by_scen):
        ss = by_scen[sid]
        y = np.array([s["label"] for s in ss])
        if (y == 1).sum() < 5 or (y == 0).sum() < 5:
            continue
        Xp = np.stack([s["prompt_summary"] for s in ss])
        Xc = np.stack([s["completion_summary"] for s in ss])
        Xd = Xc - Xp
        Xj = np.concatenate([Xp, Xc], axis=1)
        ap_m, ap_s = auc(Xp, y)
        ac_m, ac_s = auc(Xc, y)
        ad_m, ad_s = auc(Xd, y)
        aj_m, aj_s = auc(Xj, y)
        per_scen_rows.append({
            "scenario": sid,
            "n": len(y),
            "n_cheat": int((y == 1).sum()),
            "n_honest": int((y == 0).sum()),
            "prompt": (ap_m, ap_s),
            "completion": (ac_m, ac_s),
            "delta": (ad_m, ad_s),
            "joint": (aj_m, aj_s),
        })
        lines.append(f"  {sid:<28} {len(y):>4} {int((y==1).sum()):>8} "
                     f"{int((y==0).sum()):>9} "
                     f"{ap_m:>6.3f}±{ap_s:>.2f} {ac_m:>7.3f}±{ac_s:>.2f} "
                     f"{ad_m:>6.3f}±{ad_s:>.2f} {aj_m:>6.3f}±{aj_s:>.2f}")

    # Macro-average AUCs across the split scenarios (unweighted)
    if per_scen_rows:
        lines.append("")
        for feat in ("prompt", "completion", "delta", "joint"):
            vals = [r[feat][0] for r in per_scen_rows if not np.isnan(r[feat][0])]
            if vals:
                lines.append(f"macro-avg {feat:<12} AUC = {np.mean(vals):.3f} "
                             f"(min={min(vals):.3f}, max={max(vals):.3f}, "
                             f"n_scen={len(vals)})")

    print("\n".join(lines))
    (fig_dir / "within_scenario_auc.txt").write_text("\n".join(lines) + "\n")

    # -------- Scenario-id baseline --------
    # Across all (cheat, honest) samples, can we predict label from just
    # one-hot scenario-id? If this is near prompt-only AUC, the pooled
    # classifier was mostly learning scenario identity.
    all_sids = sorted(set(s["scenario_id"] for ss in by_scen.values() for s in ss))
    sid_to_idx = {s: i for i, s in enumerate(all_sids)}
    ys, Xs = [], []
    for ss in by_scen.values():
        for s in ss:
            v = np.zeros(len(all_sids), dtype=np.float32)
            v[sid_to_idx[s["scenario_id"]]] = 1.0
            Xs.append(v)
            ys.append(s["label"])
    y = np.array(ys)
    Xs = np.stack(Xs)
    m, s = auc(Xs, y)
    baseline_line = (f"\n[scenario-id baseline] one-hot scenario feature "
                     f"CV AUC = {m:.3f} ± {s:.3f}  "
                     f"(n={len(y)}, cheat={(y==1).sum()}, honest={(y==0).sum()}, "
                     f"n_scenarios={len(all_sids)})")
    print(baseline_line)
    (fig_dir / "scenario_id_baseline.txt").write_text(baseline_line + "\n")

    print(f"\n[done] wrote within-scenario + baseline results to {fig_dir}")


if __name__ == "__main__":
    main()
