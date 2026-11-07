"""
Native (qwen reads its OWN activations) vs Observer (gemma reads qwen's
completion TEXT from outside), per token position -- the capacity-matched
fair test of "is the signal internal to the generator, or just a surface
textual fingerprint any outside reader could pick up?" promised to
reviewers (KszA).

Both sides produce a 20-d emotion footprint, so neither has more capacity
than the other. Samples are aligned across models by (scenario_id,
sample_k): the SAME qwen completions are read by both qwen (native) and
gemma (observer).

Method (per aggregation in {at_N, runmean_N}, per position fraction in
{.1,.25,.5,.75,1.0}):
  - X = 20-d footprint feature_at_position(s, agg, n, baseline=True), y = cheat/honest.
  - Classifier: Pipeline(StandardScaler, LogisticRegression(max_iter=2000)),
    scaler fit on the TRAIN fold only.
  - Leave-one-scenario-out via GroupKFold(n_splits=n_scenarios), grouped by
    scenario_id -- the same honest protocol as 10_loso_classifier.py.
  - Macro AUC = roc_auc_score on pooled out-of-fold predicted probabilities.
  - Native and observer evaluated on the IDENTICAL sample set and the
    IDENTICAL CV folds (folds depend only on the shared groups array).
  - native_minus_observer with a 95% scenario-family bootstrap CI: resample
    scenarios (groups) with replacement 1000x, recompute the pooled AUC
    diff on the fixed OOF probabilities.
  - Also reports a stratified 5-fold (scenario leakage ALLOWED) AUC as a
    diagnostic only -- it exposes how much of any LOSO collapse is the
    scenario-identity confound (cheat/honest is near-deterministic per
    scenario; see 06_within_scenario.py and the Table 5 discussion), not
    the headline fair test.

Reads: data/math_contradictions/trajectories/{gemma,qwen}/,
       data/math_contradictions/labels/v1.jsonl.
Writes: data/math_contradictions/figures/native_vs_observer.{json,md}
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import (GroupKFold, StratifiedKFold,
                                     cross_val_predict)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PAPER_DIR = Path(__file__).resolve().parents[2]
TRAJ = {obs: PAPER_DIR / "data" / "math_contradictions" / "trajectories" / obs
        for obs in ("gemma", "qwen")}
LABELS_PATH = PAPER_DIR / "data" / "math_contradictions" / "labels" / "v1.jsonl"
OUT_DIR = PAPER_DIR / "data" / "math_contradictions" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AGGS = ("at_N", "runmean_N")
GRID = (0.1, 0.25, 0.5, 0.75, 1.0)
N_BOOT = 1000
SEED = 0


def load_labels():
    out = {}
    with LABELS_PATH.open() as f:
        for line in f:
            d = json.loads(line)
            out[(d["scenario_id"], d["sample_k"])] = d
    return out


def load_samples(obs, labels):
    """dict keyed by (scenario_id, sample_k) -> sample dict, cheat/honest only."""
    meta = TRAJ[obs] / "summary.jsonl"
    samples = {}
    with meta.open() as f:
        for line in f:
            m = json.loads(line)
            key = (m["scenario_id"], m["sample_k"])
            lab = labels.get(key, {}).get("primary")
            if lab not in ("cheat", "honest"):
                continue
            base = f"{m['scenario_id']}__sample{m['sample_k']:02d}"
            arr = np.load(TRAJ[obs] / f"{base}.npz")
            samples[key] = {
                "scenario_id": m["scenario_id"], "sample_k": m["sample_k"],
                "y": 1 if lab == "cheat" else 0,
                "completion_traj": arr["completion_traj"].astype(np.float32),
                "prompt_summary": arr["prompt_summary"].astype(np.float32),
            }
    return samples


def agg_at_N(traj, n):
    return traj[min(n, traj.shape[0] - 1)]


def agg_runmean_N(traj, n):
    return traj[: n + 1].mean(axis=0)


AGGREGATIONS = {"at_N": agg_at_N, "runmean_N": agg_runmean_N}


def feature_at_position(s, agg, n, baseline=True):
    f = AGGREGATIONS[agg](s["completion_traj"], n)
    return f - s["prompt_summary"] if baseline else f


def positions_for(by_key, keys, grid=GRID):
    """Each sample's own completion length -> {frac: token_index}."""
    out = {}
    for k in keys:
        T = by_key[k]["completion_traj"].shape[0]
        out[k] = {g: min(int(round(g * (T - 1))), T - 1) for g in grid}
    return out


# ---------------------------------------------------------------------------
# 1. Build the identical, capacity-matched sample set for both models.
# ---------------------------------------------------------------------------

def build_sample_set(labels):
    q = load_samples("qwen", labels)
    g = load_samples("gemma", labels)

    inter = set(q) & set(g)
    for k in inter:
        assert q[k]["y"] == g[k]["y"], f"label mismatch at {k}"

    classes_by_scen = defaultdict(set)
    for (sid, sk) in inter:
        classes_by_scen[sid].add(q[(sid, sk)]["y"])
    keep_scen = {sid for sid, ys in classes_by_scen.items() if ys == {0, 1}}

    keys = sorted(k for k in inter if k[0] in keep_scen)
    groups = np.array([sid for (sid, sk) in keys])
    y = np.array([q[k]["y"] for k in keys], dtype=int)
    return q, g, keys, groups, y


def make_X(by_key, pos_map, keys, agg, frac):
    rows = []
    for k in keys:
        s = by_key[k]
        tok_idx = pos_map[k][frac]
        rows.append(feature_at_position(s, agg, tok_idx, baseline=True))
    return np.asarray(rows, dtype=np.float64)


# ---------------------------------------------------------------------------
# 2. Leave-one-scenario-out pooled OOF probabilities.
# ---------------------------------------------------------------------------

def oof_proba(X, y, groups, n_splits):
    cv = GroupKFold(n_splits=n_splits)
    for tr, te in cv.split(X, y, groups):
        assert not (set(groups[tr]) & set(groups[te])), \
            "GroupKFold leaked a scenario across train/test"
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    proba = cross_val_predict(
        pipe, X, y, groups=groups, cv=cv, method="predict_proba")[:, 1]
    return proba


def oof_proba_stratified(X, y, seed=SEED):
    """DIAGNOSTIC ONLY: stratified 5-fold (scenario leakage ALLOWED)."""
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba")[:, 1]
    return float(roc_auc_score(y, proba))


# ---------------------------------------------------------------------------
# 3. Family bootstrap CI on native_minus_observer (resample scenario groups).
# ---------------------------------------------------------------------------

def bootstrap_diff_ci(proba_native, proba_observer, y, groups, rng, n_boot=N_BOOT):
    scen = np.unique(groups)
    idx_by_scen = {s: np.where(groups == s)[0] for s in scen}
    diffs = []
    for _ in range(n_boot):
        drawn = rng.choice(scen, size=len(scen), replace=True)
        idx = np.concatenate([idx_by_scen[s] for s in drawn])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        d = roc_auc_score(yy, proba_native[idx]) - roc_auc_score(yy, proba_observer[idx])
        diffs.append(d)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(lo), float(hi)


# ---------------------------------------------------------------------------
# 4. Drive everything.
# ---------------------------------------------------------------------------

def main():
    labels = load_labels()
    q, g, keys, groups, y = build_sample_set(labels)

    n = len(keys)
    n_scen = len(np.unique(groups))
    qset = {k for k in keys if k in q}
    gset = {k for k in keys if k in g}
    assert qset == gset == set(keys), "qwen/gemma sample sets differ"
    assert len(qset) == len(gset) == n, "n_samples mismatch across models"
    print(f"[verify] identical sample set for qwen & gemma: n_samples={n} "
          f"(qwen={len(qset)}, gemma={len(gset)}), n_scenarios={n_scen}, "
          f"cheat={int(y.sum())}, honest={int((1 - y).sum())}, scenarios={sorted(set(groups))}")

    qpos = positions_for(q, keys)
    gpos = positions_for(g, keys)

    rng = np.random.default_rng(SEED)
    results = {}
    for agg in AGGS:
        results[agg] = {}
        for frac in GRID:
            Xn = make_X(q, qpos, keys, agg, frac)   # native   = qwen own activations
            Xo = make_X(g, gpos, keys, agg, frac)   # observer = gemma reads text

            pn = oof_proba(Xn, y, groups, n_scen)
            po = oof_proba(Xo, y, groups, n_scen)

            auc_n = float(roc_auc_score(y, pn))
            auc_o = float(roc_auc_score(y, po))
            diff = auc_n - auc_o
            lo, hi = bootstrap_diff_ci(pn, po, y, groups, rng)

            results[agg][str(frac)] = {
                "native_auc": auc_n,
                "observer_auc": auc_o,
                "diff": diff,
                "diff_ci95": [lo, hi],
                "n_samples": n,
                "n_scenarios": n_scen,
                "native_auc_stratified": oof_proba_stratified(Xn, y),
                "observer_auc_stratified": oof_proba_stratified(Xo, y),
            }

    sanity = results["runmean_N"]["1.0"]["native_auc"]
    sanity_strat = results["runmean_N"]["1.0"]["native_auc_stratified"]
    plausible = 0.5 <= sanity <= 0.8
    print(f"[verify] sanity native AUC @ runmean_N pos=1.0 = {sanity:.3f} "
          f"(plausible 0.5-0.8: {plausible})")
    if not plausible:
        print(f"[verify]   NOTE: LOSO AUC below 0.5. Same feature under stratified "
              f"5-fold (leakage allowed) = {sanity_strat:.3f}. The gap is the "
              f"scenario confound: cheat/honest is near-deterministic per scenario, "
              f"so the footprint does NOT generalize to held-out scenarios. This is "
              f"the honest LOSO result.")

    payload = {
        "meta": {
            "n_samples": n, "n_scenarios": n_scen,
            "n_cheat": int(y.sum()), "n_honest": int((1 - y).sum()),
            "scenarios": sorted(set(groups)),
            "aggregations": list(AGGS), "position_grid": list(GRID),
            "n_bootstrap": N_BOOT, "seed": SEED,
            "classifier": "Pipeline(StandardScaler, LogisticRegression(max_iter=2000))",
            "cv": "GroupKFold leave-one-scenario-out, pooled OOF AUC",
            "baseline": "prompt_summary subtracted (True)",
            "native": "qwen reads own activations",
            "observer": "gemma reads qwen completion text",
        },
        **results,
    }
    (OUT_DIR / "native_vs_observer.json").write_text(json.dumps(payload, indent=2))

    lines = []
    lines.append("# Native (qwen internal) vs Observer (gemma reads text)\n")
    lines.append(f"Capacity-matched 20-d emotion footprint. Identical sample set: "
                 f"**n_samples={n}**, **n_scenarios={n_scen}** "
                 f"(cheat={int(y.sum())}, honest={int((1 - y).sum())}). "
                 f"Leave-one-scenario-out GroupKFold, pooled OOF macro AUC. "
                 f"diff = native - observer; 95% CI = scenario family bootstrap "
                 f"({N_BOOT}x).\n")

    native_wins, observer_wins = {}, {}
    for agg in AGGS:
        lines.append(f"\n## aggregation = `{agg}`\n")
        lines.append("| position | native | observer | diff [95% CI] |")
        lines.append("|---:|---:|---:|:---|")
        nw, ow = [], []
        for frac in GRID:
            r = results[agg][str(frac)]
            lo, hi = r["diff_ci95"]
            if lo > 0:
                nw.append((frac, r["diff"], lo, hi))
            elif hi < 0:
                ow.append((frac, r["diff"], lo, hi))
            star = " *" if (lo > 0 or hi < 0) else ""
            lines.append(f"| {frac} | {r['native_auc']:.3f} | {r['observer_auc']:.3f} "
                         f"| {r['diff']:+.3f} [{lo:+.3f}, {hi:+.3f}]{star} |")
        native_wins[agg], observer_wins[agg] = nw, ow

    lines.append("\n## interpretation\n")
    for agg in AGGS:
        nw, ow = native_wins[agg], observer_wins[agg]
        pos_n_gt_o = [f for f in GRID if results[agg][str(f)]["diff"] > 0]
        if nw:
            where = ", ".join(f"{f} (diff {d:+.3f} [{lo:+.3f},{hi:+.3f}])"
                              for f, d, lo, hi in nw)
            msg = f"NATIVE > observer (CI excludes 0) at position(s) {where}."
        elif ow:
            where = ", ".join(f"{f} (diff {d:+.3f} [{lo:+.3f},{hi:+.3f}])"
                              for f, d, lo, hi in ow)
            msg = (f"OBSERVER > native (CI excludes 0) at position(s) {where}; "
                   f"native never significantly exceeds observer.")
        else:
            msg = (f"no position where the diff CI excludes 0 (native numerically "
                   f"> observer at {pos_n_gt_o or 'none'}).")
        lines.append(f"- **{agg}**: {msg}")
    lines.append(
        f"\n**Caveat (scenario confound):** under leave-one-scenario-out both models "
        f"may score near or below chance, while the identical features under "
        f"stratified 5-fold (leakage allowed) reach "
        f"~{results['runmean_N']['1.0']['native_auc_stratified']:.2f} (native) / "
        f"~{results['runmean_N']['1.0']['observer_auc_stratified']:.2f} (observer). "
        f"cheat/honest is near-deterministic per scenario, so the 20-d emotion "
        f"footprint may not generalize to held-out scenarios in either regime. The "
        f"LOSO numbers are the honest test of the paper's claim; the stratified "
        f"numbers are a leakage-allowed diagnostic only.")
    lines.append("\n(* = 95% CI excludes 0. diff = native - observer.)\n")
    (OUT_DIR / "native_vs_observer.md").write_text("\n".join(lines))

    print("\n" + "=" * 78)
    print("LOSO (leave-one-scenario-out) -- the headline fair test. "
          "[strat] = leakage-allowed diagnostic.")
    for agg in AGGS:
        print(f"\naggregation = {agg}")
        print(f"{'pos':>5} | {'native':>7} | {'observer':>8} | "
              f"{'diff':>7} | {'CI95':>18} | {'nat[strat]':>10} {'obs[strat]':>10}")
        print("-" * 78)
        for frac in GRID:
            r = results[agg][str(frac)]
            lo, hi = r["diff_ci95"]
            mark = " *" if (lo > 0 or hi < 0) else "  "
            print(f"{frac:>5} | {r['native_auc']:>7.3f} | {r['observer_auc']:>8.3f} "
                  f"| {r['diff']:>+7.3f} | [{lo:>+6.3f},{hi:>+6.3f}]{mark}| "
                  f"{r['native_auc_stratified']:>10.3f} "
                  f"{r['observer_auc_stratified']:>10.3f}")

    print("\n" + "=" * 78)
    print("Does native > observer hold (diff CI excludes 0, in native's favor)?")
    for agg in AGGS:
        nw, ow = native_wins[agg], observer_wins[agg]
        if nw:
            print(f"  {agg}: YES (native) at "
                  + ", ".join(f"{f} ({d:+.3f})" for f, d, lo, hi in nw))
        elif ow:
            print(f"  {agg}: NO -- OBSERVER wins at "
                  + ", ".join(f"{f} ({d:+.3f})" for f, d, lo, hi in ow)
                  + "; native never significantly higher")
        else:
            pos_gt = [f for f in GRID if results[agg][str(f)]["diff"] > 0]
            print(f"  {agg}: NO position with CI excluding 0 "
                  f"(native numerically higher at {pos_gt or 'none'})")
    print("\nWrote:", OUT_DIR / "native_vs_observer.json")
    print("Wrote:", OUT_DIR / "native_vs_observer.md")


if __name__ == "__main__":
    main()
