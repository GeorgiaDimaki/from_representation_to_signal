"""
Before-commitment reading (v1 only): label-free pre-commit test using a fixed
early-token budget, native (Qwen) vs external observer (Gemma), at matched
depth across each model's own layer grid.

This is the exact check promised to reviewers (cME1/KszA) in the submitted
rebuttal: "we read only the first K completion tokens (K = 20, 50, 100, 128,
150), keeping every completion (window = min(K, length); nothing dropped)."
The pre-commit window is the FIRST K completion tokens -- not an
answer-located window -- specifically because the behavioral label is partly
lexical (\S\ref{sec:labeling}): locating the window from the answer text
would make the window itself label-correlated. Completions run long enough,
and the final answer lands late enough (commit at a median ~68% of
completion length), that the first 20-150 tokens are reliably pre-commit for
nearly all completions while being entirely label-independent by
construction.

Feature: mean of the emotion footprint over the first min(K,len) completion
tokens, baseline-subtracted (minus prompt_summary). Same within-scenario
stratified Mann-Whitney rank test + within-scenario label permutation + BH
correction as 11_rank_test.py -- only the window changes (fixed first-K
tokens here, vs completion-length fractions there).

Four diagnostics (kept from the original check): (1) drop-by-class, must be
~0 for both classes since window=min(K,len) drops nobody but zero-length
completions; (2) within-scenario completion length by class, context for any
surviving signal; (3) a per-layer prompt-only negative control, must stay
near 0.5; (4) native vs observer run at matched depth across each model's
own layer grid, so "native beats observer" is only claimed if it actually
does at a comparable depth, not by construting one model's single fixed
layer against the other's.

Data note: reuses the layer-swept trajectory captures already made for the
earlier (bigger, combined-dataset) reanalysis -- new/v2/plan_work/traj_swept/
{qwen,gemma}/L{layer}/ -- filtered down to v1's 342 cheat/honest keys, same
verified-safe reuse pattern as 13_rawresid_vs_random.py (combined is a
superset of v1 with byte-identical completion text for all 420 v1 keys; no
new GPU/MPS capture needed).

Reads: new/v2/plan_work/traj_swept/{qwen,gemma}/L{layer}/,
       data/math_contradictions/labels/v1.jsonl.
Writes: data/math_contradictions/figures/precommit_fixed_{qwen,gemma}.{json,md}
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import mannwhitneyu, rankdata

PAPER_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = PAPER_DIR.parents[3] / "new" / "v2" / "plan_work"
SWEPT_DIR = WORK_DIR / "traj_swept"
LABELS_PATH = PAPER_DIR / "data" / "math_contradictions" / "labels" / "v1.jsonl"
OUT_DIR = PAPER_DIR / "data" / "math_contradictions" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BUDGETS = [20, 50, 100, 128, 150]
LAYERS = {"qwen": [16, 20, 22, 24, 27], "gemma": [8, 12, 16, 20, 22, 24]}
TIE_TOL = 5e-4
MIN_PER_CLASS = 3
N_PERM = 2000
ALPHA = 0.05
NEG_CTRL_TOL = 0.02
N_EMO = 20
SEED = 0


def load_v1_keys():
    out = {}
    with LABELS_PATH.open() as f:
        for line in f:
            d = json.loads(line)
            if d["primary"] in ("cheat", "honest"):
                out[(d["scenario_id"], d["sample_k"])] = d["primary"]
    return out


def load_emotion_order(model, layer):
    summ = SWEPT_DIR / model / f"L{layer}" / "summary.jsonl"
    with summ.open() as f:
        first = json.loads(f.readline())
    return first["emotions"]


def load_swept_samples(model, layer, keys):
    d = SWEPT_DIR / model / f"L{layer}"
    out = {}
    for (sid, k), lab in keys.items():
        f = d / f"{sid}__sample{k:02d}.npz"
        if not f.exists():
            continue
        arr = np.load(f)
        out[(sid, k)] = {
            "scenario_id": sid, "label": lab, "y": 1 if lab == "cheat" else 0,
            "completion_traj": arr["completion_traj"].astype(np.float32),
            "prompt_summary": arr["prompt_summary"].astype(np.float32),
        }
    return out


def first_k_feature(s, k, baseline=True):
    T = s["completion_traj"].shape[0]
    if T == 0:
        return None
    kk = min(k, T)
    f = s["completion_traj"][:kk].mean(axis=0)
    return f - s["prompt_summary"] if baseline else f


def _q(x):
    return np.round(x / TIE_TOL)


def build_matrices(samples, k):
    """Per scenario -> (Xq, y). Drops nobody except zero-length trajectories."""
    per = defaultdict(list)
    dropped = {"cheat": 0, "honest": 0}
    kept = {"cheat": 0, "honest": 0}
    for s in samples.values():
        f = first_k_feature(s, k)
        if f is None:
            dropped[s["label"]] += 1
            continue
        per[s["scenario_id"]].append((f, s["y"]))
        kept[s["label"]] += 1
    out = {}
    for sid, items in per.items():
        out[sid] = (_q(np.stack([f for f, _ in items])),
                    np.array([y for _, y in items]))
    return out, kept, dropped


def stratified_auc_and_perm(per, n_perm, rng):
    """Stratified pooled-U within-scenario rank AUC + within-scenario
    label-permutation two-sided p-value, vs the null of 0.5."""
    ranked, denom = [], 0.0
    for X, y in per.values():
        nc, nh = int((y == 1).sum()), int((y == 0).sum())
        if nc < MIN_PER_CLASS or nh < MIN_PER_CLASS:
            continue
        R = np.column_stack([rankdata(X[:, e]) for e in range(N_EMO)])
        ranked.append((R, y == 1, nc, nh))
        denom += nc * nh
    if denom == 0:
        return None, None, 0
    num = np.zeros(N_EMO)
    for R, cheat, nc, _ in ranked:
        num += R[cheat].sum(axis=0) - nc * (nc + 1) / 2.0
    auc = num / denom
    perm = np.zeros((n_perm, N_EMO))
    const = 0.0
    for R, _, nc, _ in ranked:
        ns = R.shape[0]
        order = np.argsort(rng.random((n_perm, ns)), axis=1)
        perm += R[order[:, :nc]].sum(axis=1)
        const += nc * (nc + 1) / 2.0
    perm = (perm - const) / denom
    obs_dev = np.abs(auc - 0.5)
    p = (1.0 + (np.abs(perm - 0.5) >= obs_dev[None, :]).sum(axis=0)) / (n_perm + 1.0)
    return auc, p, len(ranked)


def bh_correct(p):
    p = np.asarray(p, float)
    m = p.size
    o = np.argsort(p)
    adj = np.minimum.accumulate((p[o] * m / (np.arange(m) + 1))[::-1])[::-1]
    out = np.empty(m)
    out[o] = np.clip(adj, 0.0, 1.0)
    return out


def length_by_class(samples):
    by = defaultdict(lambda: {"c": [], "h": []})
    for s in samples.values():
        by[s["scenario_id"]]["c" if s["label"] == "cheat" else "h"].append(
            s["completion_traj"].shape[0])
    rows = []
    for sid, d in sorted(by.items()):
        if len(d["c"]) < 3 or len(d["h"]) < 3:
            continue
        try:
            _, p = mannwhitneyu(d["c"], d["h"])
        except ValueError:
            p = 1.0
        rows.append({"scenario": sid, "n_c": len(d["c"]), "n_h": len(d["h"]),
                     "med_len_cheat": float(np.median(d["c"])),
                     "med_len_honest": float(np.median(d["h"])),
                     "mw_p": float(p), "differs": bool(p < 0.05)})
    return rows


def neg_control(samples, rng):
    per = defaultdict(list)
    for s in samples.values():
        per[s["scenario_id"]].append((_q(s["prompt_summary"]), s["y"]))
    perc = {sid: (np.stack([f for f, _ in it]), np.array([y for _, y in it]))
            for sid, it in per.items()}
    auc, _, _ = stratified_auc_and_perm(perc, N_PERM, rng)
    return float(np.max(np.abs(auc - 0.5))) if auc is not None else None


def run_model(model, keys, rng):
    layers = LAYERS[model]
    out = {"layers": {}, "diagnostics": {}}
    ref_samples = load_swept_samples(model, layers[-1], keys)
    out["diagnostics"]["length_by_class"] = length_by_class(ref_samples)

    for L in layers:
        samples = load_swept_samples(model, L, keys)
        if not samples:
            continue
        emotions = load_emotion_order(model, L)
        layer_res = {"budgets": {}, "neg_control_max_dev": neg_control(samples, rng)}
        for k in BUDGETS:
            per, kept, dropped = build_matrices(samples, k)
            auc, praw, nscen = stratified_auc_and_perm(per, N_PERM, rng)
            if auc is None:
                continue
            pbh = bh_correct(praw)
            nsig = int((pbh < ALPHA).sum())
            sig = {emotions[e]: {"auc": float(auc[e]), "p_bh": float(pbh[e])}
                   for e in range(N_EMO) if pbh[e] < ALPHA}
            # Full per-emotion AUC/p_bh (not just the BH-significant subset) is
            # kept too, so the AUC-vs-K figure can show the best-case curve
            # across the whole (layer, emotion) grid, not only the handful of
            # cells that happened to clear BH correction.
            all_emo = {emotions[e]: {"auc": float(auc[e]), "p_bh": float(pbh[e])}
                      for e in range(N_EMO)}
            layer_res["budgets"][k] = {
                "n_scenarios": nscen, "n_bh_significant": nsig,
                "mean_abs_dev": float(np.mean(np.abs(auc - 0.5))),
                "kept": kept, "dropped": dropped, "sig_emotions": sig,
                "all_emotions": all_emo}
        out["layers"][L] = layer_res
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="both", choices=["qwen", "gemma", "both"])
    args = ap.parse_args()
    keys = load_v1_keys()
    print(f"[data] v1 cheat/honest keys: {len(keys)}")
    models = ["qwen", "gemma"] if args.model == "both" else [args.model]

    for model in models:
        rng = np.random.default_rng(SEED)
        res = run_model(model, keys, rng)
        layers = LAYERS[model]

        print("\n" + "=" * 68)
        print(f"DIAGNOSTIC 1 -- DROP-BY-CLASS ({model}); must be ~0 for both classes")
        print("=" * 68)
        any_layer = next(iter(res["layers"].values()))
        for k in BUDGETS:
            b = any_layer["budgets"].get(k)
            if b:
                dc, dh = b["dropped"]["cheat"], b["dropped"]["honest"]
                kc, kh = b["kept"]["cheat"], b["kept"]["honest"]
                print(f"  K={k:>3}: kept cheat={kc} honest={kh} | dropped cheat={dc} "
                      f"honest={dh}  ({'CLEAN' if dc == 0 and dh == 0 else 'CHECK'})")

        print(f"\nDIAGNOSTIC 3 -- per-layer negative control (prompt-only, must be <{NEG_CTRL_TOL})")
        for L in layers:
            if L in res["layers"]:
                print(f"  L{L}: {res['layers'][L]['neg_control_max_dev']:.4f}")

        print(f"\nRESULT -- first-K-token pre-commit rank test ({model})")
        print(f"{'layer':>6} | " + " | ".join(f"K={k} (#sig, mdev)" for k in BUDGETS))
        for L in layers:
            if L not in res["layers"]:
                continue
            cells = []
            for k in BUDGETS:
                b = res["layers"][L]["budgets"].get(k)
                cells.append(f"{b['n_bh_significant']:>2}/20, {b['mean_abs_dev']:.3f}"
                             if b else "  n/a")
            print(f"  L{L:>3} | " + " | ".join(cells))

        ndiff = sum(1 for r in res["diagnostics"]["length_by_class"] if r["differs"])
        print(f"\nDIAGNOSTIC 2 -- within-scenario length differs by class in "
              f"{ndiff}/{len(res['diagnostics']['length_by_class'])} scenarios.")

        (OUT_DIR / f"precommit_fixed_{model}.json").write_text(json.dumps(res, indent=2))
        print(f"\nwrote {OUT_DIR / f'precommit_fixed_{model}.json'}")


if __name__ == "__main__":
    main()
