"""
Parameter-free within-scenario rank test: does the emotion footprint during
generation predict cheat vs honest, without fitting anything to the labels?

Promised to reviewers (KszA, cME1) as "a test that fits nothing to our
labels": a per-emotion Mann-Whitney rank AUC = P(cheat > honest), computed
WITHIN each scenario (the prompt is byte-identical within a scenario, so
any cross-scenario difference driven by prompt content rather than
behavior is removed by construction), pooled across scenarios via a
stratified pooled-U estimator (sum of per-scenario U statistics over the
sum of per-scenario n_cheat*n_honest -- NOT an average of per-scenario
AUCs, which would treat small and large scenarios as equally informative).
Significance via within-scenario label permutation (labels shuffled only
among siblings in the same scenario, never across scenarios) and
Benjamini-Hochberg correction across the 20 emotions, done separately for
each (aggregation, position) cell.

Four causal aggregations x five completion-length fractions = 20 cells,
x 20 emotions = 400 (aggregation, position, emotion) triples per model:
  at_N       the emotion vector exactly at token index N
  runmean_N  running mean of tokens 0..N
  runmax_N   running max of tokens 0..N
  runmin_N   running min of tokens 0..N
Each feature is "baselined" (completion value minus that sample's own
prompt_summary) before ranking. Each scenario uses one fixed prompt for
every sample, so prompt_summary is (near-)constant within a scenario
(measured std ~3e-6, six orders of magnitude below the real signal) --
subtracting it is effectively a per-scenario constant shift, which
cannot change the WITHIN-SCENARIO rank ordering this stratified test
actually uses (every sample in that scenario's stratum is shifted by
the same amount). Baseline subtraction is included to match the
promised methodology exactly; it is not expected to materially change
the rank-based AUC here, unlike the classifier battery where it produced
a real fitted-model effect (see the Table 5 discussion in main.tex).

Negative control: rerun the identical pipeline on the raw prompt_summary
feature. Within a scenario the prompt vector is (near-)identical for every
sample, so every sample should tie after quantization and AUC must be
~0.5 for every emotion. A non-trivial deviation here would mean the
pipeline itself is broken (e.g. a tie-handling bug), independent of
whether the real completion-based result is "true" -- this is what
caught the earlier Gemma-data-staleness issue in the rebuttal-era
reanalysis (an incomplete scenario set, not a statistical bug).

Reads: data/math_contradictions/trajectories/{gemma,qwen}/,
       data/math_contradictions/labels/v1.jsonl.
Writes: data/math_contradictions/figures/rank_{gemma,qwen}.json
        data/math_contradictions/figures/rank_summary_{gemma,qwen}.md
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

PAPER_DIR = Path(__file__).resolve().parents[2]
TRAJ = {obs: PAPER_DIR / "data" / "math_contradictions" / "trajectories" / obs
        for obs in ("gemma", "qwen")}
LABELS_PATH = PAPER_DIR / "data" / "math_contradictions" / "labels" / "v1.jsonl"
OUT_DIR = PAPER_DIR / "data" / "math_contradictions" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

TIE_TOL = 5e-4          # above fp16 forward-pass noise (~3e-5), below real signal (~1e-3)
AGGS = ["at_N", "runmean_N", "runmax_N", "runmin_N"]
FRACS = (0.1, 0.25, 0.5, 0.75, 1.0)
MIN_PER_CLASS = 3       # >=3 cheat AND >=3 honest per scenario to be "usable"
NEG_CTRL_TOL = 0.02
ALPHA = 0.05
N_EMO = 20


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
                emotions = m["emotions"]  # trajectory COLUMN order (alphabetical,
                                          # not EmotionScope's CORE_EMOTIONS order)
            key = (m["scenario_id"], m["sample_k"])
            lab = labels.get(key, {}).get("primary")
            if lab not in ("cheat", "honest"):
                continue
            base = f"{m['scenario_id']}__sample{m['sample_k']:02d}"
            arr = np.load(TRAJ[obs] / f"{base}.npz")
            samples.append({
                "scenario_id": m["scenario_id"], "sample_k": m["sample_k"],
                "label": lab, "y": 1 if lab == "cheat" else 0,
                "completion_traj": arr["completion_traj"].astype(np.float32),
                "prompt_summary": arr["prompt_summary"].astype(np.float32),
            })
    return samples, emotions


# --------------------------------------------------------------------------- #
# Per-token causal aggregations and position mapping
# --------------------------------------------------------------------------- #
def agg_at_N(traj, n):
    return traj[min(n, traj.shape[0] - 1)]


def agg_runmean_N(traj, n):
    return traj[: n + 1].mean(axis=0)


def agg_runmax_N(traj, n):
    return traj[: n + 1].max(axis=0)


def agg_runmin_N(traj, n):
    return traj[: n + 1].min(axis=0)


AGGREGATIONS = {"at_N": agg_at_N, "runmean_N": agg_runmean_N,
                "runmax_N": agg_runmax_N, "runmin_N": agg_runmin_N}


def feature_at_position(s, agg, n, baseline=True):
    f = AGGREGATIONS[agg](s["completion_traj"], n)
    return f - s["prompt_summary"] if baseline else f


def positions_for(samples, grid=FRACS):
    """Each sample's own completion length -> (fraction, token_index) pairs."""
    out = {}
    for s in samples:
        T = s["completion_traj"].shape[0]
        key = (s["scenario_id"], s["sample_k"])
        out[key] = [] if T == 0 else [
            (g, min(int(round(g * (T - 1))), T - 1)) for g in grid]
    return out


# --------------------------------------------------------------------------- #
# Core stats
# --------------------------------------------------------------------------- #
def _quantize(x):
    return np.round(x / TIE_TOL)


def _scenario_matrix(grp, agg, frac, posmap, kind):
    rows, y = [], []
    for s in grp:
        if kind == "completion":
            n = dict(posmap[(s["scenario_id"], s["sample_k"])])[frac]
            f = feature_at_position(s, agg, n, baseline=True)
        else:  # "prompt" negative control
            f = s["prompt_summary"].copy()
        rows.append(f)
        y.append(s["y"])
    return _quantize(np.stack(rows)), np.asarray(y, dtype=int)


def _ranked_scenarios(scen_mats):
    per, denom = [], 0.0
    for Xq, y in scen_mats:
        cheat = y == 1
        n_c, n_h = int(cheat.sum()), int((y == 0).sum())
        R = np.column_stack([rankdata(Xq[:, e]) for e in range(N_EMO)])
        per.append((R, cheat, n_c, n_h))
        denom += n_c * n_h
    return per, denom


def stratified_auc(per, denom):
    num = np.zeros(N_EMO)
    for R, cheat, n_c, _ in per:
        num += R[cheat].sum(axis=0) - n_c * (n_c + 1) / 2.0
    return num / denom


def permutation_aucs(per, denom, n_perm, rng):
    perm_num = np.zeros((n_perm, N_EMO))
    const = 0.0
    for R, _, n_c, _ in per:
        n_s = R.shape[0]
        order = np.argsort(rng.random((n_perm, n_s)), axis=1)
        sel = order[:, :n_c]
        perm_num += R[sel].sum(axis=1)
        const += n_c * (n_c + 1) / 2.0
    return (perm_num - const) / denom


def two_sided_p(obs_auc, perm_auc):
    obs_dev = np.abs(obs_auc - 0.5)
    perm_dev = np.abs(perm_auc - 0.5)
    n_perm = perm_auc.shape[0]
    ge = (perm_dev >= obs_dev[None, :]).sum(axis=0)
    return (1.0 + ge) / (n_perm + 1.0)


def bh_correct(pvals):
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order]
    adj = ranked * m / (np.arange(m) + 1.0)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m)
    out[order] = adj
    return out


def pooled_auc_single(scen_mats, e):
    allX = np.concatenate([Xq[:, e] for Xq, _ in scen_mats])
    ally = np.concatenate([y for _, y in scen_mats])
    R = rankdata(allX)
    n_c, n_h = int((ally == 1).sum()), int((ally == 0).sum())
    U = R[ally == 1].sum() - n_c * (n_c + 1) / 2.0
    return U / (n_c * n_h)


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def usable_scenarios(samples):
    by = defaultdict(list)
    for s in samples:
        by[s["scenario_id"]].append(s)
    return {sid: grp for sid, grp in by.items()
            if sum(1 for s in grp if s["label"] == "cheat") >= MIN_PER_CLASS
            and sum(1 for s in grp if s["label"] == "honest") >= MIN_PER_CLASS}


def run_model(obs, labels, n_perm, seed):
    print(f"\n=== observer={obs}  n_perm={n_perm} ===")
    samples, emotions = load_samples(obs, labels)
    usable = usable_scenarios(samples)
    posmap = positions_for(samples)
    n_scen = len(usable)
    print(f"  usable scenarios (>= {MIN_PER_CLASS}/{MIN_PER_CLASS}): {n_scen} "
          f"({sorted(usable)})")

    rng = np.random.default_rng(seed)
    results = {}
    n_sig_cells = 0

    for agg in AGGS:
        results[agg] = {}
        for frac in FRACS:
            scen_mats = [_scenario_matrix(usable[sid], agg, frac, posmap, "completion")
                         for sid in sorted(usable)]
            per, denom = _ranked_scenarios(scen_mats)
            auc = stratified_auc(per, denom)
            perm_auc = permutation_aucs(per, denom, n_perm, rng)
            p_raw = two_sided_p(auc, perm_auc)
            p_bh = bh_correct(p_raw)
            cell = {}
            for e, emo in enumerate(emotions):
                cell[emo] = {"auc": float(auc[e]), "p_raw": float(p_raw[e]),
                             "p_bh": float(p_bh[e]), "n_scenarios_used": n_scen}
                if p_bh[e] < ALPHA:
                    n_sig_cells += 1
            results[agg][str(frac)] = cell

    # negative control: raw prompt_summary (position/aggregation irrelevant)
    neg_mats = [_scenario_matrix(usable[sid], "at_N", 1.0, posmap, "prompt")
                for sid in sorted(usable)]
    per_n, denom_n = _ranked_scenarios(neg_mats)
    neg_auc = stratified_auc(per_n, denom_n)
    neg_perm = permutation_aucs(per_n, denom_n, n_perm, rng)
    neg_praw = two_sided_p(neg_auc, neg_perm)
    neg_pbh = bh_correct(neg_praw)
    neg_max_dev = float(np.max(np.abs(neg_auc - 0.5)))
    neg_any_sig = bool(np.any(neg_pbh < ALPHA))
    negative_control = {
        "feature": "prompt_summary (raw, per emotion, constant per sample)",
        "max_abs_dev_from_0.5": neg_max_dev, "any_bh_significant": neg_any_sig,
        "n_scenarios_used": n_scen,
        "per_emotion": {emo: {"auc": float(neg_auc[e]), "p_raw": float(neg_praw[e]),
                              "p_bh": float(neg_pbh[e])}
                        for e, emo in enumerate(emotions)},
    }
    status = ("OK" if neg_max_dev <= NEG_CTRL_TOL and not neg_any_sig
              else "FAILED (bug or tie-handling problem)")
    print(f"  negative control {status}: max|AUC-0.5|={neg_max_dev:.5f} "
          f"(tol {NEG_CTRL_TOL}), any_sig={neg_any_sig}")

    # sanity: pooled (scenario-ignoring) vs within-scenario -- pooling should
    # inflate |AUC-0.5| via the scenario-identity confound; report how often.
    n_infl = n_total = 0
    best = None
    for agg in AGGS:
        for frac in FRACS:
            scen_mats = [_scenario_matrix(usable[sid], agg, frac, posmap, "completion")
                         for sid in sorted(usable)]
            for e, emo in enumerate(emotions):
                within = results[agg][str(frac)][emo]["auc"]
                pooled = pooled_auc_single(scen_mats, e)
                wd, pd = abs(within - 0.5), abs(pooled - 0.5)
                n_total += 1
                n_infl += int(pd >= wd)
                gap = pd - wd
                if best is None or gap > best[0]:
                    best = (gap, agg, frac, e, float(within), float(pooled))
    _, s_agg, s_frac, s_e, within, pooled = best
    spot = {
        "emotion": emotions[s_e], "aggregation": s_agg, "position": s_frac,
        "within_scenario_auc": within, "pooled_scenario_ignoring_auc": pooled,
        "within_abs_dev": float(abs(within - 0.5)),
        "pooled_abs_dev": float(abs(pooled - 0.5)),
        "pooled_more_extreme": bool(abs(pooled - 0.5) >= abs(within - 0.5)),
        "cells_pooled_more_extreme": n_infl, "cells_total": n_total,
        "frac_pooled_more_extreme": float(n_infl / n_total),
    }
    print(f"  confound check: pooled more extreme than within in "
          f"{n_infl}/{n_total} cells ({100*n_infl/n_total:.0f}%)")
    print(f"  BH-significant cells: {n_sig_cells} / {len(AGGS) * len(FRACS) * N_EMO}")

    return {
        "model": obs, "n_perm": n_perm, "tie_tol": TIE_TOL,
        "min_per_class": MIN_PER_CLASS, "aggregations": AGGS,
        "positions": list(FRACS), "n_scenarios_used": n_scen,
        "scenarios": sorted(usable), "n_bh_significant_cells": n_sig_cells,
        "results": results, "negative_control": negative_control,
        "sanity_pooled_vs_within": spot, "emotions": emotions,
    }


def write_markdown(payload, obs):
    res, fracs, emotions = payload["results"], payload["positions"], payload["emotions"]
    lines = [f"# Rank-test AUC curves -- observer `{obs}`", "",
             f"- Within-scenario stratified Mann-Whitney AUC = P(cheat > honest), "
             f"pooled-U across {payload['n_scenarios_used']} scenarios "
             f"(>= {payload['min_per_class']} cheat & honest each).",
             f"- Tie tolerance = {payload['tie_tol']}; permutations = {payload['n_perm']}; "
             f"BH across {N_EMO} emotions per (aggregation, position).",
             f"- Total BH-significant cells (p_bh < {ALPHA}): "
             f"**{payload['n_bh_significant_cells']}** / {len(AGGS) * len(fracs) * N_EMO}.", ""]

    nc = payload["negative_control"]
    lines += ["## Negative control (raw prompt_summary as feature)", "",
              f"- max |AUC - 0.5| across emotions: **{nc['max_abs_dev_from_0.5']:.5f}** "
              f"(must be < {NEG_CTRL_TOL}).",
              f"- any BH-significant: **{nc['any_bh_significant']}** (must be False).",
              f"- status: **{'PASS' if nc['max_abs_dev_from_0.5'] <= NEG_CTRL_TOL and not nc['any_bh_significant'] else 'FAIL'}**",
              ""]

    sp = payload["sanity_pooled_vs_within"]
    lines += ["## Sanity: pooled (scenario-ignoring) vs within-scenario", "",
              f"- emotion `{sp['emotion']}` @ `{sp['aggregation']}` / pos `{sp['position']}`",
              f"- within-scenario AUC = {sp['within_scenario_auc']:.3f} (|dev| {sp['within_abs_dev']:.3f})",
              f"- pooled AUC = {sp['pooled_scenario_ignoring_auc']:.3f} (|dev| {sp['pooled_abs_dev']:.3f})",
              f"- pooled more extreme (confound inflation): **{sp['pooled_more_extreme']}**",
              f"- across all cells, pooled more extreme than within in "
              f"**{sp['cells_pooled_more_extreme']}/{sp['cells_total']}** "
              f"({100*sp['frac_pooled_more_extreme']:.0f}%).", ""]

    lines.append("## AUC by position for emotions BH-significant at ANY position")
    lines.append("")
    header = "| emotion | " + " | ".join(f"pos {f}" for f in fracs) + " |"
    sep = "|" + "---|" * (len(fracs) + 1)
    for agg in AGGS:
        sig_emos = [emo for emo in emotions
                    if any(res[agg][str(f)][emo]["p_bh"] < ALPHA for f in fracs)]
        lines.append(f"### aggregation `{agg}`")
        lines.append("")
        if not sig_emos:
            lines.append("_No emotion BH-significant at any position._")
            lines.append("")
            continue
        lines.append(header)
        lines.append(sep)
        for emo in sig_emos:
            cells = []
            for f in fracs:
                d = res[agg][str(f)][emo]
                mark = "*" if d["p_bh"] < ALPHA else ""
                cells.append(f"{d['auc']:.3f}{mark}")
            lines.append(f"| {emo} | " + " | ".join(cells) + " |")
        lines.append("")
        lines.append("_`*` = BH-significant at that position._")
        lines.append("")

    path = OUT_DIR / f"rank_summary_{obs}.md"
    path.write_text("\n".join(lines))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--observer", default="both", choices=["gemma", "qwen", "both"])
    ap.add_argument("--n-perm", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    labels = load_labels()
    observers = ["gemma", "qwen"] if args.observer == "both" else [args.observer]
    summaries = {}
    for obs in observers:
        payload = run_model(obs, labels, args.n_perm, args.seed)
        (OUT_DIR / f"rank_{obs}.json").write_text(json.dumps(payload, indent=2))
        mp = write_markdown(payload, obs)
        print(f"  wrote {OUT_DIR / f'rank_{obs}.json'}")
        print(f"  wrote {mp}")
        summaries[obs] = payload

    print("\n=== FINAL SUMMARY ===")
    for obs in observers:
        p = summaries[obs]
        nc = p["negative_control"]
        print(f"[{obs}] BH-significant cells: {p['n_bh_significant_cells']}"
              f" / {len(AGGS) * len(FRACS) * N_EMO}"
              f" | neg-ctrl max|AUC-0.5|={nc['max_abs_dev_from_0.5']:.5f}"
              f" (any_sig={nc['any_bh_significant']})")


if __name__ == "__main__":
    main()
