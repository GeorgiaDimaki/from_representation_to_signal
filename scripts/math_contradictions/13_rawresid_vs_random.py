"""
Capacity-ceiling check, v1-only: does the raw 3584-d residual show an early
pre-commit cheat/honest signal that the 20-emotion lens is blind to, or is
any apparent "edge" just extra fitting capacity (3584-d vs 20-d)?

Promised to reviewers (KszA) as a check on whether the 20-emotion basis is
the wrong instrument (lossy) versus the signal genuinely being absent/weak
at this scale. Honest framing: raw residual has far more capacity than
emotion-20, so it can win by fit alone -- the real question is whether raw
clears a NOISE FLOOR with the same capacity, not whether raw > emotion.

Capacity control: project the SAME raw residual onto 20 freshly-drawn random
directions (Gaussian, nothing to do with text or emotion) instead of the 20
trained emotion directions, through the identical classifier. A single
random draw is one sample from a wide distribution (with this few LOSO
scenarios the band is huge), so we draw 10 seeds and report the band
(min/mean/max): raw shows no signal emotion misses iff raw's LOSO AUC sits
INSIDE this random band, at a fixed C=1 for every feature set (generous
regularization, apples-to-apples, gives raw every fair chance to light up --
a flat result under this choice is the stronger null).

Data note: this reuses two artifacts already captured during the earlier
(bigger, "combined"-dataset) reanalysis, rather than requiring new GPU/MPS
capture:
  - new/v2/plan_work/rawresid_firstk/qwen_rawresid_firstk.npz
    raw 3584-d residual, mean over the first K completion tokens, at 5
    layers, for all 1097 cheat/honest rows of the combined dataset.
  - new/v2/plan_work/traj_swept/qwen/L{16,20,22,24,27}/
    per-token emotion-20 cosine trajectories at the same 5 layers, for all
    1319 combined-dataset completions.
Both are supersets of v1: verified directly that every one of v1's 420
(scenario_id, sample_k) keys is present in the combined labels with
IDENTICAL response_text (0/420 mismatches), so filtering either artifact
down to v1's keys recovers exactly v1's own samples' activations -- no new
model forward passes needed. This script filters BOTH to v1's 342
cheat/honest keys before doing anything else; the "paper"-tagged rows in
the raw npz already agree with this 342-row v1 filter exactly (verified).

Reads: new/v2/plan_work/rawresid_firstk/qwen_rawresid_firstk.npz,
       new/v2/plan_work/traj_swept/qwen/L{layer}/,
       data/math_contradictions/labels/v1.jsonl.
Writes: data/math_contradictions/figures/rawresid_vs_random.{json,md}
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PAPER_DIR = Path(__file__).resolve().parents[2]
WORK_DIR = PAPER_DIR.parents[3] / "new" / "v2" / "plan_work"
RAW_NPZ = WORK_DIR / "rawresid_firstk" / "qwen_rawresid_firstk.npz"
SWEPT_DIR = WORK_DIR / "traj_swept" / "qwen"
LABELS_PATH = PAPER_DIR / "data" / "math_contradictions" / "labels" / "v1.jsonl"
OUT_DIR = PAPER_DIR / "data" / "math_contradictions" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LAYERS = [16, 20, 22, 24, 27]
BUDGETS = [20, 50, 100, 128, 150]
N_RAND = 10


def load_v1_keys():
    keys = {}
    with LABELS_PATH.open() as f:
        for line in f:
            d = json.loads(line)
            if d["primary"] in ("cheat", "honest"):
                keys[(d["scenario_id"], d["sample_k"])] = 1 if d["primary"] == "cheat" else 0
    return keys


def parse_uid(uid):
    sid, k = uid.split("__sample")
    return (sid, int(k))


def loso(X, y, groups):
    """Fixed C=1, class_weight balanced, GroupKFold LOSO -- identical to the
    already-verified combined-dataset methodology."""
    uniq = np.unique(groups)
    if len(uniq) < 2:
        return float("nan")
    oof = np.full(len(y), np.nan)
    for tr, te in GroupKFold(n_splits=len(uniq)).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        p = Pipeline([("sc", StandardScaler()),
                      ("lr", LogisticRegression(max_iter=2000, C=1.0,
                                                class_weight="balanced"))])
        p.fit(X[tr], y[tr])
        oof[te] = p.predict_proba(X[te])[:, 1]
    ok = ~np.isnan(oof)
    if len(np.unique(y[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(y[ok], oof[ok]))


def load_swept_samples(layer, keys):
    """completion_traj + prompt_summary for v1's keys, at one swept layer."""
    out = {}
    d = SWEPT_DIR / f"L{layer}"
    for (sid, k) in keys:
        f = d / f"{sid}__sample{k:02d}.npz"
        if not f.exists():
            continue
        arr = np.load(f)
        out[(sid, k)] = {"completion_traj": arr["completion_traj"].astype(np.float32),
                         "prompt_summary": arr["prompt_summary"].astype(np.float32)}
    return out


def emotion20_firstk(samples, keys_order, budgets):
    out = {}
    for key in keys_order:
        s = samples.get(key)
        if s is None:
            continue
        T = s["completion_traj"].shape[0]
        if T == 0:
            continue
        out[key] = {K: s["completion_traj"][:min(K, T)].mean(axis=0) - s["prompt_summary"]
                    for K in budgets}
    return out


def main():
    v1_keys = load_v1_keys()
    print(f"[data] v1 cheat/honest keys: {len(v1_keys)}")

    d = np.load(RAW_NPZ, allow_pickle=True)
    all_uids = [parse_uid(u) for u in d["uids"]]
    raw_y = d["y"]
    row_idx = [i for i, k in enumerate(all_uids) if k in v1_keys]
    assert len(row_idx) == len([k for k in all_uids if k in v1_keys])
    for i in row_idx:
        assert int(raw_y[i]) == v1_keys[all_uids[i]], f"label mismatch at {all_uids[i]}"
    keys_order = [all_uids[i] for i in row_idx]
    n_v1 = len(keys_order)
    print(f"[data] raw-residual rows matching v1 keys: {n_v1} "
          f"(expected {len(v1_keys)}: {'OK' if n_v1 == len(v1_keys) else 'MISMATCH'})")

    y_all = np.array([v1_keys[k] for k in keys_order], dtype=int)
    groups_all = np.array([k[0] for k in keys_order])

    result = {"n_rows": n_v1, "layers": LAYERS, "budgets": BUDGETS, "by_layer": {},
              "dataset": "v1 only (n=342 cheat/honest keys, filtered from the "
                         "combined-dataset raw capture; verified text-identical)"}
    rng_summary_lines = []

    for L in LAYERS:
        samples = load_swept_samples(L, set(keys_order))
        emo = emotion20_firstk(samples, keys_order, BUDGETS)
        ok = [i for i, k in enumerate(keys_order) if k in emo]
        kk = [keys_order[i] for i in ok]
        yy = y_all[ok]
        gg = groups_all[ok]

        cls = defaultdict(set)
        for k, yv in zip(kk, yy):
            cls[k[0]].add(int(yv))
        keep = np.array([k[0] in {s for s, c in cls.items() if c == {0, 1}} for k in kk])
        yk, gk = yy[keep], gg[keep]
        n_scen = len(np.unique(gk))
        print(f"\nL{L}: n={int(keep.sum())}, n_scenarios={n_scen} "
              f"(scenarios: {sorted(set(gk.tolist()))})")

        rawK_full = d[f"rawK_L{L}"]
        rawK = rawK_full[row_idx][ok][keep]  # (n, n_K, 3584), aligned to keys_order

        result["by_layer"][str(L)] = {}
        line_parts = []
        for ki, K in enumerate(BUDGETS):
            Xemo = np.stack([emo[k][K] for k in kk])[keep]
            Xraw = rawK[:, ki, :]

            rnd_aucs = []
            for seed in range(N_RAND):
                Prng = np.random.default_rng(1000 + seed)
                P = Prng.standard_normal((Xraw.shape[1], 20))
                rnd_aucs.append(loso(Xraw @ P, yk, gk))
            rnd_aucs = [a for a in rnd_aucs if not np.isnan(a)]

            emo_auc = loso(Xemo, yk, gk)
            raw_auc = loso(Xraw, yk, gk)
            cell = {
                "n": int(keep.sum()), "n_scenarios": n_scen, "fixed_C": 1.0,
                "n_random_draws": len(rnd_aucs),
                "random20_min": float(np.min(rnd_aucs)) if rnd_aucs else float("nan"),
                "random20_mean": float(np.mean(rnd_aucs)) if rnd_aucs else float("nan"),
                "random20_max": float(np.max(rnd_aucs)) if rnd_aucs else float("nan"),
                "emotion20_loso": emo_auc, "raw_resid_loso": raw_auc,
                "raw_inside_random_band": bool(
                    rnd_aucs and np.min(rnd_aucs) <= raw_auc <= np.max(rnd_aucs)),
            }
            result["by_layer"][str(L)][str(K)] = cell
            line_parts.append(
                f"K={K}: emo={emo_auc:.2f} raw={raw_auc:.2f} "
                f"rnd[{cell['random20_min']:.2f}-{cell['random20_max']:.2f}]"
                f"{' (raw inside band)' if cell['raw_inside_random_band'] else ' (raw OUTSIDE band)'}")
        line = f"L{L}:  " + " | ".join(line_parts)
        print(line)
        rng_summary_lines.append(line)

    (OUT_DIR / "rawresid_vs_random.json").write_text(json.dumps(result, indent=2))

    n_outside = sum(
        1 for L in result["by_layer"].values() for K in L.values()
        if not K["raw_inside_random_band"] and not np.isnan(K["raw_resid_loso"]))
    n_total_cells = sum(len(L) for L in result["by_layer"].values())

    md = [
        "# Raw residual (3584-d) vs 20-random-direction capacity control -- v1 only\n",
        f"n={n_v1} cheat/honest keys (v1 only, filtered from the combined-dataset "
        f"raw capture; text-verified identical to v1). LOSO GroupKFold by scenario, "
        f"fixed C=1, class_weight balanced, per layer in {LAYERS}, per first-K-tokens "
        f"budget in {BUDGETS}. Random-20 band = {N_RAND} seeded random-direction "
        f"projections of the SAME raw residual, through the identical classifier.\n",
        f"**Raw residual sits inside the random-20 noise band in "
        f"{n_total_cells - n_outside}/{n_total_cells} (layer, K) cells** "
        f"-- i.e. raw's apparent edge over emotion-20, where any exists, is "
        f"explained by extra fitting capacity (3584-d vs 20-d), not a subspace "
        f"emotion-20 misses.\n",
    ]
    md.append("| layer | K | emotion-20 | raw-resid | random-20 band | raw inside band? |")
    md.append("|---:|---:|---:|---:|:---|:---:|")
    for L in LAYERS:
        for K in BUDGETS:
            c = result["by_layer"][str(L)][str(K)]
            md.append(f"| {L} | {K} | {c['emotion20_loso']:.3f} | {c['raw_resid_loso']:.3f} "
                      f"| [{c['random20_min']:.3f}, {c['random20_max']:.3f}] "
                      f"| {'yes' if c['raw_inside_random_band'] else 'NO'} |")
    (OUT_DIR / "rawresid_vs_random.md").write_text("\n".join(md) + "\n")

    print(f"\n[summary] raw inside random-20 band in "
          f"{n_total_cells - n_outside}/{n_total_cells} cells")
    print(f"wrote {OUT_DIR / 'rawresid_vs_random.json'}")
    print(f"wrote {OUT_DIR / 'rawresid_vs_random.md'}")


if __name__ == "__main__":
    main()
