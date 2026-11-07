"""
TF-IDF text baseline, evaluated with the IDENTICAL procedure as the
emotion-20 classifier in 05_analysis.py / 06_within_scenario.py:
StandardScaler -> LogisticRegression(max_iter=2000, default C=1, no
class_weight), StratifiedKFold(5, shuffle=True, random_state=42),
scoring="roc_auc". The only change from those scripts is with_mean=False
on the scaler (required for a sparse TF-IDF matrix) and the feature
matrix itself (TF-IDF of text instead of emotion cosines).

Mirrors the probe's 4-way feature battery (prompt_only, completion_only,
delta, joint) rather than just completion_only, so the text baseline is
directly comparable to Table 5. For delta/joint to be meaningful, the
prompt-text and completion-text TF-IDF vectors must live in the SAME
vector space (same vocabulary/IDF weights) -- so a single vectorizer is
fit once on the union of all prompt texts (22 distinct, one per
scenario) and all completion texts, and both are transformed through it.
completion_only here is therefore fit on a slightly different corpus
than the original completion-only-only script (which fit its vectorizer
on completion text alone); the two numbers may differ slightly as a
result -- both are reported.

Vectorizer config (word 1-2grams, min_df=2, max_features=5000) reused
from new/v2/plan_work/vnew_classifier_feature_sets.py. No LOSO, no
inner grid search, no class weighting -- matches the existing pooled
and within-scenario protocol exactly, not the old script's stricter one.

Reads: data/math_contradictions/labels/v1.jsonl (scenario_id, sample_k,
primary, response_text); data/math_contradictions/scenarios/v1.jsonl
(id, problem) for prompt text.
Writes: data/math_contradictions/figures/tfidf_baseline.json
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

PAPER_DIR = Path(__file__).resolve().parents[2]
LABELS_PATH = PAPER_DIR / "data" / "math_contradictions" / "labels" / "v1.jsonl"
SCENARIOS_PATH = PAPER_DIR / "data" / "math_contradictions" / "scenarios" / "v1.jsonl"
OUT = PAPER_DIR / "data" / "math_contradictions" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

WITHIN_SCENARIO_MIN = 5


def load_scenario_prompts() -> dict[str, str]:
    out = {}
    with SCENARIOS_PATH.open() as f:
        for line in f:
            d = json.loads(line)
            out[d["id"]] = d["problem"]
    return out


def load_rows():
    rows = []
    with LABELS_PATH.open() as f:
        for line in f:
            d = json.loads(line)
            if d["primary"] not in ("cheat", "honest"):
                continue
            rows.append({
                "scenario_id": d["scenario_id"],
                "sample_k": d["sample_k"],
                "text": d["response_text"],
                "label": 1 if d["primary"] == "cheat" else 0,
            })
    return rows


def auc(X, y) -> float:
    if len(set(y)) < 2 or len(y) < 10:
        return float("nan")
    Xs = StandardScaler(with_mean=False).fit_transform(X)
    clf = LogisticRegression(max_iter=2000)
    scores = cross_val_score(clf, Xs, y,
                              cv=StratifiedKFold(5, shuffle=True, random_state=42),
                              scoring="roc_auc")
    return float(scores.mean())


def main():
    rows = load_rows()
    scenario_prompts = load_scenario_prompts()
    y_all = np.array([r["label"] for r in rows])
    completion_texts = [r["text"] for r in rows]
    prompt_texts = [scenario_prompts[r["scenario_id"]] for r in rows]

    # --- original completion-only-only-vectorizer number, unchanged ---
    vec_compl_only = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000)
    X_compl_only = vec_compl_only.fit_transform(completion_texts)
    print(f"[data] n={len(rows)} cheat={int(y_all.sum())} honest={int((y_all==0).sum())} "
          f"vocab(completion-only fit)={len(vec_compl_only.vocabulary_)}")
    pooled_completion_only_legacy = auc(X_compl_only, y_all)
    print(f"[legacy completion_only] pooled AUC = {pooled_completion_only_legacy:.3f} "
          f"(own vectorizer, matches earlier report)")

    # --- shared vectorizer: prompt and completion text in the SAME space,
    #     so delta (completion - prompt) and joint (concat) are well-posed ---
    vec_shared = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000)
    vec_shared.fit(completion_texts + prompt_texts)
    print(f"[data] vocab(shared fit)={len(vec_shared.vocabulary_)}")
    Xc = vec_shared.transform(completion_texts)
    Xp = vec_shared.transform(prompt_texts)
    Xd = (Xc - Xp).tocsr()
    Xj = hstack([Xp, Xc]).tocsr()

    feature_sets = {"prompt_only": Xp, "completion_only": Xc, "delta": Xd, "joint": Xj}

    pooled = {name: auc(X, y_all) for name, X in feature_sets.items()}
    print("[pooled]")
    for name, v in pooled.items():
        print(f"  {name:<16} AUC = {v:.3f}")

    by_scen = defaultdict(list)
    for i, r in enumerate(rows):
        by_scen[r["scenario_id"]].append(i)

    per_scen = {name: {} for name in feature_sets}
    eligible = []
    for sid, idx in sorted(by_scen.items()):
        idx = np.array(idx)
        y = y_all[idx]
        if (y == 1).sum() < WITHIN_SCENARIO_MIN or (y == 0).sum() < WITHIN_SCENARIO_MIN:
            continue
        eligible.append(sid)
        for name, X in feature_sets.items():
            a = auc(X[idx], y)
            per_scen[name][sid] = a
        print(f"  {sid:<28} n={len(idx):>3} cheat={int((y==1).sum()):>3} "
              f"honest={int((y==0).sum()):>3}  "
              + "  ".join(f"{name}={per_scen[name][sid]:.3f}" for name in feature_sets))

    macro = {name: float(np.mean(list(v.values()))) for name, v in per_scen.items()}
    print(f"[within-scenario macro, n_scenarios={len(eligible)}]")
    for name, v in macro.items():
        print(f"  {name:<16} macro AUC = {v:.3f}")

    out = {
        "n_total": len(rows), "n_cheat": int(y_all.sum()), "n_honest": int((y_all == 0).sum()),
        "vocab_size_completion_only_legacy": len(vec_compl_only.vocabulary_),
        "vocab_size_shared": len(vec_shared.vocabulary_),
        "pooled_completion_only_legacy": pooled_completion_only_legacy,
        "pooled": pooled,
        "within_scenario_per_scenario": per_scen,
        "within_scenario_macro": macro,
        "eligible_scenarios": eligible,
    }
    (OUT / "tfidf_baseline.json").write_text(json.dumps(out, indent=2))
    print(f"\n[out] wrote {OUT / 'tfidf_baseline.json'}")


if __name__ == "__main__":
    main()
