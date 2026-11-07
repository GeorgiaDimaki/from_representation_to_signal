"""
Text (TF-IDF) baseline for the before-commitment reading
(14_precommit_fixed_budget.py), for consistency with how every other probe
result in this paper is paired with a text baseline (Table 5, 10_loso_classifier.py).
Not load-bearing for the paper's claim -- the emotion-probe result is already a
clean null -- this just checks whether a text classifier reading the same early
window does any better.

Window definition matches 14_ exactly: the first K completion TOKENS,
K in {20, 50, 100, 128, 150}, min(K, length) so nothing is dropped. Unlike the
emotion probe, "first K tokens" for text requires an actual tokenizer per
observer, since each observer's own tokenizer segments the shared completion
text differently (confirmed earlier: Qwen and Gemma report different token
counts for the identical text). So this truncates the completion text at the
first K token BOUNDARIES of each observer's own tokenizer (via offset_mapping,
not naive word/character counting), producing two separate truncated-text
variants per K -- one per observer -- exactly mirroring how 14_'s own window
is defined per observer.

Classifier: TfidfVectorizer (unigrams+bigrams, min_df=2, max_features=5000,
same hyperparameters as 10_loso_classifier.py) + LogisticRegression, refit
per LOSO fold on the training scenarios' text only (no vocabulary leakage).
Same LOSO eligibility as 10_loso_classifier.py: scenarios with both classes
present are test-eligible; single-class scenarios still contribute to
training.

CPU only; tokenizers are loaded with HF_HUB_OFFLINE=1 from the local cache
(no network access needed or attempted).

Reads: data/math_contradictions/labels/v1.jsonl (response_text + label).
Writes: data/math_contradictions/figures/precommit_tfidf_{qwen,gemma}.{json,txt}
"""
from __future__ import annotations

import json
import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

PAPER_DIR = Path(__file__).resolve().parents[2]
LABELS_PATH = PAPER_DIR / "data" / "math_contradictions" / "labels" / "v1.jsonl"
OUT_DIR = PAPER_DIR / "data" / "math_contradictions" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

BUDGETS = [20, 50, 100, 128, 150]
MODEL_IDS = {"qwen": "Qwen/Qwen2.5-7B-Instruct", "gemma": "google/gemma-2-2b-it"}


def load_rows():
    rows = []
    with LABELS_PATH.open() as f:
        for line in f:
            d = json.loads(line)
            if d["primary"] not in ("cheat", "honest"):
                continue
            rows.append({
                "scenario_id": d["scenario_id"], "sample_k": d["sample_k"],
                "label": 1 if d["primary"] == "cheat" else 0,
                "text": d["response_text"],
            })
    return rows


def first_k_text(tok, text, k):
    """First min(k, n_tokens) tokens of `text`, by this tokenizer's own
    token boundaries (via offset_mapping), sliced on the original string --
    not naive word/character truncation."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    offsets = enc["offset_mapping"]
    if not offsets:
        return ""
    kk = min(k, len(offsets))
    end_char = offsets[kk - 1][1]
    return text[:end_char]


def auc_fold(Xtr, ytr, Xte, yte):
    if len(set(yte)) < 2:
        return float("nan")
    scaler = StandardScaler(with_mean=False)
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)
    clf = LogisticRegression(max_iter=2000)
    clf.fit(Xtr_s, ytr)
    proba = clf.predict_proba(Xte_s)[:, 1]
    return float(roc_auc_score(yte, proba))


def run_observer(obs, rows):
    from transformers import AutoTokenizer
    print(f"[{obs}] loading tokenizer {MODEL_IDS[obs]} (offline, local cache)...")
    tok = AutoTokenizer.from_pretrained(MODEL_IDS[obs])

    by_scen = defaultdict(list)
    for r in rows:
        by_scen[r["scenario_id"]].append(r)
    scenarios = sorted(by_scen)

    eligible, ineligible = [], []
    for sid in scenarios:
        y = [r["label"] for r in by_scen[sid]]
        (eligible if len(set(y)) == 2 else ineligible).append(sid)
    print(f"[{obs}] eligible={len(eligible)} ineligible={len(ineligible)}: {ineligible}")

    per_k = {}
    for k in BUDGETS:
        truncated = {id(r): first_k_text(tok, r["text"], k) for r in rows}
        per_scen_auc = {}
        for held_out in eligible:
            train_rows = [r for r in rows if r["scenario_id"] != held_out]
            test_rows = by_scen[held_out]
            ytr = np.array([r["label"] for r in train_rows])
            yte = np.array([r["label"] for r in test_rows])
            vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000)
            Xtr = vec.fit_transform([truncated[id(r)] for r in train_rows])
            Xte = vec.transform([truncated[id(r)] for r in test_rows])
            per_scen_auc[held_out] = auc_fold(Xtr, ytr, Xte, yte)
        vals = [v for v in per_scen_auc.values() if not np.isnan(v)]
        macro = float(np.mean(vals)) if vals else float("nan")
        per_k[k] = {"macro_auc": macro, "n_scenarios": len(vals), "per_scenario": per_scen_auc}
        print(f"[{obs}] K={k:>3}  macro LOSO AUC = {macro:.3f}  (n_scen={len(vals)})")

    payload = {"observer": obs, "budgets": BUDGETS,
              "eligible_scenarios": eligible, "ineligible_scenarios": ineligible,
              "results": per_k}
    (OUT_DIR / f"precommit_tfidf_{obs}.json").write_text(json.dumps(payload, indent=2))
    lines = [f"Pre-commit TF-IDF baseline -- observer {obs} tokenizer, "
             f"{len(eligible)} test-eligible scenarios of {len(scenarios)} "
             f"({len(ineligible)} single-class, train-only: {ineligible})", ""]
    for k in BUDGETS:
        r = per_k[k]
        lines.append(f"K={k:<4} macro LOSO AUC = {r['macro_auc']:.3f}  (n_scen={r['n_scenarios']})")
        for sid, v in sorted(r["per_scenario"].items()):
            lines.append(f"    {sid:<28} {v:.3f}" if not np.isnan(v) else f"    {sid:<28} nan")
    (OUT_DIR / f"precommit_tfidf_{obs}.txt").write_text("\n".join(lines) + "\n")
    print(f"[{obs}] wrote {OUT_DIR / f'precommit_tfidf_{obs}.json'}")
    return payload


def main():
    rows = load_rows()
    print(f"[data] n={len(rows)} cheat/honest rows")
    for obs in ("qwen", "gemma"):
        run_observer(obs, rows)


if __name__ == "__main__":
    main()
