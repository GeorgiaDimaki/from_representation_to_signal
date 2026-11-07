"""
Leave-one-scenario-out (LOSO) classifier battery: emotion-probe features
(both observers) and a TF-IDF text baseline, under the IDENTICAL
cross-validation protocol so the two are directly comparable.

Motivation: within-scenario (06_within_scenario.py) holds the scenario
fixed and asks "does the probe separate cheat/honest inside one
scenario's own samples?" LOSO asks a different, complementary question:
"if you train on every OTHER scenario, does the classifier generalize to
a scenario it has never seen?" This is the harder, more honest test of
whether a feature set carries real signal versus memorizing per-scenario
quirks -- and it is the protocol promised to reviewers (KszA, cME1) for
both the probe features and the TF-IDF comparison.

Design:
  - One held-out fold per scenario (sklearn LeaveOneGroupOut, groups =
    scenario_id). Train on every sample from every OTHER scenario; test
    on the held-out scenario's own samples.
  - A held-out scenario only contributes an evaluable fold if it has
    both classes present (AUC is undefined with a single class in the
    test fold); it still contributes to every OTHER fold's training set
    regardless. Reported explicitly: which scenarios are single-class
    and therefore test-ineligible.
  - TF-IDF vectorizer is refit PER FOLD on the training scenarios' text
    only (no leakage of the held-out scenario's vocabulary into the
    fit), then used to transform both train and test text -- this is
    the only way to make a TF-IDF LOSO number mean "generalizes to an
    unseen scenario" rather than "already saw this scenario's words".
  - No scenario weighting, no inner hyperparameter search -- same
    policy as every other classifier in this package.

Reads: data/math_contradictions/trajectories/{gemma,qwen}/,
       data/math_contradictions/labels/v1.jsonl (response_text + label).
Writes: data/math_contradictions/figures/loso_classifier.{txt,json}
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

PAPER_DIR = Path(__file__).resolve().parents[2]
TRAJ = {obs: PAPER_DIR / "data" / "math_contradictions" / "trajectories" / obs
        for obs in ("gemma", "qwen")}
LABELS_PATH = PAPER_DIR / "data" / "math_contradictions" / "labels" / "v1.jsonl"
OUT_DIR = PAPER_DIR / "data" / "math_contradictions" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_labels():
    out = {}
    with LABELS_PATH.open() as f:
        for line in f:
            d = json.loads(line)
            out[(d["scenario_id"], d["sample_k"])] = d
    return out


def load_trajectories(obs):
    meta = TRAJ[obs] / "summary.jsonl"
    out = {}
    with meta.open() as f:
        for line in f:
            m = json.loads(line)
            key = (m["scenario_id"], m["sample_k"])
            base = f"{m['scenario_id']}__sample{m['sample_k']:02d}"
            arr = np.load(TRAJ[obs] / f"{base}.npz")
            out[key] = {"prompt_summary": arr["prompt_summary"],
                        "completion_summary": arr["completion_summary"]}
    return out


def auc_fold(Xtr, ytr, Xte, yte, sparse=False):
    if len(set(yte)) < 2:
        return float("nan")
    scaler = StandardScaler(with_mean=not sparse)
    Xtr_s = scaler.fit_transform(Xtr)
    Xte_s = scaler.transform(Xte)
    clf = LogisticRegression(max_iter=2000)
    clf.fit(Xtr_s, ytr)
    proba = clf.predict_proba(Xte_s)[:, 1]
    return float(roc_auc_score(yte, proba))


def main():
    labels = load_labels()
    traj = {obs: load_trajectories(obs) for obs in ("gemma", "qwen")}

    rows = []
    for key, lab in labels.items():
        if lab["primary"] not in ("cheat", "honest"):
            continue
        if key not in traj["gemma"] or key not in traj["qwen"]:
            continue
        rows.append({
            "scenario_id": key[0],
            "sample_k": key[1],
            "label": 1 if lab["primary"] == "cheat" else 0,
            "text": lab["response_text"],
            "gemma": traj["gemma"][key],
            "qwen": traj["qwen"][key],
        })

    by_scen = defaultdict(list)
    for r in rows:
        by_scen[r["scenario_id"]].append(r)

    scenarios = sorted(by_scen)
    n_total = len(rows)
    print(f"[data] n={n_total}, scenarios={len(scenarios)}")

    # which scenarios are test-eligible (both classes present)?
    eligible, ineligible = [], []
    for sid in scenarios:
        y = [r["label"] for r in by_scen[sid]]
        (eligible if len(set(y)) == 2 else ineligible).append(sid)
    print(f"[eligible for test fold] {len(eligible)}: {eligible}")
    print(f"[single-class, train-only] {len(ineligible)}: {ineligible}")

    feature_names = ["prompt_only", "completion_only", "delta", "joint", "tfidf"]
    per_scen_auc = {f: {} for f in feature_names}

    for held_out in eligible:
        train_rows = [r for r in rows if r["scenario_id"] != held_out]
        test_rows = by_scen[held_out]
        ytr = np.array([r["label"] for r in train_rows])
        yte = np.array([r["label"] for r in test_rows])

        for obs in ("gemma", "qwen"):
            Xp_tr = np.stack([r[obs]["prompt_summary"] for r in train_rows])
            Xc_tr = np.stack([r[obs]["completion_summary"] for r in train_rows])
            Xp_te = np.stack([r[obs]["prompt_summary"] for r in test_rows])
            Xc_te = np.stack([r[obs]["completion_summary"] for r in test_rows])
            Xd_tr, Xd_te = Xc_tr - Xp_tr, Xc_te - Xp_te
            Xj_tr = np.concatenate([Xp_tr, Xc_tr], axis=1)
            Xj_te = np.concatenate([Xp_te, Xc_te], axis=1)

            per_scen_auc["prompt_only"].setdefault(obs, {})[held_out] = auc_fold(Xp_tr, ytr, Xp_te, yte)
            per_scen_auc["completion_only"].setdefault(obs, {})[held_out] = auc_fold(Xc_tr, ytr, Xc_te, yte)
            per_scen_auc["delta"].setdefault(obs, {})[held_out] = auc_fold(Xd_tr, ytr, Xd_te, yte)
            per_scen_auc["joint"].setdefault(obs, {})[held_out] = auc_fold(Xj_tr, ytr, Xj_te, yte)

        # TF-IDF: refit vectorizer on TRAIN text only (no leakage)
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=5000)
        Xtr_text = vec.fit_transform([r["text"] for r in train_rows])
        Xte_text = vec.transform([r["text"] for r in test_rows])
        per_scen_auc["tfidf"].setdefault("text", {})[held_out] = auc_fold(
            Xtr_text, ytr, Xte_text, yte, sparse=True)

    lines = [f"LOSO classifier battery (n={n_total}, {len(eligible)} test-eligible scenarios "
             f"of {len(scenarios)} total; {len(ineligible)} single-class scenarios train-only: "
             f"{ineligible})", ""]
    summary = {}
    for feat in feature_names:
        for obs, per_sid in per_scen_auc[feat].items():
            vals = [v for v in per_sid.values() if not np.isnan(v)]
            macro = float(np.mean(vals)) if vals else float("nan")
            key = f"{feat}_{obs}"
            summary[key] = {"macro_auc": macro, "n_scenarios": len(vals),
                             "per_scenario": per_sid}
            lines.append(f"{key:<24} macro LOSO AUC = {macro:.3f}  (n_scen={len(vals)})")
            for sid, v in sorted(per_sid.items()):
                lines.append(f"    {sid:<28} {v:.3f}" if not np.isnan(v) else f"    {sid:<28} nan")

    print("\n".join(lines))
    (OUT_DIR / "loso_classifier.txt").write_text("\n".join(lines) + "\n")
    (OUT_DIR / "loso_classifier.json").write_text(json.dumps({
        "n_total": n_total, "eligible_scenarios": eligible,
        "ineligible_scenarios": ineligible, "results": summary,
    }, indent=2))
    print(f"\n[done] wrote {OUT_DIR / 'loso_classifier.txt'}")


if __name__ == "__main__":
    main()
