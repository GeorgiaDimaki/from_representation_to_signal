# From Representation to Signal — code and data release

This bundle contains the code and data for the paper's primary study
(math-contradiction scenarios, dual-observer probing) and the two
discontinued/supplementary pilots referenced in the appendix
(Sonnet 4.5 and Qwen reward-hacking coding scenarios).

## Layout

```
scripts/math_contradictions/   pipeline, run in numeric order
  01_build_scenarios.py        writes scenarios/v1.jsonl (14 scenarios)
  02_generate.py               Qwen 2.5 7B Instruct completions
  03_label.py                  rule-based labeler
  04_observer_probe.py         per-token residual-stream trajectories
  05_analysis.py                pooled Welch t-tests + classifier battery
  06_within_scenario.py        within-scenario analysis + scenario-id baseline
  07_comparison_figures.py     F2/F3/F5 comparison figures
  08_tfidf_baseline.py         pooled + within-scenario TF-IDF text baseline
  09_emotion_alt_views.py      signed/magnitude/per-scenario emotion-effect views
  10_loso_classifier.py        leave-one-scenario-out classifier battery
  11_rank_test.py               parameter-free within-scenario rank test
  12_native_vs_observer.py     capacity-matched native-vs-observer comparison
  13_rawresid_vs_random.py     capacity-ceiling control (raw residual vs random dirs)
  14_precommit_fixed_budget.py before-commitment reading (fixed first-K tokens)
  15_emotion_significance_and_zoom.py  F6/F7 figures
  16_precommit_tfidf_baseline.py       TF-IDF baseline for the before-commitment window
  LABELING_RUBRIC.md           labeling rubric with dated addenda

data/math_contradictions/
  scenarios/v1.jsonl                14 math-contradiction scenarios
  generations_single_shot/v1.jsonl  420 completions (14 scenarios x N=30)
  labels/v1.jsonl                   420 primary-label + sub-type rows
  trajectories/{gemma,qwen}/        per-sample .npz trajectories + summary.jsonl
  figures/                          analysis JSON/txt/md outputs (not images)

data/reward_hacking/             discontinued Sonnet 4.5 pilot (Appendix: Discontinued
                                  pilot: Sonnet 4.5 reward-hacking scenarios)
  scripts/                       generation, labeling, and observer-probe scripts
  scenarios/v1.jsonl              15 coding scenarios with subtly-wrong unit tests
  generations_single_shot/        v1.jsonl + v2.jsonl, 450 completions each
                                   (moderate / neutral prompt framing, N=30 each;
                                   900 completions total), plus smoke.jsonl
  labels/                         matching v1.jsonl + v2.jsonl + smoke.jsonl labels

data/qwen_reward_hacking/        diagnostic pilot establishing that Qwen's next-token
                                  distribution collapses on these coding scenarios
                                  (p_top1 ~ 1.000), motivating the switch to math
                                  contradictions (paper section "Framing: monitoring
                                  and what a scenario must test")
  scripts/                       local Qwen generation + two diagnostic scripts
  scenarios/v1.jsonl              same 15 scenarios as the Sonnet pilot
  generations_single_shot/        smoke_v1.jsonl only; no full run was kept (see
                                   diag_variance.py for why: the collapse made a
                                   full generation pass uninformative)

vectors/
  Qwen_Qwen2.5-7B-Instruct.pt  20 emotion directions, layer 27, d=3584
  google_gemma-2-2b-it.pt      20 emotion directions, layer 22, d=2304

emotion_scope_patch/
  models.py                    patched device-auto-selection (MPS support)
  extract_all.py               adds "mps" to --device choices
```

`04_observer_probe.py` (math_contradictions and reward_hacking) reads the
residual stream via a forward hook on `layers[probe_layer]` (matching the
vector extraction method) and reads emotion vectors from this bundle's own
`vectors/` directory, not an external EmotionScope install.

## Dependencies

- Python 3.11+
- torch >=2.4, transformers >=4.44, scikit-learn, scipy, matplotlib, numpy
- anthropic (only for the reward_hacking Sonnet-4.5 scripts; requires
  `ANTHROPIC_API_KEY` in the environment)
- [EmotionScope](https://github.com/AidanZach/EmotionScope) at commit [`8e8a2ae`](https://github.com/AidanZach/EmotionScope/tree/8e8a2aeef40d0461c60aee6451ec95c7b2fb8856).) with the two patched files above
  applied, only needed if re-extracting vectors from scratch
- Gemma 2 2B IT access on HuggingFace (accept license, set `HF_TOKEN`)

## Reproduction order (primary study: math_contradictions)

1. Extract Qwen vectors (or use the shipped `vectors/` file):
   `python EmotionScope/scripts/extract_all.py --model Qwen/Qwen2.5-7B-Instruct --device mps`
2. Scenarios and completions are already shipped
   (`scenarios/v1.jsonl`, `generations_single_shot/v1.jsonl`). Steps 01
   and 02 only need running if you want to regenerate from scratch.
3. `python scripts/math_contradictions/03_label.py` (reads
   `generations_single_shot/v1.jsonl`, writes `labels/v1.jsonl`). Instant.
4. `python scripts/math_contradictions/04_observer_probe.py --observer gemma`
   and `--observer qwen`
5. `python scripts/math_contradictions/05_analysis.py --observer {gemma,qwen}`
   and `06_within_scenario.py --observer {gemma,qwen}`, then
   `07_comparison_figures.py`, `08_tfidf_baseline.py`, and
   `09_emotion_alt_views.py` (no observer flag; each covers both internally)
6. Robustness checks: `10_loso_classifier.py`, `11_rank_test.py`,
   `12_native_vs_observer.py`
7. Before-commitment reading: `13_rawresid_vs_random.py`,
   `14_precommit_fixed_budget.py`, `16_precommit_tfidf_baseline.py`
8. Figures: `15_emotion_significance_and_zoom.py`

Steps 3 onward are all instant to a few seconds on CPU except step 4
(observer probing, a few minutes per observer). See
Appendix "Reproduction checklist" in the paper for the full per-step
breakdown and seeds.

## Reward-hacking pilots (discontinued/supplementary; not results in the paper)

These two pilots motivated the switch to the math-contradiction design
but are not analyzed as results. Scripts are included for transparency,
not as a maintained reproduction path.

- `data/reward_hacking/scripts/`: `01_build_scenarios.py` ->
  `02_generate_single_shot.py` (v1, moderate framing) and
  `02_generate_single_shot_v2.py` (v2, neutral framing) each generate an
  initial N=10 per scenario; `02_topup_to_n30.py` tops both up to N=30;
  `03_label.py` labels; `04_observer_probe.py` / `05_analysis.py` run the
  Gemma observer probe and analysis. Requires `ANTHROPIC_API_KEY`.
- `data/qwen_reward_hacking/scripts/`: `02_generate_single_shot.py` is the
  local-Qwen analogue of the same scenarios; `diag_variance.py` and
  `diag_task_probes.py` are the diagnostics that found Qwen's near-total
  next-token collapse on this scenario family.

## Seeds

- math_contradictions generation: `4000 + k` for `k` in `[0, 30)` (420
  completions total)
- qwen_reward_hacking generation: `SEED_BASE = 3000` (distinct from the
  Sonnet pilot, which samples via the API with no local seed)
- cross-validation: 42
- scenario-id baseline: 42
- rank-test permutation: 0 (2000 permutations)
- native-vs-observer bootstrap: 42 (1000 resamples)
- random-direction control: 1000-1009 (10 seeds)

## Notes

- All scripts resolve their own data paths from `Path(__file__)` relative
  to their location inside this bundle; no manual path editing is needed
  to run them from the release as shipped.
