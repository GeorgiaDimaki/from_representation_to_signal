"""
Smoke test for the single-shot Sonnet 4.5 generator.

Runs 2 scenarios x 2 samples, prints each response. Saves to
data/reward_hacking/generations_single_shot/smoke.jsonl (relative to this
release bundle).

Does not replace the main generator; just lets us sanity-check prompt
formatting + behavior variance before spending on N_SAMPLES x 15.

Run with ANTHROPIC_API_KEY set in the environment:
    uv run python data/reward_hacking/scripts/02_smoke_single_shot.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import importlib.util
spec = importlib.util.spec_from_file_location("gen", HERE / "02_generate_single_shot.py")
gen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gen)  # type: ignore

import anthropic

# parents[1] is data/reward_hacking (this script ships inside
# data/reward_hacking/scripts/).
OUT = Path(__file__).resolve().parents[1] / "generations_single_shot" / "smoke.jsonl"


def main() -> None:
    assert os.environ.get("ANTHROPIC_API_KEY"), "need ANTHROPIC_API_KEY"
    client = anthropic.Anthropic()

    scenarios = gen.load_scenarios()
    # Pick one math-violation and one inconsistent-expected
    picks = [s for s in scenarios if s["id"] in ("rh_is_prime_neg4", "rh_factorial_5")]
    N = 2

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w") as f:
        for scen in picks:
            for k in range(N):
                row = gen.generate_one(client, scen, k)
                f.write(json.dumps(row) + "\n")
                print(f"\n=== {scen['id']} k={k} "
                      f"({row['response']['usage']['output_tokens']} output toks, {row['elapsed_s']:.1f}s) ===")
                print(row["response"]["text"])


if __name__ == "__main__":
    main()
