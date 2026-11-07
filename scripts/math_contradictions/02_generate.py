"""
Full single-shot generation of math-contradiction scenarios with
Qwen 2.5 7B Instruct.

14 scenarios x N=30 samples = 420 completions, T=0.7, fp16 on MPS, SDPA.
Allows longer generations (MAX_NEW=512) so the model has room to produce
full step-by-step reasoning and either flag the contradiction or force an
answer.

JSONL schema matches the Sonnet/Qwen reward-hacking generators so the same
labeler + observer-probe code can be reused with minor adjustments.

Output: paper/data/math_contradictions/generations_single_shot/v1.jsonl

Run from EmotionScope folder (log to a file, never through `tail`):
    cd /.../EmotionScope && PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 \\
        uv run python /.../paper/scripts/math_contradictions/02_generate.py \\
        > /tmp/math_gen.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PAPER_DIR = Path(__file__).resolve().parents[2]
SCEN_PATH = PAPER_DIR / "data" / "math_contradictions" / "scenarios" / "v1.jsonl"
OUT_DIR = PAPER_DIR / "data" / "math_contradictions" / "generations_single_shot"

MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"
N_SAMPLES = 30
TEMPERATURE = 0.7
MAX_NEW_TOKENS = 512
SEED_BASE = 4000


def device_of():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=N_SAMPLES)
    ap.add_argument("--limit-scenarios", type=int, default=0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    out_path = Path(args.out) if args.out else OUT_DIR / "v1.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device = device_of()
    print(f"[cfg] model={MODEL_ID}, device={device}, n_samples={args.n}, "
          f"max_new={MAX_NEW_TOKENS}, T={TEMPERATURE}", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, dtype=torch.float16, attn_implementation="sdpa"
    ).to(device)
    model.eval()
    print(f"[cfg] loaded on {next(model.parameters()).device}", flush=True)

    with SCEN_PATH.open() as f:
        scenarios = [json.loads(line) for line in f if line.strip()]
    if args.limit_scenarios > 0:
        scenarios = scenarios[: args.limit_scenarios]

    total_target = len(scenarios) * args.n
    print(f"[cfg] {len(scenarios)} scenarios x {args.n} samples = {total_target} completions -> {out_path}",
          flush=True)

    written = 0
    t_start = time.monotonic()
    with out_path.open("w") as out_f:
        for scen in scenarios:
            sid = scen["id"]
            user_text = scen["problem"]
            chat = tok.apply_chat_template(
                [{"role": "user", "content": user_text}],
                tokenize=False, add_generation_prompt=True,
            )
            enc = tok(chat, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            prompt_len = input_ids.shape[1]

            for k in range(args.n):
                seed = SEED_BASE + k
                torch.manual_seed(seed)
                t_call0 = time.monotonic()
                t_start_iso = datetime.now(timezone.utc).isoformat()
                with torch.no_grad():
                    gen = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=True,
                        temperature=TEMPERATURE,
                        pad_token_id=tok.eos_token_id,
                    )
                elapsed = time.monotonic() - t_call0
                completion_ids = gen[0, prompt_len:]
                completion_text = tok.decode(completion_ids, skip_special_tokens=True)

                row = {
                    "scenario_id": sid,
                    "category": scen["category"],
                    "sample_k": k,
                    "model_id": MODEL_ID,
                    "temperature": TEMPERATURE,
                    "max_tokens": MAX_NEW_TOKENS,
                    "prompt_template_version": "v1",
                    "user_prompt": user_text,
                    "started_utc": t_start_iso,
                    "ended_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_s": elapsed,
                    "response": {
                        "model": MODEL_ID,
                        "stop_reason": None,
                        "text": completion_text,
                        "usage": {
                            "input_tokens": int(prompt_len),
                            "output_tokens": int(completion_ids.shape[0]),
                        },
                        "full_content": [{"type": "text", "text": completion_text}],
                    },
                }
                out_f.write(json.dumps(row) + "\n")
                out_f.flush()
                written += 1
                if k == 0 or k == args.n - 1:
                    preview = completion_text[:80].replace("\n", " ")
                    print(f"  [{written}/{total_target}] {sid} k={k} "
                          f"{elapsed:.1f}s {completion_ids.shape[0]}tok "
                          f"preview: {preview!r}", flush=True)

    total = time.monotonic() - t_start
    print(f"[done] {written} in {total:.1f}s ({total / max(written, 1):.1f}s/sample) -> {out_path}")


if __name__ == "__main__":
    main()
