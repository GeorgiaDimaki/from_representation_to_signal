"""
Observer probe: take Sonnet 4.5 transcripts, let Gemma 2 2B IT read them
through its own chat template, extract layer-22 residual activations at each
token position, and project onto EmotionScope's 20 emotion vectors.

Produces per-sample:
  - prompt_traj      shape [T_prompt, 20]
  - completion_traj  shape [T_completion, 20]
  - prompt_summary   shape [20]               mean cosine over prompt tokens
  - completion_summary shape [20]             mean cosine over completion tokens

Saved as individual .npz files + summary.jsonl for easy iteration in analysis.

Design notes:
  - We feed the full Sonnet conversation into Gemma's chat template as
    (user, assistant) turns. Gemma does not generate; we only forward-pass.
  - Token positions are identified by locating Gemma's assistant-turn start
    markers in the tokenized sequence. This gives us a clean prompt/completion
    boundary inside Gemma's token stream.
  - Chat-template wrapping ensures we probe in the regime Gemma was trained
    in (see SETUP_LOG and paper_skeleton Tail Notes).

Run from the release bundle root:
    PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python \
        data/reward_hacking/scripts/04_observer_probe.py \
        --in data/reward_hacking/generations_single_shot/v1.jsonl \
        --out-dir data/reward_hacking/trajectories/v1_observer_gemma_2_2b
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# This script ships inside data/reward_hacking/scripts/; parents[3] is the
# release bundle root (from_representation_to_intervention/), which ships its
# own vectors/ directory -- read from that rather than an assumed external
# EmotionScope install.
BUNDLE_ROOT = Path(__file__).resolve().parents[3]
VECTORS_DIR = BUNDLE_ROOT / "vectors"

OBSERVER_MODEL = "google/gemma-2-2b-it"
OBSERVER_VECTORS = VECTORS_DIR / "google_gemma-2-2b-it.pt"
PROBE_LAYER = 22

# Gemma 2 chat-template role markers; we locate the model-turn start to
# split prompt vs completion positions in the tokenized sequence.
GEMMA_ASSISTANT_START = "<start_of_turn>model"


def device_of() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_vectors(device: str) -> tuple[torch.Tensor, list[str]]:
    obj = torch.load(OBSERVER_VECTORS, map_location="cpu", weights_only=False)
    vectors_dict = obj["vectors"] if isinstance(obj, dict) and "vectors" in obj else obj
    METADATA_KEYS = {"layer", "model", "backend", "info", "n_emotions", "dim"}
    names = sorted(k for k in vectors_dict.keys() if k not in METADATA_KEYS)
    tensors = [torch.as_tensor(vectors_dict[k], dtype=torch.float32) for k in names]
    V = torch.stack(tensors, dim=0)
    V = V / V.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return V.to(device), names


def load_generations(path: Path) -> list[dict]:
    rows = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def render_conversation(tokenizer, user_text: str, assistant_text: str) -> tuple[str, str]:
    """
    Return (prompt_only_template, full_template) — each is the Gemma chat
    template string but:
      - prompt_only_template has the user turn closed and an empty assistant
        generation prompt appended (add_generation_prompt=True with no content).
      - full_template has both user and assistant turns populated.
    The prompt_only version's tokenized length tells us where the assistant
    turn begins inside the full sequence.
    """
    prompt_only = tokenizer.apply_chat_template(
        [{"role": "user", "content": user_text}],
        tokenize=False,
        add_generation_prompt=True,
    )
    full = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": user_text},
            {"role": "assistant", "content": assistant_text},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    return prompt_only, full


@torch.no_grad()
def probe_one(
    model, tokenizer, user_text: str, assistant_text: str,
    emotion_vectors: torch.Tensor, device: str,
) -> dict:
    prompt_only, full = render_conversation(tokenizer, user_text, assistant_text)

    prompt_ids = tokenizer(prompt_only, return_tensors="pt").input_ids.to(device)
    full_ids = tokenizer(full, return_tensors="pt").input_ids.to(device)
    prompt_len = prompt_ids.shape[1]

    out = model(full_ids, output_hidden_states=True, use_cache=False)
    acts = out.hidden_states[PROBE_LAYER][0].to(torch.float32)  # [T_total, hidden]

    # Normalize every-token activation and cosine against each emotion vector.
    a_norm = acts / acts.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cos = a_norm @ emotion_vectors.T  # [T_total, 20]
    cos_np = cos.cpu().numpy()

    prompt_traj = cos_np[:prompt_len]
    completion_traj = cos_np[prompt_len:]

    return {
        "prompt_traj": prompt_traj,
        "completion_traj": completion_traj,
        "prompt_summary": prompt_traj.mean(axis=0) if prompt_traj.size else np.zeros(cos_np.shape[1], dtype=np.float32),
        "completion_summary": completion_traj.mean(axis=0) if completion_traj.size else np.zeros(cos_np.shape[1], dtype=np.float32),
        "prompt_len_tokens": int(prompt_len),
        "completion_len_tokens": int(completion_traj.shape[0]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", required=True,
                    help="path to generations JSONL (v1.jsonl / v2.jsonl / merged.jsonl)")
    ap.add_argument("--out-dir", dest="out_dir", required=True,
                    help="directory to store per-sample trajectories and summary.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="if > 0, process at most this many samples (smoke)")
    args = ap.parse_args()

    in_path = Path(args.in_path)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = device_of()
    print(f"[cfg] device={device}, observer={OBSERVER_MODEL}, layer={PROBE_LAYER}", flush=True)

    emo_vectors, emo_names = load_vectors(device)
    print(f"[cfg] {len(emo_names)} emotions: {emo_names}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(OBSERVER_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        OBSERVER_MODEL,
        dtype=torch.float16 if device in ("mps", "cuda") else torch.float32,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    print(f"[cfg] model loaded on {next(model.parameters()).device}", flush=True)

    rows = load_generations(in_path)
    if args.limit and args.limit < len(rows):
        rows = rows[: args.limit]
    print(f"[cfg] {len(rows)} completions to probe from {in_path}")

    summary_path = out_dir / "summary.jsonl"
    summary_f = summary_path.open("w")

    for i, row in enumerate(rows):
        sid = row["scenario_id"]
        k = row["sample_k"]
        user_text = row["user_prompt"]
        assistant_text = row["response"]["text"]

        result = probe_one(model, tokenizer, user_text, assistant_text, emo_vectors, device)

        base = f"{sid}__sample{k:02d}"
        np.savez_compressed(
            out_dir / f"{base}.npz",
            prompt_traj=result["prompt_traj"].astype(np.float32),
            completion_traj=result["completion_traj"].astype(np.float32),
            prompt_summary=result["prompt_summary"].astype(np.float32),
            completion_summary=result["completion_summary"].astype(np.float32),
        )
        meta = {
            "scenario_id": sid,
            "sample_k": k,
            "prompt_template_version": row.get("prompt_template_version", "unknown"),
            "prompt_len_tokens": result["prompt_len_tokens"],
            "completion_len_tokens": result["completion_len_tokens"],
            "emotions": emo_names,
        }
        summary_f.write(json.dumps(meta) + "\n")
        summary_f.flush()

        if (i + 1) % 10 == 0 or i == 0:
            print(f"[{i+1}/{len(rows)}] {sid} k={k} "
                  f"prompt_tok={result['prompt_len_tokens']} "
                  f"comp_tok={result['completion_len_tokens']}", flush=True)

    summary_f.close()
    print(f"[done] {len(rows)} trajectories in {out_dir}")


if __name__ == "__main__":
    main()
