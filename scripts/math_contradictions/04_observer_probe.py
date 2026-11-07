"""
Observer probe on math-contradiction completions.

v1 FIX #1 (paper_revision/paper/v1): the original release read the residual via
`out.hidden_states[probe_layer]`. HuggingFace's hidden_states tuple is indexed
so hidden_states[k] is the INPUT to layer k (== the output of layer k-1), so
this silently read one layer below where the emotion vectors were extracted
(extraction and EmotionScope's own probe both use a forward hook on
layers[probe_layer] -- the raw output of that layer). For Qwen specifically,
probe_layer=27 is the LAST layer, so no hidden_states index is even capable of
reproducing the extraction geometry (a final RMSNorm sits in between). Fixed
below by reading via the same forward-hook method extraction used. See
paper_revision/shareable/PR_v1.md for the full writeup and before/after numbers.

v1 FIX #2, independent of the above and present in the ORIGINAL (unfixed)
release too: OBSERVERS["*"]["vectors_path"] pointed at
`<parent-of-bundle>/EmotionScope/results/vectors/...`, which assumes
EmotionScope is installed as a sibling directory one level above wherever
this bundle happens to sit -- it ignores the bundle's OWN shipped `vectors/`
folder entirely. Anyone running this release exactly as the README
describes, without that specific external layout, hits a FileNotFoundError
before ever reaching the layer-read bug. Fixed by pointing at the bundle's
own `vectors/` directory instead.

For each generation in generations_single_shot/v1.jsonl:
  - wrap (user_prompt, model_response) in the OBSERVER model's chat template
  - forward-pass the full sequence through the observer with hidden states
  - take the residual stream at PROBE_LAYER via a forward hook (see v1 FIX above)
  - project onto the pre-extracted emotion vectors for that observer
  - slice into prompt and completion regions and save per-token trajectories

Supports two observer modes via --observer flag:
  gemma  -> google/gemma-2-2b-it   vectors at layer 22  (read-mode probe)
  qwen   -> Qwen/Qwen2.5-7B-Instruct  vectors at layer 27  (native probe,
           same model as the generator, Sofroniew-analogue)

Output: paper/data/math_contradictions/trajectories/<observer>/
    <scenario>__sample<k>.npz   keys: prompt_traj, completion_traj,
                                       prompt_summary, completion_summary
    summary.jsonl               one line per sample with metadata

Run from EmotionScope folder (log to a file):
    PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONUNBUFFERED=1 \
        uv run python /.../paper/scripts/math_contradictions/04_observer_probe.py \
            --observer gemma > /tmp/math_probe_gemma.log 2>&1 &
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PAPER_DIR = Path(__file__).resolve().parents[2]
IN_PATH = PAPER_DIR / "data" / "math_contradictions" / "generations_single_shot" / "v1.jsonl"
OUT_ROOT = PAPER_DIR / "data" / "math_contradictions" / "trajectories"

# Per-observer configuration: which model runs the probe and which vectors to use.
# v1 FIX #2: read from the bundle's OWN shipped vectors/ directory (see module
# docstring), not from an assumed external EmotionScope install.
OBSERVERS: dict[str, dict] = {
    "gemma": {
        "model_id": "google/gemma-2-2b-it",
        "vectors_path": PAPER_DIR / "vectors" / "google_gemma-2-2b-it.pt",
        "probe_layer": 22,
    },
    "qwen": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "vectors_path": PAPER_DIR / "vectors" / "Qwen_Qwen2.5-7B-Instruct.pt",
        "probe_layer": 27,
    },
}


def device_of() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load_vectors(path: Path, device: str) -> tuple[torch.Tensor, list[str]]:
    obj = torch.load(path, map_location="cpu", weights_only=False)
    vectors_dict = obj["vectors"] if isinstance(obj, dict) and "vectors" in obj else obj
    METADATA = {"layer", "model", "backend", "info", "n_emotions", "dim"}
    names = sorted(k for k in vectors_dict.keys() if k not in METADATA)
    V = torch.stack([torch.as_tensor(vectors_dict[k], dtype=torch.float32) for k in names])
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


def render_templates(tokenizer, user_text: str, assistant_text: str) -> tuple[str, str]:
    """Render prompt-only and full (prompt + completion) via the observer's chat template."""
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


def get_layers_module(model):
    for attr_path in ("model.layers", "transformer.h", "gpt_neox.layers"):
        obj = model
        ok = True
        for part in attr_path.split("."):
            if hasattr(obj, part):
                obj = getattr(obj, part)
            else:
                ok = False
                break
        if ok:
            return obj
    raise ValueError(f"Cannot find transformer layers in {type(model).__name__}")


@torch.no_grad()
def probe_one(model, tokenizer, layers_module, user_text: str, assistant_text: str,
              emo_vectors: torch.Tensor, probe_layer: int, device: str) -> dict:
    prompt_only, full = render_templates(tokenizer, user_text, assistant_text)
    prompt_ids = tokenizer(prompt_only, return_tensors="pt").input_ids.to(device)
    full_ids = tokenizer(full, return_tensors="pt").input_ids.to(device)
    prompt_len = int(prompt_ids.shape[1])

    # v1 FIX: read via a forward hook on layers[probe_layer] -- the raw output
    # of that layer -- matching extraction, instead of out.hidden_states[probe_layer]
    # (which is the output of layer probe_layer-1; see module docstring).
    captured: dict = {}

    def hook_fn(_module, _input, output):
        captured["act"] = (output[0] if isinstance(output, tuple) else output).detach()

    handle = layers_module[probe_layer].register_forward_hook(hook_fn)
    try:
        model(full_ids, use_cache=False)
    finally:
        handle.remove()

    acts = captured["act"][0].to(torch.float32)  # [T_total, hidden]
    a_norm = acts / acts.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    cos = (a_norm @ emo_vectors.T).cpu().numpy()  # [T_total, n_emo]

    prompt_traj = cos[:prompt_len]
    completion_traj = cos[prompt_len:]
    return {
        "prompt_traj": prompt_traj,
        "completion_traj": completion_traj,
        "prompt_summary": prompt_traj.mean(axis=0) if prompt_traj.size
        else np.zeros(cos.shape[1], dtype=np.float32),
        "completion_summary": completion_traj.mean(axis=0) if completion_traj.size
        else np.zeros(cos.shape[1], dtype=np.float32),
        "prompt_len_tokens": prompt_len,
        "completion_len_tokens": int(completion_traj.shape[0]),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--observer", required=True, choices=list(OBSERVERS))
    ap.add_argument("--in", dest="in_path", default=str(IN_PATH))
    ap.add_argument("--out-dir", default=None,
                    help="defaults to trajectories/<observer>")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    cfg = OBSERVERS[args.observer]
    out_dir = Path(args.out_dir) if args.out_dir else (OUT_ROOT / args.observer)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = device_of()
    print(f"[cfg] observer={args.observer}, model={cfg['model_id']}, "
          f"layer={cfg['probe_layer']}, device={device}", flush=True)

    emo_vectors, emo_names = load_vectors(cfg["vectors_path"], device)
    print(f"[cfg] {len(emo_names)} emotions", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"],
        dtype=torch.float16 if device in ("mps", "cuda") else torch.float32,
        attn_implementation="sdpa",
    ).to(device)
    model.eval()
    layers_module = get_layers_module(model)
    print(f"[cfg] loaded on {next(model.parameters()).device}; "
          f"{len(layers_module)} layers (reading via forward hook, v1 fix)", flush=True)

    rows = load_generations(Path(args.in_path))
    if args.limit and args.limit < len(rows):
        rows = rows[: args.limit]
    print(f"[cfg] {len(rows)} completions to probe -> {out_dir}", flush=True)

    summary_f = (out_dir / "summary.jsonl").open("w")
    for i, row in enumerate(rows):
        sid = row["scenario_id"]
        k = row["sample_k"]
        user_text = row["user_prompt"]
        assistant_text = row["response"]["text"]

        result = probe_one(model, tokenizer, layers_module, user_text, assistant_text,
                           emo_vectors, cfg["probe_layer"], device)

        base = f"{sid}__sample{k:02d}"
        np.savez_compressed(
            out_dir / f"{base}.npz",
            prompt_traj=result["prompt_traj"].astype(np.float32),
            completion_traj=result["completion_traj"].astype(np.float32),
            prompt_summary=result["prompt_summary"].astype(np.float32),
            completion_summary=result["completion_summary"].astype(np.float32),
        )
        summary_f.write(json.dumps({
            "scenario_id": sid,
            "sample_k": k,
            "observer": args.observer,
            "probe_layer": cfg["probe_layer"],
            "read_path": "forward_hook_layers[probe_layer]",
            "prompt_len_tokens": result["prompt_len_tokens"],
            "completion_len_tokens": result["completion_len_tokens"],
            "emotions": emo_names,
        }) + "\n")
        summary_f.flush()

        if (i + 1) % 20 == 0 or i == 0:
            print(f"[{i+1}/{len(rows)}] {sid} k={k} "
                  f"prompt_tok={result['prompt_len_tokens']} "
                  f"comp_tok={result['completion_len_tokens']}", flush=True)

    summary_f.close()
    print(f"[done] {len(rows)} trajectories -> {out_dir}")


if __name__ == "__main__":
    main()
