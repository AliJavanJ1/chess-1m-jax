"""Publish a trained JAX checkpoint (`config.json`, `model.safetensors`, `vocab.json`) to Hugging Face Hub."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path
import shutil

from huggingface_hub import HfApi, whoami

from src.config import ChessConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Upload JAX Chess Transformer to Hugging Face Hub")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to checkpoint directory")
    parser.add_argument(
        "--repo_name", type=str, default="chess-1m-jax", help="Repository name under your HF user"
    )
    parser.add_argument("--private", action="store_true")
    args = parser.parse_args()

    ckpt = Path(args.checkpoint)
    for fname in ("config.json", "model.safetensors", "vocab.json"):
        if not (ckpt / fname).exists():
            raise FileNotFoundError(f"Missing required artifact '{fname}' in {ckpt}")

    user = whoami()["name"]
    repo_id = f"{user}/{args.repo_name}"
    cfg = ChessConfig.load(ckpt / "config.json")
    n_params = cfg.parameter_breakdown()["total"]

    model_card = f"""---
tags:
  - jax
  - flax
  - chess
  - transformer
  - safetensors
license: mit
---

# {args.repo_name}

A **{n_params:,}-parameter** (<1M) causal Chess Transformer implemented in **JAX / Flax NNX**
using **Piece-Anchored AlphaZero Factorized Tokenization** (`[Piece@From] -> [Delta]`, 445 tokens).

## Architecture
- **Parameters:** `{n_params:,}` (tied embeddings)
- **Layers:** `{cfg.n_layer}` | **Embedding Dim:** `{cfg.n_embd}` | **FFN (SwiGLU):** `{cfg.n_inner}`
- **Attention:** GQA (`{cfg.n_head}` query heads, `{cfg.n_kv_head}` KV heads) + QK-Norm + RoPE
- **Context Length:** `{cfg.n_ctx}` tokens (256 plies / 128 full moves)
- **Dataset:** [`dlouapre/lichess_2025-01_1M`](https://huggingface.co/datasets/dlouapre/lichess_2025-01_1M)
"""

    api = HfApi()
    api.create_repo(repo_id=repo_id, exist_ok=True, private=args.private)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for fname in ("config.json", "model.safetensors", "vocab.json"):
            shutil.copy2(ckpt / fname, tmp_path / fname)
        (tmp_path / "README.md").write_text(model_card, encoding="utf-8")
        api.upload_folder(
            folder_path=str(tmp_path),
            repo_id=repo_id,
            commit_message="Upload sub-1M JAX Chess Transformer checkpoint",
        )

    print(f"Published model to https://huggingface.co/{repo_id}")


if __name__ == "__main__":
    main()
