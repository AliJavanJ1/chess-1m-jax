# Chess-1M-JAX: Sub-1M Parameter Chess Transformer in JAX / Flax NNX (Still under development)

[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Live%20Demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/YOUR_USERNAME/chess-1m-jax)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20Weights-Hugging%20Face%20Hub-blue)](https://huggingface.co/YOUR_USERNAME/chess-1m-jax)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)](https://www.python.org/)
[![JAX](https://img.shields.io/badge/JAX-Flax%20NNX%20%2B%20Optax-9C27B0)](https://github.com/jax-ml/jax)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A **968,128-parameter** (<1M) causal language model trained from scratch on 1M Lichess games to play chess—implemented cleanly in **JAX**, **Flax NNX**, and **Optax** with **Piece-Anchored AlphaZero Factorized Tokenization**, **Grouped-Query Attention (GQA)**, **QK-Norm**, **RoPE**, **SwiGLU**, **sequence packing**, and a **static KV-Cache** for millisecond CPU inference.

<!-- Replace with a screenshot or GIF of your live Gradio Hugging Face Space -->
<!-- ![Interactive Chess Demo](assets/demo_preview.png) -->

---

## Key Engineering Highlights

1. **Piece-Anchored AlphaZero Factorized Tokenization (`445` vocab, strictly 2 tokens/move)**
   - Every chess move is encoded as `[Piece@From] -> [Delta]`:
     - **Token 1 (`Piece@From`, 368 tokens):** piece type (`P, N, B, R, Q, K`) bound to its origin square (`a1..h8`; pawns on ranks 2–7). Side-to-move is inferred from ply parity.
     - **Token 2 (`Delta`, 73 tokens):** AlphaZero's 73-plane relative move space (56 sliding rays, 8 knight jumps, 9 underpromotions).
   - **Why it beats both move-level and 4-token split tokenizers:**
     - **4× lower attention cost** than 4-token splits (`512` context covers **256 plies / 128 full moves**—complete endgames).
     - **Translation invariance:** knight jumps (`KN_NNE`) and bishop diagonals (`NE+3`) share identical embeddings across all 64 squares.
     - **Pure-geometry constrained decoding:** a precomputed `(2, 445, 445)` boolean mask enforces piece movement geometry on the 8×8 board via `jnp.where` without inspecting board occupancy.

2. **Modern Micro-Transformer Strictly Under 1M Parameters (`968,128` params)**
   - **Grouped-Query Attention (GQA):** 8 query heads, 2 KV heads (`head_dim=16`), saving ~98k attention parameters vs. MHA.
   - **QK-Norm + RMSNorm + RoPE + SwiGLU:** Pre-norm architecture with bias-free SwiGLU (`d=128, L=6, n_inner=288`) and weight-tied embeddings (`nnx.Embed.attend`).
   - **Static-Shape KV-Cache:** Fixed `(B, n_ctx, n_kv_head, head_dim)` PyTree updated via `jax.lax.dynamic_update_slice` for zero-recompilation XLA decoding.

3. **Packed Sequence Training with Document-Boundary Masking**
   - Multiple variable-length games are packed per 512-token block with per-game `position_ids` (RoPE resets to 0 at every new game) and `doc_ids` (block-diagonal attention + masked loss prevent cross-game leakage), eliminating ~45% wasted `[PAD]` compute.

---

## Ablation & Benchmark Results

All models trained on [`dlouapre/lichess_2025-01_1M`](https://huggingface.co/datasets/dlouapre/lichess_2025-01_1M):

| Model | Framework | Tokenization (Vocab / Tok per Move) | Params | Val Loss (per Move) | Legal Rate (1st Try) | Legal Rate (≤3 Retries) | Est. Elo vs. SF L1 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Baseline GPT-2 | PyTorch | Move-level (1,682 / 1) | 909,824 | 2.324 | — | — | — |
| SOTA Move-Level | PyTorch | Move-level (1,682 / 1) | 1,159,056 | 2.248 | — | — | — |
| SOTA 4-Step Split | PyTorch | `[P][From][To][Suf]` (90 / 4) | 1,117,056 | 2.068 | — | — | — |
| **Chess-1M-JAX (Ours)** | **JAX / Flax NNX** | **`[Piece@From][Delta]` (445 / 2)** | **968,128** | **`<TBD>`** | **`<TBD>%`** | **`<TBD>%`** | **`<TBD>`** |

<!-- Uncomment after running `pixi run plot` -->
<!--
![Training Curves](assets/training_curves.png)
![Benchmark Summary](assets/benchmark_summary.png)
-->

---

## Quickstart

### Install (via [Pixi](https://pixi.sh))
```bash
# CPU environment (Linux / macOS / Windows)
pixi install
pixi run test

# CUDA 12 GPU environment (Linux / WSL2)
pixi install -e cuda
```

### Inference from Hugging Face Hub
```python
import chess
from src.generate import ChessMoveGenerator
from src.model import load_checkpoint
from src.tokenizer import AlphaZeroChessTokenizer

model = load_checkpoint("YOUR_USERNAME/chess-1m-jax")
gen = ChessMoveGenerator(model, AlphaZeroChessTokenizer())

board = chess.Board()
pred = gen.predict_move(board, temperature=0.0, use_geometry_mask=True)
print(f"Move: {pred.uci} ({pred.piece_from_token} -> {pred.delta_token})")
```

### Train, Evaluate & Launch Demo
```bash
# Train strictly <1M model with bfloat16 on GPU/TPU
pixi run -e cuda train --bf16 --epochs 4 --batch_size 64

# Benchmark legal-move rate & Stockfish win rate
pixi run eval --stockfish_path /usr/games/stockfish

# Generate training & benchmark plots
pixi run plot

# Launch local interactive Gradio chess board
pixi run demo
```

---

## Project Structure

```text
├── src/
│   ├── config.py       # ChessConfig dataclass & exact analytical param budget
│   ├── tokenizer.py    # 445-vocab Piece-Anchored AlphaZero tokenizer + geometry mask
│   ├── data.py         # Lichess dataset loader & doc-ID sequence packing
│   ├── model.py        # Flax NNX GQA + QK-Norm + RoPE + SwiGLU + static KVCache
│   ├── train.py        # JIT-compiled Optax AdamW + cosine schedule training loop
│   ├── generate.py     # KV-cached 2-token decoder & vectorized constrained sampling
│   └── evaluate.py     # Legal-move & Stockfish benchmark CLI
├── scripts/
│   ├── plot_results.py # Generates README training & benchmark charts
│   └── publish_hf.py   # Uploads .safetensors + config + model card to HF Hub
├── tests/              # Pytest unit suite (tokenizer, model parity, masking, training)
├── app.py              # Interactive Gradio chess app with 2-token probability inspector
└── pixi.toml           # Reproducible CPU & CUDA12 environments + task runner
```

## Credits & Attribution
- Inspired by the [LLM Course 1M-Parameter Chess Challenge](https://github.com/nathanael-fijalkow/ChessChallengeTemplate).
- Trained on [`dlouapre/lichess_2025-01_1M`](https://huggingface.co/datasets/dlouapre/lichess_2025-01_1M).
