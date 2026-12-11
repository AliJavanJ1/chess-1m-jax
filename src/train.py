"""Training pipeline for the sub-1M JAX/Flax NNX Chess Transformer.

Uses:
  - Optax AdamW with linear warmup + cosine decay and global gradient clipping
  - Packed sequences with document-boundary masking (zero wasted pad compute)
  - Optional `bfloat16` mixed-precision activations with `float32` master weights
  - Automatic best/final `.safetensors` checkpointing and `history.json` logging
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from src.config import ChessConfig
from src.data import batch_iterator, load_packed_splits
from src.model import ChessTransformer, count_parameters, save_checkpoint
from src.tokenizer import AlphaZeroChessTokenizer


def compute_loss(
    model: ChessTransformer,
    input_ids: jax.Array,
    doc_ids: jax.Array,
    position_ids: jax.Array,
    pad_token_id: int = 0,
    compute_dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Compute shifted next-token cross-entropy loss over packed chess games.

    Tokens that are padding (`doc_ids < 0` or `target == pad_token_id`) OR that
    cross a game boundary (`doc_ids[:, :-1] != doc_ids[:, 1:]`) must be excluded
    from the loss so the model is never penalized for predicting the start of an
    unrelated next game in the same packed sequence.

    Args:
        model: `ChessTransformer` instance.
        input_ids: Token IDs of shape `(B, S)`.
        doc_ids: Document IDs of shape `(B, S)` (`-1` for padding).
        position_ids: Per-game position IDs of shape `(B, S)`.
        pad_token_id: Padding token ID.
        compute_dtype: Activation dtype (`jnp.bfloat16` or `jnp.float32`).

    Returns:
        Scalar float32 mean cross-entropy loss over valid token transitions.
    """
    # TODO(Step 5a): Implement shifted masked cross-entropy loss.
    #
    # Learning Guide reference: LEARNING_GUIDE.md -> Step 5 (JIT Training Step & Optax)
    #
    # Walkthrough (~10 lines):
    #   1. Run forward pass:
    #        `logits, _ = model(input_ids, position_ids=position_ids, doc_ids=doc_ids, compute_dtype=compute_dtype)`
    #   2. Shift logits and targets by 1 position for next-token prediction:
    #        `shift_logits = logits[:, :-1, :]`    # (B, S-1, V)
    #        `shift_targets = input_ids[:, 1:]`    # (B, S-1)
    #   3. Build boolean `valid_mask` of shape `(B, S-1)` that is True iff:
    #        - `doc_ids[:, :-1] == doc_ids[:, 1:]` (same game — no cross-game boundary)
    #        - `doc_ids[:, 1:] >= 0`               (not padding)
    #        - `shift_targets != pad_token_id`
    #   4. Compute per-token loss with:
    #        `per_tok_loss = optax.softmax_cross_entropy_with_integer_labels(shift_logits, shift_targets)`
    #   5. Mask and average safely:
    #        `valid_f = valid_mask.astype(jnp.float32)`
    #        `return (per_tok_loss * valid_f).sum() / jnp.maximum(valid_f.sum(), 1.0)`
    #
    # Verify with: `pixi run test-step5`
    raise NotImplementedError("TODO(Step 5a): Implement compute_loss in src/train.py")


@partial(nnx.jit, static_argnames=("pad_token_id", "compute_dtype"))
def train_step(
    model: ChessTransformer,
    optimizer: nnx.Optimizer,
    input_ids: jax.Array,
    doc_ids: jax.Array,
    position_ids: jax.Array,
    pad_token_id: int = 0,
    compute_dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """Run one JIT-compiled forward, backward, and optimizer update step.

    Returns:
        Scalar float32 training loss for this batch.
    """
    # TODO(Step 5b): Implement the JIT-compiled NNX training step (~5 lines).
    #
    # Learning Guide reference: LEARNING_GUIDE.md -> Step 5 (JIT Training Step & Optax)
    #
    # Walkthrough:
    #   1. Define a closure `def loss_fn(m): return compute_loss(m, ...)` taking only `model`.
    #   2. Differentiate with `loss, grads = nnx.value_and_grad(loss_fn)(model)`.
    #   3. Apply the Optax update in-place via `optimizer.update(model, grads)`.
    #   4. Return `loss`.
    #
    # Verify with: `pixi run test-step5`
    raise NotImplementedError("TODO(Step 5b): Implement train_step in src/train.py")


@partial(nnx.jit, static_argnames=("pad_token_id", "compute_dtype"))
def eval_step(
    model: ChessTransformer,
    input_ids: jax.Array,
    doc_ids: jax.Array,
    position_ids: jax.Array,
    pad_token_id: int = 0,
    compute_dtype: jnp.dtype = jnp.float32,
) -> jax.Array:
    """JIT-compiled validation step."""
    return compute_loss(
        model,
        input_ids=input_ids,
        doc_ids=doc_ids,
        position_ids=position_ids,
        pad_token_id=pad_token_id,
        compute_dtype=compute_dtype,
    )


def build_optimizer(
    model: ChessTransformer,
    total_steps: int,
    learning_rate: float = 2e-3,
    min_lr: float = 2e-5,
    warmup_ratio: float = 0.05,
    weight_decay: float = 0.05,
    grad_clip: float = 1.0,
) -> tuple[nnx.Optimizer, optax.Schedule]:
    """Create Optax AdamW optimizer with warmup cosine schedule and grad clipping."""
    warmup_steps = max(1, int(total_steps * warmup_ratio))
    decay_steps = max(warmup_steps + 1, total_steps)
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=0.0,
        peak_value=learning_rate,
        warmup_steps=warmup_steps,
        decay_steps=decay_steps,
        end_value=min_lr,
    )
    tx = optax.chain(
        optax.clip_by_global_norm(grad_clip),
        optax.adamw(learning_rate=schedule, weight_decay=weight_decay, b1=0.9, b2=0.95),
    )
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    return optimizer, schedule


def evaluate_split(
    model: ChessTransformer,
    val_packed: tuple[np.ndarray, np.ndarray, np.ndarray],
    batch_size: int,
    pad_token_id: int,
    compute_dtype: jnp.dtype,
) -> float:
    losses: list[float] = []
    for batch in batch_iterator(val_packed, batch_size=batch_size, rng=None, drop_last=True):
        loss = eval_step(
            model,
            jnp.asarray(batch["input_ids"]),
            jnp.asarray(batch["doc_ids"]),
            jnp.asarray(batch["position_ids"]),
            pad_token_id=pad_token_id,
            compute_dtype=compute_dtype,
        )
        losses.append(float(loss))
    return float(np.mean(losses)) if losses else float("nan")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train sub-1M JAX Chess Transformer")
    # Architecture (defaults = 968,128 params)
    parser.add_argument("--n_embd", type=int, default=128)
    parser.add_argument("--n_layer", type=int, default=6)
    parser.add_argument("--n_head", type=int, default=8)
    parser.add_argument("--n_kv_head", type=int, default=2)
    parser.add_argument("--n_inner", type=int, default=288)
    parser.add_argument("--n_ctx", type=int, default=512)
    # Data
    parser.add_argument("--dataset_name", type=str, default="dlouapre/lichess_2025-01_1M")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--val_samples", type=int, default=5_000)
    parser.add_argument("--min_plies", type=int, default=10)
    # Optimization
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--max_steps", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--learning_rate", type=float, default=2e-3)
    parser.add_argument("--min_lr", type=float, default=2e-5)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--grad_clip", type=float, default=1.0)
    parser.add_argument("--bf16", action="store_true", help="Use bfloat16 compute precision")
    parser.add_argument("--seed", type=int, default=42)
    # Logging & Checkpoints
    parser.add_argument("--log_every", type=int, default=100)
    parser.add_argument("--eval_every", type=int, default=1_000)
    parser.add_argument("--output_dir", type=str, default="./checkpoints/chess_1m_jax")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"JAX devices: {jax.devices()}")
    tokenizer = AlphaZeroChessTokenizer()
    tokenizer.save(out_dir)

    config = ChessConfig(
        vocab_size=tokenizer.vocab_size,
        n_embd=args.n_embd,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_kv_head=args.n_kv_head,
        n_inner=args.n_inner,
        n_ctx=args.n_ctx,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        unk_token_id=tokenizer.unk_token_id,
    )

    model = ChessTransformer(config, rngs=nnx.Rngs(args.seed))
    n_params = count_parameters(model)
    status = "WITHIN 1M BUDGET" if n_params <= 1_000_000 else "OVER 1M BUDGET!"
    print(f"Model parameters: {n_params:,} ({status})")

    print(f"Loading & packing dataset: {args.dataset_name} ...")
    train_packed, val_packed = load_packed_splits(
        tokenizer=tokenizer,
        dataset_name=args.dataset_name,
        seq_len=args.n_ctx,
        max_train_samples=args.max_train_samples,
        val_samples=args.val_samples,
        min_plies=args.min_plies,
    )
    steps_per_epoch = max(1, len(train_packed[0]) // args.batch_size)
    total_steps = args.max_steps if args.max_steps else steps_per_epoch * args.epochs
    print(
        f"Packed blocks -> train: {len(train_packed[0]):,}, val: {len(val_packed[0]):,} "
        f"| steps/epoch: {steps_per_epoch:,} | total_steps: {total_steps:,}"
    )

    compute_dtype = jnp.bfloat16 if args.bf16 else jnp.float32
    optimizer, schedule = build_optimizer(
        model,
        total_steps=total_steps,
        learning_rate=args.learning_rate,
        min_lr=args.min_lr,
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
    )

    rng = np.random.default_rng(args.seed)
    history: list[dict] = []
    best_val_loss = float("inf")
    global_step = 0
    t_start = time.perf_counter()
    running_losses: list[float] = []

    for epoch in range(1, args.epochs + 1):
        for batch in batch_iterator(train_packed, batch_size=args.batch_size, rng=rng, drop_last=True):
            loss = train_step(
                model,
                optimizer,
                jnp.asarray(batch["input_ids"]),
                jnp.asarray(batch["doc_ids"]),
                jnp.asarray(batch["position_ids"]),
                pad_token_id=tokenizer.pad_token_id,
                compute_dtype=compute_dtype,
            )
            global_step += 1
            running_losses.append(float(loss))

            if global_step % args.log_every == 0 or global_step == 1:
                elapsed = max(time.perf_counter() - t_start, 1e-6)
                avg_loss = float(np.mean(running_losses))
                running_losses.clear()
                tok_per_sec = (global_step * args.batch_size * args.n_ctx) / elapsed
                lr_now = float(schedule(global_step))
                print(
                    f"epoch {epoch} | step {global_step:>6d}/{total_steps} | "
                    f"train_loss {avg_loss:.4f} (per_move {2 * avg_loss:.4f}) | "
                    f"lr {lr_now:.2e} | {tok_per_sec:,.0f} tok/s"
                )
                history.append(
                    {
                        "step": global_step,
                        "epoch": epoch,
                        "train_loss": avg_loss,
                        "train_per_move_loss": 2.0 * avg_loss,
                        "lr": lr_now,
                        "tok_per_sec": tok_per_sec,
                    }
                )

            if global_step % args.eval_every == 0 or global_step == total_steps:
                val_loss = evaluate_split(
                    model, val_packed, args.batch_size, tokenizer.pad_token_id, compute_dtype
                )
                print(f"  [eval] step {global_step} | val_loss {val_loss:.4f} (per_move {2 * val_loss:.4f})")
                history.append(
                    {
                        "step": global_step,
                        "epoch": epoch,
                        "val_loss": val_loss,
                        "val_per_move_loss": 2.0 * val_loss,
                    }
                )
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    save_checkpoint(model, out_dir / "best")
                    tokenizer.save(out_dir / "best")
                (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

            if global_step >= total_steps:
                break
        if global_step >= total_steps:
            break

    save_checkpoint(model, out_dir / "final")
    tokenizer.save(out_dir / "final")
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    print(f"Done! Best val_loss={best_val_loss:.4f} saved to {out_dir / 'best'}")


if __name__ == "__main__":
    main()
