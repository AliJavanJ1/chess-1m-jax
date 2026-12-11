"""Fast KV-cached 2-token move generation with pure-geometry constrained decoding."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import chess
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from src.model import ChessTransformer, KVCache
from src.tokenizer import AlphaZeroChessTokenizer


@dataclass
class MovePrediction:
    """Structured prediction returned by `ChessMoveGenerator.predict_move`."""

    uci: str | None
    piece_from_token: str
    delta_token: str
    top_piece_from: list[tuple[str, float]]
    top_deltas: list[tuple[str, float]]
    is_legal: bool
    retries: int


@partial(jax.jit, static_argnames=("top_k",))
def constrained_sample_step(
    logits: jax.Array,
    valid_mask: jax.Array,
    rng_key: jax.Array,
    temperature: float = 0.0,
    top_k: int = 10,
) -> tuple[jax.Array, jax.Array]:
    """Apply a boolean grammar/geometry mask to logits and sample the next token ID.

    Args:
        logits: Unnormalized logits of shape `(vocab_size,)`.
        valid_mask: Boolean mask of shape `(vocab_size,)`; True = allowed token.
        rng_key: JAX PRNG key (`jax.random.key(...)`).
        temperature: Sampling temperature (`<= 1e-5` performs greedy argmax).
        top_k: Number of highest-logit tokens to sample from when stochastic.

    Returns:
        Tuple `(next_token_id, probs)`:
          - `next_token_id`: scalar int32 token ID.
          - `probs`: `(vocab_size,)` float32 probability vector over allowed tokens.
    """
    # TODO(Step 6): Implement JIT-compiled constrained masking + greedy/top-k sampling.
    #
    # Learning Guide reference: LEARNING_GUIDE.md -> Step 6 (Constrained Decoding & PRNG Keys)
    #
    # Walkthrough (~18-25 lines):
    #   1. Mask disallowed logits with `-1e9` (or `jnp.finfo(jnp.float32).min`):
    #        `masked_logits = jnp.where(valid_mask, logits.astype(jnp.float32), -1e9)`
    #   2. Compute masked probabilities for inspection/UI:
    #        `safe_temp = jnp.maximum(temperature, 1e-5)`
    #        `probs = jax.nn.softmax(masked_logits / safe_temp)`
    #        (Note: when `temperature <= 1e-5`, compute `probs = jax.nn.softmax(masked_logits)`
    #         so the UI still displays clean unscaled confidence scores.)
    #   3. Define two branches for `jax.lax.cond(temperature <= 1e-5, greedy_fn, sample_fn)`:
    #        - `greedy_fn(_)`: return `jnp.argmax(masked_logits).astype(jnp.int32)`
    #        - `sample_fn(_)`:
    #            * `k = min(top_k, masked_logits.shape[-1])`
    #            * `top_vals, top_idx = jax.lax.top_k(masked_logits, k)`
    #            * `choice = jax.random.categorical(rng_key, top_vals / safe_temp)`
    #            * return `top_idx[choice].astype(jnp.int32)`
    #   4. Return `(next_token_id, probs)`.
    #
    # Verify with: `pixi run test-step6`
    raise NotImplementedError(
        "TODO(Step 6): Implement constrained_sample_step in src/generate.py"
    )


@nnx.jit
def _forward_cached(
    model: ChessTransformer,
    input_ids: jax.Array,
    kv_caches: list[KVCache],
) -> tuple[jax.Array, list[KVCache]]:
    """JIT-compiled forward pass with static KV-Cache."""
    logits, new_caches = model(input_ids, kv_caches=kv_caches)
    assert new_caches is not None
    return logits, new_caches


class ChessMoveGenerator:
    """High-level move generator backed by `ChessTransformer` + `AlphaZeroChessTokenizer`."""

    def __init__(self, model: ChessTransformer, tokenizer: AlphaZeroChessTokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.all_mask = jnp.ones((tokenizer.vocab_size,), dtype=bool)
        self.piece_from_mask = jnp.asarray(tokenizer.piece_from_mask, dtype=bool)
        self.geometry_delta_mask = jnp.asarray(tokenizer.geometry_delta_mask, dtype=bool)

    def _top_k_readable(self, probs: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        top_idx = np.argsort(probs)[::-1][:k]
        return [(self.tokenizer.id_to_token(int(i)), float(probs[i])) for i in top_idx if probs[i] > 1e-4]

    def _legal_move_masks(self, board: chess.Board) -> tuple[jax.Array, dict[int, jax.Array]]:
        """Optional legal-move masks derived from `python-chess` (for interactive showcase mode)."""
        pf_mask = np.zeros((self.tokenizer.vocab_size,), dtype=bool)
        delta_by_pf: dict[int, np.ndarray] = {}
        for move in board.legal_moves:
            piece_obj = board.piece_at(move.from_square)
            piece = piece_obj.symbol().upper() if piece_obj else "P"
            from_sq = chess.square_name(move.from_square)
            to_sq = chess.square_name(move.to_square)
            promo = chess.piece_symbol(move.promotion).upper() if move.promotion else None
            pf_id, delta_id = self.tokenizer.encode_move_parts(piece, from_sq, to_sq, promo)
            pf_mask[pf_id] = True
            if pf_id not in delta_by_pf:
                delta_by_pf[pf_id] = np.zeros((self.tokenizer.vocab_size,), dtype=bool)
            delta_by_pf[pf_id][delta_id] = True
        return jnp.asarray(pf_mask), {k: jnp.asarray(v) for k, v in delta_by_pf.items()}

    def predict_move(
        self,
        board: chess.Board,
        temperature: float = 0.0,
        top_k: int = 10,
        use_geometry_mask: bool = True,
        use_legal_filter: bool = False,
        max_retries: int = 3,
        seed: int = 0,
    ) -> MovePrediction:
        """Predict the next 2-token chess move `(Piece@From, Delta)` for `board`."""
        turn = 0 if board.turn == chess.WHITE else 1
        token_ids = self.tokenizer.encode_board(board, add_bos=True)

        # Keep most recent complete moves within n_ctx - 2
        max_prompt = self.model.config.n_ctx - 2
        if len(token_ids) > max_prompt:
            # Preserve BOS + even number of move tokens so ply parity stays aligned
            tail_len = max_prompt - 1
            if tail_len % 2 != 0:
                tail_len -= 1
            token_ids = [self.tokenizer.bos_token_id] + token_ids[-tail_len:]

        # Prefill KV-Cache once with the board history
        caches = self.model.init_kv_caches(batch_size=1, max_len=self.model.config.n_ctx)
        prompt_arr = jnp.asarray([token_ids], dtype=jnp.int32)
        prefill_logits, caches_after_prompt = _forward_cached(self.model, prompt_arr, caches)
        pf_logits = prefill_logits[0, -1]  # (vocab_size,)

        legal_pf_mask = None
        legal_delta_by_pf: dict[int, jax.Array] = {}
        if use_legal_filter:
            legal_pf_mask, legal_delta_by_pf = self._legal_move_masks(board)

        rng_key = jax.random.key(seed)
        last_pred: MovePrediction | None = None

        attempts = 1 if (temperature <= 1e-5 or use_legal_filter) else max_retries
        for retry in range(attempts):
            rng_key, k1, k2 = jax.random.split(rng_key, 3)

            # Step 1: Sample Token 1 (Piece@From)
            if use_legal_filter and legal_pf_mask is not None:
                mask1 = legal_pf_mask
            elif use_geometry_mask:
                mask1 = self.piece_from_mask
            else:
                mask1 = self.all_mask

            pf_id_arr, pf_probs = constrained_sample_step(
                pf_logits, mask1, k1, temperature=temperature, top_k=top_k
            )
            pf_id = int(pf_id_arr)

            # Step 2: Single-token KV-cached decode for Token 2 (Delta)
            step2_logits, _ = _forward_cached(
                self.model, jnp.array([[pf_id]], dtype=jnp.int32), caches_after_prompt
            )
            delta_logits = step2_logits[0, -1]

            if use_legal_filter and pf_id in legal_delta_by_pf:
                mask2 = legal_delta_by_pf[pf_id]
            elif use_geometry_mask:
                mask2 = self.geometry_delta_mask[turn, pf_id]
                # Fallback if token 1 wasn't a Piece@From token (when mask1 disabled)
                mask2 = jnp.where(mask2.any(), mask2, self.all_mask)
            else:
                mask2 = self.all_mask

            delta_id_arr, delta_probs = constrained_sample_step(
                delta_logits, mask2, k2, temperature=temperature, top_k=top_k
            )
            delta_id = int(delta_id_arr)

            uci = self.tokenizer.decode_move(pf_id, delta_id, turn=turn)
            is_legal = False
            if uci is not None:
                try:
                    is_legal = chess.Move.from_uci(uci) in board.legal_moves
                except ValueError:
                    is_legal = False

            last_pred = MovePrediction(
                uci=uci,
                piece_from_token=self.tokenizer.id_to_token(pf_id),
                delta_token=self.tokenizer.id_to_token(delta_id),
                top_piece_from=self._top_k_readable(np.asarray(pf_probs)),
                top_deltas=self._top_k_readable(np.asarray(delta_probs)),
                is_legal=is_legal,
                retries=retry,
            )
            if is_legal:
                return last_pred

        assert last_pred is not None
        return last_pred
