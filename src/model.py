"""Sub-1M parameter Chess Transformer implemented in JAX + Flax NNX.

Architecture highlights:
  - RoPE (Rotary Positional Embeddings) with explicit `position_ids`
  - RMSNorm (pre-norm) + QK-Norm (OLMo-2 style attention stabilization)
  - Grouped-Query Attention (GQA) with static-shape KV-Cache for fast XLA decoding
  - SwiGLU bias-free feed-forward blocks
  - Weight tying between token embeddings and LM head via `nnx.Embed.attend`
"""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from safetensors.numpy import load_file, save_file

from src.config import ChessConfig


class KVCache(NamedTuple):
    """Fixed-shape KV-Cache PyTree for a single Transformer layer.

    Keeping `k` and `v` at static shape `(batch, max_len, n_kv_head, head_dim)`
    prevents XLA recompilation during autoregressive decoding.
    """

    k: jax.Array  # (B, max_len, n_kv_head, head_dim)
    v: jax.Array  # (B, max_len, n_kv_head, head_dim)
    pos: jax.Array  # scalar int32: next write index into the cache


class RMSNorm(nnx.Module):
    """Root Mean Square Layer Normalization (Llama style)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        self.eps = eps
        self.weight = nnx.Param(jnp.ones((dim,), dtype=jnp.float32))

    def __call__(self, x: jax.Array) -> jax.Array:
        """Normalize `x` over its last axis in float32, cast back, and scale by `self.weight`.

        Formula:
            rms = rsqrt(mean(x_f32^2, axis=-1, keepdims=True) + eps)
            out = (x_f32 * rms).astype(x.dtype) * self.weight.value.astype(x.dtype)
        """
        # TODO(Step 1a): Implement RMSNorm forward pass.
        #
        # Learning Guide reference: LEARNING_GUIDE.md -> Step 1 (RMSNorm & RoPE)
        #
        # Key JAX details:
        #   - Upcast `x` to `jnp.float32` before squaring/averaging for numerical stability
        #     under `bfloat16` mixed precision.
        #   - Use `jax.lax.rsqrt(...)` (or `1.0 / jnp.sqrt(...)`).
        #   - Access Flax NNX parameters via `self.weight.value` (or `self.weight[...]`).
        #   - Cast the output back to `x.dtype` before returning.
        #
        # Verify with: `pixi run test-step1`
        raise NotImplementedError("TODO(Step 1a): Implement RMSNorm.__call__ in src/model.py")


def apply_rope(
    q: jax.Array,
    k: jax.Array,
    position_ids: jax.Array,
    theta: float = 10_000.0,
) -> tuple[jax.Array, jax.Array]:
    """Apply Rotary Positional Embeddings (RoPE) to query and key tensors.

    Args:
        q: Query tensor of shape `(B, S, n_head, head_dim)`.
        k: Key tensor of shape `(B, S, n_kv_head, head_dim)`.
        position_ids: Integer positions of shape `(B, S)`.
        theta: Base frequency (default 10,000.0).

    Returns:
        Tuple `(q_rot, k_rot)` with the exact same shapes and dtypes as `(q, k)`.
    """
    # TODO(Step 1b): Implement Rotary Positional Embeddings (RoPE).
    #
    # Learning Guide reference: LEARNING_GUIDE.md -> Step 1 (RMSNorm & RoPE)
    #
    # Walkthrough (~10-15 lines):
    #   1. Extract `head_dim = q.shape[-1]`.
    #   2. Compute inverse frequencies in float32:
    #        `inv_freq = 1.0 / (theta ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / head_dim))`
    #   3. Compute angles for every `(batch, seq_pos, freq)` with `jnp.einsum`:
    #        `freqs = jnp.einsum("bs,d->bsd", position_ids.astype(jnp.float32), inv_freq)`
    #   4. Duplicate frequencies across both halves (`emb = jnp.concatenate([freqs, freqs], axis=-1)`)
    #      and compute `cos = jnp.cos(emb)[:, :, None, :]`, `sin = jnp.sin(emb)[:, :, None, :]`
    #      so they broadcast across the head dimension `(B, S, 1, head_dim)`.
    #   5. Define `rotate_half(x)` splitting the last axis in half and returning `concat([-x2, x1])`.
    #   6. Rotate `q` and `k` in float32 (or original dtype), cast back to `q.dtype`/`k.dtype`,
    #      and return `(q_rot, k_rot)`.
    #
    # Verify with: `pixi run test-step1`
    raise NotImplementedError("TODO(Step 1b): Implement apply_rope in src/model.py")


class GroupedQueryAttention(nnx.Module):
    """Grouped-Query Attention with QK-Norm, RoPE, document masking, and static KV-Cache."""

    def __init__(self, config: ChessConfig, *, rngs: nnx.Rngs) -> None:
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.head_dim = config.head_dim
        self.kv_repeats = config.kv_repeats
        self.rope_theta = config.rope_theta

        init = nnx.initializers.normal(stddev=0.02)
        self.q_proj = nnx.Linear(
            config.n_embd, config.n_embd, use_bias=False, kernel_init=init, rngs=rngs
        )
        self.k_proj = nnx.Linear(
            config.n_embd,
            config.n_kv_head * config.head_dim,
            use_bias=False,
            kernel_init=init,
            rngs=rngs,
        )
        self.v_proj = nnx.Linear(
            config.n_embd,
            config.n_kv_head * config.head_dim,
            use_bias=False,
            kernel_init=init,
            rngs=rngs,
        )
        self.o_proj = nnx.Linear(
            config.n_embd, config.n_embd, use_bias=False, kernel_init=init, rngs=rngs
        )

        self.q_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(config.head_dim, eps=config.rms_norm_eps)

    def __call__(
        self,
        x: jax.Array,
        position_ids: jax.Array,
        doc_ids: jax.Array | None = None,
        kv_cache: KVCache | None = None,
    ) -> tuple[jax.Array, KVCache | None]:
        """Run GQA forward pass.

        Args:
            x: Input hidden states of shape `(B, S, n_embd)`.
            position_ids: Position indices of shape `(B, S)`.
            doc_ids: Optional packed-game document IDs of shape `(B, S)` where
                `-1` marks padding tokens. Used when `kv_cache is None`.
            kv_cache: Optional `KVCache(k, v, pos)` for cached prefill / decoding.

        Returns:
            Tuple `(attn_out, updated_kv_cache)` where `attn_out` has shape
            `(B, S, n_embd)` and `updated_kv_cache` is `None` iff `kv_cache is None`.
        """
        # TODO(Step 2): Implement GQA with QK-Norm, RoPE, static KV-Cache, and masking.
        #
        # Learning Guide reference: LEARNING_GUIDE.md -> Step 2 (GQA & Static KV-Cache)
        #
        # Walkthrough (~30-40 lines):
        #   1. Project and reshape:
        #        q -> (B, S, n_head, head_dim)
        #        k -> (B, S, n_kv_head, head_dim)
        #        v -> (B, S, n_kv_head, head_dim)
        #   2. Apply QK-Norm (`self.q_norm(q)`, `self.k_norm(k)`) BEFORE RoPE.
        #   3. Apply RoPE: `q, k = apply_rope(q, k, position_ids, theta=self.rope_theta)`.
        #   4. Handle KV-Cache vs. training/uncached path:
        #        - If `kv_cache is not None`:
        #            Write `k` and `v` into `kv_cache.k` and `kv_cache.v` at index
        #            `(0, kv_cache.pos, 0, 0)` using `jax.lax.dynamic_update_slice`
        #            (ensure dtype matches cache dtype).
        #            `new_cache = KVCache(k=k_full, v=v_full, pos=kv_cache.pos + S)`
        #            Build causal mask of shape `(1, 1, S, max_len)`:
        #              `q_pos = kv_cache.pos + jnp.arange(S)[:, None]`
        #              `k_pos = jnp.arange(max_len)[None, :]`
        #              `mask = (k_pos <= q_pos)[None, None, :, :]`
        #            Use `k_attn, v_attn = k_full, v_full`.
        #        - Else (`kv_cache is None`):
        #            `new_cache = None`
        #            `k_attn, v_attn = k, v`
        #            Start with lower-triangular causal mask `(1, 1, S, S)`.
        #            If `doc_ids is not None`:
        #              Combine with same-document mask:
        #              `(doc_ids[:, :, None] == doc_ids[:, None, :]) & (doc_ids[:, None, :] >= 0)`
        #              reshaped to `(B, 1, S, S)`.
        #   5. Expand KV heads for GQA:
        #        `k_exp = jnp.repeat(k_attn, self.kv_repeats, axis=2)`
        #        `v_exp = jnp.repeat(v_attn, self.kv_repeats, axis=2)`
        #   6. Scaled dot-product attention in float32 for stability:
        #        `scale = 1.0 / jnp.sqrt(jnp.array(self.head_dim, dtype=jnp.float32))`
        #        `scores = jnp.einsum("bqhd,bkhd->bhqk", q.astype(jnp.float32), k_exp.astype(jnp.float32)) * scale`
        #        `scores = jnp.where(mask, scores, jnp.finfo(jnp.float32).min)`
        #        `weights = jax.nn.softmax(scores, axis=-1)`
        #        (Note: if a padded query row has all-False mask, zero it out via `jnp.where(mask.any(axis=-1, keepdims=True), weights, 0.0)`.)
        #        `out = jnp.einsum("bhqk,bkhd->bqhd", weights, v_exp.astype(jnp.float32)).astype(x.dtype)`
        #   7. Reshape `out` to `(B, S, n_embd)` and return `(self.o_proj(out), new_cache)`.
        #
        # Verify with: `pixi run test-step2`
        raise NotImplementedError(
            "TODO(Step 2): Implement GroupedQueryAttention.__call__ in src/model.py"
        )


class SwiGLU(nnx.Module):
    """Bias-free SwiGLU Feed-Forward Network."""

    def __init__(self, config: ChessConfig, *, rngs: nnx.Rngs) -> None:
        init = nnx.initializers.normal(stddev=0.02)
        self.gate_proj = nnx.Linear(
            config.n_embd, config.n_inner, use_bias=False, kernel_init=init, rngs=rngs
        )
        self.up_proj = nnx.Linear(
            config.n_embd, config.n_inner, use_bias=False, kernel_init=init, rngs=rngs
        )
        self.down_proj = nnx.Linear(
            config.n_inner, config.n_embd, use_bias=False, kernel_init=init, rngs=rngs
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        """Compute `down_proj(silu(gate_proj(x)) * up_proj(x))`."""
        # TODO(Step 3a): Implement SwiGLU feed-forward pass (1 line!).
        #
        # Learning Guide reference: LEARNING_GUIDE.md -> Step 3 (SwiGLU & TransformerBlock)
        # Hint: Use `jax.nn.silu` for the SiLU / Swish activation.
        #
        # Verify with: `pixi run test-step3`
        raise NotImplementedError("TODO(Step 3a): Implement SwiGLU.__call__ in src/model.py")


class TransformerBlock(nnx.Module):
    """Pre-Norm Transformer block combining GQA and SwiGLU."""

    def __init__(self, config: ChessConfig, *, rngs: nnx.Rngs) -> None:
        self.input_layernorm = RMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.self_attn = GroupedQueryAttention(config, rngs=rngs)
        self.post_attention_layernorm = RMSNorm(config.n_embd, eps=config.rms_norm_eps)
        self.mlp = SwiGLU(config, rngs=rngs)

    def __call__(
        self,
        x: jax.Array,
        position_ids: jax.Array,
        doc_ids: jax.Array | None = None,
        kv_cache: KVCache | None = None,
    ) -> tuple[jax.Array, KVCache | None]:
        """Apply pre-norm attention residual followed by pre-norm SwiGLU residual."""
        # TODO(Step 3b): Implement Pre-Norm TransformerBlock forward pass (~4 lines).
        #
        # Learning Guide reference: LEARNING_GUIDE.md -> Step 3 (SwiGLU & TransformerBlock)
        #
        # Steps:
        #   1. `attn_out, new_cache = self.self_attn(self.input_layernorm(x), position_ids, doc_ids=doc_ids, kv_cache=kv_cache)`
        #   2. `x = x + attn_out`
        #   3. `x = x + self.mlp(self.post_attention_layernorm(x))`
        #   4. Return `(x, new_cache)`
        #
        # Verify with: `pixi run test-step3`
        raise NotImplementedError(
            "TODO(Step 3b): Implement TransformerBlock.__call__ in src/model.py"
        )


class ChessTransformer(nnx.Module):
    """Causal Language Model for chess move prediction in JAX / Flax NNX."""

    def __init__(self, config: ChessConfig, *, rngs: nnx.Rngs) -> None:
        self.config = config
        init = nnx.initializers.normal(stddev=0.02)

        self.embed_tokens = nnx.Embed(
            num_embeddings=config.vocab_size,
            features=config.n_embd,
            embedding_init=init,
            rngs=rngs,
        )
        list_cls = getattr(nnx, "List", list)
        self.layers = list_cls(
            [TransformerBlock(config, rngs=rngs) for _ in range(config.n_layer)]
        )
        self.norm = RMSNorm(config.n_embd, eps=config.rms_norm_eps)

        if not config.tie_weights:
            self.lm_head: nnx.Linear | None = nnx.Linear(
                config.n_embd, config.vocab_size, use_bias=False, kernel_init=init, rngs=rngs
            )
        else:
            self.lm_head = None

    def init_kv_caches(
        self,
        batch_size: int = 1,
        max_len: int | None = None,
        dtype: jnp.dtype = jnp.float32,
    ) -> list[KVCache]:
        """Allocate zeroed static-shape KV-Caches for all layers."""
        length = max_len or self.config.n_ctx
        shape = (batch_size, length, self.config.n_kv_head, self.config.head_dim)
        return [
            KVCache(
                k=jnp.zeros(shape, dtype=dtype),
                v=jnp.zeros(shape, dtype=dtype),
                pos=jnp.array(0, dtype=jnp.int32),
            )
            for _ in range(self.config.n_layer)
        ]

    def __call__(
        self,
        input_ids: jax.Array,
        position_ids: jax.Array | None = None,
        doc_ids: jax.Array | None = None,
        kv_caches: list[KVCache] | None = None,
        compute_dtype: jnp.dtype | None = None,
    ) -> tuple[jax.Array, list[KVCache] | None]:
        """Forward pass returning `(logits, updated_kv_caches)`.

        Args:
            input_ids: Token IDs of shape `(B, S)`.
            position_ids: Optional position indices `(B, S)`. Auto-inferred from
                `kv_caches[0].pos` (or `0..S-1`) if omitted.
            doc_ids: Optional packed-game document IDs `(B, S)`.
            kv_caches: Optional list of `n_layer` `KVCache` objects.
            compute_dtype: Optional activation dtype (e.g. `jnp.bfloat16` for training).
        """
        batch_size, seq_len = input_ids.shape
        if position_ids is None:
            offset = kv_caches[0].pos if kv_caches is not None else 0
            position_ids = (offset + jnp.arange(seq_len, dtype=jnp.int32))[None, :]
            position_ids = jnp.broadcast_to(position_ids, (batch_size, seq_len))

        x = self.embed_tokens(input_ids)
        if compute_dtype is not None:
            x = x.astype(compute_dtype)

        new_caches: list[KVCache] | None = [] if kv_caches is not None else None
        for idx, layer in enumerate(self.layers):
            layer_cache = kv_caches[idx] if kv_caches is not None else None
            x, updated_cache = layer(x, position_ids, doc_ids=doc_ids, kv_cache=layer_cache)
            if new_caches is not None and updated_cache is not None:
                new_caches.append(updated_cache)

        x = self.norm(x)
        if self.lm_head is not None:
            logits = self.lm_head(x)
        else:
            # Weight-tied output projection: x @ embed_tokens.embedding.T
            logits = self.embed_tokens.attend(x.astype(self.embed_tokens.embedding.value.dtype))

        return logits.astype(jnp.float32), new_caches


def count_parameters(model: ChessTransformer) -> int:
    """Count total trainable parameters in a Flax NNX model."""
    params = nnx.state(model, nnx.Param)
    return int(sum(int(x.size) for x in jax.tree.leaves(params)))


def _flatten_state(state_dict: dict, prefix: str = "") -> dict[str, np.ndarray]:
    flat: dict[str, np.ndarray] = {}
    for k, v in state_dict.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            flat.update(_flatten_state(v, key))
        else:
            flat[key] = np.asarray(v)
    return flat


def _unflatten_into_state(template: dict, flat: dict[str, np.ndarray], prefix: str = "") -> dict:
    out: dict = {}
    for k, v in template.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict):
            out[k] = _unflatten_into_state(v, flat, key)
        else:
            out[k] = jnp.asarray(flat[key])
    return out


def save_checkpoint(model: ChessTransformer, directory: str | Path) -> None:
    """Save model weights (`model.safetensors`) and `config.json`."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    model.config.save(directory / "config.json")
    raw_state = nnx.state(model, nnx.Param).to_pure_dict()
    flat = _flatten_state(raw_state)
    save_file(flat, str(directory / "model.safetensors"))


def load_checkpoint(directory_or_repo: str | Path) -> ChessTransformer:
    """Load `ChessTransformer` from a local directory or Hugging Face Hub repo ID."""
    path = Path(directory_or_repo)
    if path.exists():
        config_path = path / "config.json"
        weights_path = path / "model.safetensors"
    else:
        from huggingface_hub import hf_hub_download

        repo_id = str(directory_or_repo)
        config_path = Path(hf_hub_download(repo_id=repo_id, filename="config.json"))
        weights_path = Path(hf_hub_download(repo_id=repo_id, filename="model.safetensors"))

    config = ChessConfig.load(config_path)
    model = ChessTransformer(config, rngs=nnx.Rngs(0))
    flat = load_file(str(weights_path))

    template_state = nnx.state(model, nnx.Param)
    pure_loaded = _unflatten_into_state(template_state.to_pure_dict(), flat)
    template_state.replace_by_pure_dict(pure_loaded)
    nnx.update(model, template_state)
    return model
