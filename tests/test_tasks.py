"""Step-by-step verification tests for the 6 JAX implementation tasks.

Run each step individually as you work through LEARNING_GUIDE.md:
    pixi run test-step1   # RMSNorm + RoPE
    pixi run test-step2   # Grouped-Query Attention + Static KV-Cache + Doc Masking
    pixi run test-step3   # SwiGLU + TransformerBlock + Full Model Param Count
    pixi run test-step4   # Sequence Packing with doc_ids & position_ids
    pixi run test-step5   # JIT Training Step + Masked Cross-Entropy + Optax
    pixi run test-step6   # JIT Constrained Sampling + PRNG Keys + Move Generation
"""

from __future__ import annotations

import chess
import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from src.config import ChessConfig
from src.data import pack_games_with_doc_ids
from src.generate import ChessMoveGenerator, constrained_sample_step
from src.model import (
    ChessTransformer,
    GroupedQueryAttention,
    KVCache,
    RMSNorm,
    SwiGLU,
    TransformerBlock,
    apply_rope,
    count_parameters,
)
from src.tokenizer import AlphaZeroChessTokenizer
from src.train import build_optimizer, compute_loss, train_step


def _tiny_config() -> ChessConfig:
    return ChessConfig(
        vocab_size=445,
        n_embd=32,
        n_layer=2,
        n_head=4,
        n_kv_head=2,
        n_inner=64,
        n_ctx=32,
    )


# ---------------------------------------------------------------------------
# Step 1: RMSNorm & RoPE
# ---------------------------------------------------------------------------


def test_step1_rmsnorm_values_and_dtype():
    norm = RMSNorm(dim=8, eps=1e-6)
    x = jnp.array([[3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=jnp.float32)
    y = norm(x)
    assert y.shape == x.shape
    assert y.dtype == x.dtype
    # RMS of [3, 4, 0*6] = sqrt(25/8); mean(y^2) should be ~1.0
    np.testing.assert_allclose(float(jnp.mean(y**2)), 1.0, atol=1e-4)

    # Mixed precision: bfloat16 input must return bfloat16 without NaNs
    x_bf16 = x.astype(jnp.bfloat16)
    y_bf16 = norm(x_bf16)
    assert y_bf16.dtype == jnp.bfloat16
    assert jnp.isfinite(y_bf16).all()


def test_step1_rope_norm_preservation_and_relative_offset():
    key = jax.random.key(0)
    q = jax.random.normal(key, (2, 6, 4, 8), dtype=jnp.float32)
    k = jax.random.normal(jax.random.key(1), (2, 6, 2, 8), dtype=jnp.float32)
    pos = jnp.broadcast_to(jnp.arange(6, dtype=jnp.int32)[None, :], (2, 6))

    q_rot, k_rot = apply_rope(q, k, pos)
    assert q_rot.shape == q.shape and q_rot.dtype == q.dtype
    assert k_rot.shape == k.shape and k_rot.dtype == k.dtype

    # RoPE is an orthogonal rotation -> preserves L2 norm of every head vector
    np.testing.assert_allclose(
        np.linalg.norm(np.asarray(q_rot), axis=-1),
        np.linalg.norm(np.asarray(q), axis=-1),
        atol=1e-5,
    )
    # Position 0 must be the identity rotation (cos(0)=1, sin(0)=0)
    np.testing.assert_allclose(np.asarray(q_rot[:, 0]), np.asarray(q[:, 0]), atol=1e-5)

    # Relative shift property: dot(RoPE(q, p+d), RoPE(k, p)) depends only on d
    q1 = q[:1, :1, :1, :]
    k1 = k[:1, :1, :1, :]
    qa, ka = apply_rope(q1, k1, jnp.array([[5]]))
    qb, kb = apply_rope(q1, k1, jnp.array([[2]]))
    # dot(R_5 q, R_2 k) == dot(R_3 q, R_0 k)
    qc, _ = apply_rope(q1, k1, jnp.array([[3]]))
    _, kc = apply_rope(q1, k1, jnp.array([[0]]))
    np.testing.assert_allclose(
        float(jnp.sum(qa * kb)), float(jnp.sum(qc * kc)), atol=1e-5
    )


# ---------------------------------------------------------------------------
# Step 2: Grouped-Query Attention + Static KV-Cache + Document Masking
# ---------------------------------------------------------------------------


def test_step2_gqa_causal_and_doc_masking():
    cfg = _tiny_config()
    attn = GroupedQueryAttention(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(2), (1, 6, cfg.n_embd))
    pos = jnp.array([[0, 1, 2, 0, 1, 2]], dtype=jnp.int32)
    doc_ids = jnp.array([[0, 0, 0, 1, 1, 1]], dtype=jnp.int32)

    out1, cache1 = attn(x, pos, doc_ids=doc_ids, kv_cache=None)
    assert out1.shape == x.shape
    assert cache1 is None

    # Mutating Game 0 (tokens 0..2) MUST NOT change Game 1's attention output (tokens 3..5)
    x_perturbed = x.at[:, :3, :].set(x[:, :3, :] + 10.0)
    out2, _ = attn(x_perturbed, pos, doc_ids=doc_ids, kv_cache=None)
    np.testing.assert_allclose(np.asarray(out1[:, 3:, :]), np.asarray(out2[:, 3:, :]), atol=1e-5)


def test_step2_gqa_kv_cache_matches_uncached():
    cfg = _tiny_config()
    attn = GroupedQueryAttention(cfg, rngs=nnx.Rngs(1))
    x = jax.random.normal(jax.random.key(3), (1, 6, cfg.n_embd))
    pos = jnp.arange(6, dtype=jnp.int32)[None, :]

    full_out, _ = attn(x, pos, doc_ids=None, kv_cache=None)

    # Prefill first 4 tokens, then decode tokens 4 and 5 one-by-one using static KV-Cache
    cache = KVCache(
        k=jnp.zeros((1, cfg.n_ctx, cfg.n_kv_head, cfg.head_dim)),
        v=jnp.zeros((1, cfg.n_ctx, cfg.n_kv_head, cfg.head_dim)),
        pos=jnp.array(0, dtype=jnp.int32),
    )
    prefill_out, cache = attn(x[:, :4, :], pos[:, :4], kv_cache=cache)
    assert int(cache.pos) == 4
    step4_out, cache = attn(x[:, 4:5, :], pos[:, 4:5], kv_cache=cache)
    assert int(cache.pos) == 5
    step5_out, cache = attn(x[:, 5:6, :], pos[:, 5:6], kv_cache=cache)
    assert int(cache.pos) == 6

    cached_out = jnp.concatenate([prefill_out, step4_out, step5_out], axis=1)
    np.testing.assert_allclose(np.asarray(cached_out), np.asarray(full_out), atol=1e-5)


# ---------------------------------------------------------------------------
# Step 3: SwiGLU + TransformerBlock + Full Sub-1M Model Parity
# ---------------------------------------------------------------------------


def test_step3_swiglu_block_and_full_model():
    cfg = _tiny_config()
    mlp = SwiGLU(cfg, rngs=nnx.Rngs(0))
    x = jax.random.normal(jax.random.key(4), (2, 5, cfg.n_embd))
    assert mlp(x).shape == x.shape

    block = TransformerBlock(cfg, rngs=nnx.Rngs(1))
    pos = jnp.broadcast_to(jnp.arange(5, dtype=jnp.int32)[None, :], (2, 5))
    bx, bcache = block(x, pos)
    assert bx.shape == x.shape and bcache is None

    # Full default sub-1M model matches analytical ChessConfig breakdown exactly
    full_cfg = ChessConfig()
    full_model = ChessTransformer(full_cfg, rngs=nnx.Rngs(0))
    n_params = count_parameters(full_model)
    assert n_params == full_cfg.parameter_breakdown()["total"]
    assert n_params < 1_000_000

    # End-to-end cached vs uncached logits parity on tiny model
    model = ChessTransformer(cfg, rngs=nnx.Rngs(2))
    ids = jnp.array([[1, 10, 400, 20, 410, 30]], dtype=jnp.int32)
    logits_full, _ = model(ids)
    caches = model.init_kv_caches(batch_size=1, max_len=cfg.n_ctx)
    l_pre, caches = model(ids[:, :4], kv_caches=caches)
    l_4, caches = model(ids[:, 4:5], kv_caches=caches)
    l_5, _ = model(ids[:, 5:6], kv_caches=caches)
    logits_cached = jnp.concatenate([l_pre, l_4, l_5], axis=1)
    np.testing.assert_allclose(np.asarray(logits_cached), np.asarray(logits_full), atol=1e-4)


# ---------------------------------------------------------------------------
# Step 4: Sequence Packing with doc_ids & position_ids
# ---------------------------------------------------------------------------


def test_step4_pack_games_with_doc_ids():
    games = [
        [1, 10, 20, 2],  # len 4
        [1, 30, 40, 2],  # len 4 -> fits in same row of len 8!
        [1, 50, 60, 70, 80, 2],  # len 6 -> starts row 2, padded with 2 PADs
    ]
    inp, doc, pos = pack_games_with_doc_ids(games, seq_len=8, pad_token_id=0)
    assert inp.shape == (2, 8)
    assert doc.shape == (2, 8)
    assert pos.shape == (2, 8)
    assert inp.dtype == np.int32 and doc.dtype == np.int32 and pos.dtype == np.int32

    np.testing.assert_array_equal(inp[0], [1, 10, 20, 2, 1, 30, 40, 2])
    np.testing.assert_array_equal(doc[0], [0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(pos[0], [0, 1, 2, 3, 0, 1, 2, 3])

    np.testing.assert_array_equal(inp[1], [1, 50, 60, 70, 80, 2, 0, 0])
    np.testing.assert_array_equal(doc[1], [0, 0, 0, 0, 0, 0, -1, -1])
    np.testing.assert_array_equal(pos[1], [0, 1, 2, 3, 4, 5, 0, 0])

    # Empty input & overlong game truncation
    e_inp, e_doc, e_pos = pack_games_with_doc_ids([], seq_len=8)
    assert e_inp.shape == (0, 8) and e_doc.shape == (0, 8) and e_pos.shape == (0, 8)
    t_inp, t_doc, t_pos = pack_games_with_doc_ids([[1, 2, 3, 4, 5, 6]], seq_len=4)
    np.testing.assert_array_equal(t_inp[0], [1, 2, 3, 4])
    np.testing.assert_array_equal(t_pos[0], [0, 1, 2, 3])


# ---------------------------------------------------------------------------
# Step 5: JIT Training Step + Masked Cross-Entropy + Optax
# ---------------------------------------------------------------------------


def test_step5_loss_and_jit_train_step():
    cfg = _tiny_config()
    model = ChessTransformer(cfg, rngs=nnx.Rngs(0))
    optimizer, _ = build_optimizer(model, total_steps=20, learning_rate=5e-3)

    # Packed batch with 2 games + padding
    input_ids = jnp.array(
        [
            [1, 10, 400, 2, 1, 20, 410, 2, 0, 0],
            [1, 15, 405, 25, 415, 2, 0, 0, 0, 0],
        ],
        dtype=jnp.int32,
    )
    doc_ids = jnp.array(
        [
            [0, 0, 0, 0, 1, 1, 1, 1, -1, -1],
            [0, 0, 0, 0, 0, 0, -1, -1, -1, -1],
        ],
        dtype=jnp.int32,
    )
    pos_ids = jnp.array(
        [
            [0, 1, 2, 3, 0, 1, 2, 3, 0, 0],
            [0, 1, 2, 3, 4, 5, 0, 0, 0, 0],
        ],
        dtype=jnp.int32,
    )

    # Loss should start near ln(vocab_size) ~= 6.1 and drop sharply over 15 steps
    initial_loss = float(compute_loss(model, input_ids, doc_ids, pos_ids, pad_token_id=0))
    assert np.isfinite(initial_loss) and 4.0 < initial_loss < 8.0

    last_loss = initial_loss
    for _ in range(15):
        last_loss = float(train_step(model, optimizer, input_ids, doc_ids, pos_ids, pad_token_id=0))

    assert np.isfinite(last_loss)
    assert last_loss < initial_loss * 0.7, (
        f"Expected training loss to drop noticeably, got {initial_loss:.3f} -> {last_loss:.3f}"
    )


# ---------------------------------------------------------------------------
# Step 6: JIT Constrained Sampling + PRNG Keys + End-to-End Move Generation
# ---------------------------------------------------------------------------


def test_step6_constrained_sampling_and_move_generator():
    logits = jnp.array([10.0, 2.0, 5.0, 1.0, 9.0], dtype=jnp.float32)
    mask = jnp.array([False, True, True, False, False], dtype=bool)

    # Greedy must select index 2 (highest among ALLOWED indices {1, 2}, NOT 0 or 4)
    tok_id, probs = constrained_sample_step(logits, mask, jax.random.key(0), temperature=0.0, top_k=3)
    assert int(tok_id) == 2
    assert float(probs[0]) < 1e-6 and float(probs[4]) < 1e-6
    np.testing.assert_allclose(float(probs[1] + probs[2]), 1.0, atol=1e-5)

    # Stochastic sampling must NEVER pick a masked-out token across 20 keys
    for seed in range(20):
        sampled, _ = constrained_sample_step(
            logits, mask, jax.random.key(seed), temperature=0.8, top_k=2
        )
        assert int(sampled) in (1, 2)

    # End-to-end 2-token move generation with pure-geometry mask
    cfg = _tiny_config()
    model = ChessTransformer(cfg, rngs=nnx.Rngs(0))
    tok = AlphaZeroChessTokenizer()
    gen = ChessMoveGenerator(model, tok)
    pred = gen.predict_move(chess.Board(), temperature=0.0, use_geometry_mask=True)
    assert pred.uci is not None and len(pred.uci) in (4, 5)
    assert "@" in pred.piece_from_token
