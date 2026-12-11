"""Model configuration and exact parameter budget calculation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class ChessConfig:
    """Configuration for the sub-1M parameter GQA + SwiGLU + RoPE Chess Transformer.

    Default hyperparameters yield **968,128** parameters (96.8% of the 1M budget)
    with tensor-core-friendly dimensions (`n_embd=128`, `head_dim=16`, `n_inner=288`).
    """

    vocab_size: int = 445
    n_embd: int = 128
    n_layer: int = 6
    n_head: int = 8
    n_kv_head: int = 2
    n_inner: int = 288
    n_ctx: int = 512
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    tie_weights: bool = True
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3

    def __post_init__(self) -> None:
        if self.n_embd % self.n_head != 0:
            raise ValueError(f"n_embd ({self.n_embd}) must be divisible by n_head ({self.n_head})")
        if self.n_head % self.n_kv_head != 0:
            raise ValueError(
                f"n_head ({self.n_head}) must be divisible by n_kv_head ({self.n_kv_head})"
            )
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head

    @property
    def kv_repeats(self) -> int:
        return self.n_head // self.n_kv_head

    def parameter_breakdown(self) -> dict[str, int]:
        """Exact analytical parameter count matching `ChessTransformer`."""
        d = self.n_embd
        v = self.vocab_size
        h_dim = self.head_dim
        kv_dim = self.n_kv_head * h_dim

        token_emb = v * d
        q_proj = d * d
        k_proj = d * kv_dim
        v_proj = d * kv_dim
        o_proj = d * d
        qk_norm = 2 * h_dim  # RMSNorm(head_dim) for Q and K
        layer_norms = 2 * d  # input_layernorm + post_attention_layernorm
        swiglu = 3 * d * self.n_inner  # gate_proj, up_proj, down_proj (bias=False)

        per_layer = q_proj + k_proj + v_proj + o_proj + qk_norm + layer_norms + swiglu
        all_layers = self.n_layer * per_layer
        final_norm = d
        lm_head = 0 if self.tie_weights else v * d
        total = token_emb + all_layers + final_norm + lm_head

        return {
            "token_embeddings": token_emb,
            "per_layer_attention": q_proj + k_proj + v_proj + o_proj + qk_norm,
            "per_layer_swiglu": swiglu,
            "per_layer_norms": layer_norms,
            "all_layers": all_layers,
            "final_norm": final_norm,
            "lm_head": lm_head,
            "total": total,
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> ChessConfig:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)
