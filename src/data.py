"""Dataset loading and sequence packing for Lichess chess games.

Implements sequence packing with document IDs so multiple short games share a
fixed `seq_len` context window with zero cross-game attention leakage and minimal
wasted padding compute.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Sequence

import numpy as np
from tqdm import tqdm

from src.tokenizer import AlphaZeroChessTokenizer


def pack_games_with_doc_ids(
    tokenized_games: Sequence[Sequence[int]],
    seq_len: int,
    pad_token_id: int = 0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack variable-length tokenized games into fixed-length training blocks.

    Each returned row has length `seq_len` and contains one or more games laid
    end-to-end (each game already starts with `[BOS]` and ends with `[EOS]`).
    Alongside `input_ids`, we track:
      - `doc_ids`: integer ID (0, 1, 2, ...) identifying which game each token
        belongs to inside its row (use `-1` for `[PAD]` tokens). The attention
        layer uses `doc_ids[:, :, None] == doc_ids[:, None, :]` to prevent tokens
        from attending to previous games in the same packed sequence.
      - `position_ids`: per-game local position counter resetting to `0` at the
        start of every game inside a packed row, so RoPE always sees move 0 of a
        new game at position 0 (use `0` for `[PAD]` tokens).

    Args:
        tokenized_games: Sequence of token-ID lists (each `[BOS, ..., EOS]`).
        seq_len: Target fixed length of each packed row.
        pad_token_id: Token ID used to pad the final partial row (if any).

    Returns:
        Tuple of int32 NumPy arrays `(input_ids, doc_ids, position_ids)`, each of
        shape `(num_blocks, seq_len)`.

    Edge cases to handle:
      - Empty `tokenized_games`: return three empty `(0, seq_len)` int32 arrays.
      - A game longer than `seq_len`: truncate it to `game[:seq_len]`.
      - If appending the next game would exceed `seq_len`, flush/pad the current
        row first and start a fresh row (with `doc_id = 0`) for that game, so
        games are never split mid-move across rows.
    """
    # TODO(Step 4): Implement sequence packing with `doc_ids` and per-game `position_ids`.
    #
    # Learning Guide reference: LEARNING_GUIDE.md -> Step 4 (Sequence Packing & Document Masking)
    #
    # Walkthrough of what to build (~25-35 lines of pure Python / NumPy):
    #   1. If `not tokenized_games`, return three `np.empty((0, seq_len), dtype=np.int32)` arrays.
    #   2. Maintain lists of finished blocks (`all_inputs`, `all_docs`, `all_pos`) plus the
    #      current row buffers (`cur_inputs`, `cur_docs`, `cur_pos`) and `cur_doc_id = 0`.
    #   3. For each `game` in `tokenized_games`:
    #        - Skip empty games; truncate `game = list(game[:seq_len])`.
    #        - If `cur_inputs` is non-empty and `len(cur_inputs) + len(game) > seq_len`:
    #            pad `cur_inputs` with `pad_token_id`, `cur_docs` with `-1`, `cur_pos` with `0`
    #            up to `seq_len`, append them to `all_*`, and reset buffers + `cur_doc_id = 0`.
    #        - Append `game` to `cur_inputs`, `[cur_doc_id] * len(game)` to `cur_docs`,
    #          and `range(len(game))` to `cur_pos`; increment `cur_doc_id`.
    #   4. After the loop, if `cur_inputs` is non-empty, pad and flush the last row.
    #   5. Return `(np.asarray(all_inputs, np.int32), np.asarray(all_docs, np.int32),
    #      np.asarray(all_pos, np.int32))`.
    #
    # Verify with: `pixi run test-step4`
    raise NotImplementedError("TODO(Step 4): Implement pack_games_with_doc_ids in src/data.py")


def load_packed_splits(
    tokenizer: AlphaZeroChessTokenizer,
    dataset_name: str = "dlouapre/lichess_2025-01_1M",
    seq_len: int = 512,
    max_train_samples: int | None = None,
    val_samples: int = 5_000,
    min_plies: int = 10,
) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Download, filter, tokenize, and pack train/validation splits from Hugging Face Hub."""
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split="train")
    total = len(ds)
    n_train = min(max_train_samples, total - val_samples) if max_train_samples else total - val_samples
    n_val = min(val_samples, total - n_train)

    def _tokenize_range(start: int, end: int, desc: str) -> list[list[int]]:
        games: list[list[int]] = []
        min_tokens = 2 * min_plies + 2  # BOS + 2 tokens/ply + EOS
        for idx in tqdm(range(start, end), desc=desc, leave=False):
            ids = tokenizer.encode_extended_uci_game(ds[idx]["text"], add_bos=True, add_eos=True)
            if len(ids) >= min_tokens:
                games.append(ids)
        return games

    train_games = _tokenize_range(0, n_train, "Tokenizing train")
    val_games = _tokenize_range(n_train, n_train + n_val, "Tokenizing val")

    train_packed = pack_games_with_doc_ids(train_games, seq_len=seq_len, pad_token_id=tokenizer.pad_token_id)
    val_packed = pack_games_with_doc_ids(val_games, seq_len=seq_len, pad_token_id=tokenizer.pad_token_id)
    return train_packed, val_packed


def batch_iterator(
    packed: tuple[np.ndarray, np.ndarray, np.ndarray],
    batch_size: int,
    rng: np.random.Generator | None = None,
    drop_last: bool = True,
) -> Iterator[dict[str, np.ndarray]]:
    """Yield shuffled fixed-shape batches `(input_ids, doc_ids, position_ids)` for JIT."""
    input_ids, doc_ids, position_ids = packed
    n = len(input_ids)
    indices = np.arange(n)
    if rng is not None:
        rng.shuffle(indices)

    limit = (n // batch_size) * batch_size if drop_last else n
    for start in range(0, limit, batch_size):
        batch_idx = indices[start : start + batch_size]
        yield {
            "input_ids": input_ids[batch_idx],
            "doc_ids": doc_ids[batch_idx],
            "position_ids": position_ids[batch_idx],
        }
