"""Piece-Anchored AlphaZero Factorized Tokenizer for Chess.

Every chess move is encoded as **strictly 2 tokens**:
  1. `Piece@From` (368 tokens): piece type (`P, N, B, R, Q, K`) bound to its origin
     square (`a1`..`h8`, with pawns restricted to ranks 2..7). Side-to-move is
     determined by ply parity (even ply = White, odd ply = Black).
  2. `Delta` (73 tokens): AlphaZero's 73-plane relative move vector:
     - 56 sliding rays: 8 compass directions x distances 1..7
       (covers Q/R/B/K, castling = E+2/W+2, pawn pushes/captures/en passant, and Q-promotions)
     - 8 knight jumps: (+-2, +-1) and (+-1, +-2)
     - 9 pawn underpromotions: file shift in {-1, 0, +1} x piece in {N, B, R}
       (rank advances 7->8 for White, 2->1 for Black)

Total vocabulary size: 4 specials + 368 Piece@From + 73 Deltas = **445 tokens**.

The tokenizer also precomputes a pure-geometry boolean mask of shape `(2, 445, 445)`
mapping `(turn_parity, piece_from_id)` to geometrically valid on-board delta tokens
without inspecting board occupancy.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import chess
import numpy as np

# Compass directions as (rank_delta, file_delta) where rank 0 = '1', file 0 = 'a'
SLIDE_DIRECTIONS: list[tuple[str, int, int]] = [
    ("N", 1, 0),
    ("NE", 1, 1),
    ("E", 0, 1),
    ("SE", -1, 1),
    ("S", -1, 0),
    ("SW", -1, -1),
    ("W", 0, -1),
    ("NW", 1, -1),
]

KNIGHT_DELTAS: list[tuple[str, int, int]] = [
    ("KN_NNE", 2, 1),
    ("KN_ENE", 1, 2),
    ("KN_ESE", -1, 2),
    ("KN_SSE", -2, 1),
    ("KN_SSW", -2, -1),
    ("KN_WSW", -1, -2),
    ("KN_WNW", 1, -2),
    ("KN_NNW", 2, -1),
]

UNDERPROMO_PIECES: list[str] = ["N", "B", "R"]
UNDERPROMO_FILE_DELTAS: list[tuple[str, int]] = [("L", -1), ("S", 0), ("R", 1)]

FILES = "abcdefgh"
RANKS = "12345678"

# Matches Lichess extended UCI tokens such as:
#   WPe2e4, BNg8f6(x), WKe1g1(o), WPe7e8=Q(+*), BPa2b1=N(x+)
EXTENDED_UCI_RE = re.compile(
    r"^[WB]([PNBRQK])([a-h][1-8])([a-h][1-8])(?:=([QRBN]))?"
)


def _sq_to_rf(sq: str) -> tuple[int, int]:
    """Convert algebraic square (e.g. 'e2') to 0-indexed (rank, file)."""
    return int(sq[1]) - 1, ord(sq[0]) - ord("a")


def _rf_to_sq(rank: int, file: int) -> str:
    """Convert 0-indexed (rank, file) to algebraic square."""
    return f"{FILES[file]}{RANKS[rank]}"


class AlphaZeroChessTokenizer:
    """Lossless, strictly 2-token-per-move tokenizer with pure-geometry decoding masks."""

    PAD_TOKEN = "[PAD]"
    BOS_TOKEN = "[BOS]"
    EOS_TOKEN = "[EOS]"
    UNK_TOKEN = "[UNK]"

    def __init__(self) -> None:
        self._tokens: list[str] = self._build_token_list()
        self._token_to_id: dict[str, int] = {t: i for i, t in enumerate(self._tokens)}
        self._id_to_token: dict[int, str] = {i: t for i, t in enumerate(self._tokens)}

        self.pad_token_id: int = self._token_to_id[self.PAD_TOKEN]
        self.bos_token_id: int = self._token_to_id[self.BOS_TOKEN]
        self.eos_token_id: int = self._token_to_id[self.EOS_TOKEN]
        self.unk_token_id: int = self._token_to_id[self.UNK_TOKEN]

        # Fast lookup tables for encoding/decoding deltas
        self._slide_lookup: dict[tuple[int, int], int] = {}
        for name, dr, df in SLIDE_DIRECTIONS:
            for dist in range(1, 8):
                self._slide_lookup[(dr * dist, df * dist)] = self._token_to_id[f"{name}+{dist}"]

        self._knight_lookup: dict[tuple[int, int], int] = {
            (dr, df): self._token_to_id[name] for name, dr, df in KNIGHT_DELTAS
        }

        self._underpromo_lookup: dict[tuple[int, str], int] = {
            (df, piece): self._token_to_id[f"UP_{fname}_{piece}"]
            for fname, df in UNDERPROMO_FILE_DELTAS
            for piece in UNDERPROMO_PIECES
        }

        self._delta_id_to_spec: dict[int, tuple[str, int, int, str | None]] = {}
        for name, dr, df in SLIDE_DIRECTIONS:
            for dist in range(1, 8):
                tid = self._token_to_id[f"{name}+{dist}"]
                self._delta_id_to_spec[tid] = ("slide", dr * dist, df * dist, None)
        for name, dr, df in KNIGHT_DELTAS:
            tid = self._token_to_id[name]
            self._delta_id_to_spec[tid] = ("knight", dr, df, None)
        for fname, df in UNDERPROMO_FILE_DELTAS:
            for piece in UNDERPROMO_PIECES:
                tid = self._token_to_id[f"UP_{fname}_{piece}"]
                self._delta_id_to_spec[tid] = ("underpromo", 0, df, piece.lower())

        # Precompute static pure-geometry masks for constrained decoding
        self.piece_from_mask: np.ndarray = self._build_piece_from_mask()
        self.geometry_delta_mask: np.ndarray = self._build_geometry_delta_mask()

    @staticmethod
    def _build_token_list() -> list[str]:
        tokens = [
            AlphaZeroChessTokenizer.PAD_TOKEN,
            AlphaZeroChessTokenizer.BOS_TOKEN,
            AlphaZeroChessTokenizer.EOS_TOKEN,
            AlphaZeroChessTokenizer.UNK_TOKEN,
        ]
        # 1. Piece@From tokens (368): pawns on ranks 2..7 (48) + N,B,R,Q,K on all 64 squares (320)
        for r in "234567":
            for f in FILES:
                tokens.append(f"P@{f}{r}")
        for piece in ("N", "B", "R", "Q", "K"):
            for r in RANKS:
                for f in FILES:
                    tokens.append(f"{piece}@{f}{r}")

        # 2. AlphaZero 73 delta tokens
        for name, _, _ in SLIDE_DIRECTIONS:
            for dist in range(1, 8):
                tokens.append(f"{name}+{dist}")
        for name, _, _ in KNIGHT_DELTAS:
            tokens.append(name)
        for fname, _ in UNDERPROMO_FILE_DELTAS:
            for piece in UNDERPROMO_PIECES:
                tokens.append(f"UP_{fname}_{piece}")

        assert len(tokens) == 445, f"Expected 445 tokens, got {len(tokens)}"
        return tokens

    @property
    def vocab_size(self) -> int:
        return len(self._tokens)

    def token_to_id(self, token: str) -> int:
        return self._token_to_id.get(token, self.unk_token_id)

    def id_to_token(self, token_id: int) -> str:
        return self._id_to_token.get(int(token_id), self.UNK_TOKEN)

    def encode_move_parts(
        self,
        piece: str,
        from_sq: str,
        to_sq: str,
        promotion: str | None = None,
    ) -> tuple[int, int]:
        """Encode a single move `(piece, from_sq, to_sq, promotion)` into `(piece_from_id, delta_id)`."""
        piece = piece.upper()
        pf_id = self._token_to_id.get(f"{piece}@{from_sq}")
        if pf_id is None:
            return self.unk_token_id, self.unk_token_id

        r1, f1 = _sq_to_rf(from_sq)
        r2, f2 = _sq_to_rf(to_sq)
        dr, df = r2 - r1, f2 - f1

        promo_upper = promotion.upper() if promotion else None
        if promo_upper in UNDERPROMO_PIECES:
            delta_id = self._underpromo_lookup.get((df, promo_upper), self.unk_token_id)
        elif (dr, df) in self._knight_lookup:
            delta_id = self._knight_lookup[(dr, df)]
        else:
            delta_id = self._slide_lookup.get((dr, df), self.unk_token_id)

        return pf_id, delta_id

    def encode_extended_uci_game(
        self,
        game_text: str,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        """Fast regex tokenization of a Lichess extended-UCI game string."""
        ids: list[int] = [self.bos_token_id] if add_bos else []
        for raw_move in game_text.strip().split():
            match = EXTENDED_UCI_RE.match(raw_move)
            if not match:
                continue
            piece, from_sq, to_sq, promo = match.groups()
            pf_id, delta_id = self.encode_move_parts(piece, from_sq, to_sq, promo)
            ids.append(pf_id)
            ids.append(delta_id)
        if add_eos:
            ids.append(self.eos_token_id)
        return ids

    def encode_board(self, board: chess.Board, add_bos: bool = True) -> list[int]:
        """Encode the move history of a `python-chess` Board."""
        ids: list[int] = [self.bos_token_id] if add_bos else []
        temp = chess.Board()
        for move in board.move_stack:
            piece_obj = temp.piece_at(move.from_square)
            piece = piece_obj.symbol().upper() if piece_obj else "P"
            from_sq = chess.square_name(move.from_square)
            to_sq = chess.square_name(move.to_square)
            promo = chess.piece_symbol(move.promotion).upper() if move.promotion else None
            pf_id, delta_id = self.encode_move_parts(piece, from_sq, to_sq, promo)
            ids.append(pf_id)
            ids.append(delta_id)
            temp.push(move)
        return ids

    def decode_move(self, pf_id: int, delta_id: int, turn: int) -> str | None:
        """Decode `(piece_from_id, delta_id)` into a UCI move string (e.g. 'e2e4', 'e7e8n').

        Args:
            pf_id: Token ID for `Piece@From`.
            delta_id: Token ID for `Delta`.
            turn: 0 for White, 1 for Black.
        """
        pf_tok = self.id_to_token(pf_id)
        if "@" not in pf_tok or delta_id not in self._delta_id_to_spec:
            return None

        piece, from_sq = pf_tok.split("@")
        r1, f1 = _sq_to_rf(from_sq)
        kind, dr, df, promo = self._delta_id_to_spec[delta_id]

        if kind == "underpromo":
            dr = 1 if turn == 0 else -1

        r2, f2 = r1 + dr, f1 + df
        if not (0 <= r2 < 8 and 0 <= f2 < 8):
            return None

        to_sq = _rf_to_sq(r2, f2)
        # Default pawn promotion to Queen when landing on back rank without underpromo
        if piece == "P" and promo is None and ((turn == 0 and r2 == 7) or (turn == 1 and r2 == 0)):
            promo = "q"

        return f"{from_sq}{to_sq}{promo or ''}"

    def decode_tokens(self, token_ids: Iterable[int]) -> list[str]:
        """Decode a full token sequence (ignoring specials) into a list of UCI moves."""
        specials = {self.pad_token_id, self.bos_token_id, self.eos_token_id, self.unk_token_id}
        clean = [int(t) for t in token_ids if int(t) not in specials]
        moves: list[str] = []
        for ply, idx in enumerate(range(0, len(clean) - 1, 2)):
            uci = self.decode_move(clean[idx], clean[idx + 1], turn=ply % 2)
            if uci is not None:
                moves.append(uci)
        return moves

    def _build_piece_from_mask(self) -> np.ndarray:
        """Boolean mask of shape `(vocab_size,)` selecting valid Token-1 (`Piece@From`) IDs."""
        mask = np.zeros(self.vocab_size, dtype=bool)
        for tid, tok in self._id_to_token.items():
            if "@" in tok:
                mask[tid] = True
        return mask

    def _build_geometry_delta_mask(self) -> np.ndarray:
        """Pure-geometry boolean mask of shape `(2, vocab_size, vocab_size)`.

        Entry `[turn, pf_id, delta_id]` is True iff `delta_id` is a geometrically valid
        on-board move for that piece type, origin square, and side to move (`turn` 0=W, 1=B).
        Does NOT inspect board occupancy or check status.
        """
        mask = np.zeros((2, self.vocab_size, self.vocab_size), dtype=bool)

        for tid, tok in self._id_to_token.items():
            if "@" not in tok:
                continue
            piece, sq = tok.split("@")
            r, f = _sq_to_rf(sq)

            for turn in (0, 1):
                if piece == "P":
                    forward = 1 if turn == 0 else -1
                    start_rank = 1 if turn == 0 else 6
                    promo_rank = 6 if turn == 0 else 1

                    # 1-step forward & diagonal captures
                    for df in (-1, 0, 1):
                        if 0 <= f + df < 8 and 0 <= r + forward < 8:
                            mask[turn, tid, self._slide_lookup[(forward, df)]] = True
                    # 2-step push from starting rank
                    if r == start_rank:
                        mask[turn, tid, self._slide_lookup[(2 * forward, 0)]] = True
                    # Underpromotions from 7th (White) or 2nd (Black) rank
                    if r == promo_rank:
                        for _, df in UNDERPROMO_FILE_DELTAS:
                            if 0 <= f + df < 8:
                                for up_piece in UNDERPROMO_PIECES:
                                    mask[turn, tid, self._underpromo_lookup[(df, up_piece)]] = True

                elif piece == "N":
                    for _, dr, df in KNIGHT_DELTAS:
                        if 0 <= r + dr < 8 and 0 <= f + df < 8:
                            mask[turn, tid, self._knight_lookup[(dr, df)]] = True

                elif piece in ("B", "R", "Q"):
                    for _, dr, df in SLIDE_DIRECTIONS:
                        is_diag = dr != 0 and df != 0
                        if piece == "B" and not is_diag:
                            continue
                        if piece == "R" and is_diag:
                            continue
                        for dist in range(1, 8):
                            if 0 <= r + dr * dist < 8 and 0 <= f + df * dist < 8:
                                mask[turn, tid, self._slide_lookup[(dr * dist, df * dist)]] = True

                elif piece == "K":
                    for _, dr, df in SLIDE_DIRECTIONS:
                        if 0 <= r + dr < 8 and 0 <= f + df < 8:
                            mask[turn, tid, self._slide_lookup[(dr, df)]] = True
                    # Castling geometry (e1 for White, e8 for Black)
                    if (turn == 0 and sq == "e1") or (turn == 1 and sq == "e8"):
                        mask[turn, tid, self._slide_lookup[(0, 2)]] = True
                        mask[turn, tid, self._slide_lookup[(0, -2)]] = True

        return mask

    def save(self, directory: str | Path) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "vocab.json").write_text(
            json.dumps(self._token_to_id, indent=2), encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: str | Path) -> AlphaZeroChessTokenizer:
        """Instantiate tokenizer and verify vocab matches saved `vocab.json`."""
        tok = cls()
        vocab_path = Path(directory) / "vocab.json"
        if vocab_path.exists():
            saved = json.loads(vocab_path.read_text(encoding="utf-8"))
            if saved != tok._token_to_id:
                raise ValueError("Saved vocab.json does not match AlphaZeroChessTokenizer layout.")
        return tok
