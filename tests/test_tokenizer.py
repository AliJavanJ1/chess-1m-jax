"""Unit tests for AlphaZeroChessTokenizer and ChessConfig (pass out of the box)."""

from __future__ import annotations

import random

import chess

from src.config import ChessConfig
from src.tokenizer import AlphaZeroChessTokenizer


def test_vocab_size_and_specials():
    tok = AlphaZeroChessTokenizer()
    assert tok.vocab_size == 445
    assert tok.pad_token_id == 0
    assert tok.bos_token_id == 1
    assert tok.eos_token_id == 2
    assert tok.unk_token_id == 3
    assert int(tok.piece_from_mask.sum()) == 368


def test_config_strictly_under_1m():
    cfg = ChessConfig()
    breakdown = cfg.parameter_breakdown()
    assert breakdown["total"] == 968_128
    assert breakdown["total"] < 1_000_000


def test_roundtrip_extended_uci_and_special_moves():
    tok = AlphaZeroChessTokenizer()
    # Extended-UCI sequence including castling, captures, queen & knight underpromotions
    valid_seq = "WPe2e4 BPe7e5 WNg1f3 BNb8c6 WKe1g1(o) BKe8c8(O) WPe7e8=Q(+) BPa2b1=N(x+*)"
    ids = tok.encode_extended_uci_game(valid_seq, add_bos=True, add_eos=True)
    # 8 moves * 2 tokens + BOS + EOS = 18 tokens
    assert len(ids) == 18
    assert tok.unk_token_id not in ids
    decoded = tok.decode_tokens(ids)
    assert decoded == ["e2e4", "e7e5", "g1f3", "b8c6", "e1g1", "e8c8", "e7e8q", "a2b1n"]


def test_geometry_mask_allows_all_legal_moves_in_random_games():
    """Verify every legal move across 50 random games (incl. en passant, castling, promos)
    round-trips losslessly and is permitted by the pure-geometry mask."""
    tok = AlphaZeroChessTokenizer()
    rng = random.Random(123)

    for _ in range(50):
        board = chess.Board()
        for _ in range(80):
            if board.is_game_over():
                break
            turn = 0 if board.turn == chess.WHITE else 1
            for mv in board.legal_moves:
                piece = board.piece_at(mv.from_square).symbol().upper()
                from_sq = chess.square_name(mv.from_square)
                to_sq = chess.square_name(mv.to_square)
                promo = chess.piece_symbol(mv.promotion).upper() if mv.promotion else None
                pf_id, delta_id = tok.encode_move_parts(piece, from_sq, to_sq, promo)
                assert pf_id != tok.unk_token_id
                assert delta_id != tok.unk_token_id
                assert tok.piece_from_mask[pf_id], f"Piece@From masked out for {mv}"
                assert tok.geometry_delta_mask[turn, pf_id, delta_id], (
                    f"Geometry mask rejected legal move {mv} ({tok.id_to_token(pf_id)} -> "
                    f"{tok.id_to_token(delta_id)}) on turn={turn}"
                )
                assert tok.decode_move(pf_id, delta_id, turn=turn) == mv.uci()
            board.push(rng.choice(list(board.legal_moves)))


def test_geometry_mask_blocks_impossible_geometry():
    tok = AlphaZeroChessTokenizer()
    # White Knight on g1 cannot slide N+2 and can only jump to e2, f3, h3 (3 valid deltas)
    ng1 = tok.token_to_id("N@g1")
    n_plus_2 = tok.token_to_id("N+2")
    assert not tok.geometry_delta_mask[0, ng1, n_plus_2]
    assert int(tok.geometry_delta_mask[0, ng1].sum()) == 3

    # White Rook on a1 can only slide N+1..7 and E+1..7 (14 valid deltas, zero diagonals)
    ra1 = tok.token_to_id("R@a1")
    ne1 = tok.token_to_id("NE+1")
    assert not tok.geometry_delta_mask[0, ra1, ne1]
    assert int(tok.geometry_delta_mask[0, ra1].sum()) == 14
