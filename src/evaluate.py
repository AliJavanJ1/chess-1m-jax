"""Benchmarking script: legal-move accuracy and games vs. Stockfish."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path

import chess
import chess.engine
from tqdm import tqdm

from src.generate import ChessMoveGenerator
from src.model import count_parameters, load_checkpoint
from src.tokenizer import AlphaZeroChessTokenizer


def evaluate_legal_moves(
    generator: ChessMoveGenerator,
    n_positions: int = 500,
    temperature: float = 0.0,
    use_geometry_mask: bool = True,
    seed: int = 42,
) -> dict:
    """Measure legal-move accuracy on random mid-game positions (pure neural mode)."""
    rng = random.Random(seed)
    total = 0
    legal_first = 0
    legal_retry = 0

    for i in tqdm(range(n_positions), desc="Legal move eval"):
        board = chess.Board()
        for _ in range(rng.randint(5, 40)):
            if board.is_game_over():
                break
            board.push(rng.choice(list(board.legal_moves)))
        if board.is_game_over():
            continue

        total += 1
        pred = generator.predict_move(
            board,
            temperature=temperature,
            use_geometry_mask=use_geometry_mask,
            use_legal_filter=False,
            max_retries=3,
            seed=seed + i,
        )
        if pred.is_legal:
            if pred.retries == 0:
                legal_first += 1
            else:
                legal_retry += 1

    return {
        "n_positions": total,
        "legal_rate_first_try": legal_first / max(total, 1),
        "legal_rate_with_retry": (legal_first + legal_retry) / max(total, 1),
        "illegal_rate": 1.0 - (legal_first + legal_retry) / max(total, 1),
    }


def evaluate_vs_stockfish(
    generator: ChessMoveGenerator,
    stockfish_path: str | None = None,
    stockfish_level: int = 1,
    n_games: int = 50,
    temperature: float = 0.2,
    use_geometry_mask: bool = True,
    use_legal_filter: bool = False,
    seed: int = 42,
) -> dict:
    """Play alternating White/Black games against Stockfish and estimate Elo."""
    sf_bin = stockfish_path or shutil.which("stockfish")
    engine = None
    if sf_bin:
        engine = chess.engine.SimpleEngine.popen_uci(sf_bin)
        engine.configure({"Skill Level": stockfish_level})
    else:
        print("WARNING: Stockfish binary not found; playing against a random opponent.")

    rng = random.Random(seed)
    wins = losses = draws = 0
    illegal_forfeits = 0
    total_plies = 0
    sample_pgn_moves: list[str] = []

    try:
        for game_idx in tqdm(range(n_games), desc=f"Games vs Stockfish L{stockfish_level}"):
            board = chess.Board()
            model_is_white = game_idx % 2 == 0
            forfeited = False

            while not board.is_game_over() and len(board.move_stack) < 200:
                is_model_turn = (board.turn == chess.WHITE) == model_is_white
                if is_model_turn:
                    pred = generator.predict_move(
                        board,
                        temperature=temperature,
                        use_geometry_mask=use_geometry_mask,
                        use_legal_filter=use_legal_filter,
                        max_retries=3,
                        seed=seed + game_idx * 1000 + len(board.move_stack),
                    )
                    if not pred.is_legal or pred.uci is None:
                        forfeited = True
                        illegal_forfeits += 1
                        break
                    board.push(chess.Move.from_uci(pred.uci))
                else:
                    if engine is not None:
                        res = engine.play(board, chess.engine.Limit(time=0.05))
                        assert res.move is not None
                        board.push(res.move)
                    else:
                        board.push(rng.choice(list(board.legal_moves)))

            total_plies += len(board.move_stack)
            if forfeited:
                losses += 1
            else:
                outcome = board.outcome()
                if outcome is None or outcome.winner is None:
                    draws += 1
                elif (outcome.winner == chess.WHITE) == model_is_white:
                    wins += 1
                    if not sample_pgn_moves:
                        sample_pgn_moves = [m.uci() for m in board.move_stack]
                else:
                    losses += 1
    finally:
        if engine is not None:
            engine.quit()

    score_rate = (wins + 0.5 * draws) / max(n_games, 1)
    # Standard logistic Elo estimate relative to Stockfish Level 1 (~1350)
    sf_elo = 1350 if stockfish_level == 1 else 1200 + 100 * stockfish_level
    clamped = min(max(score_rate, 0.01), 0.99)
    est_elo = sf_elo - 400.0 * math.log10((1.0 / clamped) - 1.0)

    return {
        "n_games": n_games,
        "opponent": f"Stockfish Level {stockfish_level}" if engine else "Random",
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "illegal_forfeits": illegal_forfeits,
        "win_rate": wins / max(n_games, 1),
        "score_rate": score_rate,
        "avg_game_plies": total_plies / max(n_games, 1),
        "estimated_elo": round(est_elo, 1),
        "sample_win_uci": sample_pgn_moves,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate JAX Chess Transformer")
    parser.add_argument("--checkpoint", type=str, required=True, help="Local dir or HF repo ID")
    parser.add_argument("--mode", choices=["legal", "winrate", "both"], default="both")
    parser.add_argument("--n_positions", type=int, default=500)
    parser.add_argument("--n_games", type=int, default=50)
    parser.add_argument("--stockfish_path", type=str, default=None)
    parser.add_argument("--stockfish_level", type=int, default=1)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--no_geometry_mask", action="store_true")
    parser.add_argument("--use_legal_filter", action="store_true")
    parser.add_argument("--output_json", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_checkpoint(args.checkpoint)
    tokenizer = AlphaZeroChessTokenizer()
    generator = ChessMoveGenerator(model, tokenizer)

    report: dict = {
        "checkpoint": args.checkpoint,
        "parameters": count_parameters(model),
        "vocab_size": tokenizer.vocab_size,
        "use_geometry_mask": not args.no_geometry_mask,
        "temperature": args.temperature,
    }

    if args.mode in ("legal", "both"):
        report["legal_eval"] = evaluate_legal_moves(
            generator,
            n_positions=args.n_positions,
            temperature=args.temperature,
            use_geometry_mask=not args.no_geometry_mask,
        )
    if args.mode in ("winrate", "both"):
        report["stockfish_eval"] = evaluate_vs_stockfish(
            generator,
            stockfish_path=args.stockfish_path,
            stockfish_level=args.stockfish_level,
            n_games=args.n_games,
            temperature=max(args.temperature, 0.1) if args.n_games > 2 else args.temperature,
            use_geometry_mask=not args.no_geometry_mask,
            use_legal_filter=args.use_legal_filter,
        )

    print(json.dumps(report, indent=2))
    if args.output_json:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved evaluation report to {out}")


if __name__ == "__main__":
    main()
