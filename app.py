"""Interactive Gradio Chess Arena for the Sub-1M JAX/Flax NNX Transformer.

Deploy directly to Hugging Face Spaces (free CPU tier) by setting the
`MODEL_ID` environment variable to your Hugging Face Hub model repo
(e.g. `your-username/chess-1m-jax`), or run locally with a checkpoint path.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import chess
import chess.svg
import gradio as gr

from src.generate import ChessMoveGenerator, MovePrediction
from src.model import count_parameters, load_checkpoint
from src.tokenizer import AlphaZeroChessTokenizer

DEFAULT_MODEL_SOURCE = os.environ.get("MODEL_ID", "./checkpoints/chess_1m_jax/best")

_GENERATOR: ChessMoveGenerator | None = None
_MODEL_PARAMS: int = 0


def get_generator() -> tuple[ChessMoveGenerator, int]:
    global _GENERATOR, _MODEL_PARAMS
    if _GENERATOR is None:
        source = DEFAULT_MODEL_SOURCE
        if not Path(source).exists() and "/" not in source:
            raise FileNotFoundError(
                f"Model checkpoint not found at '{source}'. "
                "Train a model first or set the MODEL_ID env var to a Hugging Face repo ID."
            )
        model = load_checkpoint(source)
        tokenizer = AlphaZeroChessTokenizer()
        _GENERATOR = ChessMoveGenerator(model, tokenizer)
        _MODEL_PARAMS = count_parameters(model)
    return _GENERATOR, _MODEL_PARAMS


def _render_board(board: chess.Board, play_as_white: bool) -> str:
    last_move = board.peek() if board.move_stack else None
    check_sq = board.king(board.turn) if board.is_check() else None
    svg = chess.svg.board(
        board,
        lastmove=last_move,
        check=check_sq,
        orientation=chess.WHITE if play_as_white else chess.BLACK,
        size=440,
    )
    return f'<div style="display:flex;justify-content:center;">{svg}</div>'


def _legal_move_choices(board: chess.Board) -> list[str]:
    choices = []
    for mv in board.legal_moves:
        san = board.san(mv)
        choices.append(f"{mv.uci()} ({san})")
    return sorted(choices)


def _format_inspector(pred: MovePrediction | None, latency_ms: float | None) -> str:
    if pred is None:
        return "_Make a move to inspect the model's 2-token `[Piece@From] -> [Delta]` probabilities._"

    status = "Legal" if pred.is_legal else "Illegal attempt"
    lines = [
        f"### Last Model Prediction (`{pred.uci or 'N/A'}` — **{status}**)",
        f"- **Token 1 (`Piece@From`):** `{pred.piece_from_token}`",
        f"- **Token 2 (`Delta`):** `{pred.delta_token}`",
    ]
    if latency_ms is not None:
        lines.append(f"- **JAX Inference Latency:** `{latency_ms:.1f} ms`")

    lines.append("\n**Top-5 Token 1 Candidates (`Piece@From`):**")
    for tok, prob in pred.top_piece_from:
        lines.append(f"- `{tok}`: {prob:.1%}")

    lines.append("\n**Top-5 Token 2 Candidates (`Delta`):**")
    for tok, prob in pred.top_deltas:
        lines.append(f"- `{tok}`: {prob:.1%}")

    return "\n".join(lines)


def _format_history(board: chess.Board) -> str:
    if not board.move_stack:
        return "_Game hasn't started yet._"
    temp = chess.Board()
    sans = []
    for mv in board.move_stack:
        sans.append(temp.san(mv))
        temp.push(mv)
    pairs = []
    for i in range(0, len(sans), 2):
        w = sans[i]
        b = sans[i + 1] if i + 1 < len(sans) else ""
        pairs.append(f"{i // 2 + 1}. {w} {b}".strip())
    return "  ".join(pairs)


def _board_status(board: chess.Board) -> str:
    if board.is_checkmate():
        winner = "Black" if board.turn == chess.WHITE else "White"
        return f"Checkmate! **{winner} wins.**"
    if board.is_stalemate():
        return "Draw by stalemate."
    if board.is_insufficient_material():
        return "Draw by insufficient material."
    if board.can_claim_draw():
        return "Draw claimable (repetition / 50-move rule)."
    turn_str = "White" if board.turn == chess.WHITE else "Black"
    check_str = " (Check!)" if board.is_check() else ""
    return f"**{turn_str} to move**{check_str}"


def _run_model_turn(
    board: chess.Board,
    temperature: float,
    use_geometry_mask: bool,
    use_legal_filter: bool,
) -> tuple[MovePrediction | None, float | None, str]:
    if board.is_game_over():
        return None, None, _board_status(board)

    gen, _ = get_generator()
    t0 = time.perf_counter()
    pred = gen.predict_move(
        board,
        temperature=temperature,
        use_geometry_mask=use_geometry_mask,
        use_legal_filter=use_legal_filter,
        max_retries=3,
        seed=int(time.time() * 1000) % (2**31 - 1),
    )
    latency_ms = (time.perf_counter() - t0) * 1000.0

    if pred.is_legal and pred.uci is not None:
        board.push(chess.Move.from_uci(pred.uci))
        return pred, latency_ms, _board_status(board)

    return (
        pred,
        latency_ms,
        f"Model attempted illegal move `{pred.piece_from_token} -> {pred.delta_token}` "
        f"(`{pred.uci}`). Enable **Legal-Move Filter** to continue playing past slips.",
    )


def start_game(color: str, temperature: float, use_geometry_mask: bool, use_legal_filter: bool):
    board = chess.Board()
    play_as_white = color == "White"
    pred, latency_ms, status = None, None, _board_status(board)

    if not play_as_white:
        pred, latency_ms, status = _run_model_turn(
            board, temperature, use_geometry_mask, use_legal_filter
        )

    moves_uci = [m.uci() for m in board.move_stack]
    choices = _legal_move_choices(board)
    return (
        moves_uci,
        _render_board(board, play_as_white),
        status,
        gr.update(choices=choices, value=choices[0] if choices else None),
        _format_inspector(pred, latency_ms),
        _format_history(board),
    )


def play_human_move(
    selected_move: str,
    moves_uci: list[str],
    color: str,
    temperature: float,
    use_geometry_mask: bool,
    use_legal_filter: bool,
):
    board = chess.Board()
    for u in moves_uci:
        board.push(chess.Move.from_uci(u))

    play_as_white = color == "White"
    if not selected_move or board.is_game_over():
        choices = _legal_move_choices(board)
        return (
            moves_uci,
            _render_board(board, play_as_white),
            _board_status(board),
            gr.update(choices=choices, value=choices[0] if choices else None),
            _format_inspector(None, None),
            _format_history(board),
        )

    uci_str = selected_move.split()[0].strip()
    try:
        mv = chess.Move.from_uci(uci_str)
        if mv not in board.legal_moves:
            raise ValueError("Illegal move")
        board.push(mv)
    except ValueError:
        choices = _legal_move_choices(board)
        return (
            moves_uci,
            _render_board(board, play_as_white),
            f"Invalid move `{uci_str}`.",
            gr.update(choices=choices, value=choices[0] if choices else None),
            _format_inspector(None, None),
            _format_history(board),
        )

    pred, latency_ms, status = _run_model_turn(
        board, temperature, use_geometry_mask, use_legal_filter
    )
    updated_uci = [m.uci() for m in board.move_stack]
    choices = _legal_move_choices(board)
    return (
        updated_uci,
        _render_board(board, play_as_white),
        status,
        gr.update(choices=choices, value=choices[0] if choices else None),
        _format_inspector(pred, latency_ms),
        _format_history(board),
    )


def undo_turn(moves_uci: list[str], color: str):
    trimmed = moves_uci[:-2] if len(moves_uci) >= 2 else []
    board = chess.Board()
    for u in trimmed:
        board.push(chess.Move.from_uci(u))
    play_as_white = color == "White"
    choices = _legal_move_choices(board)
    return (
        trimmed,
        _render_board(board, play_as_white),
        _board_status(board),
        gr.update(choices=choices, value=choices[0] if choices else None),
        _format_inspector(None, None),
        _format_history(board),
    )


def build_demo() -> gr.Blocks:
    initial_board = chess.Board()
    initial_choices = _legal_move_choices(initial_board)

    with gr.Blocks(title="Sub-1M JAX Chess Transformer", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # Sub-1M Parameter JAX Chess Transformer
            Play against a **< 1M parameter** GQA + SwiGLU + RoPE Transformer built in **JAX / Flax NNX**
            using **Piece-Anchored AlphaZero Factorized Tokenization** (`[Piece@From] -> [Delta]`, 445 tokens).
            """
        )

        moves_state = gr.State([])

        with gr.Row():
            with gr.Column(scale=5):
                board_html = gr.HTML(_render_board(initial_board, play_as_white=True))
                status_md = gr.Markdown(_board_status(initial_board))
                with gr.Row():
                    move_dropdown = gr.Dropdown(
                        choices=initial_choices,
                        value=initial_choices[0],
                        label="Your Move (UCI / SAN)",
                        allow_custom_value=True,
                        scale=3,
                    )
                    play_btn = gr.Button("Play Move", variant="primary", scale=1)
                with gr.Row():
                    color_radio = gr.Radio(["White", "Black"], value="White", label="Play As")
                    new_game_btn = gr.Button("New Game")
                    undo_btn = gr.Button("Undo")

            with gr.Column(scale=4):
                gr.Markdown("### Decoding Controls")
                temp_slider = gr.Slider(0.0, 1.0, value=0.1, step=0.05, label="Temperature (0 = Greedy)")
                geom_checkbox = gr.Checkbox(
                    value=True,
                    label="Pure-Geometry Mask (piece movement rules only, no board state)",
                )
                legal_checkbox = gr.Checkbox(
                    value=False,
                    label="Legal-Move Filter (optional full-game showcase mode)",
                )
                inspector_md = gr.Markdown(_format_inspector(None, None))
                gr.Markdown("### Move History")
                history_md = gr.Markdown(_format_history(initial_board))

        outputs = [moves_state, board_html, status_md, move_dropdown, inspector_md, history_md]
        play_btn.click(
            play_human_move,
            inputs=[move_dropdown, moves_state, color_radio, temp_slider, geom_checkbox, legal_checkbox],
            outputs=outputs,
        )
        new_game_btn.click(
            start_game,
            inputs=[color_radio, temp_slider, geom_checkbox, legal_checkbox],
            outputs=outputs,
        )
        color_radio.change(
            start_game,
            inputs=[color_radio, temp_slider, geom_checkbox, legal_checkbox],
            outputs=outputs,
        )
        undo_btn.click(undo_turn, inputs=[moves_state, color_radio], outputs=outputs)

    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch()
