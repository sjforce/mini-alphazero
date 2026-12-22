"""Verification tests for Mini-AlphaZero M×N Chess."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from src.arena import MatchRecord, fit_elo_ratings
from src.env import EMPTY, KING, PAWN, PRESETS, QUEEN, ROOK, ChessEnv
from src.mcts import MCTSConfig, mcts_search_single
from src.net import AlphaZeroNet
from src.plot import main as plot_main
from src.train import main as train_main


def test_presets_opening_moves() -> None:
    expected = {
        "gardner-5x5": 7,    # 5 pawns + 2 knight moves
        "mini-6x6": 10,      # 6 pawns + 4 knight moves
        "classic-8x8": 20,   # 16 pawn pushes + 4 knight moves
    }
    for name in PRESETS:
        env = ChessEnv.from_preset(name)
        moves = env.legal_moves()
        assert len(moves) > 0, f"{name} should have legal opening moves"
        if name in expected:
            assert len(moves) == expected[name], f"{name}: expected {expected[name]}, got {len(moves)}"
        assert env.terminal_outcome() is None


def test_canonical_roundtrip_both_colors() -> None:
    env = ChessEnv.from_preset("mini-6x6")
    # White turn
    for fsq, tsq in env.legal_moves():
        a = env.move_to_canonical_action(fsq, tsq)
        assert env.canonical_action_to_move(a) == (fsq, tsq)

    # Play one move -> Black turn
    env.step_move(*env.legal_moves()[0])
    assert env.turn == -1
    for fsq, tsq in env.legal_moves():
        a = env.move_to_canonical_action(fsq, tsq)
        assert env.canonical_action_to_move(a) == (fsq, tsq)


def test_checkmate_and_stalemate() -> None:
    # 6x6 back-rank checkmate: Black King at (0,0), White Queen at (1,1) protected by White King at (2,1)
    board = [EMPTY] * 36
    board[0] = -KING
    board[7] = QUEEN
    board[13] = KING
    env = ChessEnv(rows=6, cols=6, board=board, turn=-1)
    assert env.is_in_check(-1)
    assert env.terminal_outcome() == -1.0

    # Stalemate: Black King at (0,0), White Queen at (2,1), White King at (2,2) -> Black not in check, no moves
    board2 = [EMPTY] * 36
    board2[0] = -KING
    board2[13] = QUEEN
    board2[14] = KING
    env2 = ChessEnv(rows=6, cols=6, board=board2, turn=-1)
    assert not env2.is_in_check(-1)
    assert env2.terminal_outcome() == 0.0


def test_net_is_board_size_agnostic() -> None:
    """One single AlphaZeroNet instance must run on 5×5, 6×6, 8×8, 10×8, and 10×10."""
    net = AlphaZeroNet(channels=32, num_blocks=2, policy_dim=16)
    net.eval()

    for preset_name in PRESETS:
        env = ChessEnv.from_preset(preset_name)
        x = torch.from_numpy(env.encode_canonical()[None, ...])
        with torch.no_grad():
            logits, val = net(x)
        assert logits.shape == (1, env.action_size)
        assert val.shape == (1,)
        assert -1.0 <= float(val[0]) <= 1.0


def test_mcts_finds_mate_in_1() -> None:
    """MCTS should reliably find a mate-in-1 even with an untrained network."""
    # 6x6: Black King at a6 (sq 0), White King at c5 (sq 8), White Rook at b1 (sq 31) -> Rb6# (31 -> 1)
    board = [EMPTY] * 36
    board[0] = -KING
    board[12] = KING   # a4 (protects b5/a5? Let's put White King at c6=2? No, c5=8!)
    board[12] = EMPTY
    board[13] = KING   # b4
    board[31] = ROOK   # b1 -> wait, a6 is sq 0, b6 is sq 1, a5 is sq 6, b5 is sq 7
    # Put Black King at a6 (0), White King at b4 (13) -> actually put White King at a4 (12) + Queen at c5 (8) -> Qb5# or Qa5#
    board = [EMPTY] * 36
    board[0] = -KING   # a6
    board[13] = KING   # b4
    board[14] = QUEEN  # c4 -> Qb5# (14 -> 7) is mate! (a6 attacked by Qb5, a5 attacked by Qb5 & Kb4, b6 attacked by Qb5)
    env = ChessEnv(rows=6, cols=6, board=board, turn=1)

    # Verify Qb5 (14 -> 7) is indeed checkmate
    check_env = env.clone()
    check_env.step_move(14, 7)
    assert check_env.terminal_outcome() == -1.0

    torch.manual_seed(0)
    net = AlphaZeroNet(channels=16, num_blocks=1, policy_dim=8)
    cfg = MCTSConfig(num_sims=64, c_puct=1.5)
    chosen, _, _, _ = mcts_search_single(env, net, torch.device("cpu"), cfg, add_noise=False)
    fsq, tsq = env.canonical_action_to_move(chosen)

    after = env.clone()
    after.step_move(fsq, tsq)
    assert after.terminal_outcome() == -1.0, f"Expected mate-in-1, got {env.move_to_uci(fsq, tsq)}"


def test_elo_solver_monotonic() -> None:
    records = [
        MatchRecord("Greedy", "Random", wins_a=18, draws=1, wins_b=1),
        MatchRecord("AB-d1", "Greedy", wins_a=16, draws=2, wins_b=2),
        MatchRecord("AB-d2", "AB-d1", wins_a=15, draws=3, wins_b=2),
    ]
    elos = fit_elo_ratings(records, anchor_name="Random", anchor_elo=0.0)
    assert elos["Random"] == 0.0
    assert elos["Random"] < elos["Greedy"] < elos["AB-d1"] < elos["AB-d2"]


def test_end_to_end_pure_and_warmstart_smoke(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"

    # 1. Pure AlphaZero tiny 2-iter smoke test
    train_main([
        "--preset", "mini-6x6",
        "--run-name", "pure_smoke",
        "--runs-dir", str(runs_dir),
        "--device", "cpu",
        "--blocks", "2",
        "--channels", "32",
        "--iters", "2",
        "--games-per-iter", "6",
        "--num-parallel", "6",
        "--sims", "12",
        "--eval-every", "2",
        "--eval-games", "4",
        "--eval-sims", "8",
        "--anchor-games", "4",
        "--max-ab-depth", "1",
    ])

    # 2. Warm-start AlphaZero tiny 2-iter smoke test
    train_main([
        "--preset", "mini-6x6",
        "--run-name", "warm_smoke",
        "--runs-dir", str(runs_dir),
        "--device", "cpu",
        "--blocks", "2",
        "--channels", "32",
        "--warmstart",
        "--warmstart-games", "8",
        "--warmstart-depth", "1",
        "--warmstart-epochs", "2",
        "--iters", "2",
        "--games-per-iter", "6",
        "--num-parallel", "6",
        "--sims", "12",
        "--eval-every", "2",
        "--eval-games", "4",
        "--eval-sims", "8",
        "--anchor-games", "4",
        "--max-ab-depth", "1",
    ])

    # 3. Plot comparison + opening policy heatmap
    out_png = tmp_path / "elo_comparison.png"
    heat_png = tmp_path / "opening_policy.png"
    plot_main([
        "--runs", str(runs_dir / "pure_smoke"), str(runs_dir / "warm_smoke"),
        "--out", str(out_png),
        "--heatmap-ckpt", str(runs_dir / "warm_smoke" / "checkpoints" / "latest.pt"),
        "--heatmap-out", str(heat_png),
    ])

    assert out_png.exists() and out_png.stat().st_size > 1000
    assert heat_png.exists() and heat_png.stat().st_size > 1000

    # 4. Verify --resume continues seamlessly from iter 2 -> iter 3 preserving metrics & buffer
    pure_dir = runs_dir / "pure_smoke"
    assert (pure_dir / "resume_state.pt").exists()
    train_main([
        "--preset", "mini-6x6",
        "--run-name", "pure_smoke",
        "--runs-dir", str(runs_dir),
        "--device", "cpu",
        "--resume",
        "--iters", "3",
        "--games-per-iter", "4",
        "--num-parallel", "4",
        "--sims", "8",
        "--fast-sims", "4",
        "--full-prob", "0.5",
        "--eval-every", "1",
        "--eval-games", "4",
        "--eval-sims", "8",
        "--max-ab-depth", "1",
    ])
    lines = [l for l in (pure_dir / "metrics.jsonl").read_text().splitlines() if l.strip()]
    iters_logged = [int(__import__("json").loads(l)["iter"]) for l in lines]
    assert iters_logged == [0, 1, 2, 3], f"Expected continuous iters [0,1,2,3], got {iters_logged}"


def test_cpp_python_parity() -> None:
    """Verify _mini_az_cpp matches Python ChessEnv identically across all 5 presets."""
    import _mini_az_cpp

    rng = np.random.default_rng(123)
    for preset_name in PRESETS:
        py_env = ChessEnv.from_preset(preset_name)
        cpp_env = _mini_az_cpp.FastEnv.from_preset(preset_name)

        for _ in range(25):
            py_legal = sorted(py_env.legal_canonical_actions())
            cpp_legal = sorted(cpp_env.legal_canonical_actions())
            assert py_legal == cpp_legal, f"Legal move mismatch on {preset_name} at ply {py_env.ply}"

            py_enc = py_env.encode_canonical()
            cpp_enc = cpp_env.encode_canonical()
            assert np.allclose(py_enc, cpp_enc), f"Encoding mismatch on {preset_name} at ply {py_env.ply}"

            py_term = py_env.terminal_outcome()
            cpp_term = cpp_env.terminal_status()
            if py_term is None:
                assert cpp_term == 2
            else:
                assert cpp_term == int(py_term)
                break

            chosen = int(py_legal[int(rng.integers(0, len(py_legal)))])
            py_env.step_canonical_action(chosen)
            cpp_env.step_canonical(chosen)


def test_function_preserving_expansion(tmp_path: Path) -> None:
    """Expanding a 4x64 checkpoint to 6x96 or 8x128 must preserve exact outputs at step 0."""
    torch.manual_seed(0)
    small = AlphaZeroNet(channels=64, num_blocks=4, policy_dim=32)
    # Run one dummy train pass so BatchNorm running stats are non-trivial
    small.train()
    dummy_6x6 = torch.randn(8, 19, 6, 6)
    small(dummy_6x6)
    small.eval()

    ckpt = tmp_path / "small_4x64.pt"
    small.save_checkpoint(ckpt)

    for (blocks, ch) in ((6, 96), (8, 128)):
        big, _ = AlphaZeroNet.load_expanded_checkpoint(ckpt, target_channels=ch, target_blocks=blocks)
        big.eval()
        for preset_name in ("mini-6x6", "classic-8x8", "grand-10x10"):
            env = ChessEnv.from_preset(preset_name)
            x = torch.from_numpy(env.encode_canonical()[None, ...])
            with torch.no_grad():
                l1, v1 = small(x)
                l2, v2 = big(x)
            assert torch.allclose(l1, l2, atol=1e-4), f"Policy mismatch on {preset_name} for {blocks}x{ch}"
            assert torch.allclose(v1, v2, atol=1e-4), f"Value mismatch on {preset_name} for {blocks}x{ch}"
