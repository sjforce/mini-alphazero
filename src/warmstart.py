"""Optional --warmstart module (AlphaGo-style supervised pre-training).

Generates teacher games from an Alpha-Beta baseline (with randomized 2-ply
openings for diversity) and pre-trains the AlphaZeroNet before handing off to
pure MCTS self-play RL.
"""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from .baselines import AlphaBetaBot
from .env import ChessEnv
from .mcts import TrainingSample

try:
    import _mini_az_cpp  # type: ignore[import-not-found]
except ImportError:
    _mini_az_cpp = None


def generate_warmstart_samples(
    preset_name: str,
    num_games: int = 200,
    teacher_depth: int = 2,
    opening_plies: int = 2,
    seed: int = 7,
) -> Tuple[List[TrainingSample], dict]:
    """Play `num_games` teacher games using AlphaBetaBot and return TrainingSamples."""
    if _mini_az_cpp is not None:
        states_arr, actions_list, probs_list, vals_arr, st = _mini_az_cpp.generate_warmstart_cpp(
            preset_name, int(num_games), int(teacher_depth), int(opening_plies), int(seed)
        )
        samples = [
            TrainingSample(
                state=states_arr[i],
                actions=actions_list[i],
                probs=probs_list[i],
                value=float(vals_arr[i]),
            )
            for i in range(len(actions_list))
        ]
        stats = {
            "games": int(st["games"]),
            "samples": int(st["samples"]),
            "white_wins": int(st["white_wins"]),
            "black_wins": int(st["black_wins"]),
            "draws": int(st["draws"]),
            "avg_plies": round(float(st["avg_plies"]), 1),
        }
        return samples, stats

    rng = np.random.default_rng(seed)
    teacher = AlphaBetaBot(depth=teacher_depth, noise_cp=10, name=f"Teacher-d{teacher_depth}")
    samples: List[TrainingSample] = []
    white_wins = 0
    black_wins = 0
    draws = 0
    total_plies = 0

    for _ in range(num_games):
        env = ChessEnv.from_preset(preset_name)
        history: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []

        while True:
            outcome = env.terminal_outcome()
            if outcome is not None:
                white_outcome = outcome if env.turn == 1 else -outcome
                if white_outcome > 0.5:
                    white_wins += 1
                elif white_outcome < -0.5:
                    black_wins += 1
                else:
                    draws += 1
                total_plies += env.ply
                for st, acts, prbs, turn_at_move in history:
                    z = white_outcome if turn_at_move == 1 else -white_outcome
                    samples.append(TrainingSample(state=st, actions=acts, probs=prbs, value=float(z)))
                break

            legal = env.legal_canonical_actions()
            if env.ply < opening_plies:
                chosen = int(legal[int(rng.integers(0, len(legal)))])
            else:
                chosen = teacher.select_action(env, rng)
                # Label only teacher-chosen positions with one-hot target policy (smoothed slightly)
                acts = np.array(legal, dtype=np.int32)
                eps = 0.05
                probs = np.full(len(legal), eps / len(legal), dtype=np.float32)
                chosen_idx = legal.index(chosen)
                probs[chosen_idx] += 1.0 - eps
                history.append((env.encode_canonical(), acts, probs, env.turn))

            env.step_canonical_action(chosen)

    stats = {
        "games": num_games,
        "samples": len(samples),
        "white_wins": white_wins,
        "black_wins": black_wins,
        "draws": draws,
        "avg_plies": round(total_plies / max(1, num_games), 1),
    }
    return samples, stats


_UCI_VARIANT_MAP = {
    "gardner-5x5": "gardner",
    "mini-6x6": "losalamos",
    "classic-8x8": None,
    "capablanca-10x8": "capablanca",
    "grand-10x10": "grand",
}


def generate_warmstart_uci(
    preset_name: str,
    engine_path: str,
    num_games: int = 200,
    depth: int = 6,
    movetime_ms: int = 0,
    opening_plies: int = 4,
    seed: int = 7,
) -> Tuple[List[TrainingSample], dict]:
    """Generate warm-start teacher games using an external UCI engine (Stockfish / Fairy-Stockfish).

    - On `classic-8x8`, standard Stockfish works out of the box.
    - On `mini-6x6`, `capablanca-10x8`, or `grand-10x10`, pass a Fairy-Stockfish binary.
    """
    import subprocess

    rng = np.random.default_rng(seed)
    proc = subprocess.Popen(
        [engine_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None

    def _send(cmd: str) -> None:
        proc.stdin.write(cmd + "\n")
        proc.stdin.flush()

    def _wait_for(prefix: str) -> str:
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"UCI engine '{engine_path}' exited unexpectedly while waiting for '{prefix}'")
            line = line.strip()
            if line.startswith(prefix):
                return line

    samples: List[TrainingSample] = []
    white_wins = 0
    black_wins = 0
    draws = 0
    total_plies = 0

    try:
        _send("uci")
        _wait_for("uciok")
        variant = _UCI_VARIANT_MAP.get(preset_name)
        if variant is not None:
            _send(f"setoption name UCI_Variant value {variant}")
        _send("isready")
        _wait_for("readyok")

        go_cmd = f"go movetime {movetime_ms}" if movetime_ms > 0 else f"go depth {depth}"

        for _ in range(num_games):
            _send("ucinewgame")
            _send("isready")
            _wait_for("readyok")

            env = ChessEnv.from_preset(preset_name)
            uci_moves: List[str] = []
            history: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []

            while True:
                outcome = env.terminal_outcome()
                if outcome is not None:
                    white_outcome = outcome if env.turn == 1 else -outcome
                    if white_outcome > 0.5:
                        white_wins += 1
                    elif white_outcome < -0.5:
                        black_wins += 1
                    else:
                        draws += 1
                    total_plies += env.ply
                    for st, acts, prbs, turn_at_move in history:
                        z = white_outcome if turn_at_move == 1 else -white_outcome
                        samples.append(TrainingSample(state=st, actions=acts, probs=prbs, value=float(z)))
                    break

                legal_moves = env.legal_moves()
                uci_to_action = {
                    env.move_to_uci(f, t): env.move_to_canonical_action(f, t)
                    for f, t in legal_moves
                }
                legal_actions = list(uci_to_action.values())

                if env.ply < opening_plies:
                    idx = int(rng.integers(0, len(legal_moves)))
                    f, t = legal_moves[idx]
                    chosen_uci = env.move_to_uci(f, t)
                    chosen_act = uci_to_action[chosen_uci]
                else:
                    pos_cmd = "position startpos" + (f" moves {' '.join(uci_moves)}" if uci_moves else "")
                    _send(pos_cmd)
                    _send(go_cmd)
                    best_line = _wait_for("bestmove")
                    parts = best_line.split()
                    raw_uci = parts[1] if len(parts) >= 2 else ""
                    base_uci = raw_uci[:4]
                    if base_uci not in uci_to_action:
                        # Fallback if engine returns unexpected move format
                        idx = int(rng.integers(0, len(legal_moves)))
                        f, t = legal_moves[idx]
                        chosen_uci = env.move_to_uci(f, t)
                        chosen_act = uci_to_action[chosen_uci]
                    else:
                        chosen_uci = base_uci
                        chosen_act = uci_to_action[base_uci]

                    acts = np.array(legal_actions, dtype=np.int32)
                    eps = 0.05
                    probs = np.full(len(legal_actions), eps / len(legal_actions), dtype=np.float32)
                    probs[legal_actions.index(chosen_act)] += 1.0 - eps
                    history.append((env.encode_canonical(), acts, probs, env.turn))

                uci_moves.append(chosen_uci)
                env.step_canonical_action(chosen_act)
    finally:
        try:
            _send("quit")
        except Exception:
            pass
        proc.wait(timeout=5)

    stats = {
        "games": num_games,
        "samples": len(samples),
        "white_wins": white_wins,
        "black_wins": black_wins,
        "draws": draws,
        "avg_plies": round(total_plies / max(1, num_games), 1),
    }
    return samples, stats
