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
