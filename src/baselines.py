"""Baseline opponents and AlphaZero agent wrapper for Elo benchmarking and warm-starting."""

from __future__ import annotations

from functools import lru_cache
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np
import torch

from .env import (
    ARCHBISHOP,
    BISHOP,
    CHANCELLOR,
    EMPTY,
    KING,
    KNIGHT,
    PAWN,
    PIECE_VALUES,
    QUEEN,
    ROOK,
    ChessEnv,
)
from .mcts import MCTSConfig, mcts_search_single
from .net import AlphaZeroNet

MATE_SCORE = 100_000


class Agent(Protocol):
    name: str

    def select_action(self, env: ChessEnv, rng: np.random.Generator) -> int:
        """Return a legal canonical action index."""
        ...


class RandomBot:
    def __init__(self, name: str = "Random") -> None:
        self.name = name

    def select_action(self, env: ChessEnv, rng: np.random.Generator) -> int:
        actions = env.legal_canonical_actions()
        return int(actions[int(rng.integers(0, len(actions)))])


class GreedyBot:
    """1-ply material capturer / promoter (breaks ties randomly)."""

    def __init__(self, name: str = "Greedy") -> None:
        self.name = name

    def select_action(self, env: ChessEnv, rng: np.random.Generator) -> int:
        moves = env.legal_moves()
        best_score = -10**9
        best_moves: List[Tuple[int, int]] = []
        b = env.board
        rows, cols = env.rows, env.cols

        for fsq, tsq in moves:
            cap = abs(b[tsq])
            piece = abs(b[fsq])
            tr = tsq // cols
            score = PIECE_VALUES[cap]
            if piece == PAWN and (tr == 0 or tr == rows - 1):
                score += PIECE_VALUES[QUEEN] - PIECE_VALUES[PAWN]
            if score > best_score:
                best_score = score
                best_moves = [(fsq, tsq)]
            elif score == best_score:
                best_moves.append((fsq, tsq))

        fsq, tsq = best_moves[int(rng.integers(0, len(best_moves)))]
        return env.move_to_canonical_action(fsq, tsq)


@lru_cache(maxsize=32)
def _dynamic_pst(rows: int, cols: int) -> Dict[int, Tuple[int, ...]]:
    """Lightweight dynamic M×N Piece-Square Tables (White perspective)."""
    size = rows * cols
    mid_r = (rows - 1) / 2.0
    mid_c = (cols - 1) / 2.0
    max_r = max(1.0, mid_r)
    max_c = max(1.0, mid_c)

    tables: Dict[int, List[int]] = {
        p: [0] * size for p in (PAWN, KNIGHT, BISHOP, ROOK, ARCHBISHOP, CHANCELLOR, QUEEN, KING)
    }

    for r in range(rows):
        for c in range(cols):
            idx = r * cols + c
            file_c = 1.0 - abs(c - mid_c) / max_c
            rank_c = 1.0 - abs(r - mid_r) / max_r
            center = 0.5 * (file_c + rank_c)
            rim = 1 if (r == 0 or r == rows - 1 or c == 0 or c == cols - 1) else 0
            prog = (rows - 1 - r) / max(1, rows - 1)

            p_val = round(prog * prog * 60 + file_c * 15 - 6)
            if r == 1:
                p_val += 30
            tables[PAWN][idx] = p_val
            tables[KNIGHT][idx] = round(center * 48 - 20 - rim * 12)
            tables[BISHOP][idx] = round(center * 32 - 10 - rim * 8)
            tables[ROOK][idx] = round(file_c * 12 - 4 + (20 if r == 1 else 0))
            tables[ARCHBISHOP][idx] = round(center * 44 - 14 - rim * 8)
            tables[CHANCELLOR][idx] = round(center * 32 - 10 + (18 if r == 1 else 0))
            tables[QUEEN][idx] = round(center * 22 - 8 - rim * 6)
            tables[KING][idx] = round(-prog * 30 - center * 12)

    return {k: tuple(v) for k, v in tables.items()}


def evaluate_static(env: ChessEnv) -> int:
    """Fast static evaluation in centipawns from side-to-move perspective."""
    pst = _dynamic_pst(env.rows, env.cols)
    flip = env.geom.flip_sq
    score = 0  # White - Black
    for sq, p in enumerate(env.board):
        if p == EMPTY:
            continue
        if p > 0:
            score += PIECE_VALUES[p] + pst[p][sq]
        else:
            ap = -p
            score -= PIECE_VALUES[ap] + pst[ap][flip[sq]]
    return score if env.turn == 1 else -score


class AlphaBetaBot:
    """Classical Negamax Alpha-Beta baseline generalized for any M×N board."""

    def __init__(self, depth: int = 2, noise_cp: int = 4, name: Optional[str] = None) -> None:
        self.depth = depth
        self.noise_cp = noise_cp
        self.name = name or f"AB-d{depth}"

    def _order_moves(self, env: ChessEnv, moves: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
        b = env.board
        rows, cols = env.rows, env.cols

        def _key(m: Tuple[int, int]) -> int:
            fsq, tsq = m
            cap = abs(b[tsq])
            att = abs(b[fsq])
            s = 0
            if cap != EMPTY:
                s += 10_000 + PIECE_VALUES[cap] * 10 - PIECE_VALUES[att]
            if att == PAWN:
                tr = tsq // cols
                if tr == 0 or tr == rows - 1:
                    s += 9_000
            return s

        return sorted(moves, key=_key, reverse=True)

    def _negamax(self, env: ChessEnv, depth: int, alpha: int, beta: int, ply: int) -> int:
        outcome = env.terminal_outcome()
        if outcome is not None:
            if outcome < -0.5:
                return -MATE_SCORE + ply
            if outcome > 0.5:
                return MATE_SCORE - ply
            return 0

        if depth <= 0:
            return evaluate_static(env)

        moves = self._order_moves(env, env.legal_moves())
        best = -MATE_SCORE - 1
        for fsq, tsq in moves:
            child = env.clone()
            child.step_move(fsq, tsq)
            val = -self._negamax(child, depth - 1, -beta, -alpha, ply + 1)
            if val > best:
                best = val
            if best > alpha:
                alpha = best
            if alpha >= beta:
                break
        return best

    def select_action(self, env: ChessEnv, rng: np.random.Generator) -> int:
        moves = self._order_moves(env, env.legal_moves())
        best_val = -MATE_SCORE - 100
        best_move = moves[0]
        alpha = -MATE_SCORE - 100
        beta = MATE_SCORE + 100

        for fsq, tsq in moves:
            child = env.clone()
            child.step_move(fsq, tsq)
            val = -self._negamax(child, self.depth - 1, -beta, -alpha, 1)
            if self.noise_cp > 0 and abs(val) < MATE_SCORE - 1000:
                val += int(rng.integers(-self.noise_cp, self.noise_cp + 1))
            if val > best_val:
                best_val = val
                best_move = (fsq, tsq)
            if val > alpha:
                alpha = val

        return env.move_to_canonical_action(best_move[0], best_move[1])


class AlphaZeroAgent:
    """Wraps an AlphaZeroNet + PUCT MCTS as an Arena opponent.

    Set `num_sims=0` to evaluate the raw policy network with zero tree search.
    """

    def __init__(
        self,
        net: AlphaZeroNet,
        device: torch.device,
        num_sims: int = 64,
        c_puct: float = 1.5,
        use_amp: bool = False,
        name: str = "AlphaZero",
    ) -> None:
        self.net = net
        self.device = device
        self.num_sims = num_sims
        self.use_amp = use_amp
        self.name = name
        self.config = MCTSConfig(num_sims=num_sims, c_puct=c_puct)

    def select_action(self, env: ChessEnv, rng: np.random.Generator) -> int:
        if self.num_sims <= 0:
            legal = env.legal_canonical_actions()
            state = env.encode_canonical()[None, ...]
            logits_b, _ = self.net.predict_batch(state, device=self.device, use_amp=self.use_amp)
            legal_logits = logits_b[0][legal]
            return int(legal[int(np.argmax(legal_logits))])

        action, _, _, _ = mcts_search_single(
            env,
            self.net,
            device=self.device,
            config=self.config,
            add_noise=False,
            use_amp=self.use_amp,
            rng=rng,
        )
        return action
