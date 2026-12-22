"""Head-to-head Arena runner and Bradley-Terry / Logistic MLE Elo estimator.

Uses color-swapped 2-ply random opening pairs so every match plays diverse,
fair positions (the same methodology used by Stockfish Fishtest & CCRL).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .baselines import Agent, AlphaBetaBot, AlphaZeroAgent, GreedyBot, RandomBot
from .env import ChessEnv

try:
    import _mini_az_cpp  # type: ignore[import-not-found]
except ImportError:
    _mini_az_cpp = None


@dataclass
class MatchRecord:
    player_a: str
    player_b: str
    wins_a: int
    draws: int
    wins_b: int

    @property
    def games(self) -> int:
        return self.wins_a + self.draws + self.wins_b

    @property
    def score_a(self) -> float:
        return self.wins_a + 0.5 * self.draws

    @property
    def win_rate_a(self) -> float:
        return self.score_a / max(1, self.games)


def _sample_opening_env(preset_name: str, opening_plies: int, rng: np.random.Generator) -> ChessEnv:
    env = ChessEnv.from_preset(preset_name)
    for _ in range(opening_plies):
        if env.terminal_outcome() is not None:
            break
        actions = env.legal_canonical_actions()
        chosen = int(actions[int(rng.integers(0, len(actions)))])
        env.step_canonical_action(chosen)
    return env


def play_single_game(
    white: Agent,
    black: Agent,
    start_env: ChessEnv,
    rng: np.random.Generator,
) -> float:
    """Play one game from `start_env`. Returns +1.0 (White win), -1.0 (Black win), or 0.0."""
    env = start_env.clone()
    while True:
        outcome = env.terminal_outcome()
        if outcome is not None:
            return outcome if env.turn == 1 else -outcome
        agent = white if env.turn == 1 else black
        action = agent.select_action(env, rng)
        env.step_canonical_action(action)


def _classical_spec(agent: Agent) -> Optional[Tuple[str, int]]:
    if isinstance(agent, RandomBot):
        return ("random", 0)
    if isinstance(agent, GreedyBot):
        return ("greedy", 0)
    if isinstance(agent, AlphaBetaBot):
        return ("ab", agent.depth)
    return None


def play_match(
    agent_a: Agent,
    agent_b: Agent,
    preset_name: str,
    num_games: int = 20,
    opening_plies: int = 2,
    seed: int = 42,
) -> MatchRecord:
    """Play `num_games` between agent_a and agent_b using color-swapped openings."""
    if _mini_az_cpp is not None:
        spec_a = _classical_spec(agent_a)
        spec_b = _classical_spec(agent_b)
        if spec_a is not None and spec_b is not None:
            wa, dr, wb = _mini_az_cpp.play_classical_match_cpp(
                preset_name, spec_a[0], spec_a[1], spec_b[0], spec_b[1], num_games, opening_plies, int(seed)
            )
            return MatchRecord(agent_a.name, agent_b.name, int(wa), int(dr), int(wb))

        if isinstance(agent_a, AlphaZeroAgent) and agent_a.num_sims > 0 and (
            spec_b is not None or (isinstance(agent_b, AlphaZeroAgent) and agent_b.num_sims > 0)
        ):
            opp_type = spec_b[0] if spec_b is not None else "az_b"
            ab_depth = spec_b[1] if spec_b is not None else 2
            ab_noise = agent_b.noise_cp if isinstance(agent_b, AlphaBetaBot) else 5
            session = _mini_az_cpp.FastArenaSession(
                preset_name=preset_name,
                num_games=num_games,
                opening_plies=opening_plies,
                num_sims=agent_a.num_sims,
                c_puct=agent_a.config.c_puct,
                opponent_type=opp_type,
                ab_depth=ab_depth,
                ab_noise_cp=ab_noise,
                seed=int(seed),
            )
            empty_l = np.zeros((0, 1), dtype=np.float32)
            empty_v = np.zeros((0,), dtype=np.float32)
            while True:
                st_a, st_b = session.next_batches()
                if st_a.shape[0] == 0 and st_b.shape[0] == 0:
                    break
                if st_a.shape[0] > 0:
                    la, va = agent_a.net.predict_batch(st_a, device=agent_a.device, use_amp=agent_a.use_amp)
                else:
                    la, va = empty_l, empty_v
                if st_b.shape[0] > 0 and isinstance(agent_b, AlphaZeroAgent):
                    lb, vb = agent_b.net.predict_batch(st_b, device=agent_b.device, use_amp=agent_b.use_amp)
                else:
                    lb, vb = empty_l, empty_v
                session.apply_batches(la, va, lb, vb)
            wa, dr, wb = session.get_score()
            return MatchRecord(agent_a.name, agent_b.name, int(wa), int(dr), int(wb))

    rng = np.random.default_rng(seed)
    wins_a = 0
    draws = 0
    wins_b = 0

    pairs = max(1, num_games // 2)
    for _ in range(pairs):
        opening = _sample_opening_env(preset_name, opening_plies, rng)

        # Game 1: A plays White, B plays Black
        res1 = play_single_game(agent_a, agent_b, opening, rng)
        if res1 > 0.5:
            wins_a += 1
        elif res1 < -0.5:
            wins_b += 1
        else:
            draws += 1

        # Game 2: B plays White, A plays Black (exact same opening)
        res2 = play_single_game(agent_b, agent_a, opening, rng)
        if res2 < -0.5:
            wins_a += 1
        elif res2 > 0.5:
            wins_b += 1
        else:
            draws += 1

    return MatchRecord(
        player_a=agent_a.name,
        player_b=agent_b.name,
        wins_a=wins_a,
        draws=draws,
        wins_b=wins_b,
    )


def play_multi_match(
    agent_a: AlphaZeroAgent,
    opponents: Sequence[Agent],
    preset_name: str,
    num_games_per_opp: int = 16,
    opening_plies: int = 2,
    seed: int = 42,
) -> List[MatchRecord]:
    """Run all Arena opponents in ONE combined C++ GPU batch with MCTS tree reuse."""
    if _mini_az_cpp is not None and agent_a.num_sims > 0 and hasattr(_mini_az_cpp, "FastMultiArenaSession"):
        opp_specs: List[Tuple[str, int, int]] = []
        az_b_agent: Optional[AlphaZeroAgent] = None
        can_batch = True

        for opp in opponents:
            cs = _classical_spec(opp)
            if cs is not None:
                noise = opp.noise_cp if isinstance(opp, AlphaBetaBot) else 5
                opp_specs.append((cs[0], cs[1], noise))
            elif isinstance(opp, AlphaZeroAgent) and opp.num_sims > 0 and az_b_agent is None:
                az_b_agent = opp
                opp_specs.append(("az_b", 0, 0))
            else:
                can_batch = False
                break

        if can_batch and opp_specs:
            session = _mini_az_cpp.FastMultiArenaSession(
                preset_name=preset_name,
                num_games_per_opp=num_games_per_opp,
                opening_plies=opening_plies,
                num_sims=agent_a.num_sims,
                c_puct=agent_a.config.c_puct,
                opponents=opp_specs,
                seed=int(seed),
            )
            empty_l = np.zeros((0, 1), dtype=np.float32)
            empty_v = np.zeros((0,), dtype=np.float32)
            while True:
                st_a, st_b = session.next_batches()
                if st_a.shape[0] == 0 and st_b.shape[0] == 0:
                    break
                if st_a.shape[0] > 0:
                    la, va = agent_a.net.predict_batch(st_a, device=agent_a.device, use_amp=agent_a.use_amp)
                else:
                    la, va = empty_l, empty_v
                if st_b.shape[0] > 0 and az_b_agent is not None:
                    lb, vb = az_b_agent.net.predict_batch(st_b, device=az_b_agent.device, use_amp=az_b_agent.use_amp)
                else:
                    lb, vb = empty_l, empty_v
                session.apply_batches(la, va, lb, vb)

            scores = session.get_scores()
            return [
                MatchRecord(agent_a.name, opp.name, int(wa), int(dr), int(wb))
                for opp, (wa, dr, wb) in zip(opponents, scores)
            ]

    return [
        play_match(
            agent_a,
            opp,
            preset_name=preset_name,
            num_games=num_games_per_opp,
            opening_plies=opening_plies,
            seed=seed + k * 31,
        )
        for k, opp in enumerate(opponents)
    ]


def fit_elo_ratings(
    records: Sequence[MatchRecord],
    anchor_name: str = "Random",
    anchor_elo: float = 0.0,
    prior_strength: float = 0.05,
    max_iters: int = 400,
) -> Dict[str, float]:
    """Fit global logistic (Bradley-Terry) Elo ratings across all MatchRecords.

    Pins `anchor_name` to `anchor_elo` (default Random = 0.0). A mild virtual-draw
    prior (`prior_strength`) prevents infinite ratings on 100% / 0% sweeps.
    """
    players = sorted({r.player_a for r in records} | {r.player_b for r in records})
    if not players:
        return {}
    if anchor_name not in players:
        anchor_name = players[0]

    idx = {p: i for i, p in enumerate(players)}
    n = len(players)
    anchor_idx = idx[anchor_name]

    # Optimize natural-log strength theta_i where Elo_i = anchor_elo + (400 / ln 10) * (theta_i - theta_anchor)
    scale = 400.0 / math.log(10.0)
    theta = np.zeros(n, dtype=np.float64)

    # Pre-unpack match tuples
    matches: List[Tuple[int, int, float, float]] = []
    for r in records:
        if r.games <= 0:
            continue
        ia, ib = idx[r.player_a], idx[r.player_b]
        # Add tiny symmetric virtual draw (0.5 * prior_strength to each side) for stability
        s_a = r.score_a + 0.5 * prior_strength
        g = r.games + prior_strength
        matches.append((ia, ib, s_a, g))

    # Newton-Raphson / damped gradient ascent on concave log-likelihood
    for _ in range(max_iters):
        grad = np.zeros(n, dtype=np.float64)
        hess_diag = np.full(n, 1e-4, dtype=np.float64)
        for ia, ib, s_a, g in matches:
            diff = max(-30.0, min(30.0, theta[ia] - theta[ib]))
            p_a = 1.0 / (1.0 + math.exp(-diff))
            grad[ia] += s_a - g * p_a
            grad[ib] += (g - s_a) - g * (1.0 - p_a)
            w = g * p_a * (1.0 - p_a)
            hess_diag[ia] += w
            hess_diag[ib] += w

        step = grad / hess_diag
        step[anchor_idx] = 0.0
        # Damping for smooth convergence
        max_step = float(np.max(np.abs(step)))
        if max_step > 1.0:
            step /= max_step
        theta += 0.5 * step
        theta -= theta[anchor_idx]
        if max_step < 1e-6:
            break

    return {p: round(anchor_elo + scale * float(theta[i]), 1) for p, i in idx.items()}


def calibrate_anchors(
    anchors: Sequence[Agent],
    preset_name: str,
    games_per_pair: int = 20,
    seed: int = 100,
) -> Tuple[List[MatchRecord], Dict[str, float]]:
    """Play adjacent anchor pairs (Random vs Greedy vs AB-d1 vs AB-d2 ...) to establish the ladder."""
    records: List[MatchRecord] = []
    for i in range(len(anchors) - 1):
        rec = play_match(
            anchors[i + 1],
            anchors[i],
            preset_name=preset_name,
            num_games=games_per_pair,
            seed=seed + i * 17,
        )
        records.append(rec)
    elos = fit_elo_ratings(records, anchor_name=anchors[0].name, anchor_elo=0.0)
    return records, elos
