"""Batched parallel PUCT Monte Carlo Tree Search (AlphaZero).

Runs N games in lockstep inside a single process and batches leaf neural-network
evaluations into a single (N, 19, H, W) tensor forward pass—avoiding cross-process
CUDA/MPS IPC issues while running 10-20× faster than batch_size=1 Python MCTS.
"""

from __future__ import annotations

import math
import os
import pickle
import tempfile
import traceback
from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np

from .env import ChessEnv

if TYPE_CHECKING:
    import torch
    from .net import AlphaZeroNet

try:
    import _mini_az_cpp  # type: ignore[import-not-found]
    HAS_CPP_BACKEND = True
except ImportError:
    _mini_az_cpp = None
    HAS_CPP_BACKEND = False


@dataclass
class MCTSConfig:
    num_sims: int = 64
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_eps: float = 0.25
    temp_plies: int = 8
    eval_temp: float = 0.05
    fast_sims: int = 0          # >0 enables KataGo Playout Cap Randomization
    full_prob: float = 1.0      # fraction of moves using full num_sims (e.g. 0.25)
    tree_reuse: bool = True     # reuse MCTS subtree across consecutive moves


@dataclass
class TrainingSample:
    """Compact replay-buffer sample (sparse policy keeps memory small even on 10×10)."""
    state: np.ndarray        # (19, H, W) float32
    actions: np.ndarray      # (K,) int32 canonical legal actions
    probs: np.ndarray        # (K,) float32 MCTS visit distribution
    value: float             # +1, 0, or -1 from side-to-move perspective


class MCTSNode:
    __slots__ = ("prior", "visit_count", "value_sum", "children", "is_expanded")

    def __init__(self, prior: float = 1.0) -> None:
        self.prior: float = prior
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.children: Dict[int, MCTSNode] = {}
        self.is_expanded: bool = False

    @property
    def q_value(self) -> float:
        return self.value_sum / self.visit_count if self.visit_count > 0 else 0.0


def _softmax_legal(logits: np.ndarray, legal_actions: List[int]) -> np.ndarray:
    legal_logits = logits[legal_actions].astype(np.float64)
    legal_logits -= np.max(legal_logits)
    exps = np.exp(legal_logits)
    s = np.sum(exps)
    if s <= 0.0 or not np.isfinite(s):
        return np.full(len(legal_actions), 1.0 / len(legal_actions), dtype=np.float32)
    return (exps / s).astype(np.float32)


def _expand_node(
    node: MCTSNode,
    legal_actions: List[int],
    logits: np.ndarray,
    add_noise: bool = False,
    dirichlet_alpha: float = 0.3,
    dirichlet_eps: float = 0.25,
    rng: Optional[np.random.Generator] = None,
) -> None:
    probs = _softmax_legal(logits, legal_actions)
    if add_noise and len(legal_actions) > 1:
        gen = rng if rng is not None else np.random.default_rng()
        noise = gen.dirichlet(np.full(len(legal_actions), dirichlet_alpha))
        probs = (1.0 - dirichlet_eps) * probs + dirichlet_eps * noise
    node.children = {a: MCTSNode(float(p)) for a, p in zip(legal_actions, probs)}
    node.is_expanded = True


def _select_child(node: MCTSNode, c_puct: float) -> Tuple[int, MCTSNode]:
    """Select child maximizing -Q(child) + c_puct * P * sqrt(N_parent) / (1 + N_child)."""
    sqrt_n = math.sqrt(max(1, node.visit_count))
    best_score = -1e18
    best_action = -1
    best_child: Optional[MCTSNode] = None

    for action, child in node.children.items():
        # child.q_value is from child's side-to-move perspective -> negate for parent
        q = -child.q_value if child.visit_count > 0 else 0.0
        u = c_puct * child.prior * sqrt_n / (1 + child.visit_count)
        score = q + u
        if score > best_score:
            best_score = score
            best_action = action
            best_child = child

    assert best_child is not None
    return best_action, best_child


def _backpropagate(path: List[MCTSNode], leaf_value: float) -> None:
    val = leaf_value
    for node in reversed(path):
        node.visit_count += 1
        node.value_sum += val
        val = -val


def _visit_policy(root: MCTSNode, temperature: float) -> Tuple[np.ndarray, np.ndarray]:
    actions = np.array(list(root.children.keys()), dtype=np.int32)
    visits = np.array([child.visit_count for child in root.children.values()], dtype=np.float64)
    if visits.sum() <= 0:
        probs = np.full(len(actions), 1.0 / len(actions), dtype=np.float32)
        return actions, probs

    if temperature <= 1e-3:
        best = int(np.argmax(visits))
        probs = np.zeros(len(actions), dtype=np.float32)
        probs[best] = 1.0
        return actions, probs

    # Compute visits^(1/T) stably in log space
    log_v = np.log(np.maximum(visits, 1e-12)) / temperature
    log_v -= np.max(log_v)
    w = np.exp(log_v)
    probs = (w / np.sum(w)).astype(np.float32)
    return actions, probs


def mcts_search_single(
    env: ChessEnv,
    net: AlphaZeroNet,
    device: torch.device,
    config: MCTSConfig,
    add_noise: bool = False,
    use_amp: bool = False,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[int, np.ndarray, np.ndarray, float]:
    """Run PUCT MCTS on a single position (used in Arena / inference / puzzles).

    Returns:
        chosen_action: canonical action index
        actions:       (K,) int32 legal canonical actions
        probs:         (K,) float32 visit distribution (temperature=1 normalized)
        root_value:    estimated root Q-value for current player
    """
    legal = env.legal_canonical_actions()
    if len(legal) == 1:
        return legal[0], np.array(legal, dtype=np.int32), np.array([1.0], dtype=np.float32), 0.0

    root = MCTSNode()
    state = env.encode_canonical()[None, ...]
    logits_b, vals_b = net.predict_batch(state, device=device, use_amp=use_amp)
    _expand_node(
        root,
        legal,
        logits_b[0],
        add_noise=add_noise,
        dirichlet_alpha=config.dirichlet_alpha,
        dirichlet_eps=config.dirichlet_eps,
        rng=rng,
    )
    root.visit_count = 1
    root.value_sum = float(vals_b[0])

    for _ in range(config.num_sims):
        sim_env = env.clone()
        node = root
        path = [node]

        while node.is_expanded and node.children:
            action, node = _select_child(node, config.c_puct)
            sim_env.step_canonical_action(action)
            path.append(node)

        outcome = sim_env.terminal_outcome()
        if outcome is not None:
            _backpropagate(path, outcome)
        else:
            sim_legal = sim_env.legal_canonical_actions()
            s_arr = sim_env.encode_canonical()[None, ...]
            l_b, v_b = net.predict_batch(s_arr, device=device, use_amp=use_amp)
            _expand_node(node, sim_legal, l_b[0], add_noise=False)
            _backpropagate(path, float(v_b[0]))

    # Normalized raw visit distribution (T=1) for diagnostics
    actions, raw_probs = _visit_policy(root, temperature=1.0)
    temp = 1.0 if (add_noise and env.ply < config.temp_plies) else 0.0
    if temp == 0.0:
        best_idx = int(np.argmax(raw_probs))
        chosen = int(actions[best_idx])
    else:
        gen = rng if rng is not None else np.random.default_rng()
        chosen = int(gen.choice(actions, p=raw_probs))
    return chosen, actions, raw_probs, root.q_value


@dataclass
class SelfPlayStats:
    games: int
    white_wins: int
    black_wins: int
    draws: int
    total_plies: int

    @property
    def avg_plies(self) -> float:
        return self.total_plies / max(1, self.games)


def _run_self_play_core(
    preset_name: str,
    predict_fn,
    num_games: int,
    num_parallel: int,
    config: MCTSConfig,
    seed: Optional[int] = None,
) -> Tuple[List[TrainingSample], SelfPlayStats]:
    """Core batched lockstep self-play loop using any `predict_fn(states) -> (logits, vals)`."""
    rng = np.random.default_rng(seed)
    samples: List[TrainingSample] = []
    white_wins = 0
    black_wins = 0
    draws = 0
    total_plies = 0
    games_started = 0
    games_finished = 0

    class _ActiveGame:
        __slots__ = ("env", "history")

        def __init__(self, env: ChessEnv) -> None:
            self.env = env
            # (encoded_state, actions, probs, turn_at_move)
            self.history: List[Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []

    active: List[_ActiveGame] = []
    while len(active) < min(num_parallel, num_games):
        active.append(_ActiveGame(ChessEnv.from_preset(preset_name)))
        games_started += 1

    while active:
        n_act = len(active)
        roots = [MCTSNode() for _ in range(n_act)]

        # 1. Batch-expand all roots
        root_states = np.stack([g.env.encode_canonical() for g in active], axis=0)
        root_logits, root_vals = predict_fn(root_states)
        for i, g in enumerate(active):
            legal = g.env.legal_canonical_actions()
            _expand_node(
                roots[i],
                legal,
                root_logits[i],
                add_noise=True,
                dirichlet_alpha=config.dirichlet_alpha,
                dirichlet_eps=config.dirichlet_eps,
                rng=rng,
            )
            roots[i].visit_count = 1
            roots[i].value_sum = float(root_vals[i])

        # 2. Run `num_sims` lockstep MCTS simulations across all active games
        for _ in range(config.num_sims):
            eval_indices: List[int] = []
            eval_paths: List[List[MCTSNode]] = []
            eval_envs: List[ChessEnv] = []
            eval_states: List[np.ndarray] = []

            for i, g in enumerate(active):
                sim_env = g.env.clone()
                node = roots[i]
                path = [node]

                while node.is_expanded and node.children:
                    action, node = _select_child(node, config.c_puct)
                    sim_env.step_canonical_action(action)
                    path.append(node)

                outcome = sim_env.terminal_outcome()
                if outcome is not None:
                    _backpropagate(path, outcome)
                else:
                    eval_indices.append(i)
                    eval_paths.append(path)
                    eval_envs.append(sim_env)
                    eval_states.append(sim_env.encode_canonical())

            if eval_states:
                batch_arr = np.stack(eval_states, axis=0)
                logits_b, vals_b = predict_fn(batch_arr)
                for j, path in enumerate(eval_paths):
                    leaf_node = path[-1]
                    sim_legal = eval_envs[j].legal_canonical_actions()
                    _expand_node(leaf_node, sim_legal, logits_b[j], add_noise=False)
                    _backpropagate(path, float(vals_b[j]))

        # 3. Sample moves, record training targets, and step each active game
        next_active: List[_ActiveGame] = []
        for i, g in enumerate(active):
            # Target policy is always normalized visit counts (temperature = 1.0)
            actions, target_probs = _visit_policy(roots[i], temperature=1.0)
            g.history.append((root_states[i], actions, target_probs, g.env.turn))

            # Move selection temperature
            if g.env.ply < config.temp_plies:
                chosen = int(rng.choice(actions, p=target_probs))
            else:
                _, sel_probs = _visit_policy(roots[i], temperature=config.eval_temp)
                chosen = int(rng.choice(actions, p=sel_probs))

            g.env.step_canonical_action(chosen)
            outcome = g.env.terminal_outcome()
            if outcome is not None:
                # outcome is from g.env.turn's perspective -> convert to White's perspective
                white_outcome = outcome if g.env.turn == 1 else -outcome
                if white_outcome > 0.5:
                    white_wins += 1
                elif white_outcome < -0.5:
                    black_wins += 1
                else:
                    draws += 1
                total_plies += g.env.ply
                games_finished += 1

                for st, acts, prbs, turn_at_move in g.history:
                    z = white_outcome if turn_at_move == 1 else -white_outcome
                    samples.append(TrainingSample(state=st, actions=acts, probs=prbs, value=float(z)))

                if games_started < num_games:
                    next_active.append(_ActiveGame(ChessEnv.from_preset(preset_name)))
                    games_started += 1
            else:
                next_active.append(g)

        active = next_active

    stats = SelfPlayStats(
        games=games_finished,
        white_wins=white_wins,
        black_wins=black_wins,
        draws=draws,
        total_plies=total_plies,
    )
    return samples, stats


def _self_play_worker_entry(
    worker_id: int,
    preset_name: str,
    num_games: int,
    num_parallel: int,
    config: MCTSConfig,
    seed: int,
    req_queue,
    resp_queue,
    out_path: str,
) -> None:
    """Pure-CPU worker process (zero torch/CUDA imports): runs MCTS and delegates NN evals to main GPU server."""
    try:
        def _remote_predict(states_np: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            req_queue.put(("EVAL", worker_id, states_np))
            return resp_queue.get()

        samples, stats = _run_self_play_core(
            preset_name=preset_name,
            predict_fn=_remote_predict,
            num_games=num_games,
            num_parallel=num_parallel,
            config=config,
            seed=seed,
        )
        # Write large sample list to temp file instead of pushing MBs through Windows named-pipe Queue
        with open(out_path, "wb") as f:
            pickle.dump((samples, stats), f, protocol=pickle.HIGHEST_PROTOCOL)
        req_queue.put(("DONE", worker_id, out_path))
    except Exception:
        req_queue.put(("ERROR", worker_id, traceback.format_exc()))


def run_self_play_multiprocess(
    preset_name: str,
    net: AlphaZeroNet,
    device: torch.device,
    num_games: int,
    num_parallel: int,
    config: MCTSConfig,
    num_workers: int,
    use_amp: bool = False,
    seed: Optional[int] = None,
) -> Tuple[List[TrainingSample], SelfPlayStats]:
    """Parallelize CPU-bound MCTS across `num_workers` torch-free processes feeding one central GPU server."""
    import multiprocessing as mp
    import queue

    num_workers = max(1, min(num_workers, num_games))
    ctx = mp.get_context("spawn")
    req_queue = ctx.Queue()
    resp_queues = [ctx.Queue() for _ in range(num_workers)]

    # Split num_games and num_parallel evenly across workers
    base_games, rem = divmod(num_games, num_workers)
    per_worker_par = max(1, (num_parallel + num_workers - 1) // num_workers)
    base_seed = seed if seed is not None else 0

    tmp_dir = tempfile.mkdtemp(prefix="mini_az_sp_")
    out_paths = [os.path.join(tmp_dir, f"worker_{wid}.pkl") for wid in range(num_workers)]

    procs = []
    for wid in range(num_workers):
        wg = base_games + (1 if wid < rem else 0)
        p = ctx.Process(
            target=_self_play_worker_entry,
            args=(
                wid,
                preset_name,
                wg,
                min(per_worker_par, wg),
                config,
                base_seed + wid * 10007,
                req_queue,
                resp_queues[wid],
                out_paths[wid],
            ),
        )
        p.start()
        procs.append(p)

    all_samples: List[TrainingSample] = []
    total_games = 0
    white_wins = 0
    black_wins = 0
    draws = 0
    total_plies = 0
    finished_ids = set()

    try:
        while len(finished_ids) < num_workers:
            try:
                msg = req_queue.get(timeout=2.0)
            except queue.Empty:
                # Check if any active worker died unexpectedly (e.g. OOM) so we never hang silently
                for wid, p in enumerate(procs):
                    if wid not in finished_ids and not p.is_alive():
                        raise RuntimeError(f"Self-play worker {wid} exited unexpectedly with code {p.exitcode}")
                continue

            eval_batch: List[Tuple[int, np.ndarray]] = []
            msgs = [msg]
            while True:
                try:
                    msgs.append(req_queue.get_nowait())
                except queue.Empty:
                    break

            for m in msgs:
                if m[0] == "EVAL":
                    eval_batch.append((m[1], m[2]))
                elif m[0] == "DONE":
                    _, wid, path = m
                    with open(path, "rb") as f:
                        w_samples, w_stats = pickle.load(f)
                    all_samples.extend(w_samples)
                    total_games += w_stats.games
                    white_wins += w_stats.white_wins
                    black_wins += w_stats.black_wins
                    draws += w_stats.draws
                    total_plies += w_stats.total_plies
                    finished_ids.add(wid)
                elif m[0] == "ERROR":
                    _, wid, tb = m
                    raise RuntimeError(f"Self-play worker {wid} failed:\n{tb}")

            if eval_batch:
                stacked = np.concatenate([arr for _, arr in eval_batch], axis=0)
                logits_all, vals_all = net.predict_batch(stacked, device=device, use_amp=use_amp)
                offset = 0
                for wid, arr in eval_batch:
                    n = arr.shape[0]
                    # Copy slice so pickling sends only this worker's subarray
                    resp_queues[wid].put((
                        np.ascontiguousarray(logits_all[offset : offset + n]),
                        np.ascontiguousarray(vals_all[offset : offset + n]),
                    ))
                    offset += n
    finally:
        for p in procs:
            if p.is_alive():
                p.terminate()
            p.join(timeout=5)
        for path in out_paths:
            if os.path.exists(path):
                try:
                    os.remove(path)
                except OSError:
                    pass
        try:
            os.rmdir(tmp_dir)
        except OSError:
            pass

    return all_samples, SelfPlayStats(
        games=total_games,
        white_wins=white_wins,
        black_wins=black_wins,
        draws=draws,
        total_plies=total_plies,
    )


def run_self_play_cpp(
    preset_name: str,
    net: AlphaZeroNet,
    device: torch.device,
    num_games: int,
    num_parallel: int,
    config: MCTSConfig,
    use_amp: bool = False,
    seed: Optional[int] = None,
) -> Tuple[List[TrainingSample], SelfPlayStats]:
    """Run batched self-play using the C++17 MCTS backend (zero Python loop / pickling overhead)."""
    assert _mini_az_cpp is not None
    session = _mini_az_cpp.FastSelfPlaySession(
        preset_name=preset_name,
        num_games=num_games,
        num_parallel=num_parallel,
        full_sims=config.num_sims,
        fast_sims=config.fast_sims,
        full_prob=config.full_prob,
        c_puct=config.c_puct,
        dirichlet_alpha=config.dirichlet_alpha,
        dirichlet_eps=config.dirichlet_eps,
        temp_plies=config.temp_plies,
        eval_temp=config.eval_temp,
        tree_reuse=config.tree_reuse,
        seed=int(seed if seed is not None else 42),
    )
    while not session.is_done():
        batch = session.next_batch()
        if batch.shape[0] == 0:
            break
        logits, vals = net.predict_batch(batch, device=device, use_amp=use_amp)
        session.apply_batch(logits, vals)

    states_arr, actions_list, probs_list, vals_arr, st = session.harvest_results()
    samples = [
        TrainingSample(
            state=states_arr[i],
            actions=actions_list[i],
            probs=probs_list[i],
            value=float(vals_arr[i]),
        )
        for i in range(len(actions_list))
    ]
    stats = SelfPlayStats(
        games=int(st["games"]),
        white_wins=int(st["white_wins"]),
        black_wins=int(st["black_wins"]),
        draws=int(st["draws"]),
        total_plies=int(st["total_plies"]),
    )
    return samples, stats


def run_self_play_games(
    preset_name: str,
    net: AlphaZeroNet,
    device: torch.device,
    num_games: int,
    num_parallel: int,
    config: MCTSConfig,
    use_amp: bool = False,
    seed: Optional[int] = None,
    num_workers: int = 1,
    use_cpp: bool = True,
) -> Tuple[List[TrainingSample], SelfPlayStats]:
    """Generate `num_games` self-play games (C++ backend if available, else Python)."""
    if use_cpp and HAS_CPP_BACKEND:
        return run_self_play_cpp(
            preset_name=preset_name,
            net=net,
            device=device,
            num_games=num_games,
            num_parallel=num_parallel,
            config=config,
            use_amp=use_amp,
            seed=seed,
        )

    if num_workers > 1 and num_games >= 2:
        return run_self_play_multiprocess(
            preset_name=preset_name,
            net=net,
            device=device,
            num_games=num_games,
            num_parallel=num_parallel,
            config=config,
            num_workers=num_workers,
            use_amp=use_amp,
            seed=seed,
        )

    return _run_self_play_core(
        preset_name=preset_name,
        predict_fn=lambda arr: net.predict_batch(arr, device=device, use_amp=use_amp),
        num_games=num_games,
        num_parallel=num_parallel,
        config=config,
        seed=seed,
    )
