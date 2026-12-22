"""Main Mini-AlphaZero training loop with --warmstart and live Elo tracking.

Runs seamlessly on NVIDIA CUDA (RTX 3080), Apple Silicon MPS (MacBook Air), and CPU.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import deque
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .arena import MatchRecord, calibrate_anchors, fit_elo_ratings, play_multi_match
from .baselines import Agent, AlphaBetaBot, AlphaZeroAgent, GreedyBot, RandomBot
from .env import PRESETS, ChessEnv
from .mcts import HAS_CPP_BACKEND, MCTSConfig, TrainingSample, run_self_play_games
from .net import AlphaZeroNet, select_device
from .warmstart import generate_warmstart_samples, generate_warmstart_uci


def _make_batch(
    samples: Sequence[TrainingSample],
    action_size: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    b = len(samples)
    states = np.stack([s.state for s in samples], axis=0)
    target_pi = np.zeros((b, action_size), dtype=np.float32)
    legal_mask = np.zeros((b, action_size), dtype=np.bool_)
    target_v = np.empty(b, dtype=np.float32)

    for i, s in enumerate(samples):
        target_pi[i, s.actions] = s.probs
        legal_mask[i, s.actions] = True
        target_v[i] = s.value

    return (
        torch.from_numpy(states),
        torch.from_numpy(target_pi),
        torch.from_numpy(legal_mask),
        torch.from_numpy(target_v),
    )


def train_network(
    net: AlphaZeroNet,
    optimizer: torch.optim.Optimizer,
    scaler: Optional[torch.amp.GradScaler],
    samples: Sequence[TrainingSample],
    action_size: int,
    device: torch.device,
    batch_size: int = 128,
    epochs: int = 3,
    use_amp: bool = False,
    rng: Optional[random.Random] = None,
    max_steps: int = 0,
) -> Tuple[float, float]:
    """Run up to `epochs` (or `max_steps` minibatches if >0) of SGD on AlphaZero loss."""
    if not samples:
        return 0.0, 0.0

    net.train()
    indices = list(range(len(samples)))
    py_rng = rng if rng is not None else random.Random()

    total_p_loss = 0.0
    total_v_loss = 0.0
    steps = 0

    for _ in range(epochs):
        py_rng.shuffle(indices)
        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            if len(batch_idx) < 4 and len(indices) >= 4:
                continue
            batch = [samples[k] for k in batch_idx]
            x, target_pi, legal_mask, target_v = _make_batch(batch, action_size)
            x = x.to(device)
            target_pi = target_pi.to(device)
            legal_mask = legal_mask.to(device)
            target_v = target_v.to(device)

            optimizer.zero_grad(set_to_none=True)

            if use_amp and device.type == "cuda" and scaler is not None:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits, values = net(x)
                    masked_logits = logits.masked_fill(~legal_mask, -1e4)
                    log_probs = F.log_softmax(masked_logits, dim=-1)
                    p_loss = -(target_pi * log_probs).sum(dim=-1).mean()
                    v_loss = F.mse_loss(values, target_v)
                    loss = p_loss + v_loss
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits, values = net(x)
                masked_logits = logits.masked_fill(~legal_mask, -1e9)
                log_probs = F.log_softmax(masked_logits, dim=-1)
                p_loss = -(target_pi * log_probs).sum(dim=-1).mean()
                v_loss = F.mse_loss(values, target_v)
                loss = p_loss + v_loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optimizer.step()

            total_p_loss += float(p_loss.item())
            total_v_loss += float(v_loss.item())
            steps += 1
            if max_steps > 0 and steps >= max_steps:
                return total_p_loss / steps, total_v_loss / steps

    return total_p_loss / max(1, steps), total_v_loss / max(1, steps)


def build_anchors(max_ab_depth: int) -> List[Agent]:
    anchors: List[Agent] = [RandomBot(), GreedyBot()]
    for d in range(1, max_ab_depth + 1):
        anchors.append(AlphaBetaBot(depth=d, noise_cp=5, name=f"AB-d{d}"))
    return anchors


def evaluate_checkpoint(
    net: AlphaZeroNet,
    iter_idx: int,
    preset_name: str,
    anchors: Sequence[Agent],
    prev_agent: Optional[Agent],
    all_records: List[MatchRecord],
    device: torch.device,
    eval_sims: int,
    eval_games: int,
    use_amp: bool,
    seed: int,
) -> Tuple[float, Dict[str, float], Dict[str, float]]:
    """Play Arena matches against anchors (+ previous checkpoint) and re-fit global Elo."""
    tag = f"AZ-iter{iter_idx:03d}"
    az_agent = AlphaZeroAgent(
        net=net,
        device=device,
        num_sims=eval_sims,
        use_amp=use_amp,
        name=tag,
    )

    win_rates: Dict[str, float] = {}
    opponents: List[Agent] = list(anchors)
    if prev_agent is not None:
        opponents.append(prev_agent)

    records = play_multi_match(
        az_agent,
        opponents,
        preset_name=preset_name,
        num_games_per_opp=eval_games,
        opening_plies=2,
        seed=seed + iter_idx * 101,
    )
    for rec in records:
        all_records.append(rec)
        win_rates[rec.player_b] = round(rec.win_rate_a, 3)

    elos = fit_elo_ratings(all_records, anchor_name=anchors[0].name, anchor_elo=0.0)
    return elos.get(tag, 0.0), win_rates, elos


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Mini-AlphaZero M×N Chess Trainer")
    p.add_argument("--preset", default="mini-6x6", choices=sorted(PRESETS.keys()))
    p.add_argument("--run-name", default="pure_6x6")
    p.add_argument("--runs-dir", default="runs")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    p.add_argument("--seed", type=int, default=42)

    # Model
    p.add_argument("--blocks", type=int, default=4)
    p.add_argument("--channels", type=int, default=64)
    p.add_argument("--policy-dim", type=int, default=32)
    p.add_argument("--resume-weights", type=str, default=None, help="Load initial weights (even from another board size)")

    p.add_argument("--resume", action="store_true", help="Resume an existing run from runs/<run-name>/resume_state.pt (cross-device MPS<->CUDA<->CPU)")

    # Self-play & training
    p.add_argument("--iters", type=int, default=40)
    p.add_argument("--games-per-iter", type=int, default=128)
    p.add_argument("--num-parallel", type=int, default=32)
    p.add_argument("--workers", type=int, default=1, help="Number of parallel CPU MCTS worker processes feeding the central GPU server (e.g. 4-8 on desktop)")
    p.add_argument("--sims", type=int, default=64)
    p.add_argument("--fast-sims", type=int, default=0, help="KataGo playout cap randomization: fast-move sim count (e.g. 24; 0 disables)")
    p.add_argument("--full-prob", type=float, default=1.0, help="KataGo playout cap randomization: probability of full-sim recorded move (e.g. 0.25)")
    p.add_argument("--no-tree-reuse", action="store_true", help="Disable MCTS subtree reuse across consecutive moves")
    p.add_argument("--c-puct", type=float, default=1.5)
    p.add_argument("--temp-plies", type=int, default=8)
    p.add_argument("--buffer-size", type=int, default=50_000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--max-train-steps", type=int, default=300, help="Cap gradient steps per RL iteration (0 = uncapped full epochs; keeps iter time constant as buffer grows)")
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)

    # Optional AlphaGo-style warm-start
    p.add_argument("--warmstart", action="store_true", help="Pre-train on teacher games (built-in AB or external UCI engine) before RL")
    p.add_argument("--warmstart-uci", type=str, default=None, help="Path to Stockfish (8x8) or Fairy-Stockfish (6x6/8x8/10x10) UCI binary")
    p.add_argument("--warmstart-games", type=int, default=300)
    p.add_argument("--warmstart-depth", type=int, default=2)
    p.add_argument("--warmstart-movetime-ms", type=int, default=0, help="If >0, use UCI 'go movetime <ms>' instead of --warmstart-depth")
    p.add_argument("--warmstart-epochs", type=int, default=6)

    # Arena Elo evaluation
    p.add_argument("--eval-every", type=int, default=2)
    p.add_argument("--eval-games", type=int, default=16)
    p.add_argument("--eval-sims", type=int, default=48)
    p.add_argument("--anchor-games", type=int, default=20)
    p.add_argument("--max-ab-depth", type=int, default=2)
    return p.parse_args(argv)


def _save_resume_state(
    path: Path,
    iter_idx: int,
    net: AlphaZeroNet,
    optimizer: torch.optim.Optimizer,
    replay_buffer: Deque[TrainingSample],
    all_records: List[MatchRecord],
    prev_ckpt_name: str,
    wall_sec: float,
    preset: str,
) -> None:
    """Atomically save full training state on CPU tensors so it resumes cleanly on any device (MPS <-> CUDA <-> CPU)."""
    cpu_model = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    opt_state = optimizer.state_dict()
    cpu_opt_state = {
        "state": {
            k: {sk: (sv.detach().cpu() if torch.is_tensor(sv) else sv) for sk, sv in v.items()}
            for k, v in opt_state["state"].items()
        },
        "param_groups": opt_state["param_groups"],
    }
    payload = {
        "iter": iter_idx,
        "preset": preset,
        "net_config": net.config,
        "model_state_dict": cpu_model,
        "optimizer_state_dict": cpu_opt_state,
        "replay_buffer": list(replay_buffer),
        "all_records": [
            {
                "player_a": r.player_a,
                "player_b": r.player_b,
                "wins_a": r.wins_a,
                "draws": r.draws,
                "wins_b": r.wins_b,
            }
            for r in all_records
        ],
        "prev_ckpt_name": prev_ckpt_name,
        "wall_sec": wall_sec,
    }
    tmp_path = path.with_suffix(".pt.tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    py_rng = random.Random(args.seed)

    device = select_device(args.device)
    use_amp = device.type == "cuda"
    run_dir = Path(args.runs_dir) / args.run_name
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    resume_path = run_dir / "resume_state.pt"

    probe_env = ChessEnv.from_preset(args.preset)
    action_size = probe_env.action_size
    anchors = build_anchors(args.max_ab_depth)
    mcts_cfg = MCTSConfig(
        num_sims=args.sims,
        c_puct=args.c_puct,
        temp_plies=args.temp_plies,
        fast_sims=args.fast_sims,
        full_prob=args.full_prob,
        tree_reuse=not args.no_tree_reuse,
    )
    backend_str = "C++" if HAS_CPP_BACKEND else "Python"

    def _log_metric(row: Dict) -> None:
        with metrics_path.open("a") as f:
            f.write(json.dumps(row) + "\n")

    t_start = time.time()
    wall_offset = 0.0
    start_iter = 1

    if args.resume:
        if not resume_path.exists():
            raise FileNotFoundError(
                f"Cannot --resume: {resume_path} not found. Copy the entire runs/{args.run_name}/ folder first."
            )
        state = torch.load(resume_path, map_location=device, weights_only=False)
        net = AlphaZeroNet(**state["net_config"]).to(device)
        net.load_state_dict(state["model_state_dict"])
        optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        optimizer.load_state_dict(state["optimizer_state_dict"])
        # Re-apply CLI --lr / --weight-decay so resumed runs can anneal the learning rate
        for pg in optimizer.param_groups:
            pg["lr"] = args.lr
            pg["weight_decay"] = args.weight_decay
        # Ensure optimizer state tensors live on target device (MPS <-> CUDA <-> CPU)
        for opt_s in optimizer.state.values():
            for k, v in opt_s.items():
                if torch.is_tensor(v):
                    opt_s[k] = v.to(device)
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        replay_buffer: Deque[TrainingSample] = deque(state["replay_buffer"], maxlen=args.buffer_size)
        all_records = [MatchRecord(**r) for r in state["all_records"]]
        prev_ckpt_path = ckpt_dir / state["prev_ckpt_name"]
        wall_offset = float(state.get("wall_sec", 0.0))
        start_iter = int(state["iter"]) + 1

        print(
            f"Resumed Mini-AlphaZero | backend={backend_str} | run={args.run_name} | preset={args.preset} | "
            f"device={device} (amp={use_amp}) | starting at iter {start_iter}/{args.iters} | "
            f"buffer={len(replay_buffer):,} | matches={len(all_records)}"
        )
    else:
        # Initialize or load M×N-agnostic network (auto-expands if target blocks/channels > source)
        if args.resume_weights:
            net, _ = AlphaZeroNet.load_expanded_checkpoint(
                args.resume_weights,
                target_channels=args.channels,
                target_blocks=args.blocks,
                target_policy_dim=args.policy_dim,
                device=device,
            )
            print(
                f"Loaded/expanded weights from {args.resume_weights} -> "
                f"{args.blocks}x{args.channels} ({net.num_parameters():,} params)"
            )
        else:
            net = AlphaZeroNet(
                channels=args.channels,
                num_blocks=args.blocks,
                policy_dim=args.policy_dim,
            ).to(device)

        optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
        scaler = torch.amp.GradScaler("cuda") if use_amp else None

        print(
            f"Mini-AlphaZero | backend={backend_str} | preset={args.preset} ({probe_env.rows}x{probe_env.cols}) | "
            f"device={device} (amp={use_amp}) | params={net.num_parameters():,} | "
            f"mode={'WARMSTART' if args.warmstart else 'PURE'}"
        )

        # Save run config
        (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

        # 1. Calibrate fixed Elo anchors once
        print(f"Calibrating Elo anchors: {[a.name for a in anchors]} ({args.anchor_games} games/pair)...")
        all_records, anchor_elos = calibrate_anchors(
            anchors,
            preset_name=args.preset,
            games_per_pair=args.anchor_games,
            seed=args.seed + 1000,
        )
        print("Anchor Elos:", anchor_elos)
        (run_dir / "anchors.json").write_text(json.dumps(anchor_elos, indent=2))

        replay_buffer = deque(maxlen=args.buffer_size)

        # 2. Optional supervised warm-start before Iteration 0 evaluation
        ws_p_loss, ws_v_loss = 0.0, 0.0
        if args.warmstart:
            t_ws = time.time()
            if args.warmstart_uci:
                print(
                    f"Generating {args.warmstart_games} UCI warm-start games "
                    f"via {args.warmstart_uci}..."
                )
                ws_samples, ws_stats = generate_warmstart_uci(
                    preset_name=args.preset,
                    engine_path=args.warmstart_uci,
                    num_games=args.warmstart_games,
                    depth=args.warmstart_depth,
                    movetime_ms=args.warmstart_movetime_ms,
                    seed=args.seed + 7,
                )
            else:
                print(
                    f"Generating {args.warmstart_games} warm-start teacher games "
                    f"(AB-d{args.warmstart_depth})..."
                )
                ws_samples, ws_stats = generate_warmstart_samples(
                    preset_name=args.preset,
                    num_games=args.warmstart_games,
                    teacher_depth=args.warmstart_depth,
                    seed=args.seed + 7,
                )
            # Do not keep teacher samples in the RL replay buffer so RL doesn't overfit them
            ws_p_loss, ws_v_loss = train_network(
                net,
                optimizer,
                scaler,
                ws_samples,
                action_size=action_size,
                device=device,
                batch_size=args.batch_size,
                epochs=args.warmstart_epochs,
                use_amp=use_amp,
                rng=py_rng,
                max_steps=0,
            )
            print(
                f"Warm-start done in {time.time() - t_ws:.1f}s | {ws_stats} | "
                f"p_loss={ws_p_loss:.3f} v_loss={ws_v_loss:.3f}"
            )

        # Clear metrics file for a fresh run
        metrics_path.write_text("")

        # 3. Evaluate Iteration 0 baseline (random net or warm-started net)
        elo0, wr0, _ = evaluate_checkpoint(
            net,
            iter_idx=0,
            preset_name=args.preset,
            anchors=anchors,
            prev_agent=None,
            all_records=all_records,
            device=device,
            eval_sims=args.eval_sims,
            eval_games=args.eval_games,
            use_amp=use_amp,
            seed=args.seed,
        )
        net.save_checkpoint(ckpt_dir / "iter_000.pt", extra={"iter": 0, "elo": elo0, "preset": args.preset})
        net.save_checkpoint(ckpt_dir / "latest.pt", extra={"iter": 0, "elo": elo0, "preset": args.preset})
        _log_metric(
            {
                "iter": 0,
                "wall_sec": round(time.time() - t_start, 1),
                "elo": elo0,
                "win_rates": wr0,
                "p_loss": round(ws_p_loss, 4),
                "v_loss": round(ws_v_loss, 4),
                "buffer_len": len(replay_buffer),
            }
        )
        print(f"[Iter 00/{args.iters:02d}] Elo={elo0:6.1f} | win_rates={wr0}")

        prev_ckpt_path = ckpt_dir / "iter_000.pt"
        _save_resume_state(
            resume_path,
            iter_idx=0,
            net=net,
            optimizer=optimizer,
            replay_buffer=replay_buffer,
            all_records=all_records,
            prev_ckpt_name=prev_ckpt_path.name,
            wall_sec=time.time() - t_start,
            preset=args.preset,
        )

    # 4. Main AlphaZero Self-Play -> Train -> Arena loop
    for it in range(start_iter, args.iters + 1):
        t_it = time.time()

        # Self-play
        new_samples, sp_stats = run_self_play_games(
            preset_name=args.preset,
            net=net,
            device=device,
            num_games=args.games_per_iter,
            num_parallel=args.num_parallel,
            config=mcts_cfg,
            use_amp=use_amp,
            seed=args.seed + it * 997,
            num_workers=args.workers,
        )
        replay_buffer.extend(new_samples)

        # Train on replay buffer (capped at --max-train-steps for constant iter time)
        p_loss, v_loss = train_network(
            net,
            optimizer,
            scaler,
            list(replay_buffer),
            action_size=action_size,
            device=device,
            batch_size=args.batch_size,
            epochs=args.epochs,
            use_amp=use_amp,
            rng=py_rng,
            max_steps=args.max_train_steps,
        )

        elo_val: Optional[float] = None
        win_rates: Dict[str, float] = {}

        if it % args.eval_every == 0 or it == args.iters:
            print(
                f"  -> Iter {it:02d}: self-play + train done in {time.time() - t_it:.1f}s, running Arena eval...",
                flush=True,
            )
            prev_net, prev_extra = AlphaZeroNet.load_checkpoint(prev_ckpt_path, device=device)
            prev_tag = f"AZ-iter{prev_extra.get('iter', 0):03d}"
            prev_agent = AlphaZeroAgent(
                net=prev_net,
                device=device,
                num_sims=args.eval_sims,
                use_amp=use_amp,
                name=prev_tag,
            )
            elo_val, win_rates, full_elos = evaluate_checkpoint(
                net,
                iter_idx=it,
                preset_name=args.preset,
                anchors=anchors,
                prev_agent=prev_agent,
                all_records=all_records,
                device=device,
                eval_sims=args.eval_sims,
                eval_games=args.eval_games,
                use_amp=use_amp,
                seed=args.seed,
            )
            ckpt_file = ckpt_dir / f"iter_{it:03d}.pt"
            net.save_checkpoint(ckpt_file, extra={"iter": it, "elo": elo_val, "preset": args.preset})
            prev_ckpt_path = ckpt_file

            # Update anchor Elos with latest joint Bradley-Terry fit
            updated_anchors = {a.name: full_elos[a.name] for a in anchors if a.name in full_elos}
            (run_dir / "anchors.json").write_text(json.dumps(updated_anchors, indent=2))

        net.save_checkpoint(
            ckpt_dir / "latest.pt",
            extra={"iter": it, "elo": elo_val, "preset": args.preset},
        )

        cum_wall = wall_offset + (time.time() - t_start)
        _save_resume_state(
            resume_path,
            iter_idx=it,
            net=net,
            optimizer=optimizer,
            replay_buffer=replay_buffer,
            all_records=all_records,
            prev_ckpt_name=prev_ckpt_path.name,
            wall_sec=cum_wall,
            preset=args.preset,
        )

        row = {
            "iter": it,
            "wall_sec": round(cum_wall, 1),
            "iter_sec": round(time.time() - t_it, 1),
            "games": sp_stats.games,
            "w_d_b": [sp_stats.white_wins, sp_stats.draws, sp_stats.black_wins],
            "avg_plies": round(sp_stats.avg_plies, 1),
            "p_loss": round(p_loss, 4),
            "v_loss": round(v_loss, 4),
            "elo": elo_val,
            "win_rates": win_rates,
            "buffer_len": len(replay_buffer),
        }
        _log_metric(row)

        elo_str = f"Elo={elo_val:6.1f} wr={win_rates}" if elo_val is not None else "Elo=  (skip)"
        print(
            f"[Iter {it:02d}/{args.iters:02d}] "
            f"W/D/B={sp_stats.white_wins}/{sp_stats.draws}/{sp_stats.black_wins} "
            f"ply={sp_stats.avg_plies:4.1f} | p={p_loss:.3f} v={v_loss:.3f} | "
            f"{elo_str} | {row['iter_sec']:.1f}s"
        )


if __name__ == "__main__":
    main()
