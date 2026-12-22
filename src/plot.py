"""Plot Elo curves (including Pure vs. Warm-Start overlays) and opening policy heatmaps."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .env import ChessEnv
from .net import AlphaZeroNet, select_device


def load_run(run_dir: Path) -> tuple[List[dict], Dict[str, float], dict]:
    metrics = []
    m_path = run_dir / "metrics.jsonl"
    if m_path.exists():
        for line in m_path.read_text().splitlines():
            if line.strip():
                metrics.append(json.loads(line))
    anchors = json.loads((run_dir / "anchors.json").read_text()) if (run_dir / "anchors.json").exists() else {}
    config = json.loads((run_dir / "config.json").read_text()) if (run_dir / "config.json").exists() else {}
    return metrics, anchors, config


def plot_runs(run_dirs: Sequence[Path], out_path: Path) -> None:
    fig, (ax_elo, ax_loss) = plt.subplots(1, 2, figsize=(13, 5))
    colors = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626"]

    # Draw anchor horizontal reference lines from the first run
    _, ref_anchors, ref_cfg = load_run(run_dirs[0])
    for name, val in sorted(ref_anchors.items(), key=lambda kv: kv[1]):
        ax_elo.axhline(val, linestyle="--", linewidth=1.0, alpha=0.55, color="#64748b")
        ax_elo.text(0.05, val + 12, f"{name} ({val:.0f})", fontsize=8, color="#475569")

    for idx, rdir in enumerate(run_dirs):
        metrics, _, cfg = load_run(rdir)
        color = colors[idx % len(colors)]
        mode = "Warm-Start" if cfg.get("warmstart") else "Pure AZ"
        label = f"{rdir.name} ({mode})"

        elo_pts = [(m["iter"], m["elo"]) for m in metrics if m.get("elo") is not None]
        if elo_pts:
            xs, ys = zip(*elo_pts)
            ax_elo.plot(xs, ys, marker="o", linewidth=2.2, label=label, color=color)

        loss_pts = [(m["iter"], m["p_loss"], m["v_loss"]) for m in metrics if m["iter"] > 0]
        if loss_pts:
            xs, ps, vs = zip(*loss_pts)
            ax_loss.plot(xs, ps, linewidth=2.0, label=f"{rdir.name} policy", color=color)
            ax_loss.plot(xs, vs, linewidth=1.6, linestyle=":", label=f"{rdir.name} value", color=color)

    preset = ref_cfg.get("preset", "M×N")
    ax_elo.set_title(f"Mini-AlphaZero Elo Progression ({preset})")
    ax_elo.set_xlabel("Iteration")
    ax_elo.set_ylabel("Elo (anchored at Random = 0)")
    ax_elo.grid(True, alpha=0.25)
    ax_elo.legend(loc="lower right", fontsize=9)

    ax_loss.set_title("Training Losses (Policy CE & Value MSE)")
    ax_loss.set_xlabel("Iteration")
    ax_loss.set_ylabel("Loss")
    ax_loss.grid(True, alpha=0.25)
    ax_loss.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved Elo & loss plot -> {out_path}")


def plot_opening_heatmap(ckpt_path: Path, preset_name: str, out_path: Path) -> None:
    device = select_device("auto")
    net, extra = AlphaZeroNet.load_checkpoint(ckpt_path, device=device)
    env = ChessEnv.from_preset(preset_name)
    state = env.encode_canonical()[None, ...]
    logits_b, val_b = net.predict_batch(state, device=device)

    legal = env.legal_canonical_actions()
    l_vals = logits_b[0][legal].astype(np.float64)
    l_vals -= np.max(l_vals)
    probs = np.exp(l_vals)
    probs /= np.sum(probs)

    dest_heat = np.zeros((env.rows, env.cols), dtype=np.float32)
    top_moves = []
    for a, p in zip(legal, probs):
        fsq, tsq = env.canonical_action_to_move(a)
        tr, tc = divmod(tsq, env.cols)
        dest_heat[tr, tc] += float(p)
        top_moves.append((float(p), env.move_to_uci(fsq, tsq)))
    top_moves.sort(reverse=True)

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    im = ax.imshow(dest_heat, cmap="magma", interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Destination Probability")
    ax.set_xticks(range(env.cols))
    ax.set_xticklabels([chr(97 + c) for c in range(env.cols)])
    ax.set_yticks(range(env.rows))
    ax.set_yticklabels([str(env.rows - r) for r in range(env.rows)])

    top_str = ", ".join(f"{u}:{p:.0%}" for p, u in top_moves[:5])
    ax.set_title(
        f"Opening Policy Heatmap ({preset_name}, iter={extra.get('iter', '?')})\n"
        f"Root v={float(val_b[0]):+.2f} | Top: {top_str}",
        fontsize=9,
    )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Saved opening policy heatmap -> {out_path}")


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Plot Mini-AlphaZero Elo curves and heatmaps")
    p.add_argument("--runs", nargs="+", required=True, help="One or more run directories")
    p.add_argument("--out", default="elo_comparison.png")
    p.add_argument("--heatmap-ckpt", type=str, default=None)
    p.add_argument("--heatmap-preset", type=str, default=None)
    p.add_argument("--heatmap-out", default="opening_policy.png")
    return p.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = parse_args(argv)
    run_dirs = [Path(r) for r in args.runs]
    plot_runs(run_dirs, Path(args.out))

    if args.heatmap_ckpt:
        ckpt = Path(args.heatmap_ckpt)
        preset = args.heatmap_preset
        if preset is None:
            _, _, cfg = load_run(run_dirs[0])
            preset = cfg.get("preset", "mini-6x6")
        plot_opening_heatmap(ckpt, preset, Path(args.heatmap_out))


if __name__ == "__main__":
    main()
