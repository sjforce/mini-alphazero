# Mini-AlphaZero (`M×N` Chess)

A clean, hackable, **board-size-agnostic** PyTorch implementation of **AlphaZero** for generalized `M×N` chess variants (`5×5` Gardner, `6×6` Los Alamos, `8×8` Classic, `10×8` Capablanca, and `10×10` Grand Chess with Archbishop & Chancellor).

Designed so you can **watch Elo climb live** from pure random play to beating Alpha-Beta engines in 30–90 minutes on `6×6`, and compare **Pure AlphaZero (tabula rasa)** against **Warm-Started AlphaZero (AlphaGo-style)** on the same Elo chart.

## Key Features
- **Size-Agnostic Policy + Value ResNet (`src/net.py`)**: Conv trunk + Global Avg/Max Pool value head + Factorized `Q @ Kᵀ` attention policy head. Zero hardcoded board dimensions—one model architecture runs on any `H × W` board.
- **Batched Parallel PUCT MCTS (`src/mcts.py`)**: Plays 32–128 games in lockstep and batches leaf evaluations into a single GPU forward pass (works cleanly on CUDA, Apple MPS, and CPU with zero multiprocessing headaches).
- **Anchored Elo Ladder (`src/baselines.py`, `src/arena.py`)**: Calibrates `Random` (0 Elo), `Greedy`, and `Alpha-Beta d1–d4` plus past checkpoints using logistic MLE Elo so you track true playing strength rather than noisy RL loss.
- **`--warmstart` Mode (`src/warmstart.py`)**: Pre-train for a few minutes on Alpha-Beta games before launching MCTS self-play, then overlay both curves.

## Setup

### RTX 3080 Desktop (CUDA) or MacBook Air (Apple Silicon MPS)
```bash
python3 -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```
*(On Windows/Linux with an NVIDIA RTX 3080, install CUDA-enabled PyTorch from https://pytorch.org/get-started/locally/ if needed.)*

## Quickstart

### 1. Run Pure AlphaZero (tabula rasa) on 6×6 Los Alamos
```bash
python -m src.train \
  --preset mini-6x6 \
  --iters 40 \
  --games-per-iter 128 \
  --num-parallel 64 \
  --sims 64 \
  --run-name pure_6x6
```
*(On MacBook Air M5, `--num-parallel 32` is a great default; on RTX 3080, `--num-parallel 64` or `128` saturates the GPU well.)*

### 2. Run Warm-Started AlphaZero (AlphaGo-style) on the same board
```bash
python -m src.train \
  --preset mini-6x6 \
  --warmstart \
  --warmstart-games 400 \
  --iters 40 \
  --games-per-iter 128 \
  --num-parallel 64 \
  --sims 64 \
  --run-name warm_6x6
```

### 3. Plot Elo Comparison & Opening Policy Heatmap
```bash
python -m src.plot \
  --runs runs/pure_6x6 runs/warm_6x6 \
  --out elo_comparison.png \
  --heatmap-ckpt runs/pure_6x6/checkpoints/latest.pt \
  --heatmap-out opening_policy.png
```

### 4. Move Training Between Machines (MacBook Air → RTX 3080 Desktop)
Every iteration atomically saves `runs/<run-name>/resume_state.pt` using portable CPU tensors (model weights, AdamW optimizer state, replay buffer, anchor + match history, and iteration counter).

To train overnight on your MacBook Air and continue on your RTX 3080 desktop tomorrow:
1. Copy the folder `runs/pure_6x6/` from your MacBook to your desktop (via USB, AirDrop/iCloud, Google Drive, or `scp`).
2. On the RTX 3080 desktop, run with `--resume` (you can even bump `--iters` and `--num-parallel`!):
```bash
python -m src.train \
  --preset mini-6x6 \
  --run-name pure_6x6 \
  --resume \
  --iters 80 \
  --games-per-iter 128 \
  --num-parallel 64 \
  --sims 64
```
It will pick up right at `iter N+1` on CUDA with FP16 AMP, preserving the full replay buffer and continuous Elo curve in `metrics.jsonl`.

### 5. Try Larger Boards (Exact Same Code!)
```bash
# Classic 8×8 or Grand 10×10 (or transfer-learn from a 6×6 checkpoint via --resume-weights!)
python -m src.train --preset classic-8x8 --iters 50 --sims 100 --run-name az_8x8
python -m src.train --preset grand-10x10 --resume-weights runs/pure_6x6/checkpoints/latest.pt --iters 50 --sims 100 --run-name az_10x10_transfer
```

## Running Tests
```bash
pytest -v
```
