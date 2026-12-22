"""Board-size-agnostic Policy + Value ResNet for M×N chess AlphaZero.

Architecture highlights:
  - Conv2d(3×3) residual trunk: inherently independent of board height/width.
  - Value head: Global Avg + Global Max pooling -> MLP -> tanh in [-1, +1].
  - Policy head: Factorized bilinear attention (Q @ K^T / sqrt(d)) over all
    (H*W) × (H*W) square pairs. Zero hardcoded board dimensions in weights.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .env import NUM_INPUT_PLANES


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + x, inplace=True)


class AlphaZeroNet(nn.Module):
    """M×N-agnostic Policy + Value ResNet."""

    def __init__(
        self,
        in_channels: int = NUM_INPUT_PLANES,
        channels: int = 64,
        num_blocks: int = 4,
        policy_dim: int = 32,
    ) -> None:
        super().__init__()
        self.config: Dict[str, int] = {
            "in_channels": in_channels,
            "channels": channels,
            "num_blocks": num_blocks,
            "policy_dim": policy_dim,
        }
        self.policy_dim = policy_dim

        # Shared convolutional trunk
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.ModuleList([ResidualBlock(channels) for _ in range(num_blocks)])

        # Size-agnostic Value head (Global Avg + Global Max Pooling)
        self.val_conv = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.val_fc1 = nn.Linear(64, 64)
        self.val_fc2 = nn.Linear(64, 1)

        # Size-agnostic Policy head (Factorized Q @ K^T bilinear attention over squares)
        self.pol_conv = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )
        self.pol_from = nn.Conv2d(channels, policy_dim, kernel_size=1)
        self.pol_to = nn.Conv2d(channels, policy_dim, kernel_size=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass on (B, C_in, H, W) tensor of arbitrary H, W.

        Returns:
            policy_logits: (B, (H*W)*(H*W)) unnormalized logits over (from_sq, to_sq)
            values:        (B,) scalar evaluations in [-1, +1]
        """
        b, _, h, w = x.shape
        n_sq = h * w

        h_feat = self.stem(x)
        for blk in self.blocks:
            h_feat = blk(h_feat)

        # Value head
        v = self.val_conv(h_feat)
        v_avg = v.mean(dim=(2, 3))
        v_max = v.amax(dim=(2, 3))
        v_cat = torch.cat([v_avg, v_max], dim=1)
        v_out = torch.tanh(self.val_fc2(F.relu(self.val_fc1(v_cat), inplace=True))).squeeze(-1)

        # Policy head
        p = self.pol_conv(h_feat)
        q = self.pol_from(p).reshape(b, self.policy_dim, n_sq).transpose(1, 2)  # (B, N, d)
        k = self.pol_to(p).reshape(b, self.policy_dim, n_sq)                    # (B, d, N)
        logits = torch.bmm(q, k) / math.sqrt(self.policy_dim)                   # (B, N, N)
        logits = logits.reshape(b, n_sq * n_sq)

        return logits, v_out

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def predict_batch(
        self,
        states: np.ndarray,
        device: torch.device,
        use_amp: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Run batched inference on numpy array (B, 19, H, W)."""
        was_training = self.training
        if was_training:
            self.eval()
        x = torch.from_numpy(states).to(device, non_blocking=False)
        if use_amp and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits, values = self(x)
            logits = logits.float()
            values = values.float()
        else:
            logits, values = self(x)
        if was_training:
            self.train()
        return logits.cpu().numpy(), values.cpu().numpy()

    def save_checkpoint(self, path: str | Path, extra: Dict[str, Any] | None = None) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "config": self.config,
            "state_dict": self.state_dict(),
        }
        if extra:
            payload["extra"] = extra
        torch.save(payload, path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        device: torch.device | str = "cpu",
    ) -> Tuple["AlphaZeroNet", Dict[str, Any]]:
        payload = torch.load(path, map_location=device, weights_only=False)
        net = cls(**payload["config"])
        net.load_state_dict(payload["state_dict"])
        net.to(device)
        return net, payload.get("extra", {})

    @classmethod
    def load_expanded_checkpoint(
        cls,
        path: str | Path,
        target_channels: int,
        target_blocks: int,
        target_policy_dim: int = 32,
        device: torch.device | str = "cpu",
    ) -> Tuple["AlphaZeroNet", Dict[str, Any]]:
        """Load a smaller checkpoint into a larger (wider/deeper) AlphaZeroNet while
        preserving its exact initial output function (Net2Net + Zero-Init Residual blocks).

        Allows e.g. expanding a trained 4x64 (6x6) net into 6x96 (8x8) or 8x128 (10x10)
        without losing Iter-0 playing strength.
        """
        payload = torch.load(path, map_location="cpu", weights_only=False)
        src_cfg = payload["config"]
        c_old = int(src_cfg["channels"])
        b_old = int(src_cfg["num_blocks"])
        d_old = int(src_cfg["policy_dim"])
        in_ch = int(src_cfg["in_channels"])

        if target_channels < c_old or target_blocks < b_old or target_policy_dim < d_old:
            raise ValueError(
                f"Target ({target_blocks}x{target_channels}, d={target_policy_dim}) must be >= "
                f"source ({b_old}x{c_old}, d={d_old})."
            )

        if target_channels == c_old and target_blocks == b_old and target_policy_dim == d_old:
            return cls.load_checkpoint(path, device=device)

        src = cls(**src_cfg)
        src.load_state_dict(payload["state_dict"])
        dst = cls(
            in_channels=in_ch,
            channels=target_channels,
            num_blocks=target_blocks,
            policy_dim=target_policy_dim,
        )

        with torch.no_grad():
            def _copy_bn(dst_bn: nn.BatchNorm2d, src_bn: nn.BatchNorm2d, n: int) -> None:
                dst_bn.weight[:n].copy_(src_bn.weight)
                dst_bn.bias[:n].copy_(src_bn.bias)
                dst_bn.running_mean[:n].copy_(src_bn.running_mean)
                dst_bn.running_var[:n].copy_(src_bn.running_var)
                if dst_bn.num_batches_tracked is not None and src_bn.num_batches_tracked is not None:
                    dst_bn.num_batches_tracked.copy_(src_bn.num_batches_tracked)
                if dst_bn.num_features > n:
                    dst_bn.weight[n:].zero_()
                    dst_bn.bias[n:].zero_()
                    dst_bn.running_mean[n:].zero_()
                    dst_bn.running_var[n:].fill_(1.0)

            def _copy_conv_expand(dst_conv: nn.Conv2d, src_conv: nn.Conv2d, out_old: int, in_old: int) -> None:
                dst_conv.weight.mul_(0.01)
                dst_conv.weight[:out_old, :in_old].copy_(src_conv.weight)
                if dst_conv.weight.shape[1] > in_old:
                    dst_conv.weight[:out_old, in_old:].zero_()
                if dst_conv.bias is not None and src_conv.bias is not None:
                    dst_conv.bias.zero_()
                    dst_conv.bias[:out_old].copy_(src_conv.bias)

            # 1. Stem
            dst.stem[0].weight.mul_(0.01)
            dst.stem[0].weight[:c_old].copy_(src.stem[0].weight)
            _copy_bn(dst.stem[1], src.stem[1], c_old)

            # 2. Existing residual blocks (preserve old channels, zero-gate new channels)
            for i in range(b_old):
                _copy_conv_expand(dst.blocks[i].conv1, src.blocks[i].conv1, c_old, c_old)
                _copy_bn(dst.blocks[i].bn1, src.blocks[i].bn1, c_old)
                _copy_conv_expand(dst.blocks[i].conv2, src.blocks[i].conv2, c_old, c_old)
                _copy_bn(dst.blocks[i].bn2, src.blocks[i].bn2, c_old)

            # 3. New residual blocks: zero-init bn2 so each new block starts as exact identity
            for i in range(b_old, target_blocks):
                dst.blocks[i].bn2.weight.zero_()
                dst.blocks[i].bn2.bias.zero_()

            # 4. Value head
            dst.val_conv[0].weight.zero_()
            dst.val_conv[0].weight[:, :c_old].copy_(src.val_conv[0].weight)
            dst.val_conv[1].load_state_dict(src.val_conv[1].state_dict())
            dst.val_fc1.load_state_dict(src.val_fc1.state_dict())
            dst.val_fc2.load_state_dict(src.val_fc2.state_dict())

            # 5. Policy head
            _copy_conv_expand(dst.pol_conv[0], src.pol_conv[0], c_old, c_old)
            _copy_bn(dst.pol_conv[1], src.pol_conv[1], c_old)

            scale = (target_policy_dim / d_old) ** 0.25
            for dst_head, src_head in ((dst.pol_from, src.pol_from), (dst.pol_to, src.pol_to)):
                dst_head.weight.zero_()
                dst_head.weight[:d_old, :c_old].copy_(src_head.weight * scale)
                dst_head.bias.zero_()
                dst_head.bias[:d_old].copy_(src_head.bias * scale)

        dst.to(device)
        return dst, payload.get("extra", {})
