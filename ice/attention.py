"""
Attention implementations for IceModel.

Supports three modes selectable via IceConfig.attn_type:
  1. GQA   — Grouped Query Attention with Flash Attention 2 fallback
  2. MLA   — Multi-Latent Attention (DeepSeek-V2 style)
  3. MoDAv2— Mixture-of-Depths Attention v2 (cross-loop history)

Also includes multi-resolution RoPE for improved long-range modeling.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IceConfig

try:
    from flash_attn import flash_attn_func
    _HAS_FLASH_ATTN = True
except ImportError:
    _HAS_FLASH_ATTN = False


# ══════════════════════════════════════════════════════════════════════
# RMSNorm
# ══════════════════════════════════════════════════════════════════════

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


# ══════════════════════════════════════════════════════════════════════
# Multi-Resolution RoPE
# ══════════════════════════════════════════════════════════════════════

def precompute_mr_rope_freqs(
    dim: int,
    max_len: int,
    theta: float = 500000.0,
    num_resolutions: int = 3,
) -> list[torch.Tensor]:
    """Precompute RoPE frequencies at multiple resolutions.

    Creates `num_resolutions` sets of frequencies by scaling theta,
    enabling the model to attend to patterns at different timescales.

    Returns a list of complex tensors, each of shape (max_len, dim/2).
    """
    thetas = [theta * (2.0 ** i) for i in range(num_resolutions)]
    freqs_list = []
    for th in thetas:
        freqs = 1.0 / (th ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        t = torch.arange(max_len, dtype=torch.float32)
        freqs = torch.outer(t, freqs)
        freqs_list.append(torch.polar(torch.ones_like(freqs), freqs))
    return freqs_list


def precompute_rope_freqs(
    dim: int,
    max_len: int,
    theta: float = 500000.0,
) -> torch.Tensor:
    """Standard RoPE frequency precomputation.

    Returns complex tensor of shape (max_len, dim/2).
    """
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    t = torch.arange(max_len, dtype=torch.float32)
    freqs = torch.outer(t, freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def apply_rope(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings.

    Args:
        x: shape (B, T, H, head_dim), head_dim must be even.
        freqs_cis: shape (T, head_dim/2), complex precomputed frequencies.

    Returns rotated tensor of same shape and dtype as x.
    """
    xc = torch.view_as_complex(x.float().reshape(*x.shape[:-1], -1, 2))
    xc = xc * freqs_cis.unsqueeze(0).unsqueeze(2)
    return torch.view_as_real(xc).flatten(-2).to(x.dtype)


# ══════════════════════════════════════════════════════════════════════
# GQA — Grouped Query Attention
# ══════════════════════════════════════════════════════════════════════

class GQAttention(nn.Module):
    """Grouped Query Attention (Ainslie et al., 2023) with Flash Attention 2."""

    def __init__(self, cfg: IceConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.n_kv_groups = cfg.n_heads // cfg.n_kv_heads
        self.max_seq_len = cfg.max_seq_len
        self.dropout_p = cfg.dropout

        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        kv_cache: Optional[dict] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        H, HG = self.n_heads, self.head_dim

        # Project and reshape
        q = self.wq(x).view(B, T, self.n_heads, HG)
        k = self.wk(x).view(B, T, self.n_kv_heads, HG)
        v = self.wv(x).view(B, T, self.n_kv_heads, HG)

        # Apply RoPE to Q and K
        q = apply_rope(q, freqs_cis[:T])
        k = apply_rope(k, freqs_cis[:T])

        # Expand KV heads to match Q heads (repeat_interleave)
        k = k.repeat_interleave(self.n_kv_groups, dim=2)
        v = v.repeat_interleave(self.n_kv_groups, dim=2)

        # Handle KV cache for autoregressive decoding
        if kv_cache is not None:
            if "k" not in kv_cache:
                kv_cache["k"] = k
                kv_cache["v"] = v
            else:
                kv_cache["k"] = torch.cat([kv_cache["k"], k], dim=1)
                kv_cache["v"] = torch.cat([kv_cache["v"], v], dim=1)
            k, v = kv_cache["k"], kv_cache["v"]

        # Flash Attention or manual scaled dot-product
        if _HAS_FLASH_ATTN:
            q_b16 = q.transpose(1, 2).to(torch.bfloat16)  # (B, H, T, HG)
            k_b16 = k.transpose(1, 2).to(torch.bfloat16)
            v_b16 = v.transpose(1, 2).to(torch.bfloat16)
            attn_out = flash_attn_func(
                q_b16, k_b16, v_b16,
                dropout_p=self.dropout_p if self.training else 0.0,
                causal=True,
            )
            attn_out = attn_out.to(x.dtype)
        else:
            q = q.transpose(1, 2)  # (B, H, T, HG)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            scale = 1.0 / math.sqrt(HG)
            attn = torch.matmul(q, k.transpose(-2, -1)) * scale
            # Causal mask
            causal_mask = torch.triu(
                torch.ones(T, k.size(2), device=x.device, dtype=torch.bool),
                diagonal=1,
            )
            attn = attn.masked_fill(causal_mask[:T, :], float("-inf"))
            attn = F.softmax(attn, dim=-1)
            attn = F.dropout(attn, p=self.dropout_p, training=self.training)
            attn_out = torch.matmul(attn, v)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(attn_out)


# ══════════════════════════════════════════════════════════════════════
# MLA — Multi-Latent Attention (DeepSeek-V2)
# ══════════════════════════════════════════════════════════════════════

class MLAttention(nn.Module):
    """Multi-Latent Attention (DeepSeek-V2, 2024).

    Instead of caching full K and V (each size `n_heads × head_dim` per token),
    MLA compresses the KV path through a low-rank latent `c_kv` and only caches
    that plus the RoPE keys. At production scale this is ~10–20× smaller KV cache.
    """

    def __init__(self, cfg: IceConfig) -> None:
        super().__init__()
        self.n_heads = cfg.n_heads
        self.kv_lora_rank = cfg.kv_lora_rank
        self.qk_rope_dim = cfg.qk_rope_head_dim
        self.qk_nope_dim = cfg.qk_nope_head_dim
        self.v_dim = cfg.v_head_dim
        self.q_head_dim = cfg.qk_nope_head_dim + cfg.qk_rope_head_dim
        self.dropout_p = cfg.dropout

        # Q compression
        self.q_down = nn.Linear(cfg.dim, cfg.q_lora_rank, bias=False)
        self.q_norm = RMSNorm(cfg.q_lora_rank)
        self.q_up_nope = nn.Linear(
            cfg.q_lora_rank, cfg.n_heads * cfg.qk_nope_head_dim, bias=False
        )
        self.q_up_rope = nn.Linear(
            cfg.q_lora_rank, cfg.n_heads * cfg.qk_rope_head_dim, bias=False
        )

        # KV compression: output is [c_kv | k_rope_raw] concatenated
        self.kv_down = nn.Linear(
            cfg.dim, cfg.kv_lora_rank + cfg.qk_rope_head_dim, bias=False
        )
        self.kv_norm = RMSNorm(cfg.kv_lora_rank)
        self.kv_up = nn.Linear(
            cfg.kv_lora_rank,
            cfg.n_heads * (cfg.qk_nope_head_dim + cfg.v_head_dim),
            bias=False,
        )

        # Output projection
        self.wo = nn.Linear(cfg.n_heads * cfg.v_head_dim, cfg.dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        kv_cache: Optional[dict] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        NH = self.n_heads

        # ── Q path ──
        q = self.q_down(x)
        q = self.q_norm(q)
        q_nope = self.q_up_nope(q).view(B, T, NH, self.qk_nope_dim)
        q_rope = self.q_up_rope(q).view(B, T, NH, self.qk_rope_dim)

        # ── KV path ──
        kv = self.kv_down(x)
        c_kv = kv[..., : self.kv_lora_rank]        # latent (will be cached)
        k_rope_raw = kv[..., self.kv_lora_rank:]    # shared RoPE key dim

        # Expand k_rope to all heads and apply RoPE
        k_rope = k_rope_raw.unsqueeze(2).expand(-1, -1, NH, -1)
        k_rope = apply_rope(k_rope, freqs_cis[:T])

        # Apply RoPE to q_rope
        q_rope = apply_rope(q_rope, freqs_cis[:T])

        # Handle KV cache
        if kv_cache is not None:
            if "c_kv" not in kv_cache:
                kv_cache["c_kv"] = c_kv
                kv_cache["k_rope"] = k_rope
            else:
                kv_cache["c_kv"] = torch.cat([kv_cache["c_kv"], c_kv], dim=1)
                kv_cache["k_rope"] = torch.cat([kv_cache["k_rope"], k_rope], dim=1)
            c_kv, k_rope = kv_cache["c_kv"], kv_cache["k_rope"]

        # Reconstruct full K and V from latent c_kv
        c_kv_normed = self.kv_norm(c_kv)
        kv_up = self.kv_up(c_kv_normed).view(B, -1, NH, self.qk_nope_dim + self.v_dim)
        k_nope = kv_up[..., : self.qk_nope_dim]
        v = kv_up[..., self.qk_nope_dim:]

        # Assemble Q: [nope | rope]
        q_full = torch.cat([q_nope, q_rope], dim=-1)

        # Assemble K: [nope | rope]
        # k_rope already has NH heads; if T differs (cache case), trim
        k_rope_trimmed = k_rope[:, : c_kv.size(1)]
        k_full = torch.cat([k_nope, k_rope_trimmed], dim=-1)

        # Attention
        q_full = q_full.transpose(1, 2)  # (B, NH, Tq, head_dim_q)
        k_full = k_full.transpose(1, 2)  # (B, NH, Tk, head_dim_k)
        v = v.transpose(1, 2)            # (B, NH, Tk, v_dim)

        scale = 1.0 / math.sqrt(self.q_head_dim)
        attn = torch.matmul(q_full, k_full.transpose(-2, -1)) * scale

        # Causal mask
        if kv_cache is None:
            causal_mask = torch.triu(
                torch.ones(T, k_full.size(2), device=x.device, dtype=torch.bool),
                diagonal=1,
            )
            attn = attn.masked_fill(causal_mask[:T, :], float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = F.dropout(attn, p=self.dropout_p, training=self.training)
        attn_out = torch.matmul(attn, v)

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(attn_out)


# ══════════════════════════════════════════════════════════════════════
# MoDA v2 — Mixture-of-Depths Attention with Cross-Loop History
# ══════════════════════════════════════════════════════════════════════

class MoDAv2Attention(nn.Module):
    """Mixture-of-Depths Attention v2.

    Extends MoDA (Mixture-of-Depths Attention, arXiv 2603.15619) by
    allowing each attention head to jointly attend to:
      1. Current-layer KV pairs (causal)
      2. Depth KV pairs from ALL preceding loop iterations at the same token
         position, weighted by a learned depth decay.

    This creates a true latent-space chain-of-thought — each iteration's
    attention can "look back" at what previous reasoning steps concluded.
    """

    def __init__(self, cfg: IceConfig) -> None:
        super().__init__()
        assert cfg.dim % cfg.n_heads == 0, f"dim {cfg.dim} not divisible by n_heads {cfg.n_heads}"
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.history_window = cfg.moda_history_window
        self.depth_weight = cfg.moda_depth_weight
        self.dropout_p = cfg.dropout

        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)

        # Depth-aware bias: each head learns how much to attend to each past depth
        self.depth_bias = nn.Parameter(
            torch.zeros(self.n_heads, cfg.moda_history_window)
        )

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        depth_states: Optional[list[torch.Tensor]] = None,
        kv_cache: Optional[dict] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: current layer input, shape (B, T, dim)
            freqs_cis: RoPE frequencies for current positions
            depth_states: list of past loop iteration hidden states,
                          each of shape (B, T, dim). None for first iteration.
            kv_cache: optional KV cache for autoregressive generation.

        Returns:
            Attention output of shape (B, T, dim)
        """
        B, T, _ = x.shape
        H, HD = self.n_heads, self.head_dim

        # ── Project current layer ──
        q = self.wq(x).view(B, T, H, HD)
        k_cur = self.wk(x).view(B, T, H, HD)
        v_cur = self.wv(x).view(B, T, H, HD)

        q = apply_rope(q, freqs_cis[:T])
        k_cur = apply_rope(k_cur, freqs_cis[:T])

        # ── Collect all KV pairs (current + depth history) ──
        all_keys = [k_cur]
        all_vals = [v_cur]

        if depth_states:
            window = min(len(depth_states), self.history_window)
            for i, h_prev in enumerate(depth_states[-window:]):
                dk = self.wk(h_prev).view(B, T, H, HD)
                dv = self.wv(h_prev).view(B, T, H, HD)
                dk = apply_rope(dk, freqs_cis[:T])
                all_keys.append(dk)
                all_vals.append(dv)

        # ── Concatenate along a virtual "depth" axis ──
        # all_keys: list of (B, T, H, HD) -> stack to (B, T, H, num_depths, HD)
        num_depths = len(all_keys)
        k_stacked = torch.stack(all_keys, dim=-2)  # (B, T, H, D, HD)
        v_stacked = torch.stack(all_vals, dim=-2)

        # ── Flatten depth into sequence for unified attention ──
        # We create an extended key: (B, H, T*D, HD)
        k_all = k_stacked.permute(0, 2, 1, 3, 4).reshape(B, H, T * num_depths, HD)
        v_all = v_stacked.permute(0, 2, 1, 3, 4).reshape(B, H, T * num_depths, HD)

        q_t = q.transpose(1, 2)  # (B, H, T, HD)
        scale = 1.0 / math.sqrt(HD)

        # Compute attention scores
        scores = torch.matmul(q_t, k_all.transpose(-2, -1)) * scale  # (B, H, T, T*D)

        # ── Apply depth-aware bias ──
        # Reshape scores to (B, H, T, D, T)
        scores = scores.view(B, H, T, num_depths, T)
        depth_bias = self.depth_bias[:, :num_depths].view(1, H, 1, num_depths, 1)
        # Exponential decay: deeper states get lower weight
        depth_weights = torch.exp(-self.depth_weight * torch.arange(num_depths, device=x.device, dtype=x.dtype))
        scores = scores + depth_bias * depth_weights.view(1, 1, 1, num_depths, 1)
        scores = scores.view(B, H, T, T * num_depths)

        # ── Causal mask (only on the current-layer dimension) ──
        causal_mask = torch.triu(
            torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1
        )
        # Expand mask to cover depth dimension
        # For depth > 0 (past states), all positions are visible
        full_mask = causal_mask.unsqueeze(2).expand(T, T, num_depths).reshape(T, T * num_depths)
        scores = scores.masked_fill(full_mask[:T, :], float("-inf"))

        attn = F.softmax(scores, dim=-1)
        attn = F.dropout(attn, p=self.dropout_p, training=self.training)

        attn_out = torch.matmul(attn, v_all)  # (B, H, T, HD)
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, -1)
        return self.wo(attn_out)


# ══════════════════════════════════════════════════════════════════════
# MLCA — Multi-Level Cache Attention with dynamic compression
# ══════════════════════════════════════════════════════════════════════

class MultiLevelCache:
    """Multi-Level KV cache with progressive compression.

    Older KV entries are progressively compressed to save memory while
    preserving semantic information. Inspired by pyramid KV caching strategies
    (e.g., StreamingLLM, H2O) but with learnable compression ratios.
    """

    def __init__(self, compress_ratio: float = 0.5, max_levels: int = 3):
        self.compress_ratio = compress_ratio
        self.max_levels = max_levels
        self.levels: list[dict] = []  # Each level: {"k": tensor, "v": tensor, "size": int}
        self._current_k: Optional[torch.Tensor] = None
        self._current_v: Optional[torch.Tensor] = None
        self._current_size: int = 0

    def add(self, k: torch.Tensor, v: torch.Tensor) -> None:
        """Add new KV entries to the cache."""
        if self._current_k is None:
            self._current_k = k
            self._current_v = v
        else:
            self._current_k = torch.cat([self._current_k, k], dim=1)
            self._current_v = torch.cat([self._current_v, v], dim=1)
        self._current_size = self._current_k.size(1)

    def compress_level(self) -> None:
        """Compress the current level and push it down."""
        if self._current_k is None:
            return

        if len(self.levels) >= self.max_levels:
            # Merge oldest two levels
            oldest = self.levels.pop(0)
            next_old = self.levels.pop(0)
            merged_k = torch.cat([oldest["k"], next_old["k"]], dim=1)
            merged_v = torch.cat([oldest["v"], next_old["v"]], dim=1)
            # Compress merged
            target_size = max(1, int(merged_k.size(1) * self.compress_ratio))
            # Average pooling for compression
            if merged_k.size(1) > target_size:
                compressed_k = F.avg_pool1d(
                    merged_k.transpose(1, 2), kernel_size=2, stride=2
                ).transpose(1, 2)
                compressed_v = F.avg_pool1d(
                    merged_v.transpose(1, 2), kernel_size=2, stride=2
                ).transpose(1, 2)
                self.levels.insert(0, {"k": compressed_k, "v": compressed_v})
            else:
                self.levels.insert(0, {"k": merged_k, "v": merged_v})

        # Push current level down
        target_size = max(1, int(self._current_size * self.compress_ratio))
        if self._current_size > target_size:
            compressed_k = F.avg_pool1d(
                self._current_k.transpose(1, 2), kernel_size=2, stride=2
            ).transpose(1, 2)
            compressed_v = F.avg_pool1d(
                self._current_v.transpose(1, 2), kernel_size=2, stride=2
            ).transpose(1, 2)
            self.levels.append({"k": compressed_k, "v": compressed_v})
        else:
            self.levels.append({"k": self._current_k, "v": self._current_v})

        self._current_k = None
        self._current_v = None
        self._current_size = 0

    def get_all(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Get all cached KV pairs as single tensors."""
        all_k = []
        all_v = []
        for level in self.levels:
            all_k.append(level["k"])
            all_v.append(level["v"])
        if self._current_k is not None:
            all_k.append(self._current_k)
            all_v.append(self._current_v)
        if all_k:
            return torch.cat(all_k, dim=1), torch.cat(all_v, dim=1)
        return None, None


# ══════════════════════════════════════════════════════════════════════
# Attention factory
# ══════════════════════════════════════════════════════════════════════

def create_attention(cfg: IceConfig) -> nn.Module:
    """Create attention module based on config.attn_type."""
    if cfg.attn_type == "gqa":
        return GQAttention(cfg)
    elif cfg.attn_type == "mla":
        return MLAttention(cfg)
    elif cfg.attn_type == "moda_v2":
        return MoDAv2Attention(cfg)
    else:
        raise ValueError(f"Unknown attn_type: {cfg.attn_type}")
