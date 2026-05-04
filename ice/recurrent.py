"""
Recurrent reasoning modules for IceModel.

Key components:
  - TransformerBlock      — standard attention + FFN block
  - LTIInjection          — stable linear time-invariant state update
  - ACTHalting            — adaptive computation time halting
  - GatedDeltaLoRA        — input-dependent depth-wise LoRA adaptation
  - MSRDLoop              — Multi-Scale Recurrent Depth loop controller
  - SpeculativeUnroller   — speculative loop iteration prediction
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IceConfig
from .attention import create_attention, RMSNorm
from .moe import MoEFFN


# ══════════════════════════════════════════════════════════════════════
# Transformer Block (used in Prelude, Recurrent, Coda)
# ══════════════════════════════════════════════════════════════════════

class TransformerBlock(nn.Module):
    """Standard transformer block: attention + MoE/dense FFN with pre-norm."""

    def __init__(
        self,
        cfg: IceConfig,
        use_moe: bool = False,
    ) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(cfg.dim)
        self.attn = create_attention(cfg)
        self.ffn_norm = RMSNorm(cfg.dim)

        if use_moe:
            self.ffn = MoEFFN(cfg)
            self._use_moe = True
        else:
            # Dense SwiGLU FFN for Prelude/Coda
            hidden_dim = 4 * cfg.dim
            self.w1 = nn.Linear(cfg.dim, hidden_dim, bias=False)
            self.w2 = nn.Linear(hidden_dim, cfg.dim, bias=False)
            self.w3 = nn.Linear(cfg.dim, hidden_dim, bias=False)
            self._use_moe = False

        self.dropout = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: torch.Tensor,
        depth_states: Optional[list[torch.Tensor]] = None,
        kv_cache: Optional[dict] = None,
        use_aec: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Returns (output, balance_loss|None).
        """
        # Attention with residual
        attn_in = self.attn_norm(x)
        if hasattr(self.attn, 'forward') and 'depth_states' in self.attn.forward.__code__.co_varnames:
            attn_out = self.attn(attn_in, freqs_cis, depth_states=depth_states, kv_cache=kv_cache)
        else:
            attn_out = self.attn(attn_in, freqs_cis, kv_cache=kv_cache)
        x = x + self.dropout(attn_out)

        # FFN with residual
        ffn_in = self.ffn_norm(x)
        if self._use_moe:
            B, T, D = ffn_in.shape
            ffn_flat = ffn_in.reshape(B * T, D)
            ffn_out, balance_loss = self.ffn(ffn_flat, use_aec=use_aec)
            ffn_out = ffn_out.reshape(B, T, D)
        else:
            ffn_out = self.w2(F.silu(self.w1(ffn_in)) * self.w3(ffn_in))
            balance_loss = None
        x = x + self.dropout(ffn_out)

        return x, balance_loss


# ══════════════════════════════════════════════════════════════════════
# LTI Injection — stable state update (ParCae, Prairie et al. 2026)
# ══════════════════════════════════════════════════════════════════════

class LTIInjection(nn.Module):
    """Stable Linear Time-Invariant state injection.

    Implements: h_{t+1} = A·h_t + B·e + transformer_out

    Where A is parameterized to guarantee spectral radius ρ(A) < 1:
      A_continuous = -exp(log_A)  — always negative diagonal
      A_discrete   = exp(Δt · A_continuous) — ZOH discretization, values ∈ (0, 1)

    This guarantees unconditional stability regardless of learning rate
    or batch noise (ParCae, Prairie et al., 2026, arXiv 2604.12946).
    """

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        # Continuous-time diagonal: always negative
        self.log_A = nn.Parameter(torch.zeros(dim))
        # Input injection matrix B
        self.B = nn.Parameter(torch.zeros(dim, dim))
        nn.init.normal_(self.B, std=0.02)
        # Learned time-step for discretization
        self.dt_log = nn.Parameter(torch.zeros(1))

    def get_A(self) -> torch.Tensor:
        """Return discrete-time diagonal A with guaranteed ρ(A) < 1."""
        dt = F.softplus(self.dt_log)
        A_cont = -torch.exp(self.log_A)  # always negative
        A_disc = torch.exp(dt * A_cont)  # ∈ (0, 1)
        return A_disc

    def forward(
        self,
        h: torch.Tensor,
        e: torch.Tensor,
        transformer_out: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            h: previous hidden state (B, T, dim)
            e: encoded input from Prelude (B, T, dim)
            transformer_out: output from the transformer block (B, T, dim)

        Returns:
            h_{t+1} = A·h_t + B·e + transformer_out
        """
        A = self.get_A()          # (dim,)
        # A·h_t: element-wise multiply
        ah = h * A.unsqueeze(0).unsqueeze(0)
        # B·e: matrix multiply
        be = F.linear(e, self.B)
        return ah + be + transformer_out


# ══════════════════════════════════════════════════════════════════════
# ACT Halting — Adaptive Computation Time
# ══════════════════════════════════════════════════════════════════════

class ACTHalting(nn.Module):
    """Adaptive Computation Time halting (Graves, 2016).

    A single linear layer maps (B, T, dim) → (B, T) followed by sigmoid.
    At each loop step, the scalar halting probability per position is
    accumulated. When cumulative sum exceeds cfg.act_threshold, the
    ACT remainder trick assigns the remaining probability mass as the
    final weight and the position stops contributing.

    The final output is an ACT-weighted sum of h across all iterations.
    """

    def __init__(self, dim: int, threshold: float = 0.99) -> None:
        super().__init__()
        self.threshold = threshold
        self.halt_linear = nn.Linear(dim, 1, bias=True)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Return per-position halting probabilities p_t ∈ (0, 1)."""
        return torch.sigmoid(self.halt_linear(h).squeeze(-1))


# ══════════════════════════════════════════════════════════════════════
# Gated Delta LoRA — input-dependent depth-wise adaptation
# ══════════════════════════════════════════════════════════════════════

class GatedDeltaLoRA(nn.Module):
    """Gated Depth-wise LoRA adapter.

    Standard LoRA: output = B(x @ A) * scale
    Gated DLRA:  output = B(x @ A) * scale * gate(x)

    The input-dependent gate lets the model decide how much depth-specific
    refinement to apply vs. reusing base parameters. This is critical in
    a looped model where the same weights are reused — the gate prevents
    the adapter from interfering when no depth-specific adjustment is needed.

    Architecture:
      down: shared Linear(dim, rank)  — down-project transformer output
      B:    shared parameter (rank, dim) — up-project back to full dim
      gate: Linear(dim, 1) → sigmoid  — input-dependent scaling
      scale: scalar base multiplier
    """

    def __init__(self, dim: int, rank: int, scale: float = 1.0, gated: bool = True) -> None:
        super().__init__()
        self.rank = rank
        self.scale = scale
        self.gated = gated

        self.down = nn.Linear(dim, rank, bias=False)
        # B is a parameter matrix (rank, dim), not a Linear layer
        self.B = nn.Parameter(torch.zeros(dim, rank))
        nn.init.normal_(self.B, std=0.02 / math.sqrt(rank))

        if gated:
            self.gate = nn.Sequential(
                nn.Linear(dim, dim // 4, bias=False),
                nn.SiLU(),
                nn.Linear(dim // 4, 1, bias=False),
                nn.Sigmoid(),
            )
        else:
            self.gate = None

    def forward(self, x: torch.Tensor, loop_idx: int) -> torch.Tensor:
        """
        Args:
            x: transformer block output (B, T, dim)
            loop_idx: current loop iteration index (used for modulation)

        Returns:
            LoRA delta of shape (B, T, dim)
        """
        # Down-project
        z = self.down(x)  # (B, T, rank)
        # Up-project via B
        delta = F.linear(z, self.B)  # (B, T, dim)

        # Scale
        delta = delta * (self.scale / self.rank)

        # Input-dependent gating
        if self.gated:
            g = self.gate(x)  # (B, T, 1)
            delta = delta * g

        return delta


# ══════════════════════════════════════════════════════════════════════
# MSRD Controller — Multi-Scale Recurrent Depths
# ══════════════════════════════════════════════════════════════════════

class MSRDFusion(nn.Module):
    """Fuse outputs from multiple parallel recurrent scales.

    Each scale i runs its own recurrent loop at a different effective depth
    (scale multiplier m_i). Shallower scales capture local patterns quickly;
    deeper scales perform longer reasoning chains. Outputs are fused via
    learned gating.
    """

    def __init__(self, dim: int, num_scales: int, fusion_type: str = "gated") -> None:
        super().__init__()
        self.num_scales = num_scales
        self.fusion_type = fusion_type

        if fusion_type == "gated":
            # Gated fusion: learn per-scale gate weights
            self.scale_gate = nn.Sequential(
                nn.Linear(dim * num_scales, dim * 2),
                nn.SiLU(),
                nn.Linear(dim * 2, num_scales),
                nn.Softmax(dim=-1),
            )
        elif fusion_type == "concat":
            self.fuse_proj = nn.Linear(dim * num_scales, dim, bias=False)
        # "weighted_sum" uses a single learned weight per scale
        else:
            self.scale_weights = nn.Parameter(torch.ones(num_scales) / num_scales)

    def forward(self, scale_outputs: list[torch.Tensor]) -> torch.Tensor:
        """
        Args:
            scale_outputs: list of (B, T, dim) tensors, one per scale.

        Returns:
            Fused output of shape (B, T, dim).
        """
        if len(scale_outputs) == 1:
            return scale_outputs[0]

        if self.fusion_type == "gated":
            stacked = torch.cat(scale_outputs, dim=-1)  # (B, T, dim*S)
            gates = self.scale_gate(stacked)             # (B, T, S)
            gates = gates.unsqueeze(-1)                  # (B, T, S, 1)
            stacked = torch.stack(scale_outputs, dim=2)  # (B, T, S, dim)
            return (stacked * gates).sum(dim=2)

        elif self.fusion_type == "concat":
            stacked = torch.cat(scale_outputs, dim=-1)
            return self.fuse_proj(stacked)

        else:  # weighted_sum
            stacked = torch.stack(scale_outputs, dim=-1)  # (B, T, dim, S)
            w = F.softmax(self.scale_weights, dim=0)
            return (stacked * w).sum(dim=-1)


# ══════════════════════════════════════════════════════════════════════
# Speculative Loop Unroller
# ══════════════════════════════════════════════════════════════════════

class SpeculativeUnroller(nn.Module):
    """Predicts optimal number of loop iterations for speculative execution.

    A lightweight predictor estimates the difficulty of the input and
    suggests how many loop iterations to run. A verifier checks if the
    result is satisfactory; if not, additional iterations are executed.
    """

    def __init__(self, dim: int, num_candidates: int = 3) -> None:
        super().__init__()
        self.num_candidates = num_candidates

        # Predict difficulty from prelude output
        self.predictor = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.SiLU(),
            nn.Linear(dim // 4, num_candidates),
        )

        # Verify if output is satisfactory
        self.verifier = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.SiLU(),
            nn.Linear(dim // 4, 1),
            nn.Sigmoid(),
        )

    def predict_loops(self, prelude_output: torch.Tensor, max_loops: int) -> int:
        """Predict optimal number of loops.

        Args:
            prelude_output: (B, T, dim) prelude output.
            max_loops: maximum allowed loops.

        Returns:
            Predicted loop count (1 to max_loops).
        """
        # Pool over sequence dimension
        pooled = prelude_output.mean(dim=1)  # (B, dim)
        logits = self.predictor(pooled)       # (B, num_candidates)

        # Map logits to discrete loop counts
        loop_options = torch.linspace(1, max_loops, self.num_candidates, device=pooled.device)
        weights = F.softmax(logits, dim=-1)
        predicted = (weights * loop_options).sum(dim=-1).round().long().clamp(1, max_loops)
        return int(predicted[0].item()) if predicted.numel() == 1 else int(predicted.mode()[0].item())

    def verify(self, output: torch.Tensor, threshold: float = 0.85) -> bool:
        """Verify if output is satisfactory. Returns True if done."""
        pooled = output.mean(dim=[0, 1])  # scalar per dim → aggregate
        confidence = self.verifier(pooled.unsqueeze(0))
        return confidence.item() > threshold


# ══════════════════════════════════════════════════════════════════════
# Loop Index Embedding
# ══════════════════════════════════════════════════════════════════════

def loop_index_embedding(
    h: torch.Tensor,
    loop_idx: int,
    loop_dim: Optional[int] = None,
) -> torch.Tensor:
    """Inject sinusoidal loop-index signal into hidden state.

    Helps the recurrent block distinguish which iteration it's on,
    enabling depth-aware behavior even though weights are shared.
    """
    B, T, D = h.shape
    device = h.device
    if loop_dim is None:
        loop_dim = D
    # Sinusoidal encoding padded to D
    position = torch.tensor([loop_idx], device=device, dtype=torch.float32)
    div_term = torch.exp(
        torch.arange(0, loop_dim, 2, device=device, dtype=torch.float32)
        * (-math.log(10000.0) / loop_dim)
    )
    pe_small = torch.zeros(loop_dim, device=device)
    pe_small[0::2] = torch.sin(position * div_term)
    pe_small[1::2] = torch.cos(position * div_term)
    # Pad to full dimension if needed
    if loop_dim < D:
        pe = torch.zeros(D, device=device)
        pe[:loop_dim] = pe_small
    else:
        pe = pe_small
    return h + pe.view(1, 1, -1)
