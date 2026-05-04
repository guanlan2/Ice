"""
Mixture-of-Experts FFN with Adaptive Expert Caching.

Based on DeepSeekVo2/V3 fine-grained expert architecture with
two key enhancements:
  1. Adaptive Expert Caching (AEC) — cache & reuse routing decisions
  2. Expert-level balance loss with aux-loss-free bias option
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import IceConfig


# ══════════════════════════════════════════════════════════════════════
# Single Expert FFN
# ══════════════════════════════════════════════════════════════════════

class Expert(nn.Module):
    """Fine-grained SwiGLU FFN expert.

    Each expert has a small hidden_dim so that activating more experts
    keeps total FLOPs comparable to a single dense SwiGLU.
    """

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)  # gate
        self.w3 = nn.Linear(d_model, hidden_dim, bias=False)  # up
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)  # down

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Compute w2(SiLU(w1(x)) ⊙ w3(x))."""
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# ══════════════════════════════════════════════════════════════════════
# Shared Expert FFN (always active)
# ══════════════════════════════════════════════════════════════════════

class SharedExpert(nn.Module):
    """Always-active shared expert capturing cross-domain common knowledge."""

    def __init__(self, d_model: int, hidden_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w3 = nn.Linear(d_model, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# ══════════════════════════════════════════════════════════════════════
# Router Gate
# ══════════════════════════════════════════════════════════════════════

class DeepSeekGate(nn.Module):
    """Token-to-expert routing gate (faithful to DeepSeek-V3).

    Routing algorithm:
      1. scores = softmax(x @ W^T)  — or sigmoid for V3 style
      2. original_scores = scores          — saved for gate weights
      3. [optional] scores += bias         — V3 aux-loss-free routing
      4. [optional] group-limited masking  — V3 device-group routing
      5. indices = topk(scores, K')
      6. weights = original_scores[indices]— un-biased original scores
      7. [sigmoid only] weights /= sum(weights) — re-normalise
      8. weights *= route_scale

    The `original_scores` (full distribution, before bias/masking) are
    returned so the MoE layer can compute expert-level balance loss.
    """

    def __init__(self, cfg: IceConfig) -> None:
        super().__init__()
        self.n_routed = cfg.n_experts
        self.n_activated = cfg.n_experts_per_tok
        self.score_func = cfg.moe_score_func
        self.n_groups = cfg.moe_n_groups
        self.topk_groups = cfg.moe_topk_groups
        self.route_scale = cfg.moe_route_scale

        self.weight = nn.Parameter(torch.empty(cfg.n_experts, cfg.dim))
        nn.init.kaiming_uniform_(self.weight, a=math_sqrt_5_approx())

        # V3-style auxiliary-loss-free bias routing
        self.e_score_correction_bias = nn.Parameter(torch.zeros(cfg.n_experts))

        self.n_experts_per_group = cfg.n_experts // cfg.moe_n_groups if cfg.moe_n_groups > 1 else cfg.n_experts

    def _compute_scores(self, x: torch.Tensor) -> torch.Tensor:
        """Compute raw routing scores."""
        scores = F.linear(x, self.weight).float()
        if self.score_func == "softmax":
            return F.softmax(scores, dim=-1)
        return F.sigmoid(scores)

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B*T, dim) flattened token features.

        Returns:
            topk_idx:   (B*T, K') indices of selected experts
            topk_weight:(B*T, K') gate weights for selected experts
            scores:     (B*T, N_r) full score distribution (for balance loss)
        """
        _, N_r = x.size(0), self.n_routed
        K = self.n_activated

        scores = self._compute_scores(x)
        original_scores = scores.clone()

        # Apply bias routing (V3 style)
        if self.n_groups > 1:
            scores = scores + self.e_score_correction_bias

        # Group-limited masking (V3 device-group routing)
        if self.n_groups > 1 and self.topk_groups < self.n_groups:
            group_scores = scores.view(-1, self.n_groups, self.n_experts_per_group).max(dim=-1)[0]
            _, group_idx = torch.topk(group_scores, self.topk_groups, dim=-1)
            group_mask = torch.zeros_like(scores).view(-1, self.n_groups, self.n_experts_per_group)
            group_mask.scatter_(1, group_idx.unsqueeze(-1).expand(-1, -1, self.n_experts_per_group), 1)
            group_mask = group_mask.view(-1, N_r)
            scores = scores.masked_fill(group_mask == 0, float("-inf"))

        # Top-K selection
        topk_weight, topk_idx = torch.topk(scores, K, dim=-1)

        # Use original (un-biased) scores as gate weights
        topk_weight = original_scores.gather(1, topk_idx)

        # Re-normalise for sigmoid gating
        if self.score_func == "sigmoid":
            topk_weight = topk_weight / topk_weight.sum(dim=-1, keepdim=True).clamp(min=1e-20)

        topk_weight = topk_weight * self.route_scale
        return topk_idx, topk_weight.type_as(x), original_scores


def math_sqrt_5_approx() -> float:
    return 2.23606797749979


# ══════════════════════════════════════════════════════════════════════
# MoE FFN with Adaptive Expert Caching
# ══════════════════════════════════════════════════════════════════════

class MoEFFN(nn.Module):
    """DeepSeek-style Mixture-of-Experts FFN with Adaptive Expert Caching.

    AEC (Adaptive Expert Caching):
      During inference within the recurrent loop, if the routing confidence
      for a token is above the threshold AND the routing decision hasn't
      changed for `stale_iters` iterations, reuse the cached expert
      outputs instead of re-computing. This saves significant compute
      during deep loop iterations.

    Balance loss (DeepSeekMoE §3.3):
      L_ExpBal = α · Σ_i  f_i · P_i
      where f_i = (N_r / (K' · T)) · #{tokens routing to i}
            P_i = (1/T) Σ_t s_{i,t}  (mean soft gate score)
    """

    def __init__(self, cfg: IceConfig) -> None:
        super().__init__()
        self.n_shared = cfg.n_shared_experts
        self.n_routed = cfg.n_experts
        self.n_activated = cfg.n_experts_per_tok
        self.balance_alpha = cfg.moe_balance_alpha
        self.d_model = cfg.dim
        self.expert_hidden = cfg.expert_dim

        # AEC config
        self.aec_enabled = cfg.aec_enabled
        self.aec_threshold = cfg.aec_cache_threshold
        self.aec_stale_iters = cfg.aec_stale_iters

        # Router gate
        self.gate = DeepSeekGate(cfg)

        # Shared experts (always active)
        self.shared_experts = None
        if self.n_shared > 0:
            self.shared_experts = SharedExpert(self.d_model, self.expert_hidden * self.n_shared)

        # Routed experts
        self.experts = nn.ModuleList([
            Expert(self.d_model, self.expert_hidden)
            for _ in range(self.n_routed)
        ])

        # AEC state (reset per forward pass)
        self._aec_cache: Optional[dict] = None
        self._aec_stale_count: Optional[dict] = None
        self._aec_loop_iter: int = 0

    def init_aec(self, batch_tokens: int, device: torch.device) -> None:
        """Initialize AEC state for a new forward pass."""
        if not self.aec_enabled:
            return
        self._aec_cache = {
            "routing": torch.full((batch_tokens, self.n_activated), -1, device=device, dtype=torch.long),
            "weights": torch.zeros(batch_tokens, self.n_activated, device=device),
            "output": torch.zeros(batch_tokens, self.d_model, device=device),
            "confidence": torch.zeros(batch_tokens, device=device),
        }
        self._aec_stale = torch.zeros(batch_tokens, device=device, dtype=torch.long)
        self._aec_loop_iter = 0

    def forward(
        self,
        x: torch.Tensor,
        use_aec: bool = False,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: (B*T, dim) flattened token features.
            use_aec: if True, attempt to use cached expert outputs.

        Returns:
            output: (B*T, dim) MoE output.
            balance_loss: scalar tensor or None (if balance_alpha == 0).
        """
        BT, D = x.shape
        original_shape = x.shape

        # ── Shared expert output (always computed) ──
        shared_out = torch.zeros_like(x)
        if self.shared_experts is not None:
            shared_out = self.shared_experts(x)

        # ── Routing ──
        topk_idx, topk_weight, routing_scores = self.gate(x)

        # ── AEC: check cache ──
        if use_aec and self.aec_enabled and self._aec_cache is not None:
            current_confidence = topk_weight.max(dim=-1)[0]
            routing_match = (topk_idx == self._aec_cache["routing"]).all(dim=-1)
            confidence_ok = current_confidence >= self.aec_threshold
            stale_ok = self._aec_stale < self.aec_stale_iters

            reuse_mask = routing_match & confidence_ok & stale_ok

            if reuse_mask.any():
                # Update staleness
                self._aec_stale[reuse_mask] += 1
                # Use cached output for matching tokens, exclude from computation
                compute_mask = ~reuse_mask
            else:
                compute_mask = torch.ones(BT, dtype=torch.bool, device=x.device)

            # Reset stale counter for non-matching tokens
            self._aec_stale[~routing_match] = 0

            # Update cache
            self._aec_cache["routing"] = topk_idx.clone()
            self._aec_cache["weights"] = topk_weight.clone()
            self._aec_cache["confidence"] = current_confidence.clone()

            self._aec_loop_iter += 1
        else:
            compute_mask = torch.ones(BT, dtype=torch.bool, device=x.device)
            reuse_mask = torch.zeros(BT, dtype=torch.bool, device=x.device)

        # ── Compute expert outputs ──
        routed_out = torch.zeros(BT, self.d_model, device=x.device, dtype=x.dtype)

        # Process each expert: aggregate tokens routed to it
        for i in range(self.n_routed):
            # Find tokens where this expert is among the top-K
            hit_i, hit_slot = (topk_idx == i).nonzero(as_tuple=True)
            if hit_i.numel() == 0:
                continue

            # Check AEC: skip if all tokens for this expert are cached
            if use_aec and self.aec_enabled and self._aec_cache is not None:
                hit_mask = torch.zeros(BT, dtype=torch.bool, device=x.device)
                hit_mask[hit_i] = True
                if (hit_mask & reuse_mask).all() and hit_mask.any():
                    # All hits are in reuse set; skip computation
                    continue

            # Only compute for tokens that need fresh processing
            need_compute = compute_mask[hit_i]
            if not need_compute.any():
                continue

            compute_tokens = hit_i[need_compute]
            compute_slots = hit_slot[need_compute]

            expert_in = x[compute_tokens]
            expert_out = self.experts[i](expert_in)
            weights = topk_weight[compute_tokens, compute_slots].unsqueeze(-1)
            routed_out.index_add_(0, compute_tokens, expert_out * weights)

        # Add cached outputs for reused tokens
        if reuse_mask.any() and self.aec_enabled and self._aec_cache is not None:
            cache_out = self._aec_cache["output"][reuse_mask]
            routed_out.index_add_(0, reuse_mask.nonzero(as_tuple=True)[0], cache_out)

        # Update AEC output cache
        if self.aec_enabled and self._aec_cache is not None:
            self._aec_cache["output"] = routed_out.clone()

        output = routed_out + shared_out

        # ── Balance loss ──
        balance_loss = None
        if self.balance_alpha > 0:
            # f_i: normalised frequency of tokens routed to expert i
            # P_i: mean gate score for expert i
            T = routing_scores.size(0)
            # topk_idx: (BT, K) → match against (1, N_r, 1)
            f_i = (topk_idx.unsqueeze(1) == torch.arange(self.n_routed, device=x.device).view(1, -1, 1)).sum(dim=[0, 2]).float()
            f_i = f_i / (T * self.n_activated)
            P_i = routing_scores.mean(dim=0)
            balance_loss = self.balance_alpha * (f_i * P_i).sum()

        return output, balance_loss
